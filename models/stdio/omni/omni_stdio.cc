/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "models/stdio/omni/omni_stdio.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "miniaudio.h"
#include "nlohmann/json.hpp"
#include "omni/any2any/any2any_session.h"
#include "omni/base/io_types.h"
#include "omni/base/model_utils.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/text2image/text2image_session.h"
#include "omni/text2speech/tts_session.h"
#include "runtime/proto/any2any_session_config.pb.h"
#include "runtime/proto/speech2text_session_config.pb.h"
#include "runtime/proto/text2image_session_config.pb.h"
#include "runtime/proto/text2speech_session_config.pb.h"
#include "stb_image_write.h"

namespace litert::omni {
namespace {

using ::litert::lm::proto::Any2AnySessionConfig;
using ::litert::lm::proto::Speech2TextSessionConfig;
using ::litert::lm::proto::Text2ImageSessionConfig;
using ::litert::lm::proto::Text2SpeechSessionConfig;
using ::nlohmann::ordered_json;

// Reads the requests on a thread of its own, so that `cancel` is seen at once.
class Requests {
 public:
  explicit Requests(std::istream& in) : in_(in), reader_([this] { Read(); }) {}
  ~Requests() { reader_.join(); }

  // Waits for the next request. False after the last one.
  bool Next(std::string& line) {
    absl::MutexLock lock(mutex_);
    mutex_.Await(absl::Condition(this, &Requests::HasNext));
    if (!has_line_) return false;
    line = std::move(line_);
    has_line_ = false;
    ++taken_;
    return true;
  }

  // Whether the request that `Next` gave last should end.
  bool cancelled() const {
    return cancelled_.load(std::memory_order_acquire) >= taken_;
  }

 private:
  bool HasNext() const ABSL_SHARED_LOCKS_REQUIRED(mutex_) {
    return has_line_ || ended_;
  }
  bool HasSpace() const ABSL_SHARED_LOCKS_REQUIRED(mutex_) {
    return !has_line_;
  }

  void Read() {
    int64_t count = 0;
    for (std::string line; std::getline(in_, line);) {
      if (line == "cancel" || absl::StartsWith(line, "{\"cancel\"")) {
        cancelled_.store(count, std::memory_order_release);
        continue;
      }
      ++count;
      absl::MutexLock lock(mutex_);
      mutex_.Await(absl::Condition(this, &Requests::HasSpace));
      line_ = std::move(line);
      has_line_ = true;
    }
    absl::MutexLock lock(mutex_);
    ended_ = true;
  }

  std::istream& in_;
  absl::Mutex mutex_;
  std::string line_ ABSL_GUARDED_BY(mutex_);
  bool has_line_ ABSL_GUARDED_BY(mutex_) = false;
  bool ended_ ABSL_GUARDED_BY(mutex_) = false;
  std::atomic<int64_t> cancelled_ = 0;  // Up to which request.
  int64_t taken_ = 0;
  std::thread reader_;  // Last, as it uses the others.
};

// The version of the lines. Changes if an older caller cannot read them.
constexpr int kVersion = 1;

enum class Task { kTranscribe, kSpeak, kImage, kChat };

// By the settings of a session, as models can have metadata of their own.
absl::StatusOr<Task> TaskOf(absl::string_view config_type) {
  if (config_type == "litert.lm.proto.Speech2TextSessionConfig") {
    return Task::kTranscribe;
  }
  if (config_type == "litert.lm.proto.Text2SpeechSessionConfig") {
    return Task::kSpeak;
  }
  if (config_type == "litert.lm.proto.Text2ImageSessionConfig") {
    return Task::kImage;
  }
  if (config_type == "litert.lm.proto.Any2AnySessionConfig") return Task::kChat;
  return absl::UnimplementedError(
      absl::StrCat("unknown kind of model: ", config_type));
}

// How much the windows of models that hear one window at a time overlap.
constexpr float kOverlapRatio = 0.4f;

// --- Fields of a request. One of the wrong type counts as missing.

std::string GetString(const ordered_json& body, const std::string& name) {
  auto it = body.find(name);
  return it != body.end() && it->is_string() ? it->get<std::string>() : "";
}

std::optional<int> GetInt(const ordered_json& body, const std::string& name,
                          int min) {
  auto it = body.find(name);
  // The check for a larger number comes first, as it would wrap around.
  if (it == body.end() || !it->is_number_integer() || *it > INT32_MAX ||
      *it < min) {
    return std::nullopt;
  }
  return it->get<int>();
}

std::optional<float> GetFloat(const ordered_json& body,
                              const std::string& name) {
  auto it = body.find(name);
  if (it == body.end() || !it->is_number()) return std::nullopt;
  return it->get<float>();
}

bool GetBool(const ordered_json& body, const std::string& name) {
  auto it = body.find(name);
  return it != body.end() && it->is_boolean() && it->get<bool>();
}

absl::StatusOr<std::string> GetBytes(const ordered_json& body,
                                     const std::string& name) {
  std::string bytes;
  if (!absl::Base64Unescape(GetString(body, name), &bytes)) {
    return absl::InvalidArgumentError(
        absl::StrCat("'", name, "' is not base64"));
  }
  return bytes;
}

// The text of a message, whose content can also be a list of parts.
std::string TextOf(const ordered_json& message) {
  auto content = message.find("content");
  if (content == message.end() || !content->is_array()) {
    return GetString(message, "content");
  }
  std::vector<std::string> texts;
  for (const ordered_json& part : *content) {
    std::string text = GetString(part, "text");
    if (!text.empty()) texts.push_back(std::move(text));
  }
  return absl::StrJoin(texts, "\n");
}

// The system prompt, and the text of all messages but the last one.
std::string SystemPrompt(const ordered_json& request) {
  std::string prompt = GetString(request, "system");
  auto messages = request.find("messages");
  if (messages == request.end() || messages->size() < 2) return prompt;
  absl::StrAppend(&prompt, prompt.empty() ? "" : "\n",
                  "The conversation so far:");
  for (size_t i = 0; i + 1 < messages->size(); ++i) {
    const ordered_json& message = (*messages)[i];
    absl::StrAppend(&prompt, "\n", GetString(message, "role"), ": ",
                    TextOf(message));
  }
  return prompt;
}

std::unique_ptr<MessageLite> ChatConfig(const ordered_json& request) {
  auto config = std::make_unique<Any2AnySessionConfig>();
  config->set_generate_audio(GetBool(request, "generate_audio"));
  std::string prompt = SystemPrompt(request);
  if (!prompt.empty()) config->set_system_prompt(std::move(prompt));
  const std::string voice = GetString(request, "voice");
  if (!voice.empty()) config->set_voice(voice);
  const std::string language = GetString(request, "language");
  if (!language.empty()) config->set_language(language);
  if (auto v = GetInt(request, "max_tokens", 1)) config->set_max_new_tokens(*v);
  if (auto v = GetFloat(request, "temperature")) config->set_temperature(*v);
  if (auto v = GetFloat(request, "top_p")) config->set_top_p(*v);
  if (auto v = GetInt(request, "top_k", 1)) config->set_top_k(*v);
  if (auto v = GetInt(request, "seed", 0)) config->set_seed(*v);
  return config;
}

// Paths are refused, as a model could open any file that is named as a voice.
absl::Status CheckVoice(const std::string& voice,
                        const std::vector<std::string>& voices) {
  if (voice.empty()) return absl::OkStatus();
  if (absl::StrContains(voice, '/') || absl::StrContains(voice, '\\') ||
      absl::StrContains(voice, "..") ||
      (!voices.empty() && !absl::c_linear_search(voices, voice))) {
    return absl::InvalidArgumentError(
        absl::StrCat("there is no voice '", voice, "'"));
  }
  return absl::OkStatus();
}

// --- Sound and pictures.

// Decodes a WAV, FLAC or MP3 file into mono samples of
// `kDefaultInputSampleRateHz`.
absl::StatusOr<std::vector<float>> DecodeAudioFile(const std::string& file) {
  ma_decoder_config config = ma_decoder_config_init(
      ma_format_f32, /*outputChannels=*/1, kDefaultInputSampleRateHz);
  ma_decoder decoder;
  if (ma_decoder_init_memory(file.data(), file.size(), &config, &decoder) !=
      MA_SUCCESS) {
    return absl::InvalidArgumentError("the sound is not WAV, FLAC or MP3");
  }
  absl::Cleanup uninit = [&decoder] { ma_decoder_uninit(&decoder); };
  std::vector<float> samples;
  std::vector<float> chunk(kDefaultInputSampleRateHz);
  while (true) {
    ma_uint64 read = 0;
    const ma_result result =
        ma_decoder_read_pcm_frames(&decoder, chunk.data(), chunk.size(), &read);
    samples.insert(samples.end(), chunk.begin(), chunk.begin() + read);
    if (result == MA_AT_END || read == 0) return samples;
    if (result != MA_SUCCESS) {
      return absl::InvalidArgumentError("the sound file is damaged");
    }
  }
}

std::vector<float> FromPcm16(absl::string_view bytes) {
  std::vector<float> samples;
  samples.reserve(bytes.size() / 2);
  for (size_t i = 0; i + 1 < bytes.size(); i += 2) {
    const uint16_t value = static_cast<uint8_t>(bytes[i]) |
                           static_cast<uint8_t>(bytes[i + 1]) << 8;
    samples.push_back(static_cast<int16_t>(value) / 32768.0f);
  }
  return samples;
}

absl::Status PushAudio(std::vector<float> samples, int rate,
                       PushInputSource& input) {
  if (samples.empty()) return absl::OkStatus();
  ABSL_RETURN_IF_ERROR(input.PushInput(OmniSession::AudioInputMetadata{
      .sample_rate_hz = rate, .num_channels = 1}));
  return input.PushInput(
      OmniSession::AudioInput{.pcm_samples = std::move(samples)});
}

// Gives the last message to a session: pictures and sound, then the text.
absl::Status PushMessage(const ordered_json& request, PushInputSource& input) {
  auto messages = request.find("messages");
  if (messages == request.end() || !messages->is_array() || messages->empty() ||
      !messages->back().is_object()) {
    return absl::InvalidArgumentError("'messages' is missing");
  }
  const ordered_json& message = messages->back();
  auto content = message.find("content");
  if (content != message.end() && content->is_array()) {
    for (const ordered_json& part : *content) {
      if (part.contains("image_url")) {
        const std::string url = GetString(part["image_url"], "url");
        const std::pair<absl::string_view, absl::string_view> halves =
            absl::StrSplit(url, absl::MaxSplits(";base64,", 1));
        std::string bytes;
        if (!absl::StartsWith(url, "data:") ||
            !absl::Base64Unescape(halves.second, &bytes) || bytes.empty()) {
          return absl::InvalidArgumentError("a picture is not a data: URL");
        }
        ABSL_RETURN_IF_ERROR(input.PushInput(
            OmniSession::ImageInput{.image_bytes = {bytes.begin(),
                                                    bytes.end()}}));
      } else if (part.contains("input_audio")) {
        const ordered_json& audio = part["input_audio"];
        ABSL_ASSIGN_OR_RETURN(const std::string bytes, GetBytes(audio, "data"));
        const std::string format = GetString(audio, "format");
        int rate = kDefaultInputSampleRateHz;
        std::vector<float> samples;
        if (format == "pcm" || format == "pcm16") {
          rate = GetInt(audio, "sample_rate", 1).value_or(rate);
          samples = FromPcm16(bytes);
        } else {
          ABSL_ASSIGN_OR_RETURN(samples, DecodeAudioFile(bytes));
        }
        ABSL_RETURN_IF_ERROR(PushAudio(std::move(samples), rate, input));
      }
    }
  }
  std::string text = TextOf(message);
  if (text.empty()) return absl::OkStatus();
  return input.PushInput(OmniSession::TextInput{.text = std::move(text)});
}

// Returns little-endian 16-bit samples.
std::string ToPcm16(const std::vector<float>& samples) {
  std::string bytes;
  bytes.reserve(samples.size() * 2);
  for (float sample : samples) {
    if (!std::isfinite(sample)) sample = 0.0f;
    const auto value = static_cast<uint16_t>(static_cast<int16_t>(
        std::lround(std::clamp(sample, -1.0f, 1.0f) * 32767.0f)));
    bytes.push_back(static_cast<char>(value & 0xff));
    bytes.push_back(static_cast<char>(value >> 8));
  }
  return bytes;
}

void AppendTo(void* text, void* data, int size) {
  static_cast<std::string*>(text)->append(static_cast<const char*>(data), size);
}

absl::StatusOr<std::string> ToPng(const ImageOutput& image) {
  const size_t expected = static_cast<size_t>(std::max(image.width, 0)) *
                          std::max(image.height, 0) *
                          std::max(image.channels, 0);
  if (expected == 0 || image.rgb_data.size() < expected) {
    return absl::InternalError("the model returned a broken picture");
  }
  std::string png;
  if (stbi_write_png_to_func(&AppendTo, &png, image.width, image.height,
                             image.channels, image.rgb_data.data(),
                             image.width * image.channels) == 0) {
    return absl::InternalError("could not write a PNG");
  }
  return png;
}

// --- The loaded model.

// Gives `factory` other settings for its next session, if it is an `F`. The
// factory reads them for each session, but Omni only takes them when the model
// is loaded, and that would take seconds for another voice.
template <typename F, typename Config>
bool SetConfig(OmniSessionFactory* factory, const MessageLite& config) {
  auto* known = dynamic_cast<F*>(factory);
  if (known == nullptr) return false;
  // The object is not const, only this accessor is.
  auto& current = const_cast<Config&>(known->session_config());
  current.Clear();
  current.CheckTypeAndMergeFrom(config);
  return true;
}

class Server {
 public:
  Server(std::string model_name, Task task, OmniEngine::Settings settings,
         std::ostream& out)
      : model_name_(std::move(model_name)),
        task_(task),
        settings_(std::move(settings)),
        out_(out) {}

  // Loads the model and says so.
  absl::Status Load() {
    // A model that can speak has to load what it needs for that now. One that
    // cannot refuses to load that way.
    if (task_ != Task::kChat || !Configure({{"generate_audio", true}}).ok()) {
      ABSL_RETURN_IF_ERROR(Configure(ordered_json::object()));
    }
    ordered_json ready = {{"ready", true}, {"version", kVersion}};
    if (auto* tts = dynamic_cast<tts::TtsSessionFactory*>(factory_.get())) {
      voices_ = tts->GetAvailableVoices();
      ready["voices"] = voices_;
    }
    Write(ready);
    return absl::OkStatus();
  }

  // Answers one request, unless it is cancelled before.
  void Answer(const ordered_json& request, const Requests& requests) {
    id_ = GetInt(request, "id", 0).value_or(0);
    if (absl::Status status = Run(request, requests); !status.ok()) {
      Write({{"id", id_}, {"error", std::string(status.message())}});
    } else {
      Write({{"id", id_},
             {"finish", requests.cancelled() ? "cancelled" : "stop"}});
    }
  }

 private:
  void Write(const ordered_json& line) {
    out_ << "@@ "
         << line.dump(-1, ' ', false, ordered_json::error_handler_t::replace)
         << std::endl;
  }

  // Makes the next session use the voice and language of a request.
  absl::Status Configure(const ordered_json& request) {
    const std::string language = GetString(request, "language");
    std::unique_ptr<MessageLite> config;
    if (task_ == Task::kTranscribe) {
      auto asr = std::make_unique<Speech2TextSessionConfig>();
      asr->set_overlap_ratio(kOverlapRatio);
      if (!language.empty()) asr->set_language(language);
      config = std::move(asr);
    } else if (task_ == Task::kSpeak) {
      auto tts = std::make_unique<Text2SpeechSessionConfig>();
      tts->set_language(language.empty() ? "en-US" : language);
      const std::string voice = GetString(request, "voice");
      if (!voice.empty()) tts->set_voice(voice);
      config = std::move(tts);
    } else if (task_ == Task::kChat) {
      config = ChatConfig(request);
    } else {
      // Size, steps and seed go with each prompt.
      config = std::make_unique<Text2ImageSessionConfig>();
    }
    std::string key = config->SerializeAsString();
    if (factory_ != nullptr && key == config_key_) return absl::OkStatus();
    if (!SetConfig<tts::TtsSessionFactory, Text2SpeechSessionConfig>(
            factory_.get(), *config) &&
        !SetConfig<any2any::Any2AnySessionFactory, Any2AnySessionConfig>(
            factory_.get(), *config)) {
      factory_.reset();  // First, or both would be in memory.
      ABSL_ASSIGN_OR_RETURN(factory_,
                            OmniRegistry::Get().CreateSessionFactory(
                                model_name_, settings_, config.get()));
    }
    config_key_ = std::move(key);
    return absl::OkStatus();
  }

  // The models draw one size only, and would not say that they ignore another.
  absl::Status CheckSize(const ImageGenInputMetadata& image) const {
    auto* factory = dynamic_cast<const text2image::Text2ImageSessionFactory*>(
        factory_.get());
    if (factory == nullptr) return absl::OkStatus();
    const ImageGenInputMetadata model = factory->ResolveDefaultPromptParams();
    if ((image.width != 0 && image.width != model.width) ||
        (image.height != 0 && image.height != model.height)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "this model only draws ", model.width, "x", model.height));
    }
    return absl::OkStatus();
  }

  // Gives the text or the sound of a request to a session.
  absl::Status Push(const ordered_json& request, PushInputSource& input) {
    if (task_ == Task::kTranscribe) {
      ABSL_ASSIGN_OR_RETURN(const std::string file,
                            GetBytes(request, "audio_file"));
      ABSL_ASSIGN_OR_RETURN(std::vector<float> samples, DecodeAudioFile(file));
      ABSL_RETURN_IF_ERROR(
          PushAudio(std::move(samples), kDefaultInputSampleRateHz, input));
    } else if (task_ == Task::kChat) {
      ABSL_RETURN_IF_ERROR(CheckVoice(GetString(request, "voice"), voices_));
      ABSL_RETURN_IF_ERROR(PushMessage(request, input));
    } else {
      std::string text = GetString(request, "text");
      if (text.empty()) return absl::InvalidArgumentError("'text' is missing");
      if (task_ == Task::kSpeak) {
        ABSL_RETURN_IF_ERROR(CheckVoice(GetString(request, "voice"), voices_));
      }
      if (task_ == Task::kImage) {
        ImageGenInputMetadata image;
        // Zero means the default of the model.
        image.width = GetInt(request, "width", 1).value_or(0);
        image.height = GetInt(request, "height", 1).value_or(0);
        image.num_inference_steps = GetInt(request, "steps", 1).value_or(0);
        image.seed = 0;
        auto seed = request.find("seed");
        if (seed != request.end() && seed->is_number_unsigned()) {
          image.seed = seed->get<uint64_t>();
        }
        ABSL_RETURN_IF_ERROR(CheckSize(image));
        ABSL_RETURN_IF_ERROR(input.PushInput(std::move(image)));
      }
      ABSL_RETURN_IF_ERROR(
          input.PushInput(OmniSession::TextInput{.text = std::move(text)}));
    }
    input.Finish();
    return absl::OkStatus();
  }

  absl::Status WriteOutput(const OmniSession::Output& output) {
    if (const auto* text = std::get_if<TextOutput>(&output)) {
      if (text->confirmed_text.empty()) return absl::OkStatus();
      // The pieces of a recognizer come without the spaces between them.
      const bool space = wrote_text_ && task_ != Task::kChat;
      Write({{"id", id_},
             {"text", absl::StrCat(space ? " " : "", text->confirmed_text)}});
      wrote_text_ = true;
    } else if (const auto* audio = std::get_if<AudioOutput>(&output)) {
      if (audio->pcm_samples.empty()) return absl::OkStatus();
      Write({{"id", id_},
             {"audio", absl::Base64Escape(ToPcm16(audio->pcm_samples))},
             {"sample_rate", audio->sample_rate_hz}});
    } else if (const auto* image = std::get_if<ImageOutput>(&output)) {
      ABSL_ASSIGN_OR_RETURN(std::string png, ToPng(*image));
      Write({{"id", id_}, {"image", absl::Base64Escape(png)}});
    }
    return absl::OkStatus();
  }

  absl::Status Run(const ordered_json& request, const Requests& requests) {
    wrote_text_ = false;
    auto input = std::make_unique<PushInputSource>();
    // Before the model is touched, as this can be wrong.
    ABSL_RETURN_IF_ERROR(Push(request, *input));
    ABSL_RETURN_IF_ERROR(Configure(request));
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<OmniSession> session,
                          factory_->Create(std::move(input)));
    while (true) {
      if (requests.cancelled()) return absl::OkStatus();
      absl::StatusOr<OmniSession::Output> output = session->ProcessNext();
      if (absl::IsNotFound(output.status()) ||
          absl::IsOutOfRange(output.status())) {
        break;  // There is no more.
      }
      ABSL_RETURN_IF_ERROR(output.status());
      ABSL_RETURN_IF_ERROR(WriteOutput(*output));
    }
    ABSL_ASSIGN_OR_RETURN(OmniSession::Output rest, session->Flush());
    return WriteOutput(rest);
  }

  const std::string model_name_;
  const Task task_;
  const OmniEngine::Settings settings_;
  std::ostream& out_;
  std::unique_ptr<OmniSessionFactory> factory_;
  std::string config_key_;  // What `factory_` was configured with.
  std::vector<std::string> voices_;
  int id_ = 0;  // Of the request that runs.
  bool wrote_text_ = false;
};

}  // namespace

absl::Status ServeOmni(std::string model_name, OmniEngine::Settings settings,
                       std::istream& in, std::ostream& out) {
  if (model_name.empty()) {
    ABSL_ASSIGN_OR_RETURN(model_name, OmniRegistry::Get().FindModelNameForPath(
                                          settings.model_path));
  }
  ABSL_ASSIGN_OR_RETURN(const OmniRegistry::RegisteredModel registered,
                        OmniRegistry::Get().GetRegisteredModel(model_name));
  ABSL_ASSIGN_OR_RETURN(const Task task,
                        TaskOf(registered.session_config_proto_type_id));

  Server server(std::move(model_name), task, std::move(settings), out);
  ABSL_RETURN_IF_ERROR(server.Load());
  Requests requests(in);
  for (std::string line; requests.Next(line);) {
    const ordered_json request =
        ordered_json::parse(line, /*cb=*/nullptr, /*allow_exceptions=*/false);
    // Something that is not an object has no fields, so it gets an error.
    server.Answer(request.is_object() ? request : ordered_json::object(),
                  requests);
  }
  return absl::OkStatus();
}

}  // namespace litert::omni
