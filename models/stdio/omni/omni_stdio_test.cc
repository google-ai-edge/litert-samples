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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "nlohmann/json.hpp"
#include "omni/base/io_types.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/text2image/text2image_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/any2any_session_config.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "runtime/proto/text2speech_session_config.pb.h"

namespace litert::omni {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::nlohmann::json;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::SizeIs;

// What the fake models have seen.
struct Seen {
  int loads = 0;
  std::vector<std::string> voices;  // Of the sessions.
  std::vector<std::string> prompts;  // Of chat models that were loaded.
  std::vector<OmniSession::Input> inputs;
};

// Gives back `outputs`, or fails if the text of the request is "bad". If it is
// "forever", the first output comes again and again.
class FakeSession : public OmniSession {
 public:
  FakeSession(std::unique_ptr<InputSource> absl_nonnull input,
              std::vector<Output> outputs, Seen* seen)
      : input_(std::move(input)), outputs_(std::move(outputs)), seen_(seen) {}

  void Reset() override {}
  absl::StatusOr<Output> ProcessNext() override {
    while (true) {
      absl::StatusOr<Input> input = input_->GetOutput();
      if (!input.ok()) break;
      const auto* text = std::get_if<TextInput>(&*input);
      if (text != nullptr && text->text == "bad") {
        return absl::InternalError("the model has failed");
      }
      forever_ = text != nullptr && text->text == "forever";
      seen_->inputs.push_back(*std::move(input));
    }
    if (forever_) return outputs_[0];
    if (next_ == outputs_.size()) return absl::OutOfRangeError("the end");
    return outputs_[next_++];
  }
  absl::StatusOr<Output> Flush() override { return TextOutput{}; }
  absl::Status ProcessAsync(OutputCallback) override {
    return absl::UnimplementedError("");
  }

 private:
  std::unique_ptr<InputSource> input_;
  std::vector<Output> outputs_;
  size_t next_ = 0;
  bool forever_ = false;
  Seen* seen_;
};

class FakeFactory : public OmniSessionFactory {
 public:
  FakeFactory(std::vector<OmniSession::Output> outputs, std::string voice,
              Seen* seen)
      : outputs_(std::move(outputs)), voice_(std::move(voice)), seen_(seen) {}

  absl::StatusOr<std::unique_ptr<OmniSession>> Create(
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input) override {
    seen_->voices.push_back(voice_);
    return std::make_unique<FakeSession>(std::move(input), outputs_, seen_);
  }

  static std::string VoiceOf(const MessageLite* absl_nullable config) {
    lm::proto::Text2SpeechSessionConfig tts;
    if (config == nullptr || config->GetTypeName() != tts.GetTypeName()) {
      return "";
    }
    tts.CheckTypeAndMergeFrom(*config);
    return tts.voice();
  }

 private:
  const std::vector<OmniSession::Output> outputs_;
  std::string voice_;
  Seen* seen_;
};

// Registers a model of the kind `type`, such as "Text2Speech".
void Register(absl::string_view name, absl::string_view type,
              std::vector<OmniSession::Output> outputs, Seen* seen) {
  ASSERT_THAT(
      OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
          .model_names = {std::string(name)},
          .get_session_factory =
              [outputs, seen](absl::string_view, const OmniEngine::Settings&,
                              const MessageLite* absl_nullable config,
                              const MessageLite* absl_nullable,
                              ::litert::Environment&, ::litert::Options&,
                              std::shared_ptr<lm::ModelResources> absl_nullable)
              -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
            ++seen->loads;
            lm::proto::Any2AnySessionConfig chat;
            if (config != nullptr &&
                config->GetTypeName() == chat.GetTypeName()) {
              chat.CheckTypeAndMergeFrom(*config);
              seen->prompts.push_back(chat.system_prompt());
            }
            return std::make_unique<FakeFactory>(
                outputs, FakeFactory::VoiceOf(config), seen);
          },
          .session_config_type_id = std::string(type),
      }),
      IsOk());
}

// Serves the model `name` and returns its answers.
std::vector<json> Serve(absl::string_view name,
                        const std::vector<std::string>& requests) {
  OmniEngine::Settings settings;
  settings.model_path = "/fake/model.litertlm";
  settings.cache_dir = ":nocache";
  std::stringstream in;
  for (const std::string& request : requests) in << request << "\n";
  std::stringstream out;
  EXPECT_THAT(ServeOmni(std::string(name), settings, in, out), IsOk());
  std::vector<json> answers;
  for (absl::string_view line :
       absl::StrSplit(out.str(), '\n', absl::SkipEmpty())) {
    EXPECT_TRUE(absl::ConsumePrefix(&line, "@@ ")) << line;
    answers.push_back(json::parse(line));
  }
  return answers;
}

// A WAV file with `count` samples at 8 kHz.
std::string Wav(int count) {
  auto number = [](uint32_t value, int bytes) {
    std::string text;
    for (int i = 0; i < bytes; ++i) text.push_back(value >> (8 * i) & 0xff);
    return text;
  };
  return absl::StrCat("RIFF", number(36 + 2 * count, 4), "WAVEfmt ",
                      number(16, 4), number(1, 2), number(1, 2),
                      number(8000, 4), number(16000, 4), number(2, 2),
                      number(16, 2), "data", number(2 * count, 4),
                      std::string(2 * count, '\1'));
}

TEST(OmniStdioTest, SpeaksWithAnotherVoice) {
  Seen seen;
  Register(
      "fake-voice", "Text2Speech",
      {AudioOutput{.pcm_samples = {0.0f, 1.0f, -2.0f}, .sample_rate_hz = 24000},
       AudioOutput{.pcm_samples = {0.5f}, .sample_rate_hz = 24000}},
      &seen);
  EXPECT_THAT(
      Serve("fake-voice", {R"({"id": 1, "text": "Hi"})",
                           R"({"id": 2, "text": "Hi", "voice": "amy"})"}),
      ElementsAre(
          json({{"ready", true}, {"version", 1}}),
          json({{"id", 1}, {"audio", "AAD/fwGA"}, {"sample_rate", 24000}}),
          json({{"id", 1}, {"audio", "AEA="}, {"sample_rate", 24000}}),
          json({{"id", 1}, {"finish", "stop"}}),
          json({{"id", 2}, {"audio", "AAD/fwGA"}, {"sample_rate", 24000}}),
          json({{"id", 2}, {"audio", "AEA="}, {"sample_rate", 24000}}),
          json({{"id", 2}, {"finish", "stop"}})));
  EXPECT_THAT(seen.voices, ElementsAre("", "amy"));
}

TEST(OmniStdioTest, LoadsAgainIfTheModelNeedsThat) {
  Seen seen;
  Register("fake-ear", "Speech2Text",
           {TextOutput{.confirmed_text = "Hello"}, TextOutput{},
            TextOutput{.confirmed_text = "there."}},
           &seen);
  const std::string sound = absl::Base64Escape(Wav(800));
  const std::vector<json> answers = Serve(
      "fake-ear",
      {json({{"id", 1}, {"audio_file", sound}}).dump(),
       json({{"id", 2}, {"audio_file", sound}}).dump(),
       json({{"id", 3}, {"audio_file", sound}, {"language", "fr"}}).dump()});
  ASSERT_THAT(answers, SizeIs(10));
  EXPECT_EQ(answers[1], json({{"id", 1}, {"text", "Hello"}}));
  EXPECT_EQ(answers[2], json({{"id", 1}, {"text", " there."}}));
  EXPECT_EQ(answers[4], json({{"id", 2}, {"text", "Hello"}}));
  EXPECT_EQ(seen.loads, 2);
  // At 16 kHz.
  ASSERT_THAT(seen.inputs, SizeIs(9));
  const auto* audio = std::get_if<AudioInput>(&seen.inputs[1]);
  ASSERT_NE(audio, nullptr);
  EXPECT_NEAR(audio->pcm_samples.size(), 1600, 2);
}

TEST(OmniStdioTest, DrawsWithTheSizeAndSeedOfARequest) {
  Seen seen;
  Register("fake-brush", "Text2Image",
           {ImageOutput{
               .rgb_data = {1, 2, 3}, .width = 1, .height = 1, .channels = 3}},
           &seen);
  const std::vector<json> answers = Serve(
      "fake-brush", {R"({"id": 7, "text": "a fox", "width": 512, "seed": 0})"});
  ASSERT_THAT(answers, SizeIs(3));
  std::string png;
  ASSERT_TRUE(
      absl::Base64Unescape(answers[1]["image"].get<std::string>(), &png));
  EXPECT_THAT(png, HasSubstr("PNG"));
  const auto* image = std::get_if<ImageGenInputMetadata>(&seen.inputs[0]);
  ASSERT_NE(image, nullptr);
  EXPECT_EQ(image->width, 512);
  EXPECT_EQ(image->height, 0);
  EXPECT_EQ(image->seed, 0);
}

TEST(OmniStdioTest, LeavesTheSeedToTheModel) {
  Seen seen;
  Register("fake-seeds", "Text2Image", {}, &seen);
  Serve("fake-seeds", {R"({"id": 1, "text": "a fox"})",
                       R"({"id": 2, "text": "a fox", "seed": 5000000000})"});
  ASSERT_THAT(seen.inputs, SizeIs(6));
  const auto& first = std::get<ImageGenInputMetadata>(seen.inputs[0]);
  EXPECT_EQ(first.seed, 0);
  const auto& second = std::get<ImageGenInputMetadata>(seen.inputs[3]);
  EXPECT_EQ(second.seed, 5000000000);
}

TEST(OmniStdioTest, RefusesASizeThatTheModelDoesNotDraw) {
  ASSERT_THAT(
      OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
          .model_names = {"fake-square"},
          .get_session_factory =
              [](absl::string_view, const OmniEngine::Settings& settings,
                 const MessageLite* absl_nullable config,
                 const MessageLite* absl_nullable, ::litert::Environment&,
                 ::litert::Options&,
                 std::shared_ptr<lm::ModelResources> absl_nullable)
              -> absl::StatusOr<std::unique_ptr<OmniSessionFactory>> {
            return std::make_unique<text2image::LeasedText2ImageSessionFactory>(
                settings, config, lm::proto::Text2ImageMetadata{},
                /*model_resources=*/nullptr, /*component_builder=*/nullptr,
                text2image::LeasedText2ImageSessionOptions{
                    .default_prompt_params = {.width = 256, .height = 256}});
          },
          .session_config_type_id = "Text2Image",
      }),
      IsOk());
  const std::vector<json> answers =
      Serve("fake-square",
            {R"({"id": 1, "text": "a fox", "width": 512, "height": 512})",
             R"({"id": 2, "text": "a fox", "width": 256, "height": 128})",
             R"({"id": 3, "text": "a fox", "width": 256, "height": 256})"});
  ASSERT_THAT(answers, SizeIs(4));
  EXPECT_EQ(answers[1]["error"], "this model only draws 256x256");
  EXPECT_EQ(answers[2]["error"], "this model only draws 256x256");
  // The size is right here. There is no real model.
  EXPECT_THAT(answers[3]["error"].get<std::string>(),
              HasSubstr("ModelResources"));
}

TEST(OmniStdioTest, RefusesAVoiceThatIsAPath) {
  Seen seen;
  Register("fake-paths", "Text2Speech", {}, &seen);
  for (const std::string voice :
       {"/etc/passwd", "a/af_heart.bin", "..", "C:\\voice.bin"}) {
    const std::vector<json> answers =
        Serve("fake-paths",
              {json({{"id", 1}, {"text", "Hi"}, {"voice", voice}}).dump()});
    ASSERT_THAT(answers, SizeIs(2));
    EXPECT_THAT(answers[1]["error"].get<std::string>(),
                HasSubstr("there is no voice"));
  }
  EXPECT_THAT(seen.voices, SizeIs(0));
}

TEST(OmniStdioTest, GoesOnAfterAWrongRequest) {
  Seen seen;
  Register("fake-errors", "Text2Speech",
           {AudioOutput{.pcm_samples = {0.5f}, .sample_rate_hz = 24000}},
           &seen);
  const std::vector<json> answers =
      Serve("fake-errors",
            {"noise", R"({"id": 1})", R"({"id": 2, "text": 3})",
             R"({"id": 3, "text": "bad"})", R"({"id": 4, "text": "good"})"});
  ASSERT_THAT(answers, SizeIs(7));
  EXPECT_EQ(answers[1], json({{"id", 0}, {"error", "'text' is missing"}}));
  EXPECT_EQ(answers[2], json({{"id", 1}, {"error", "'text' is missing"}}));
  EXPECT_EQ(answers[3], json({{"id", 2}, {"error", "'text' is missing"}}));
  EXPECT_EQ(answers[4], json({{"id", 3}, {"error", "the model has failed"}}));
  EXPECT_EQ(answers[6], json({{"id", 4}, {"finish", "stop"}}));

  Register("fake-deaf", "Speech2Text", {}, &seen);
  const std::vector<json> deaf =
      Serve("fake-deaf", {R"({"id": 1, "audio_file": "?"})",
                          R"({"id": 2, "audio_file": "bm8="})"});
  ASSERT_THAT(deaf, SizeIs(3));
  EXPECT_THAT(deaf[1]["error"].get<std::string>(), HasSubstr("not base64"));
  EXPECT_THAT(deaf[2]["error"].get<std::string>(), HasSubstr("not WAV"));
}

TEST(OmniStdioTest, CancelEndsOnlyTheRequestBefore) {
  Seen seen;
  Register("fake-talker", "Text2Speech",
           {AudioOutput{.pcm_samples = {0.5f}, .sample_rate_hz = 24000}},
           &seen);
  const std::vector<json> answers =
      Serve("fake-talker", {R"({"id": 1, "text": "forever"})", "cancel",
                            R"({"id": 2, "text": "Hi"})"});
  ASSERT_GE(answers.size(), 4);
  EXPECT_EQ(answers[answers.size() - 3],
            json({{"id", 1}, {"finish", "cancelled"}}));
  EXPECT_EQ(answers[answers.size() - 2]["id"], 2);
  EXPECT_EQ(answers.back(), json({{"id", 2}, {"finish", "stop"}}));
}

TEST(OmniStdioTest, ChatsAboutPicturesAndSound) {
  Seen seen;
  Register("fake-chat", "Any2Any",
           {TextOutput{.confirmed_text = "A c"},
            TextOutput{.confirmed_text = "at."},
            AudioOutput{.pcm_samples = {0.5f}, .sample_rate_hz = 24000}},
           &seen);
  const json picture = {{"type", "image_url"},
                        {"image_url", {{"url", "data:image/png;base64,QUJD"}}}};
  const json sound = {
      {"type", "input_audio"},
      {"input_audio", {{"data", absl::Base64Escape(Wav(800))}}}};
  const json text = {{"type", "text"}, {"text", "And this?"}};
  const json request = {
      {"id", 1},
      {"system", "Be brief."},
      {"generate_audio", true},
      {"messages",
       {{{"role", "user"}, {"content", "Hi"}},
        {{"role", "assistant"}, {"content", "Hello"}},
        {{"role", "user"},
         {"content", json::array({picture, sound, text})}}}}};
  const json broken = {
      {"id", 2},
      {"messages",
       json::array({{{"role", "user"},
                     {"content", json::array({{{"image_url",
                                                {{"url", "http://a"}}}}})}}})}};
  const std::vector<json> answers =
      Serve("fake-chat", {request.dump(), broken.dump(), R"({"id": 3})"});
  ASSERT_THAT(answers, SizeIs(7));
  EXPECT_EQ(answers[1], json({{"id", 1}, {"text", "A c"}}));
  EXPECT_EQ(answers[2], json({{"id", 1}, {"text", "at."}}));
  EXPECT_EQ(answers[4], json({{"id", 1}, {"finish", "stop"}}));
  EXPECT_THAT(answers[5]["error"].get<std::string>(), HasSubstr("data: URL"));
  EXPECT_THAT(answers[6]["error"].get<std::string>(), HasSubstr("messages"));
  EXPECT_EQ(seen.prompts.back(),
            "Be brief.\nThe conversation so far:\nuser: Hi\nassistant: Hello");
  ASSERT_GE(seen.inputs.size(), 4);
  const auto* image = std::get_if<ImageInput>(&seen.inputs[0]);
  ASSERT_NE(image, nullptr);
  EXPECT_THAT(image->image_bytes, ElementsAre('A', 'B', 'C'));
  const auto* asked = std::get_if<TextInput>(&seen.inputs[3]);
  ASSERT_NE(asked, nullptr);
  EXPECT_EQ(asked->text, "And this?");
}

TEST(OmniStdioTest, TakesCancelAsJson) {
  Seen seen;
  Register("fake-chatter", "Any2Any", {TextOutput{.confirmed_text = "la"}},
           &seen);
  const std::vector<json> answers = Serve(
      "fake-chatter",
      {R"({"id": 1, "messages": [{"role": "user", "content": "forever"}]})",
       R"({"cancel": 1})"});
  EXPECT_EQ(answers.back(), json({{"id", 1}, {"finish", "cancelled"}}));
}

TEST(OmniStdioTest, ReportsAModelThatCannotBeServed) {
  Seen seen;
  Register("fake-other", "Other", {}, &seen);
  OmniEngine::Settings settings;
  settings.model_path = "/fake/model.litertlm";
  std::stringstream in, out;
  EXPECT_THAT(ServeOmni("fake-other", settings, in, out),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("Other")));
  EXPECT_THAT(ServeOmni("no-such-model", settings, in, out),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_EQ(out.str(), "");
}

}  // namespace
}  // namespace litert::omni
