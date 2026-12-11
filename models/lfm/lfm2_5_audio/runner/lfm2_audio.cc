// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/lfm/lfm2_5_audio/runner/lfm2_audio.pb.h"
#include "models/lfm/lfm2_5_audio/runner/lfm2_audio_factory.h"
#include "models/lfm/lfm2_5_audio/runner/lfm2_audio_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/flags/flag.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "omni/any2any/any2any_session.h"
#include "omni/base/custom_model_utils.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"

ABSL_FLAG(std::string, lfm2_audio_gpu_precision, "",
          "Optional GPU precision override for all LFM2.5-Audio subgraphs "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, lfm2_audio_encoder_gpu_precision, "",
          "Optional GPU precision override for LFM2.5-Audio audio_encoder "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, lfm2_audio_llm_gpu_precision, "",
          "Optional GPU precision override for LFM2.5-Audio llm_backbone "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, lfm2_audio_tts_gpu_precision, "",
          "Optional GPU precision override for LFM2.5-Audio TTS subgraphs "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, lfm2_audio_vocoder_gpu_precision, "",
          "Optional GPU precision override for LFM2.5-Audio audio_vocoder "
          "(fp16, fp16_32, fp32).");

namespace litert::omni::any2any {
namespace {

constexpr absl::string_view kModelNames[] = {
    "lfm2.5-audio-1.5b",
    "LiquidAI/LFM2.5-Audio-1.5B",
    "lfm2_audio",
    "lfm2-audio",
};

void PopulateLfm2AudioConfigFromProto(
    const lm::proto::Any2AnyMetadata& metadata,
    const lm::proto::Lfm2Audio& proto, Lfm2AudioModelConfig& config) {
  if (metadata.has_input_sample_rate_hz() &&
      metadata.input_sample_rate_hz() > 0) {
    config.audio_input_sample_rate_hz = metadata.input_sample_rate_hz();
  }
  if (metadata.has_output_sample_rate_hz() &&
      metadata.output_sample_rate_hz() > 0) {
    config.audio_output_sample_rate_hz = metadata.output_sample_rate_hz();
  }
  if (metadata.has_system_prompt() && !metadata.system_prompt().empty()) {
    config.system_prompt = metadata.system_prompt();
  }
  if (proto.has_llm_hidden_size() && proto.llm_hidden_size() > 0) {
    config.llm_hidden_size = proto.llm_hidden_size();
  }
  if (proto.has_llm_vocab_size() && proto.llm_vocab_size() > 0) {
    config.llm_vocab_size = proto.llm_vocab_size();
  }
  if (proto.has_tts_hidden_size() && proto.tts_hidden_size() > 0) {
    config.tts_hidden_size = proto.tts_hidden_size();
  }
  if (proto.has_tts_vocab_size() && proto.tts_vocab_size() > 0) {
    config.tts_vocab_size = proto.tts_vocab_size();
  }
  if (proto.has_tts_num_codebooks() && proto.tts_num_codebooks() > 0) {
    config.tts_num_codebooks = proto.tts_num_codebooks();
  }
  if (proto.has_audio_mel_bins() && proto.audio_mel_bins() > 0) {
    config.audio_mel_bins = proto.audio_mel_bins();
  }
  if (proto.has_audio_subsampling_factor() &&
      proto.audio_subsampling_factor() > 0) {
    config.audio_subsampling_factor = proto.audio_subsampling_factor();
  }
  if (proto.has_generate_audio()) {
    config.generate_audio = proto.generate_audio();
  }
  if (proto.has_max_new_tokens() && proto.max_new_tokens() > 0) {
    config.max_new_tokens = proto.max_new_tokens();
  }
  if (proto.has_max_tts_tokens() && proto.max_tts_tokens() > 0) {
    config.max_tts_tokens = proto.max_tts_tokens();
  }
  if (proto.has_voice() && !proto.voice().empty()) {
    config.voice_name = proto.voice();
  }
  if (proto.has_language() && !proto.language().empty()) {
    config.language = proto.language();
  }
}

void ApplySessionConfigToModelConfig(
    const lm::proto::Any2AnySessionConfig& session_config,
    Lfm2AudioModelConfig& config) {
  if (session_config.has_generate_audio()) {
    config.generate_audio = session_config.generate_audio();
  }
  if (session_config.has_max_new_tokens() &&
      session_config.max_new_tokens() > 0) {
    config.max_new_tokens = session_config.max_new_tokens();
  }
  if (session_config.has_max_tts_tokens() &&
      session_config.max_tts_tokens() > 0) {
    config.max_tts_tokens = session_config.max_tts_tokens();
  }
  if (session_config.has_temperature()) {
    config.temperature = session_config.temperature();
    config.do_sample = session_config.temperature() > 0.0f;
  }
  if (session_config.has_top_p() && session_config.top_p() > 0.0f) {
    config.top_p = session_config.top_p();
  }
  if (session_config.has_top_k() && session_config.top_k() > 0) {
    config.top_k = session_config.top_k();
  }
  if (session_config.has_tts_temperature()) {
    config.tts_temperature = session_config.tts_temperature();
  }
  if (session_config.has_tts_top_p() && session_config.tts_top_p() > 0.0f) {
    config.tts_top_p = session_config.tts_top_p();
  }
  if (session_config.has_tts_top_k() && session_config.tts_top_k() > 0) {
    config.tts_top_k = session_config.tts_top_k();
  }
  if (session_config.has_system_prompt()) {
    config.system_prompt = session_config.system_prompt();
  }
  if (session_config.has_voice() && !session_config.voice().empty()) {
    config.voice_name = session_config.voice();
  }
  if (session_config.has_language() && !session_config.language().empty()) {
    config.language = session_config.language();
  }
}

std::vector<std::string> BuildAvailableVoices(absl::string_view default_voice) {
  std::vector<std::string> available_voices;
  if (!default_voice.empty()) {
    available_voices.emplace_back(default_voice);
  }
  for (absl::string_view preset_voice :
       {"default", "us_male", "us_female", "uk_male", "uk_female"}) {
    if (!absl::c_linear_search(available_voices, preset_voice)) {
      available_voices.emplace_back(preset_voice);
    }
  }
  return available_voices;
}

absl::StatusOr<std::unique_ptr<OmniSessionFactory>> GetLfm2AudioSessionFactory(
    absl::string_view model_name, const OmniEngine::Settings& settings,
    const MessageLite* absl_nullable session_config,
    const MessageLite* absl_nullable metadata, Environment& env,
    Options& /*options*/,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  if (!absl::c_linear_search(kModelNames, model_name)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected model_name: ", model_name));
  }
  if (lm_resources == nullptr &&
      absl::EndsWithIgnoreCase(settings.model_path, ".litertlm")) {
    ABSL_ASSIGN_OR_RETURN(lm_resources,
                          CreateLmModelResources(settings.model_path));
  }

  using Lfm2ResolvedMetadata =
      ResolvedCustomMetadata<lm::proto::Any2AnyMetadata, lm::proto::Lfm2Audio>;
  ABSL_ASSIGN_OR_RETURN(
      Lfm2ResolvedMetadata resolved,
      (ResolveAndUnpackCustomMetadata<lm::proto::Any2AnyMetadata,
                                      lm::proto::Lfm2Audio>(metadata)));
  if (resolved.metadata.supported_languages().empty()) {
    resolved.metadata.add_supported_languages("en-US");
  }

  Lfm2AudioModelConfig config;
  ABSL_ASSIGN_OR_RETURN(
      config.gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_lfm2_audio_gpu_precision)));
  if (!config.gpu_precision.has_value()) {
    config.gpu_precision = EffectiveGpuPrecision(settings);
  }
  ABSL_ASSIGN_OR_RETURN(
      config.audio_encoder_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_lfm2_audio_encoder_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.llm_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_lfm2_audio_llm_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.tts_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_lfm2_audio_tts_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.vocoder_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_lfm2_audio_vocoder_gpu_precision)));
  PopulateLfm2AudioConfigFromProto(resolved.metadata, resolved.custom, config);
  if (session_config != nullptr) {
    lm::proto::Any2AnySessionConfig init_session_cfg;
    init_session_cfg.CheckTypeAndMergeFrom(*session_config);
    ApplySessionConfigToModelConfig(init_session_cfg, config);
  }

  auto shared_env = std::make_shared<Environment>(std::move(env));
  const int num_threads = settings.num_threads > 0 ? settings.num_threads : 4;
  ABSL_ASSIGN_OR_RETURN(
      ModelResources model_resources,
      CreateLfm2AudioResources(config, settings.model_path, settings.cache_dir,
                               ToLmBackend(settings.backend), num_threads,
                               std::move(shared_env), std::move(lm_resources)));
  auto resources = std::make_shared<ModelResources>(std::move(model_resources));

  LeasedAny2AnySessionOptions lease_options{
      .model_display_name = "LFM2.5-Audio",
      .fallback_default_voice = config.voice_name,
  };
  std::vector<std::string> available_voices =
      BuildAvailableVoices(config.voice_name);
  LeasedAny2AnySessionFactory::ComponentBuilder component_builder =
      [base_config = std::move(config)](
          const lm::proto::Any2AnySessionConfig& effective_config,
          std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
          std::shared_ptr<ModelResources> absl_nonnull model_resources,
          std::vector<std::unique_ptr<internal::StageBase>>& stages)
      -> absl::StatusOr<Stage<Output>* absl_nonnull> {
    Lfm2AudioModelConfig session_model_config = base_config;
    ApplySessionConfigToModelConfig(effective_config, session_model_config);
    return CreateLfm2AudioComponents(session_model_config,
                                     std::move(input_source),
                                     std::move(model_resources), stages);
  };

  return std::make_unique<LeasedAny2AnySessionFactory>(
      settings, session_config, resolved.metadata, std::move(available_voices),
      std::move(resources), std::move(component_builder),
      std::move(lease_options));
}

[[maybe_unused]] const bool kLfm2AudioRegistered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &GetLfm2AudioSessionFactory,
      .session_config_type_id = "Any2Any",
  }));
  return true;
}();

}  // namespace
}  // namespace litert::omni::any2any
