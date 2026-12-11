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

#include "models/openbmb/voxcpm/runner/voxcpm.pb.h"
#include "models/openbmb/voxcpm/runner/voxcpm_factory.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/flags/flag.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "omni/base/custom_model_utils.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/text2speech/stream_text_source.h"
#include "omni/text2speech/tts_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/text2speech_metadata.pb.h"
#include "runtime/proto/text2speech_model_type.pb.h"
#include "runtime/proto/text2speech_session_config.pb.h"

ABSL_FLAG(std::string, voxcpm_gpu_precision, "",
          "Optional GPU precision override for all VoxCPM GPU subgraphs "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, voxcpm_tslm_gpu_precision, "",
          "Optional GPU precision override for VoxCPM tslm "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, voxcpm_ralm_gpu_precision, "",
          "Optional GPU precision override for VoxCPM ralm "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, voxcpm_loc_enc_gpu_precision, "",
          "Optional GPU precision override for VoxCPM loc_enc "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, voxcpm_loc_dit_gpu_precision, "",
          "Optional GPU precision override for VoxCPM loc_dit "
          "(fp16, fp16_32, fp32).");

namespace litert::omni::tts::voxcpm {
namespace {

constexpr absl::string_view kModelNames[] = {
    "voxcpm-1.5", "openbmb/VoxCPM1.5", "voxcpm1.5", "voxcpm_1.5", "voxcpm",
};

void ApplyVoxCpmProtoFields(const lm::proto::VoxCpm& proto,
                            VoxCpmModelConfig& config) {
  if (proto.has_hidden_size()) config.hidden_size = proto.hidden_size();
  if (proto.has_feat_dim()) config.feat_dim = proto.feat_dim();
  if (proto.has_patch_size()) config.patch_size = proto.patch_size();
  if (proto.has_audio_start_token_id()) {
    config.audio_start_token_id = proto.audio_start_token_id();
  }
  if (proto.has_max_cache_length()) {
    config.max_cache_length = proto.max_cache_length();
  }
  if (proto.has_prefill_chunk_size()) {
    config.prefill_chunk_size = proto.prefill_chunk_size();
  }
  if (proto.has_min_patches()) config.min_patches = proto.min_patches();
  if (proto.has_max_patches()) config.max_patches = proto.max_patches();
  if (proto.has_cfm_num_timesteps()) {
    config.cfm_num_timesteps = proto.cfm_num_timesteps();
  }
  if (proto.has_cfm_cfg_value()) config.cfm_cfg_value = proto.cfm_cfg_value();
  if (proto.has_cfm_sway_coef()) config.cfm_sway_coef = proto.cfm_sway_coef();
  if (proto.has_use_cfg_zero_star()) {
    config.use_cfg_zero_star = proto.use_cfg_zero_star();
  }
  if (proto.has_vae_hop_length()) {
    config.vae_hop_length = proto.vae_hop_length();
  }
  if (proto.has_vae_overlap_frames()) {
    config.vae_overlap_frames = proto.vae_overlap_frames();
  }
  if (proto.has_vae_chunk_frames()) {
    config.vae_chunk_frames = proto.vae_chunk_frames();
  }
  if (proto.has_vae_short_chunk_frames()) {
    config.vae_short_chunk_frames = proto.vae_short_chunk_frames();
  }
  if (proto.has_sample_rate_hz()) {
    config.sample_rate_hz = proto.sample_rate_hz();
  }
  if (proto.has_default_seed()) config.default_seed = proto.default_seed();
}

absl::Status ValidateLanguage(
    absl::string_view language,
    const std::vector<std::string>& supported_languages) {
  if (language.empty()) {
    return absl::InvalidArgumentError(
        "Text2SpeechSessionConfig::language must not be empty.");
  }
  if (!supported_languages.empty() &&
      !absl::c_any_of(supported_languages, [&](absl::string_view lang) {
        return absl::EqualsIgnoreCase(lang, language);
      })) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unsupported language '", language,
                     "' for VoxCPM. Supported languages: [",
                     absl::StrJoin(supported_languages, ", "), "]."));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<OmniSessionFactory>> GetVoxCpmSessionFactory(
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

  ABSL_ASSIGN_OR_RETURN(
      auto resolved,
      (ResolveAndUnpackCustomMetadata<lm::proto::Text2SpeechMetadata,
                                      lm::proto::VoxCpm>(metadata)));
  if (resolved.metadata.supported_languages().empty()) {
    resolved.metadata.add_supported_languages("en-US");
    resolved.metadata.add_supported_languages("zh-CN");
  }

  VoxCpmModelConfig config;
  ABSL_ASSIGN_OR_RETURN(
      config.gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_voxcpm_gpu_precision)));
  if (!config.gpu_precision.has_value()) {
    config.gpu_precision = EffectiveGpuPrecision(settings);
  }
  ABSL_ASSIGN_OR_RETURN(
      config.tslm_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_voxcpm_tslm_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.ralm_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_voxcpm_ralm_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.loc_enc_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_voxcpm_loc_enc_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.loc_dit_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_voxcpm_loc_dit_gpu_precision)));
  if (resolved.metadata.output_sample_rate() > 0) {
    config.sample_rate_hz = resolved.metadata.output_sample_rate();
  }
  ApplyVoxCpmProtoFields(resolved.custom, config);
  ABSL_RETURN_IF_ERROR(ValidateVoxCpmModelConfig(config));
  resolved.metadata.set_output_sample_rate(config.sample_rate_hz);

  auto shared_env = std::make_shared<Environment>(std::move(env));
  const int num_threads = settings.num_threads > 0 ? settings.num_threads : 4;
  ABSL_ASSIGN_OR_RETURN(
      ModelResources model_resources,
      CreateVoxCpmResources(config, settings.model_path, settings.cache_dir,
                            ToLmBackend(settings.backend), num_threads,
                            std::move(shared_env), std::move(lm_resources)));
  auto resources = std::make_shared<ModelResources>(std::move(model_resources));

  std::vector<std::string> supported_languages(
      resolved.metadata.supported_languages().begin(),
      resolved.metadata.supported_languages().end());

  return std::make_unique<LeasedTtsSessionFactory>(
      settings, session_config, resolved.metadata,
      /*available_voices=*/std::vector<std::string>{"default"},
      std::move(resources),
      [config, supported_languages = std::move(supported_languages)](
          const lm::proto::Text2SpeechSessionConfig& effective,
          std::unique_ptr<StreamTextSource> text_source,
          std::shared_ptr<ModelResources> model_resources,
          std::vector<std::unique_ptr<internal::StageBase>>& stages)
          -> absl::StatusOr<Stage<Output>* absl_nonnull> {
        ABSL_RETURN_IF_ERROR(
            ValidateLanguage(effective.language(), supported_languages));
        return CreateVoxCpmComponents(config, std::move(text_source),
                                      std::move(model_resources), stages);
      },
      LeasedTtsSessionOptions{.model_display_name = "VoxCPM"});
}

[[maybe_unused]] const bool kVoxCpmRegistered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &GetVoxCpmSessionFactory,
      .session_config_type_id = "Text2Speech",
  }));
  return true;
}();

}  // namespace
}  // namespace litert::omni::tts::voxcpm
