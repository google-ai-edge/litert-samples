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

#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"  // NOLINT: custom_model_utils.h needs the definition of Any.
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5.pb.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_factory.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/flags/flag.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_gpu_options.h"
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

ABSL_FLAG(std::string, minicpm_o_5_5_gpu_precision, "",
          "Optional GPU precision override for all MiniCPM-o 5.5 subgraphs "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, minicpm_o_5_5_llm_gpu_precision, "",
          "Optional GPU precision override for MiniCPM-o 5.5 llm_backbone "
          "(fp16, fp32).");
ABSL_FLAG(std::string, minicpm_o_5_5_vision_gpu_precision, "",
          "Optional GPU precision override for MiniCPM-o 5.5 vision_encoder "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, minicpm_o_5_5_audio_gpu_precision, "",
          "Optional GPU precision override for MiniCPM-o 5.5 audio_encoder "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, minicpm_o_5_5_tts_gpu_precision, "",
          "Optional GPU precision override for MiniCPM-o 5.5 TTS subgraphs "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, minicpm_o_5_5_vocoder_gpu_precision, "",
          "Optional GPU precision override for MiniCPM-o 5.5 audio_vocoder "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(bool, minicpm_o_5_5_enable_thinking, false,
          "Whether to open a `<think>` reasoning block before answering.");
ABSL_FLAG(int32_t, minicpm_o_5_5_max_num_tokens, 0,
          "Optional KV-cache capacity override (max_num_tokens) for "
          "MiniCPM-o 5.5 dynamic-context bundles (e.g., 8192, 65536, 262144; "
          "0 uses bundle metadata default).");

namespace litert::omni::any2any::minicpm_o_5_5 {
namespace {

constexpr absl::string_view kModelNames[] = {
    "minicpm-o-5.5", "openbmb/MiniCPM-o-5_5", "minicpm_o_5_5",
    "minicpmo-5.5",  "minicpmo5.5",
};

absl::Status ApplyPrecisionFlag(absl::string_view flag_value,
                                std::optional<GpuOptions::Precision>& target) {
  ABSL_ASSIGN_OR_RETURN(std::optional<GpuOptions::Precision> parsed,
                        ParseGpuPrecision(flag_value));
  if (parsed.has_value()) {
    target = *parsed;
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<OmniSessionFactory>>
GetMiniCpmO5_5SessionFactory(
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

  lm::proto::Any2AnyMetadata resolved_metadata;
  MiniCpmO5_5ModelConfig config;
  bool populated_from_minicpm_o = false;
  if (metadata != nullptr) {
    lm::proto::Any2AnyMetadata raw_metadata;
    raw_metadata.CheckTypeAndMergeFrom(*metadata);
    if (raw_metadata.has_any2any_model_type() &&
        raw_metadata.any2any_model_type().has_minicpm_o() &&
        !raw_metadata.any2any_model_type().has_custom_model()) {
      resolved_metadata = std::move(raw_metadata);
      ABSL_RETURN_IF_ERROR(PopulateConfigFromMiniCpmOProto(
          resolved_metadata, resolved_metadata.any2any_model_type().minicpm_o(),
          config));
      populated_from_minicpm_o = true;
    }
  }
  if (!populated_from_minicpm_o) {
    using ResolvedType = ResolvedCustomMetadata<lm::proto::Any2AnyMetadata,
                                                lm::proto::MiniCpmO5_5>;
    ABSL_ASSIGN_OR_RETURN(
        ResolvedType resolved,
        (ResolveAndUnpackCustomMetadata<lm::proto::Any2AnyMetadata,
                                        lm::proto::MiniCpmO5_5>(metadata)));
    resolved_metadata = std::move(resolved.metadata);
    ABSL_RETURN_IF_ERROR(
        PopulateConfigFromProto(resolved_metadata, resolved.custom, config));
  }
  if (resolved_metadata.supported_languages().empty()) {
    resolved_metadata.add_supported_languages("en-US");
    resolved_metadata.add_supported_languages("zh-CN");
  }
  if (absl::GetFlag(FLAGS_minicpm_o_5_5_enable_thinking)) {
    config.enable_thinking = true;
  }
  if (const int32_t max_num_tokens_flag =
          absl::GetFlag(FLAGS_minicpm_o_5_5_max_num_tokens);
      max_num_tokens_flag != 0) {
    config.max_num_tokens = max_num_tokens_flag;
  }

  // Precedence: per-subgraph CLI flag > global CLI flag >
  // `EffectiveGpuPrecision(settings)` > embedded bundle metadata > default.
  ABSL_ASSIGN_OR_RETURN(
      std::optional<GpuOptions::Precision> global_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_minicpm_o_5_5_gpu_precision)));
  if (!global_precision.has_value()) {
    global_precision = EffectiveGpuPrecision(settings);
  }
  if (global_precision.has_value()) {
    config.gpu_precision = *global_precision;
    if (*global_precision == GpuOptions::Precision::kFp16WithFp32Accum) {
      ABSL_LOG(WARNING)
          << "MiniCPM-o 5.5 llm_backbone does not support fp16_32 (LlmExecutor "
             "only supports fp16 or fp32); falling back to fp16.";
      config.llm_gpu_precision = GpuOptions::Precision::kFp16;
    } else {
      config.llm_gpu_precision = *global_precision;
    }
    config.vision_gpu_precision = *global_precision;
    config.audio_gpu_precision = *global_precision;
    config.tts_gpu_precision = *global_precision;
    config.vocoder_gpu_precision = *global_precision;
  }
  ABSL_RETURN_IF_ERROR(
      ApplyPrecisionFlag(absl::GetFlag(FLAGS_minicpm_o_5_5_llm_gpu_precision),
                         config.llm_gpu_precision));
  ABSL_RETURN_IF_ERROR(ApplyPrecisionFlag(
      absl::GetFlag(FLAGS_minicpm_o_5_5_vision_gpu_precision),
      config.vision_gpu_precision));
  ABSL_RETURN_IF_ERROR(
      ApplyPrecisionFlag(absl::GetFlag(FLAGS_minicpm_o_5_5_audio_gpu_precision),
                         config.audio_gpu_precision));
  ABSL_RETURN_IF_ERROR(
      ApplyPrecisionFlag(absl::GetFlag(FLAGS_minicpm_o_5_5_tts_gpu_precision),
                         config.tts_gpu_precision));
  ABSL_RETURN_IF_ERROR(ApplyPrecisionFlag(
      absl::GetFlag(FLAGS_minicpm_o_5_5_vocoder_gpu_precision),
      config.vocoder_gpu_precision));
  if (session_config != nullptr) {
    lm::proto::Any2AnySessionConfig init_session_cfg;
    init_session_cfg.CheckTypeAndMergeFrom(*session_config);
    ApplySessionConfigToModelConfig(init_session_cfg, config);
  }
  ABSL_RETURN_IF_ERROR(ValidateMiniCpmO5_5ModelConfig(config));

  auto shared_env = std::make_shared<Environment>(std::move(env));
  const int num_threads = settings.num_threads > 0 ? settings.num_threads : 4;
  ABSL_ASSIGN_OR_RETURN(ModelResources model_resources,
                        CreateMiniCpmO5_5Resources(
                            config, settings.model_path, settings.cache_dir,
                            ToLmBackend(settings.backend), num_threads,
                            std::move(shared_env), std::move(lm_resources)));
  auto resources = std::make_shared<ModelResources>(std::move(model_resources));

  LeasedAny2AnySessionOptions lease_options{
      .model_display_name = "MiniCPM-o-5.5",
      .fallback_default_voice = config.voice_name,
  };
  std::vector<std::string> available_voices = {config.voice_name};
  if (config.voice_name != "default") {
    available_voices.emplace_back("default");
  }
  LeasedAny2AnySessionFactory::ComponentBuilder component_builder =
      [base_config = std::move(config)](
          const lm::proto::Any2AnySessionConfig& effective_config,
          std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
          std::shared_ptr<ModelResources> absl_nonnull model_resources,
          std::vector<std::unique_ptr<internal::StageBase>>& stages)
      -> absl::StatusOr<Stage<Output>* absl_nonnull> {
    MiniCpmO5_5ModelConfig session_model_config = base_config;
    ApplySessionConfigToModelConfig(effective_config, session_model_config);
    return CreateMiniCpmO5_5Components(session_model_config,
                                       std::move(input_source),
                                       std::move(model_resources), stages);
  };

  return std::make_unique<LeasedAny2AnySessionFactory>(
      settings, session_config, resolved_metadata, std::move(available_voices),
      std::move(resources), std::move(component_builder),
      std::move(lease_options));
}

[[maybe_unused]] const bool kMiniCpmO5_5Registered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &GetMiniCpmO5_5SessionFactory,
      .session_config_type_id = "Any2Any",
  }));
  return true;
}();

}  // namespace
}  // namespace litert::omni::any2any::minicpm_o_5_5
