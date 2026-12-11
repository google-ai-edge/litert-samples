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

#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime.pb.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_factory.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/flags/flag.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/base/custom_model_utils.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/leased_session.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "runtime/proto/speech2text_session_config.pb.h"

ABSL_FLAG(std::string, voxtral_gpu_precision, "",
          "Optional GPU precision override for all Voxtral-Realtime subgraphs "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, voxtral_audio_encoder_gpu_precision, "",
          "Optional GPU precision override for Voxtral-Realtime audio_encoder "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, voxtral_llm_gpu_precision, "",
          "Optional GPU precision override for Voxtral-Realtime llm_backbone "
          "(fp16, fp32).");

namespace litert::omni::speech2text {
namespace {

constexpr absl::string_view kModelNames[] = {
    "voxtral-mini-4b-realtime-2602",
    "voxtral_mini_4b_realtime",
    "voxtral-realtime",
    "mistralai/Voxtral-Mini-4B-Realtime-2602",
};

constexpr int kDefaultNumThreads = 4;
constexpr int kSessionWorkerThreads = 3;

absl::Status ApplySpeech2TextSessionConfig(
    const MessageLite* absl_nullable session_config,
    VoxtralRealtimeModelConfig& config) {
  if (session_config == nullptr) {
    return absl::OkStatus();
  }
  lm::proto::Speech2TextSessionConfig typed_cfg;
  typed_cfg.CheckTypeAndMergeFrom(*session_config);
  if (typed_cfg.has_language() && !typed_cfg.language().empty()) {
    ABSL_RETURN_IF_ERROR(ValidateVoxtralRealtimeLanguage(typed_cfg.language()));
    config.language = typed_cfg.language();
  }
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<OmniSessionFactory>>
GetVoxtralRealtimeSessionFactory(
    absl::string_view model_name, const OmniEngine::Settings& settings,
    const MessageLite* absl_nullable session_config,
    const MessageLite* absl_nullable metadata, ::litert::Environment& env,
    ::litert::Options& /*options*/,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  if (!absl::c_linear_search(kModelNames, model_name)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected model_name: ", model_name));
  }

  ABSL_ASSIGN_OR_RETURN(
      auto unpacked_metadata,
      (ResolveAndUnpackCustomMetadata<lm::proto::Speech2TextMetadata,
                                      lm::proto::VoxtralRealtime>(metadata)));
  if (!unpacked_metadata.metadata.has_sample_rate_hz()) {
    unpacked_metadata.metadata.set_sample_rate_hz(kSampleRateHz);
  }
  VoxtralRealtimeModelConfig config;
  ABSL_ASSIGN_OR_RETURN(
      config.gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_voxtral_gpu_precision)));
  if (!config.gpu_precision.has_value()) {
    config.gpu_precision = EffectiveGpuPrecision(settings);
  }
  ABSL_ASSIGN_OR_RETURN(
      config.audio_encoder_gpu_precision,
      ParseGpuPrecision(
          absl::GetFlag(FLAGS_voxtral_audio_encoder_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.llm_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_voxtral_llm_gpu_precision)));
  if (config.llm_gpu_precision == GpuOptions::Precision::kFp16WithFp32Accum) {
    return absl::InvalidArgumentError(
        "--voxtral_llm_gpu_precision=fp16_32 is not supported by "
        "llm_backbone; use fp16 or fp32.");
  }
  ABSL_RETURN_IF_ERROR(PopulateVoxtralRealtimeConfigFromProto(
      unpacked_metadata.metadata, config));
  ABSL_RETURN_IF_ERROR(ApplySpeech2TextSessionConfig(session_config, config));

  auto shared_env = std::make_shared<Environment>(std::move(env));
  const int num_threads =
      settings.num_threads > 0 ? settings.num_threads : kDefaultNumThreads;
  ABSL_ASSIGN_OR_RETURN(ModelResources model_resources,
                        CreateVoxtralRealtimeResources(
                            config, settings.model_path, settings.cache_dir,
                            ToLmBackend(settings.backend), num_threads,
                            std::move(shared_env), std::move(lm_resources)));

  return std::make_unique<LeasedOmniSessionFactory>(
      std::make_shared<ModelResources>(std::move(model_resources)),
      kSessionWorkerThreads, "Voxtral-Mini-4B-Realtime",
      [config = std::move(config)](
          std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
          std::shared_ptr<ModelResources> absl_nonnull resources,
          std::vector<std::unique_ptr<internal::StageBase>>& stages) {
        return CreateVoxtralRealtimeComponents(config, std::move(input_source),
                                               std::move(resources), stages);
      },
      /*tokenizer=*/nullptr, "voxtral_realtime");
}

[[maybe_unused]] const bool kVoxtralRealtimeRegistered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &GetVoxtralRealtimeSessionFactory,
      .session_config_type_id = "Speech2Text",
  }));
  return true;
}();

}  // namespace
}  // namespace litert::omni::speech2text
