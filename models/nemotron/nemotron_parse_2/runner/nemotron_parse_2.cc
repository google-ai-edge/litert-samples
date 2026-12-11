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
#include <string>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2.pb.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_factory.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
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

ABSL_FLAG(std::string, nemotron_parse_2_gpu_precision, "",
          "Optional GPU precision override for all Nemotron-Parse-2.0 "
          "subgraphs (fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, nemotron_parse_2_vision_gpu_precision, "",
          "Optional GPU precision override for Nemotron-Parse-2.0 "
          "vision_encoder subgraphs (fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, nemotron_parse_2_projector_gpu_precision, "",
          "Optional GPU precision override for Nemotron-Parse-2.0 "
          "cross_kv_projector (fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, nemotron_parse_2_decoder_gpu_precision, "",
          "Optional GPU precision override for Nemotron-Parse-2.0 decoder "
          "(fp16, fp16_32, fp32).");

namespace litert::omni::any2any::nemotron_parse_2 {
namespace {

constexpr absl::string_view kModelNames[] = {
    "nemotron-parse-2.0",
    "nemotron_parse_2",
    "nemotron-parse-2",
    "nemotron_parse_2_0",
    "nemotron-parse",
    "nemotron_parse",
    "nvidia/NVIDIA-Nemotron-Parse-2.0",
    "nvidia/nvidia-nemotron-parse-2.0",
};

void ApplySessionConfigToModelConfig(
    const lm::proto::Any2AnySessionConfig& session_config,
    NemotronParse2ModelConfig& config) {
  if (session_config.has_generate_audio()) {
    config.generate_audio = session_config.generate_audio();
  }
  if (session_config.has_generate_image()) {
    config.generate_image = session_config.generate_image();
  }
  if (session_config.has_max_new_tokens() &&
      session_config.max_new_tokens() > 0) {
    config.max_new_tokens = session_config.max_new_tokens();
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
  if (session_config.has_seed()) {
    config.seed = static_cast<uint64_t>(session_config.seed());
  }
}

absl::StatusOr<std::unique_ptr<OmniSessionFactory>>
GetNemotronParse2SessionFactory(
    absl::string_view model_name, const OmniEngine::Settings& settings,
    const MessageLite* absl_nullable session_config,
    const MessageLite* absl_nullable metadata, ::litert::Environment& env,
    ::litert::Options& /*options*/,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  if (!absl::c_linear_search(kModelNames, model_name)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected model_name: ", model_name));
  }

  using ResolvedNemotronMetadata =
      ResolvedCustomMetadata<lm::proto::Any2AnyMetadata,
                             lm::proto::NemotronParse2>;
  ABSL_ASSIGN_OR_RETURN(
      ResolvedNemotronMetadata resolved_meta,
      (ResolveAndUnpackCustomMetadata<lm::proto::Any2AnyMetadata,
                                      lm::proto::NemotronParse2>(metadata)));
  if (resolved_meta.metadata.supported_languages().empty()) {
    resolved_meta.metadata.add_supported_languages("en-US");
  }
  NemotronParse2ModelConfig config;
  ABSL_ASSIGN_OR_RETURN(
      config.gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_nemotron_parse_2_gpu_precision)));
  if (!config.gpu_precision.has_value()) {
    config.gpu_precision = EffectiveGpuPrecision(settings);
  }
  ABSL_ASSIGN_OR_RETURN(
      config.vision_gpu_precision,
      ParseGpuPrecision(
          absl::GetFlag(FLAGS_nemotron_parse_2_vision_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.projector_gpu_precision,
      ParseGpuPrecision(
          absl::GetFlag(FLAGS_nemotron_parse_2_projector_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.decoder_gpu_precision,
      ParseGpuPrecision(
          absl::GetFlag(FLAGS_nemotron_parse_2_decoder_gpu_precision)));
  PopulateNemotronParse2ConfigFromProto(resolved_meta.custom, config);
  if (session_config != nullptr) {
    lm::proto::Any2AnySessionConfig init_session_cfg;
    init_session_cfg.CheckTypeAndMergeFrom(*session_config);
    ApplySessionConfigToModelConfig(init_session_cfg, config);
  }
  ABSL_RETURN_IF_ERROR(ValidateNemotronParse2ModelConfig(config));

  auto shared_env = std::make_shared<Environment>(std::move(env));
  const int num_threads = settings.num_threads > 0 ? settings.num_threads : 4;
  ABSL_ASSIGN_OR_RETURN(ModelResources model_resources,
                        CreateNemotronParse2Resources(
                            config, settings.model_path, settings.cache_dir,
                            ToLmBackend(settings.backend), num_threads,
                            std::move(shared_env), std::move(lm_resources)));
  auto resources = std::make_shared<ModelResources>(std::move(model_resources));

  LeasedAny2AnySessionOptions lease_options{
      .model_display_name = "Nemotron-Parse-2.0",
  };
  LeasedAny2AnySessionFactory::ComponentBuilder component_builder =
      [base_config = std::move(config)](
          const lm::proto::Any2AnySessionConfig& effective_config,
          std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
          std::shared_ptr<ModelResources> absl_nonnull model_resources,
          std::vector<std::unique_ptr<internal::StageBase>>& stages)
      -> absl::StatusOr<Stage<Output>* absl_nonnull> {
    NemotronParse2ModelConfig session_model_config = base_config;
    ApplySessionConfigToModelConfig(effective_config, session_model_config);
    return CreateNemotronParse2Components(session_model_config,
                                          std::move(input_source),
                                          std::move(model_resources), stages);
  };

  return std::make_unique<LeasedAny2AnySessionFactory>(
      settings, session_config, resolved_meta.metadata,
      /*available_voices=*/std::vector<std::string>{}, std::move(resources),
      std::move(component_builder), std::move(lease_options));
}

[[maybe_unused]] const bool kNemotronParse2Registered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &GetNemotronParse2SessionFactory,
      .session_config_type_id = "Any2Any",
  }));
  return true;
}();

}  // namespace
}  // namespace litert::omni::any2any::nemotron_parse_2
