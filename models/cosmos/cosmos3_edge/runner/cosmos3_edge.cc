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

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge.pb.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_factory.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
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
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"

ABSL_FLAG(std::string, cosmos3_edge_gpu_precision, "",
          "Optional GPU precision override for all Cosmos3-Edge subgraphs "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, cosmos3_edge_vision_gpu_precision, "",
          "Optional GPU precision override for Cosmos3-Edge vision_encoder "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, cosmos3_edge_llm_gpu_precision, "",
          "Optional GPU precision override for Cosmos3-Edge llm_backbone "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, cosmos3_edge_dit_gpu_precision, "",
          "Optional GPU precision override for Cosmos3-Edge cosmos3_gen_dit "
          "(fp16, fp16_32, fp32).");
ABSL_FLAG(std::string, cosmos3_edge_vae_gpu_precision, "",
          "Optional GPU precision override for Cosmos3-Edge "
          "cosmos3_vae_decoder (fp16, fp16_32, fp32).");

namespace litert::omni::any2any {
namespace {

constexpr absl::string_view kModelNames[] = {
    "cosmos3-edge",
    "cosmos3_edge",
    "nvidia/Cosmos3-Edge",
    "nvidia/cosmos3-edge",
};

void ApplySessionConfigToModelConfig(
    const lm::proto::Any2AnySessionConfig& session_config,
    Cosmos3EdgeModelConfig& config) {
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
  if (session_config.has_cfg_weight() && session_config.cfg_weight() >= 0.0f) {
    config.cfg_weight = session_config.cfg_weight();
  }
  if (session_config.has_seed()) {
    config.seed = static_cast<uint64_t>(session_config.seed());
  }
  if (session_config.has_system_prompt()) {
    config.system_prompt = session_config.system_prompt();
  }
}

absl::StatusOr<std::unique_ptr<OmniSessionFactory>> CreateSessionFactory(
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
      auto resolved_metadata,
      (ResolveAndUnpackCustomMetadata<lm::proto::Any2AnyMetadata,
                                      lm::proto::Cosmos3Edge>(metadata)));
  if (resolved_metadata.metadata.supported_languages().empty()) {
    resolved_metadata.metadata.add_supported_languages("en-US");
  }
  Cosmos3EdgeModelConfig config;
  ABSL_ASSIGN_OR_RETURN(
      config.gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_cosmos3_edge_gpu_precision)));
  if (!config.gpu_precision.has_value()) {
    config.gpu_precision = EffectiveGpuPrecision(settings);
  }
  ABSL_ASSIGN_OR_RETURN(
      config.vision_gpu_precision,
      ParseGpuPrecision(
          absl::GetFlag(FLAGS_cosmos3_edge_vision_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.llm_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_cosmos3_edge_llm_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.dit_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_cosmos3_edge_dit_gpu_precision)));
  ABSL_ASSIGN_OR_RETURN(
      config.vae_gpu_precision,
      ParseGpuPrecision(absl::GetFlag(FLAGS_cosmos3_edge_vae_gpu_precision)));
  if (resolved_metadata.metadata.has_system_prompt()) {
    config.system_prompt = resolved_metadata.metadata.system_prompt();
  }
  PopulateCosmos3EdgeConfigFromProto(resolved_metadata.custom, config);
  if (session_config != nullptr) {
    lm::proto::Any2AnySessionConfig init_session_cfg;
    init_session_cfg.CheckTypeAndMergeFrom(*session_config);
    ApplySessionConfigToModelConfig(init_session_cfg, config);
  }

  auto shared_env = std::make_shared<Environment>(std::move(env));
  const int num_threads = settings.num_threads > 0 ? settings.num_threads : 4;
  const lm::Backend lm_backend = ToLmBackend(settings.backend);
  ABSL_ASSIGN_OR_RETURN(
      ModelResources model_resources,
      CreateCosmos3EdgeResources(config, settings.model_path,
                                 settings.cache_dir, lm_backend, num_threads,
                                 std::move(shared_env),
                                 std::move(lm_resources)));
  auto resources = std::make_shared<ModelResources>(std::move(model_resources));

  LeasedAny2AnySessionOptions lease_options{
      .model_display_name = "Cosmos3-Edge",
  };
  LeasedAny2AnySessionFactory::ComponentBuilder component_builder =
      [base_config = std::move(config), model_path = settings.model_path,
       cache_dir = settings.cache_dir, lm_backend, num_threads](
          const lm::proto::Any2AnySessionConfig& effective_config,
          std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
          std::shared_ptr<ModelResources> absl_nonnull model_resources,
          std::vector<std::unique_ptr<internal::StageBase>>& stages)
      -> absl::StatusOr<Stage<Output>* absl_nonnull> {
    Cosmos3EdgeModelConfig session_model_config = base_config;
    ApplySessionConfigToModelConfig(effective_config, session_model_config);
    if (session_model_config.generate_image) {
      ABSL_RETURN_IF_ERROR(EnsureCosmos3EdgeGenerationResources(
          session_model_config, model_path, cache_dir, lm_backend, num_threads,
          *model_resources));
    }
    return CreateCosmos3EdgeComponents(session_model_config,
                                       std::move(input_source),
                                       std::move(model_resources), stages);
  };

  return std::make_unique<LeasedAny2AnySessionFactory>(
      settings, session_config, std::move(resolved_metadata.metadata),
      /*available_voices=*/std::vector<std::string>{}, std::move(resources),
      std::move(component_builder), std::move(lease_options));
}

[[maybe_unused]] const bool kCosmos3EdgeRegistered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &CreateSessionFactory,
      .session_config_type_id = "Any2Any",
  }));
  return true;
}();

}  // namespace
}  // namespace litert::omni::any2any
