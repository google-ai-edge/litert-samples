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

#ifndef MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_MINICPM_O_5_5_FACTORY_H_
#define MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_MINICPM_O_5_5_FACTORY_H_

#include <memory>
#include <vector>

#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5.pb.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "omni/any2any/any2any_resources.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"

namespace litert::omni::any2any::minicpm_o_5_5 {

// Populates `config` from `metadata` and the unpacked `MiniCpmO5_5` custom
// model proto.
absl::Status PopulateConfigFromProto(const lm::proto::Any2AnyMetadata& metadata,
                                     const lm::proto::MiniCpmO5_5& proto,
                                     MiniCpmO5_5ModelConfig& config);

// Populates `config` from `metadata` and a mainline `MiniCpmO` proto (used by
// bundles exported with `Any2AnyModelType.minicpm_o` instead of
// `custom_model`).
absl::Status PopulateConfigFromMiniCpmOProto(
    const lm::proto::Any2AnyMetadata& metadata,
    const lm::proto::MiniCpmO& proto, MiniCpmO5_5ModelConfig& config);

// Applies runtime overrides from `session_config` onto `config`, keeping LLM
// and TTS sampling switches independent.
void ApplySessionConfigToModelConfig(
    const lm::proto::Any2AnySessionConfig& session_config,
    MiniCpmO5_5ModelConfig& config);

// Builds `Any2AnyResourceOptions` for MiniCPM-o 5.5 (exposed for testing).
absl::StatusOr<Any2AnyResourceOptions> BuildResourceOptions(
    const MiniCpmO5_5ModelConfig& config, lm::Backend backend);

// Initializes all `.litertlm` compiled models and the Qwen3.5-MoE LLM runner
// into a `ModelResources` container.
absl::StatusOr<ModelResources> CreateMiniCpmO5_5Resources(
    const MiniCpmO5_5ModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources);

// Instantiates and wires the full MiniCPM-o 5.5 Any2Any stage pipeline.
absl::StatusOr<Stage<Output>* absl_nonnull> CreateMiniCpmO5_5Components(
    const MiniCpmO5_5ModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages);

}  // namespace litert::omni::any2any::minicpm_o_5_5

#endif  // MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_MINICPM_O_5_5_FACTORY_H_
