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

#ifndef MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_FACTORY_H_
#define MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_FACTORY_H_

#include <memory>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"

namespace litert::omni::any2any {

// Compiles shared `ModelResources` for NVIDIA Cosmos3-Edge (`text_embedder` on
// CPU, optional `vision_encoder`, multi-signature `llm_backbone`, and
// `GenericBinaryData("cosmos3_gen_dit")` +
// `GenericBinaryData("cosmos3_vae_decoder")` — required when
// `config.generate_image` is true and compiled opportunistically whenever
// present in the `.litertlm` bundle).
absl::StatusOr<ModelResources> CreateCosmos3EdgeResources(
    const Cosmos3EdgeModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources = nullptr);

// Assembles the 7-stage Cosmos3-Edge pipeline (`Cosmos3EdgeInputFanOutStage`,
// `Cosmos3EdgeTextStage`, optional `Cosmos3EdgeImageStage`,
// `Cosmos3EdgeFrontendStage`, `Cosmos3EdgeUndLlmStage`,
// `Cosmos3EdgeGenDenoiserStage`, and `Cosmos3EdgeVaeDecoderStage`) into
// `stages` in upstream-to-downstream order and returns the terminal output
// stage.
absl::StatusOr<Stage<Output>* absl_nonnull> CreateCosmos3EdgeComponents(
    const Cosmos3EdgeModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages);

}  // namespace litert::omni::any2any

#endif  // MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_FACTORY_H_
