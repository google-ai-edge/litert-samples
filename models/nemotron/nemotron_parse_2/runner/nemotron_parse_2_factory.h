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

#ifndef MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_NEMOTRON_PARSE_2_FACTORY_H_
#define MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_NEMOTRON_PARSE_2_FACTORY_H_

#include <memory>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"

namespace litert::omni::any2any::nemotron_parse_2 {

// Effective per-subgraph GPU precisions for Nemotron-Parse-2.0. All three GPU
// subgraphs default to FP32 for OCR numerical fidelity.
struct NemotronParse2ResolvedGpuPrecisions {
  GpuOptions::Precision vision = GpuOptions::Precision::kFp32;
  GpuOptions::Precision projector = GpuOptions::Precision::kFp32;
  GpuOptions::Precision decoder = GpuOptions::Precision::kFp32;
};

// Resolves effective per-subgraph GPU precisions with precedence:
// per-subgraph override > model-wide `gpu_precision` > `force_fp32_on_gpu` >
// per-subgraph default (FP32 for all Nemotron-Parse-2.0 GPU subgraphs).
NemotronParse2ResolvedGpuPrecisions
ResolveNemotronParse2GpuPrecisionsForTesting(
    const NemotronParse2ModelConfig& config);

// Creates shared `ModelResources` for `nvidia/NVIDIA-Nemotron-Parse-2.0`,
// compiling `tf_lite_vision_encoder`, optional
// `GenericBinaryData("vision_encoder_stage1")`,
// `GenericBinaryData("cross_kv_projector")`, and stateful
// `tf_lite_llm_backbone` into a new `ModelResources` that retains `env` and
// `lm_resources` ahead of all `CompiledModel` instances for safe teardown.
//
// If `lm_resources` is non-null, it is reused directly without reopening
// `model_path`.
absl::StatusOr<ModelResources> CreateNemotronParse2Resources(
    const NemotronParse2ModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources = nullptr);

// Instantiates the 3-stage Nemotron-Parse-2.0 pipeline
// (`NemotronParse2InputStage` -> `NemotronParse2VisionEncoderStage` ->
// `NemotronParse2DecoderStage`) and appends `input_source` plus all pipeline
// stages in upstream-to-downstream order to `stages`, returning the terminal
// `Stage<Output>` pointer.
absl::StatusOr<Stage<Output>* absl_nonnull> CreateNemotronParse2Components(
    const NemotronParse2ModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages);

}  // namespace litert::omni::any2any::nemotron_parse_2

#endif  // MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_NEMOTRON_PARSE_2_FACTORY_H_
