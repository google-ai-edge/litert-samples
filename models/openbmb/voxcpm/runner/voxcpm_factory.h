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

#ifndef MODELS_OPENBMB_VOXCPM_RUNNER_VOXCPM_FACTORY_H_
#define MODELS_OPENBMB_VOXCPM_RUNNER_VOXCPM_FACTORY_H_

#include <memory>
#include <vector>

#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/stage.h"
#include "omni/text2speech/stream_text_source.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"

namespace litert::omni::tts::voxcpm {

// Effective per-subgraph GPU precisions for VoxCPM1.5. By default `tslm` and
// `ralm` use FP32 for stop-head numerical stability, while `loc_enc` and
// `loc_dit` run in pure FP16.
struct VoxCpmResolvedGpuPrecisions {
  GpuOptions::Precision tslm = GpuOptions::Precision::kFp32;
  GpuOptions::Precision ralm = GpuOptions::Precision::kFp32;
  GpuOptions::Precision loc_enc = GpuOptions::Precision::kFp16;
  GpuOptions::Precision loc_dit = GpuOptions::Precision::kFp16;
};

// Resolves effective per-subgraph GPU precisions with precedence:
// per-subgraph override > model-wide `gpu_precision` > `force_fp32_on_gpu` >
// per-subgraph default (`tslm`/`ralm` FP32, `loc_enc`/`loc_dit` FP16).
VoxCpmResolvedGpuPrecisions ResolveVoxCpmGpuPrecisionsForTesting(
    const VoxCpmModelConfig& config);

// Compiles all 6 VoxCPM1.5 TFLite subgraphs from a `.litertlm` container into a
// `ModelResources` container.
//
// `text_embedder` (`TF_LITE_TEXT_EMBEDDING`) and `audio_vae_decoder`
// (`TF_LITE_VOCODER`) are always compiled on `lm::Backend::CPU`; `tslm`,
// `ralm`, `loc_enc`, and `loc_dit` use `backend`.
absl::StatusOr<ModelResources> CreateVoxCpmResources(
    const VoxCpmModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources = nullptr);

// Assembles the VoxCPM1.5 zero-shot TTS pipeline stages into `stages`
// (`text_source` -> `TextFrontendStage` -> `LatentGeneratorStage` ->
// `AudioVaeDecoderStage`) and returns a non-owning pointer to the terminal
// `Stage<Output>` appended at `stages.back()`.
absl::StatusOr<Stage<Output>* absl_nonnull> CreateVoxCpmComponents(
    const VoxCpmModelConfig& config,
    std::unique_ptr<StreamTextSource> absl_nonnull text_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages);

}  // namespace litert::omni::tts::voxcpm

#endif  // MODELS_OPENBMB_VOXCPM_RUNNER_VOXCPM_FACTORY_H_
