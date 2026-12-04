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

#ifndef MODELS_COSMOS_COSMOS3_EDGE_RUNNER_GEN_DENOISER_STAGE_H_
#define MODELS_COSMOS_COSMOS3_EDGE_RUNNER_GEN_DENOISER_STAGE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"
#include "omni/text2image/io_types.h"

namespace litert::omni::any2any {

// Mode B generation expert (`cosmos3_gen_dit`) UniPC-2 flow-matching denoiser:
// - Samples deterministic N(0, 1) noise directly in packed latent layout via
//   `text2image::SampleGaussianLatents`.
// - Pre-binds frozen `(k_und_for_gen, v_und)`, 3D M-RoPE `position_ids`, and
//   4D `attention_mask` once per CFG branch (`cond` and `uncond`).
// - Runs `UniPCMultistepScheduler` (`bh2`, order 2) with CFG velocity guidance
//   and emits `text2image::DenoisedLatents` directly into
//   `text2image::VaeDecoderStage`.
class Cosmos3EdgeGenDenoiserStage
    : public SingleThreadedStageWithDeque<text2image::DenoisedLatents> {
 public:
  static absl::StatusOr<std::unique_ptr<Cosmos3EdgeGenDenoiserStage>> Create(
      Stage<Cosmos3EdgeGenConditioning>* absl_nonnull und_stage,
      std::shared_ptr<CompiledModel> absl_nonnull gen_dit_model,
      const Cosmos3EdgeModelConfig& config = {});

  ~Cosmos3EdgeGenDenoiserStage() override;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;

 private:
  struct SignatureIndices {
    size_t packed_latents = 0;
    size_t timestep = 0;
    size_t position_ids = 0;
    size_t attention_mask = 0;
    size_t k_und_for_gen = 0;
    size_t v_und = 0;
    size_t velocity_out = 0;
  };

  struct BranchBuffers {
    std::vector<TensorBuffer> inputs;
    std::vector<TensorBuffer> outputs;
  };

  static absl::StatusOr<SignatureIndices> ResolveSignatureIndices(
      const CompiledModel& model);
  static absl::StatusOr<BranchBuffers> CreateValidatedDitBranchBuffers(
      LiteRtRunner& dit_runner, const SignatureIndices& idx,
      const Cosmos3EdgeModelConfig& config);

  Cosmos3EdgeGenDenoiserStage(
      Stage<Cosmos3EdgeGenConditioning>* absl_nonnull und_stage,
      std::shared_ptr<CompiledModel> absl_nonnull owned_dit_model,
      std::unique_ptr<LiteRtRunner> absl_nonnull gen_dit_runner,
      SignatureIndices indices, BranchBuffers cond_buffers,
      std::optional<BranchBuffers> uncond_buffers,
      const Cosmos3EdgeModelConfig& config);

  absl::Status BindConditioningBranch(BranchBuffers& branch, int active_und_len,
                                      absl::Span<const int32_t> vision_pos_ids,
                                      absl::Span<const float> k_und_for_gen,
                                      absl::Span<const float> v_und);
  absl::StatusOr<std::vector<float>> ExecuteUniPcCfgLoop(
      std::vector<float> packed_sample, int steps, bool use_cfg);
  absl::Status RunDenoisingTurn(const Cosmos3EdgeGenConditioning& cond);
  absl::StatusOr<std::vector<float>> RunDitStep(
      BranchBuffers& branch, absl::Span<const float> packed_latents,
      float model_timestep);

  Stage<Cosmos3EdgeGenConditioning>& und_stage_;
  Cosmos3EdgeModelConfig config_;
  std::shared_ptr<CompiledModel> owned_dit_model_;
  std::unique_ptr<LiteRtRunner> gen_dit_runner_;
  SignatureIndices indices_;
  BranchBuffers cond_buffers_;
  std::optional<BranchBuffers> uncond_buffers_;
};

}  // namespace litert::omni::any2any

#endif  // MODELS_COSMOS_COSMOS3_EDGE_RUNNER_GEN_DENOISER_STAGE_H_
