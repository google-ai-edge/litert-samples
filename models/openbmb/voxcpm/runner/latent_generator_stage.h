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

#ifndef MODELS_OPENBMB_VOXCPM_RUNNER_LATENT_GENERATOR_STAGE_H_
#define MODELS_OPENBMB_VOXCPM_RUNNER_LATENT_GENERATOR_STAGE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "models/openbmb/voxcpm/runner/io_types.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"

namespace litert::omni::tts::voxcpm {

// Autoregressive continuous-latent generator stage for OpenBMB VoxCPM1.5.
//
// For each `TextPrompt` emitted by `TextFrontendStage`:
// 1. Resets TSLM and RALM ping-pong KV caches and computes the upstream
//    per-utterance runaway cap `min(target_text_len * 6 + 10, max_patches)`.
// 2. Prefills prompt embeddings (chunked `prefill` + tail `decode`, with
//    `apply_fsq = 0`) through TSLM and RALM.
// 3. Generates one continuous audio latent patch (`[feat_dim, patch_size]`) per
//    `Schedule()` call using UnifiedCFM Euler integration on LocDiT (batched
//    CFG + Sway schedule + CFG-Zero*), re-encoding each patch with LocEnc and
//    advancing TSLM (`apply_fsq = 1`) and RALM (`lm_hidden + curr_embed`) until
//    `stop_head` fires past `min_patches`, the per-utterance patch cap is
//    reached, or KV cache capacity is exhausted.
class LatentGeneratorStage : public SingleThreadedStageWithDeque<LatentPatch> {
 public:
  // LiteRT runners for the 4 autoregressive / diffusion subgraphs.
  struct Runners {
    std::unique_ptr<LiteRtRunner> tslm;
    std::unique_ptr<LiteRtRunner> ralm;
    std::unique_ptr<LiteRtRunner> loc_enc;
    std::unique_ptr<LiteRtRunner> loc_dit;
  };

  // Signature names for each subgraph. Leave `tslm_prefill` or `ralm_prefill`
  // empty to disable chunked prefill and prefill via `decode` token-by-token.
  struct Signatures {
    Signatures();

    std::string tslm_prefill;
    std::string tslm_decode;
    std::string ralm_prefill;
    std::string ralm_decode;
    std::string loc_enc;
    std::string loc_dit;
  };

  // Input/output buffer index mappings for TSLM, RALM, and LocDiT signatures.
  struct TslmInputIndices {
    size_t inputs_embeds = 0;
    size_t position = 1;
    size_t apply_fsq = 2;
    size_t k_cache = 3;
    size_t v_cache = 4;
  };

  struct TslmOutputIndices {
    size_t lm_hidden = 0;
    size_t dit_cond = 1;
    size_t stop_logits = 2;
    size_t k_cache_out = 3;
    size_t v_cache_out = 4;
  };

  struct RalmInputIndices {
    size_t inputs_embeds = 0;
    size_t position = 1;
    size_t k_cache = 2;
    size_t v_cache = 3;
  };

  struct RalmOutputIndices {
    size_t dit_cond = 0;
    size_t k_cache_out = 1;
    size_t v_cache_out = 2;
  };

  struct LocDitInputIndices {
    size_t x = 0;
    size_t mu = 1;
    size_t t = 2;
    size_t cond = 3;
  };

  struct TensorIndices {
    TensorIndices();

    TslmInputIndices tslm_prefill_in;
    TslmOutputIndices tslm_prefill_out;
    TslmInputIndices tslm_decode_in;
    TslmOutputIndices tslm_decode_out;
    RalmInputIndices ralm_prefill_in;
    RalmOutputIndices ralm_prefill_out;
    RalmInputIndices ralm_decode_in;
    RalmOutputIndices ralm_decode_out;
    LocDitInputIndices loc_dit_in;
  };

  // Creates a `LatentGeneratorStage` reading prompts from `text_frontend`.
  //
  // `text_frontend` must outlive this stage.
  static absl::StatusOr<std::unique_ptr<LatentGeneratorStage>> Create(
      Stage<TextPrompt>* absl_nonnull text_frontend,
      const VoxCpmModelConfig& config, Runners runners,
      Signatures signatures = {}, TensorIndices indices = {});

  ~LatentGeneratorStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  void ResetInternal() override;

 private:
  friend class LatentGeneratorStageTestPeer;

  struct DualSignatureKvBuffers {
    std::vector<TensorBuffer> decode_in[2];
    std::vector<TensorBuffer> decode_out[2];
    bool has_prefill = false;
    std::vector<TensorBuffer> prefill_in[2];
    std::vector<TensorBuffer> prefill_out[2];
    int active_set = 0;
    size_t decode_k_in = 0;
    size_t decode_v_in = 0;
    size_t decode_k_out = 0;
    size_t decode_v_out = 0;
  };

  // Builds the UnifiedCFM sway-warped reverse time schedule of length
  // `num_timesteps + 1` spanning `1.0` down to `0.0` (clamped to
  // `kMaxCfmNumTimesteps`; returns empty if `num_timesteps <= 0`):
  // `t_raw[i] = 1 - i / num_timesteps`,
  // `t[i] = t_raw[i] + sway_coef * (cos(pi/2 * t_raw[i]) - 1 + t_raw[i])`.
  static std::vector<float> BuildSwayTimeSchedule(int num_timesteps,
                                                  float sway_coef);

  // Samples `count` standard normal `N(0, 1)` floats from `rng` using a
  // portable deterministic Box-Muller PRNG.
  static std::vector<float> SampleDeterministicGaussian(size_t count,
                                                        std::mt19937_64& rng);

  LatentGeneratorStage(Stage<TextPrompt>* absl_nonnull text_frontend,
                       const VoxCpmModelConfig& config, Runners runners,
                       Signatures signatures, TensorIndices indices);

  absl::Status InitBuffers();
  absl::Status InitTslmBuffers();
  absl::Status InitRalmBuffers();
  absl::Status InitLocEncBuffers();
  absl::Status InitLocDitBuffers();

  absl::Status ResetKvCaches();
  absl::Status ValidateTextPrompt(const TextPrompt& prompt) const;
  absl::StatusOr<std::vector<float>> PrefillTslm(
      absl::Span<const float> prompt_embeds, size_t num_tokens);
  absl::Status PrefillRalm(absl::Span<const float> all_lm_hidden,
                           size_t num_tokens);
  absl::Status PrefillPrompt(const TextPrompt& prompt);

  absl::Status RunTslmDecode(absl::Span<const float> embed, int32_t position,
                             float apply_fsq);
  absl::Status RunRalmDecode(absl::Span<const float> embed, int32_t position);
  absl::StatusOr<std::vector<float>> RunLocEnc(absl::Span<const float> feat_dp);
  absl::StatusOr<std::vector<float>> SolveEuler(
      absl::Span<const float> dit_hidden,
      absl::Span<const float> prefix_feat_cond);
  enum class StopReason {
    kContinue,
    kStopHead,
    kPatchCap,
    kKvLimit,
  };

  StopReason EvaluateStopReason() const;
  absl::Status AdvanceAutoregressiveStep(absl::Span<const float> pred_feat_dp);

  Stage<TextPrompt>& text_frontend_;
  const VoxCpmModelConfig config_;
  Runners runners_;
  const Signatures signatures_;
  const TensorIndices indices_;

  DualSignatureKvBuffers tslm_bufs_;
  DualSignatureKvBuffers ralm_bufs_;
  std::vector<TensorBuffer> loc_enc_in_;
  std::vector<TensorBuffer> loc_enc_out_;
  std::vector<TensorBuffer> loc_dit_in_;
  std::vector<TensorBuffer> loc_dit_out_;

  std::mt19937_64 rng_;
  bool has_active_utterance_ = false;
  int current_step_ = 0;
  int current_pos_ = 0;
  int current_utterance_max_patches_ = 0;
  std::vector<float> lm_hidden_;
  std::vector<float> lm_dit_cond_;
  std::vector<float> res_dit_cond_;
  std::array<float, 2> stop_logits_ = {0.0f, 0.0f};
  std::vector<float> prefix_feat_cond_;
};

}  // namespace litert::omni::tts::voxcpm

#endif  // MODELS_OPENBMB_VOXCPM_RUNNER_LATENT_GENERATOR_STAGE_H_
