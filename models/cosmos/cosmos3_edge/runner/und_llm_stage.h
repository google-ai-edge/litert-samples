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

#ifndef MODELS_COSMOS_COSMOS3_EDGE_RUNNER_UND_LLM_STAGE_H_
#define MODELS_COSMOS_COSMOS3_EDGE_RUNNER_UND_LLM_STAGE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_text_embedder.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/any2any/any2any_sampler.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {

// Understanding LLM / MoT backbone stage for Cosmos3-Edge:
// - Mode A (`!config.generate_image`): runs chunked `prefill` + 1-token
//   `decode` with ping-pong KV cache banks, 3D M-RoPE `[3, 1, S]`, and emits
//   `TextOutput` + `EndOfOutputTurn` directly as `Stage<Output>`.
// - Mode B (`config.generate_image`): skips VLM KV bank allocation, runs
//   `encode_for_gen` once per CFG branch, and emits frozen
//   `Cosmos3EdgeGenConditioning` via `gen_conditioning_output()`.
class Cosmos3EdgeUndLlmStage : public SingleThreadedStageWithDeque<Output> {
 public:
  static absl::StatusOr<std::unique_ptr<Cosmos3EdgeUndLlmStage>> Create(
      Stage<Cosmos3EdgeFrontendChunk>* absl_nonnull frontend,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nullable text_embedder,
      std::shared_ptr<CompiledModel> absl_nonnull llm_backbone_model,
      const Cosmos3EdgeModelConfig& config = {});

  ~Cosmos3EdgeUndLlmStage() override;

  // Mode B downstream queue consumed by `Cosmos3EdgeGenDenoiserStage`.
  Stage<Cosmos3EdgeGenConditioning>* absl_nonnull gen_conditioning_output() {
    return &gen_conditioning_queue_;
  }

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  void ResetInternal() override;

 private:
  friend class Cosmos3EdgeUndLlmStageTestPeer;

  class GenConditioningQueue
      : public SingleThreadedStageWithDeque<Cosmos3EdgeGenConditioning> {
   public:
    void Push(Cosmos3EdgeGenConditioning cond) { PushOutput(std::move(cond)); }

   protected:
    bool NeedScheduleInternal() const override { return false; }
    absl::Status ScheduleInternal() override { return absl::OkStatus(); }
  };

  struct VlmSigIndices {
    size_t inputs_embeds = 0;
    size_t position_ids = 0;
    size_t attention_mask = 0;
    size_t cache_pos = 0;
    std::optional<size_t> logits_out;
    std::vector<size_t> kv_k_in;
    std::vector<size_t> kv_v_in;
    std::vector<size_t> kv_k_out;
    std::vector<size_t> kv_v_out;
  };

  struct EncodeForGenIndices {
    size_t inputs_embeds = 0;
    size_t position_ids = 0;
    size_t attention_mask = 0;
    size_t k_und_for_gen_out = 0;
    size_t v_und_out = 0;
  };

  struct SignatureIndices {
    std::optional<VlmSigIndices> prefill;
    std::optional<VlmSigIndices> decode;
    std::optional<EncodeForGenIndices> encode_for_gen;
  };

  struct VlmBuffers {
    TensorBuffer prefill_embeds;
    TensorBuffer prefill_pos_ids;
    TensorBuffer prefill_mask;
    TensorBuffer prefill_cache_pos;

    TensorBuffer decode_embeds;
    TensorBuffer decode_pos_ids;
    TensorBuffer decode_mask;
    TensorBuffer decode_cache_pos;
    TensorBuffer decode_logits;

    std::array<std::vector<TensorBuffer>, 2> kv_k;
    std::array<std::vector<TensorBuffer>, 2> kv_v;
    std::array<std::vector<TensorBuffer>, 2> prefill_inputs;
    std::array<std::vector<TensorBuffer>, 2> prefill_outputs;
    std::array<std::vector<TensorBuffer>, 2> decode_inputs;
    std::array<std::vector<TensorBuffer>, 2> decode_outputs;
  };

  struct GenEncodeBuffers {
    std::vector<TensorBuffer> inputs;
    std::vector<TensorBuffer> outputs;
  };

  static absl::StatusOr<VlmSigIndices> ResolveVlmSigIndices(
      const CompiledModel& model, size_t sig_idx, absl::string_view sig_name,
      int num_layers, bool require_logits);
  static absl::StatusOr<EncodeForGenIndices> ResolveEncodeForGenIndices(
      const CompiledModel& model, size_t sig_idx);
  static absl::StatusOr<SignatureIndices> ResolveSignatureIndices(
      const CompiledModel& model, int num_layers, bool generate_image);

  static absl::Status BindSingleVlmSignatureBank(
      const VlmSigIndices& idx, TensorBuffer& embeds, TensorBuffer& pos_ids,
      TensorBuffer& mask, TensorBuffer& cache_pos,
      TensorBuffer* absl_nullable logits, absl::Span<TensorBuffer> in_k,
      absl::Span<TensorBuffer> in_v, absl::Span<TensorBuffer> out_k,
      absl::Span<TensorBuffer> out_v, std::vector<TensorBuffer>& bound_in,
      std::vector<TensorBuffer>& bound_out);
  static absl::Status BindPingPongBankBuffers(const VlmSigIndices& p_idx,
                                              const VlmSigIndices& d_idx,
                                              VlmBuffers& bufs);
  static absl::Status ValidateVlmNonStateBuffers(
      const VlmSigIndices& p_idx, const VlmSigIndices& d_idx,
      const Cosmos3EdgeModelConfig& config,
      const std::vector<TensorBuffer>& raw_p_in,
      const std::vector<TensorBuffer>& raw_d_in,
      const std::vector<TensorBuffer>& raw_d_out_bank0);
  static absl::StatusOr<VlmBuffers> AllocateVlmPingPongBuffers(
      LiteRtRunner& llm_runner, const VlmSigIndices& p_idx,
      const VlmSigIndices& d_idx, const Cosmos3EdgeModelConfig& config);
  static absl::StatusOr<GenEncodeBuffers> AllocateEncodeForGenBuffers(
      LiteRtRunner& llm_runner, const EncodeForGenIndices& g_idx,
      const Cosmos3EdgeModelConfig& config);

  Cosmos3EdgeUndLlmStage(
      Stage<Cosmos3EdgeFrontendChunk>* absl_nonnull frontend,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nullable text_embedder,
      std::shared_ptr<CompiledModel> absl_nonnull owned_llm_model,
      std::unique_ptr<LiteRtRunner> absl_nonnull llm_runner,
      SignatureIndices indices, std::optional<VlmBuffers> vlm_buffers,
      std::optional<GenEncodeBuffers> gen_buffers,
      const Cosmos3EdgeModelConfig& config);

  void InitSpecialTokens();
  absl::Status ZeroActiveKvBank();
  absl::Status RunModeATurn(const Cosmos3EdgeFrontendChunk& prompt);
  absl::Status PrefillPromptPrefix(const Cosmos3EdgeFrontendChunk& prompt);
  absl::StatusOr<std::vector<int>> DecodeAssistantTokens(
      const Cosmos3EdgeFrontendChunk& prompt, std::vector<float> logits);
  absl::StatusOr<std::string> DecodeVisibleAssistantText(
      absl::Span<const int> generated_token_ids) const;
  absl::Status RunModeBTurn(const Cosmos3EdgeFrontendChunk& prompt);

  absl::Status RunPrefillChunk(absl::Span<const float> chunk_embeds,
                               absl::Span<const int32_t> chunk_pos_ids_3_p,
                               int active_chunk_len, int32_t start_cache_pos);
  absl::StatusOr<std::vector<float>> RunDecodeStep(
      absl::Span<const float> token_embed, std::array<int32_t, 3> mrope_pos,
      int32_t cache_pos);
  absl::StatusOr<std::pair<std::vector<float>, std::vector<float>>>
  RunEncodeForGenBranch(absl::Span<const float> padded_embeds,
                        absl::Span<const int32_t> text_pos_ids,
                        int active_und_len);

  Stage<Cosmos3EdgeFrontendChunk>& frontend_;
  Cosmos3EdgeModelConfig config_;
  std::shared_ptr<support::Tokenizer> tokenizer_;
  std::shared_ptr<Cosmos3EdgeTextEmbedder> text_embedder_;
  std::shared_ptr<CompiledModel> owned_llm_model_;
  std::unique_ptr<LiteRtRunner> llm_runner_;
  SignatureIndices indices_;
  std::optional<VlmBuffers> vlm_buffers_;
  std::optional<GenEncodeBuffers> gen_buffers_;

  GenConditioningQueue gen_conditioning_queue_;
  Any2AnySampler text_sampler_;
  absl::flat_hash_set<int> stop_token_ids_;
  int think_end_token_id_ = cosmos3_edge::kThinkEndTokenId;

  int kv_bank_ = 0;
  int32_t kv_cache_pos_ = 0;
  int32_t mrope_pos_offset_ = 0;
};

}  // namespace litert::omni::any2any

#endif  // MODELS_COSMOS_COSMOS3_EDGE_RUNNER_UND_LLM_STAGE_H_
