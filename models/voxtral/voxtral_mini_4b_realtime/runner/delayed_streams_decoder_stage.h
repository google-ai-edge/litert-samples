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

#ifndef MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_DELAYED_STREAMS_DECODER_STAGE_H_
#define MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_DELAYED_STREAMS_DECODER_STAGE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/io_types.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_lm_runner.h"
#include "omni/base/stage.h"
#include "omni/utils/streaming_word_boundary_emitter.h"
#include "omni/utils/token_embedder_utils.h"
#include "support/tokenizer/buffered_streaming_detokenizer.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::speech2text {

// Delayed-streams autoregressive decoder stage for Voxtral-Mini-4B-Realtime.
//
// Implements Mistral's delayed-streams ASR schedule using
// `tf_lite_text_embedder` (signature `"embed"`, input `"token_ids"` `[1, 1]`,
// output `"embeddings"` `[1, 1, D]`) and `LiteRtLmRunner`
// (`tf_lite_llm_backbone`):
//   1. Buffers the first `P = left_pad_tokens + delay_tokens + 1` (`39`) audio
//      token embeddings `audio_embed[0..P-1]`.
//   2. Sums element-wise with `text_embed([bos_token_id] +
//      [streaming_pad_token_id] * (P - 1))` and executes `Prefill` followed by
//      an initial greedy `Decode` step producing `token[P]`.
//   3. For each subsequent `audio_embed[t]` (`t >= P`), sums
//      `audio_embed[t] + text_embed(prev_token)` and executes 1 greedy `Decode`
//      step.
//   4. Filters all control/special tokens (`token_id < num_special_tokens`,
//      `streaming_pad_token_id`, `bos_token_id`), stops decoding on
//      `eos_token_id` or `max_cache_length`, and emits word-boundary-aligned
//      `TextOutput` chunks (keeping CJK contiguous until fullwidth sentence
//      punctuation or stream flush). Handles one utterance per `Reset()`.
class DelayedStreamsDecoderStage : public SingleThreadedStageWithDeque<Output> {
 public:
  static absl::StatusOr<std::unique_ptr<DelayedStreamsDecoderStage>> Create(
      const VoxtralRealtimeModelConfig& config,
      Stage<VoxtralAudioToken>* absl_nonnull upstream,
      CompiledModel* absl_nonnull text_embedder,
      std::shared_ptr<LiteRtLmRunner> absl_nonnull llm_runner,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer);

  ~DelayedStreamsDecoderStage() override = default;

 protected:
  void ResetInternal() override;
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;

 private:
  struct DecoderStepBuffers {
    TensorBuffer prefill_embeds;
    TensorBuffer neg_one_token;
    TensorBuffer step_embed;
  };

  static absl::Status ValidateTextEmbedder(
      const VoxtralRealtimeModelConfig& config,
      const CompiledModel& text_embedder);
  static absl::StatusOr<DecoderStepBuffers> AllocateDecoderStepBuffers(
      const VoxtralRealtimeModelConfig& config);

  DelayedStreamsDecoderStage(
      const VoxtralRealtimeModelConfig& config,
      Stage<VoxtralAudioToken>* absl_nonnull upstream,
      std::shared_ptr<LiteRtTokenEmbedder> absl_nonnull token_embedder,
      DecoderStepBuffers step_buffers,
      std::shared_ptr<LiteRtLmRunner> absl_nonnull llm_runner,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer);

  absl::StatusOr<int32_t> ArgmaxFromLogits(TensorBuffer& logits_buf) const;
  absl::Status ConsumeAudioToken(const VoxtralAudioToken& audio_token);
  absl::Status RunPrefillAndInitialDecode(bool stream_finished);
  absl::Status RunSingleDecodeStep(absl::Span<const float> audio_embedding,
                                   bool stream_finished);
  absl::Status HandlePredictedToken(int32_t token_id, bool stream_finished);
  absl::Status FinishUtterance();
  void EmitReadyTextChunks(bool flush_remainder);

  const VoxtralRealtimeModelConfig config_;
  Stage<VoxtralAudioToken>* const absl_nonnull upstream_;
  std::shared_ptr<LiteRtTokenEmbedder> absl_nonnull token_embedder_;
  DecoderStepBuffers step_buffers_;

  std::shared_ptr<LiteRtLmRunner> absl_nonnull llm_runner_;
  std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer_;
  support::BufferedStreamingDetokenizer detokenizer_;

  std::vector<float> prefill_audio_embeds_;
  std::vector<float> prefill_summed_embeds_;
  std::vector<float> tmp_step_summed_;

  int buffered_prefill_tokens_ = 0;
  bool prefill_completed_ = false;
  bool eos_reached_ = false;
  bool utterance_flushed_ = false;
  int32_t prev_token_id_ = kStreamingPadTokenId;
  int kv_tokens_used_ = 0;
  StreamingWordBoundaryEmitter word_emitter_;
};

}  // namespace litert::omni::speech2text

#endif  // MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_DELAYED_STREAMS_DECODER_STAGE_H_
