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

#ifndef MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_STREAMING_CONFORMER_STAGE_H_
#define MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_STREAMING_CONFORMER_STAGE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/io_types.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"

namespace litert::omni::asr {

struct StreamingConformerInputIndices {
  size_t mel_chunk = 0;
  size_t is_first_chunk = 1;
  size_t cache_k = 2;
  size_t cache_v = 3;
  size_t cache_conv = 4;
  size_t sub_cache_0 = 5;
  size_t sub_cache_1 = 6;
  size_t sub_cache_2 = 7;
  size_t cache_len = 8;
  size_t prompt_one_hot = 9;
};

struct StreamingConformerOutputIndices {
  size_t enc_out = 0;
  size_t cache_k_out = 1;
  size_t cache_v_out = 2;
  size_t cache_conv_out = 3;
  size_t sub_cache_0_out = 4;
  size_t sub_cache_1_out = 5;
  size_t sub_cache_2_out = 6;
};

// Executes the cache-aware streaming FastConformer `"encode"` signature,
// managing ping-ponged attention K/V caches, depthwise conv caches, 3-stage
// causal 2D subsampling caches, `cache_len` clamping, and language-prompt
// one-hot conditioning.
class StreamingConformerStage
    : public SingleThreadedStageWithDeque<EncoderChunk> {
 public:
  using InputIndices = StreamingConformerInputIndices;
  using OutputIndices = StreamingConformerOutputIndices;

  // Resolves `"encode"` input and output tensor indices strictly by signature
  // tensor name (no positional fallback).
  static absl::StatusOr<InputIndices> ResolveInputIndices(
      const CompiledModel& model);
  static absl::StatusOr<OutputIndices> ResolveOutputIndices(
      const CompiledModel& model);

  static absl::StatusOr<std::unique_ptr<StreamingConformerStage>> Create(
      const Nemotron35AsrStreamingModelConfig& config, int32_t prompt_id,
      Stage<MelChunk>* absl_nonnull mel_stage,
      std::unique_ptr<LiteRtRunner> absl_nonnull encoder_runner,
      const InputIndices& input_indices, const OutputIndices& output_indices);

  ~StreamingConformerStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  void ResetInternal() override;

 private:
  StreamingConformerStage(
      const Nemotron35AsrStreamingModelConfig& config, int32_t prompt_id,
      Stage<MelChunk>* absl_nonnull mel_stage,
      std::unique_ptr<LiteRtRunner> absl_nonnull encoder_runner,
      const InputIndices& input_indices, const OutputIndices& output_indices,
      std::vector<TensorBuffer> input_buffers,
      std::vector<TensorBuffer> output_buffers);

  absl::Status ValidateMelChunk(const MelChunk& chunk) const;
  absl::StatusOr<EncoderChunk> RunEncodeStep(const MelChunk& chunk);
  absl::Status ClearAndInitStateBuffers();

  const size_t expected_mel_elems_;
  const int encoder_chunk_frames_;
  const int left_context_frames_;
  const int num_prompts_;
  const int decoder_hidden_size_;
  const int32_t prompt_id_;
  Stage<MelChunk>* absl_nonnull const mel_stage_;
  std::unique_ptr<LiteRtRunner> absl_nonnull encoder_runner_;
  const InputIndices input_indices_;
  const OutputIndices output_indices_;

  std::vector<TensorBuffer> input_buffers_;
  std::vector<TensorBuffer> output_buffers_;
  int32_t cache_len_ = 0;
  bool needs_state_reset_ = false;
};

}  // namespace litert::omni::asr

#endif  // MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_STREAMING_CONFORMER_STAGE_H_
