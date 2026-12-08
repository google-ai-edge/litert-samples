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

#ifndef MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_RNNT_DECODER_STAGE_H_
#define MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_RNNT_DECODER_STAGE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/io_types.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"

namespace litert::omni::asr {

struct RnntPredictInputIndices {
  size_t token_id = 0;
  size_t h_in = 1;
  size_t c_in = 2;
};

struct RnntPredictOutputIndices {
  size_t dec_out = 0;
  size_t h_out = 1;
  size_t c_out = 2;
};

struct RnntJointInputIndices {
  size_t enc_frame = 0;
  size_t dec_out = 1;
};

struct RnntJointOutputIndices {
  size_t logits = 0;
};

// Greedy RNN-T autoregressive decoding stage executing `"predict"` and
// `"joint"` signatures over `valid_enc_frames` per `EncoderChunk`, priming the
// LSTM state once per stream with `blank_token_id` and skipping `"predict"`
// whenever `"joint"` predicts `blank_token_id`.
class RnntDecoderStage
    : public SingleThreadedStageWithDeque<DecodedTokensChunk> {
 public:
  using PredictInputIndices = RnntPredictInputIndices;
  using PredictOutputIndices = RnntPredictOutputIndices;
  using JointInputIndices = RnntJointInputIndices;
  using JointOutputIndices = RnntJointOutputIndices;

  // Resolves `"predict"` and `"joint"` tensor indices strictly by signature
  // tensor name (no positional fallback).
  static absl::StatusOr<PredictInputIndices> ResolvePredictInputIndices(
      const CompiledModel& model);
  static absl::StatusOr<PredictOutputIndices> ResolvePredictOutputIndices(
      const CompiledModel& model);
  static absl::StatusOr<JointInputIndices> ResolveJointInputIndices(
      const CompiledModel& model);
  static absl::StatusOr<JointOutputIndices> ResolveJointOutputIndices(
      const CompiledModel& model);

  static absl::StatusOr<std::unique_ptr<RnntDecoderStage>> Create(
      const Nemotron35AsrStreamingModelConfig& config,
      Stage<EncoderChunk>* absl_nonnull encoder_stage,
      std::unique_ptr<LiteRtRunner> absl_nonnull predict_runner,
      std::unique_ptr<LiteRtRunner> absl_nonnull joint_runner,
      const PredictInputIndices& predict_in_indices,
      const PredictOutputIndices& predict_out_indices,
      const JointInputIndices& joint_in_indices,
      const JointOutputIndices& joint_out_indices);

  ~RnntDecoderStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  void ResetInternal() override;

 private:
  RnntDecoderStage(const Nemotron35AsrStreamingModelConfig& config,
                   Stage<EncoderChunk>* absl_nonnull encoder_stage,
                   std::unique_ptr<LiteRtRunner> absl_nonnull predict_runner,
                   std::unique_ptr<LiteRtRunner> absl_nonnull joint_runner,
                   const PredictInputIndices& predict_in_indices,
                   const PredictOutputIndices& predict_out_indices,
                   const JointInputIndices& joint_in_indices,
                   const JointOutputIndices& joint_out_indices,
                   std::vector<TensorBuffer> predict_inputs,
                   std::vector<TensorBuffer> predict_outputs,
                   std::vector<TensorBuffer> joint_inputs,
                   std::vector<TensorBuffer> joint_outputs);

  absl::Status ValidateEncoderChunk(const EncoderChunk& chunk) const;
  absl::Status DecodeSingleEncoderFrame(absl::Span<const float> enc_frame,
                                        std::vector<int32_t>& emitted_tokens);
  absl::Status RunPredictStep(int32_t token_id);
  absl::Status ClearLstmState();

  const int encoder_chunk_frames_;
  const int decoder_hidden_size_;
  const int32_t blank_token_id_;
  const int max_symbols_per_step_;
  Stage<EncoderChunk>* absl_nonnull const encoder_stage_;
  std::unique_ptr<LiteRtRunner> absl_nonnull predict_runner_;
  std::unique_ptr<LiteRtRunner> absl_nonnull joint_runner_;
  const PredictInputIndices predict_in_indices_;
  const PredictOutputIndices predict_out_indices_;
  const JointInputIndices joint_in_indices_;
  const JointOutputIndices joint_out_indices_;

  std::vector<TensorBuffer> predict_inputs_;
  std::vector<TensorBuffer> predict_outputs_;
  std::vector<TensorBuffer> joint_inputs_;
  std::vector<TensorBuffer> joint_outputs_;

  std::vector<float> cached_dec_out_;
  std::vector<float> logits_scratch_;
  bool is_primed_ = false;
};

}  // namespace litert::omni::asr

#endif  // MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_RNNT_DECODER_STAGE_H_
