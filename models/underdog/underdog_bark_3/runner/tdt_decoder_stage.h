// Copyright 2027 The ODML Authors.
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

#ifndef MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_TDT_DECODER_STAGE_H_
#define MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_TDT_DECODER_STAGE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/io_types.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"

namespace litert::omni::asr::bark {

struct PredictTensorIndices {
  size_t token = 0;
  size_t h = 1;
  size_t c = 2;
  size_t dec_out = 0;
  size_t h_out = 1;
  size_t c_out = 2;
};

struct JointTensorIndices {
  size_t enc_frame = 0;
  size_t dec_out = 1;
  size_t logits = 0;
};

// Greedy Token-and-Duration Transducer (TDT) decoding. Each joint step picks a
// token and the number of encoder frames to advance. Windows are independent
// utterances, so the prediction network restarts on every window.
class TdtDecoderStage : public SingleThreadedStageWithDeque<DecodedWindow> {
 public:
  using PredictIndices = PredictTensorIndices;
  using JointIndices = JointTensorIndices;

  // Resolve `predict` and `joint` tensor indices strictly by tensor name.
  static absl::StatusOr<PredictIndices> ResolvePredictIndices(
      const CompiledModel& model);
  static absl::StatusOr<JointIndices> ResolveJointIndices(
      const CompiledModel& model);

  static absl::StatusOr<std::unique_ptr<TdtDecoderStage>> Create(
      const UnderdogBark3ModelConfig& config,
      Stage<EncodedWindow>* absl_nonnull encoder_stage,
      std::unique_ptr<LiteRtRunner> absl_nonnull decoder_runner,
      const PredictIndices& predict_indices, const JointIndices& joint_indices);

  ~TdtDecoderStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;

 private:
  struct SignatureBuffers {
    std::vector<TensorBuffer> inputs;
    std::vector<TensorBuffer> outputs;
  };

  struct JointStep {
    int32_t token_id = 0;
    int duration = 0;
  };

  TdtDecoderStage(const UnderdogBark3ModelConfig& config,
                  Stage<EncodedWindow>* absl_nonnull encoder_stage,
                  std::unique_ptr<LiteRtRunner> absl_nonnull decoder_runner,
                  const PredictIndices& predict_indices,
                  const JointIndices& joint_indices, SignatureBuffers predict,
                  SignatureBuffers joint);

  absl::Status ValidateEncodedWindow(const EncodedWindow& window) const;
  absl::StatusOr<DecodedWindow> DecodeWindow(const EncodedWindow& window);
  absl::Status ResetPredictionNetwork();
  absl::Status RunPredict(int32_t token_id);
  absl::StatusOr<JointStep> RunJoint(absl::Span<const float> enc_frame);

  const UnderdogBark3ModelConfig config_;
  Stage<EncodedWindow>* absl_nonnull const encoder_stage_;
  std::unique_ptr<LiteRtRunner> absl_nonnull decoder_runner_;
  const PredictIndices predict_indices_;
  const JointIndices joint_indices_;
  SignatureBuffers predict_;
  SignatureBuffers joint_;

  std::vector<float> dec_out_scratch_;
  std::vector<float> logits_scratch_;
};

}  // namespace litert::omni::asr::bark

#endif  // MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_TDT_DECODER_STAGE_H_
