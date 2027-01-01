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

#ifndef MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_ENCODER_STAGE_H_
#define MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_ENCODER_STAGE_H_

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/io_types.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"

namespace litert::omni::asr::bark {

struct EncodeTensorIndices {
  size_t features = 0;
  size_t mel_mask = 1;
  size_t enc = 0;
};

// Runs the FastConformer encoder signature `encode_<T>` matching each window.
class EncoderStage : public SingleThreadedStageWithDeque<EncodedWindow> {
 public:
  using TensorIndices = EncodeTensorIndices;

  // Resolves the tensor indices of `signature` strictly by tensor name.
  static absl::StatusOr<TensorIndices> ResolveIndices(
      const CompiledModel& model, absl::string_view signature);

  // `indices` holds one entry per configured window size.
  static absl::StatusOr<std::unique_ptr<EncoderStage>> Create(
      const UnderdogBark3ModelConfig& config,
      Stage<MelWindow>* absl_nonnull mel_stage,
      std::unique_ptr<LiteRtRunner> absl_nonnull encoder_runner,
      const std::vector<TensorIndices>& indices);

  ~EncoderStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;

 private:
  struct Window {
    std::string signature;
    TensorIndices indices;
    std::vector<TensorBuffer> inputs;
    std::vector<TensorBuffer> outputs;
  };

  EncoderStage(const UnderdogBark3ModelConfig& config,
               Stage<MelWindow>* absl_nonnull mel_stage,
               std::unique_ptr<LiteRtRunner> absl_nonnull encoder_runner,
               std::vector<Window> windows);

  absl::Status ValidateMelWindow(const MelWindow& mel) const;

  const UnderdogBark3ModelConfig config_;
  Stage<MelWindow>* absl_nonnull const mel_stage_;
  std::unique_ptr<LiteRtRunner> absl_nonnull encoder_runner_;
  std::vector<Window> windows_;
};

}  // namespace litert::omni::asr::bark

#endif  // MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_ENCODER_STAGE_H_
