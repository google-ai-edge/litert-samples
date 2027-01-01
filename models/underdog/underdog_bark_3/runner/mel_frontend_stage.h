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

#ifndef MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_MEL_FRONTEND_STAGE_H_
#define MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_MEL_FRONTEND_STAGE_H_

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
#include "omni/omni_session.h"
#include "omni/speech2text/audio_input_source_drainer.h"

namespace litert::omni::asr::bark {

struct FeaturesTensorIndices {
  size_t audio = 0;
  size_t n_valid = 1;
  size_t features = 0;
  size_t mel_mask = 1;
};

// Cuts the input audio into consecutive windows and runs the `features_<T>`
// signature of the smallest window size that holds each of them.
class MelFrontendStage : public SingleThreadedStageWithDeque<MelWindow> {
 public:
  using TensorIndices = FeaturesTensorIndices;

  // Resolves the tensor indices of `signature` strictly by tensor name.
  static absl::StatusOr<TensorIndices> ResolveIndices(
      const CompiledModel& model, absl::string_view signature);

  // `indices` holds one entry per configured window size.
  static absl::StatusOr<std::unique_ptr<MelFrontendStage>> Create(
      const UnderdogBark3ModelConfig& config,
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
      std::unique_ptr<LiteRtRunner> absl_nonnull features_runner,
      const std::vector<TensorIndices>& indices);

  ~MelFrontendStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;
  void ResetInternal() override;

 private:
  struct Window {
    std::string signature;
    TensorIndices indices;
    std::vector<TensorBuffer> inputs;
    std::vector<TensorBuffer> outputs;
  };

  MelFrontendStage(
      const UnderdogBark3ModelConfig& config,
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
      std::unique_ptr<AudioInputSourceDrainer> absl_nonnull drainer,
      std::unique_ptr<LiteRtRunner> absl_nonnull features_runner,
      std::vector<Window> windows);

  bool AtEndOfInput() const;
  bool HasReadyWindow() const;
  absl::Status DrainInput(bool stop_when_ready);
  absl::StatusOr<MelWindow> PopNextWindow();

  const UnderdogBark3ModelConfig config_;
  std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source_;
  std::unique_ptr<AudioInputSourceDrainer> absl_nonnull drainer_;
  std::unique_ptr<LiteRtRunner> absl_nonnull features_runner_;
  std::vector<Window> windows_;

  std::vector<float> pending_samples_;
  bool flushed_ = false;
};

}  // namespace litert::omni::asr::bark

#endif  // MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_MEL_FRONTEND_STAGE_H_
