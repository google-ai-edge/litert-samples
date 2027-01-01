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

#ifndef MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_VOCODER_STAGE_H_
#define MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_VOCODER_STAGE_H_

#include <memory>

#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "omni/any2any/any2any_vocoder_stage.h"
#include "omni/any2any/io_types.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"

namespace litert::omni::any2any::minicpm_o_5_5 {

// Synthesizes 24 kHz PCM waveforms from discrete CosyVoice2 speech tokens via
// MiniCPM-o 5.5's causal Token2Wav vocoder.
class VocoderStage : public SingleThreadedStageWithDeque<Output> {
 public:
  static absl::StatusOr<std::unique_ptr<VocoderStage>> Create(
      Stage<Any2AnyTtsOutput>* absl_nonnull tts_stage,
      const MiniCpmO5_5ModelConfig& config,
      std::unique_ptr<LiteRtRunner> absl_nullable vocoder_runner = nullptr);

  ~VocoderStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;
  void ResetInternal() override;

 private:
  explicit VocoderStage(
      std::unique_ptr<Any2AnyVocoderStage> absl_nonnull vocoder_stage);

  std::unique_ptr<Any2AnyVocoderStage> vocoder_stage_;
};

}  // namespace litert::omni::any2any::minicpm_o_5_5

#endif  // MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_VOCODER_STAGE_H_
