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

#ifndef MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_AUDIO_STAGE_H_
#define MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_AUDIO_STAGE_H_

#include <memory>

#include "models/openbmb/minicpm_o_5_5/runner/io_types.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "omni/any2any/any2any_whisper_audio_stage.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"

namespace litert::omni::any2any::minicpm_o_5_5 {

// Encodes 16 kHz mono audio into 2048-dim MiniCPM-o 5.5 LLM embeddings via
// Whisper-medium (`apm` + `audio_projection_layer` + 5x temporal pooling).
class AudioStage : public SingleThreadedStageWithDeque<
                       Sequenced<MiniCpmO5_5EmbeddingSegment>> {
 public:
  static absl::StatusOr<std::unique_ptr<AudioStage>> Create(
      FanOutOutputQueue<OmniSession::Input, AudioInput>* absl_nonnull
          audio_queue,
      FanOutOutputQueue<OmniSession::Input, AudioInputMetadata>* absl_nonnull
          audio_input_metadata_queue,
      std::unique_ptr<LiteRtRunner> absl_nonnull audio_encoder_runner,
      const MiniCpmO5_5ModelConfig& config);

  ~AudioStage() override;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  void ResetInternal() override;

 private:
  explicit AudioStage(
      std::unique_ptr<Any2AnyWhisperAudioStage> absl_nonnull audio_stage);

  std::unique_ptr<Any2AnyWhisperAudioStage> audio_stage_;
};

}  // namespace litert::omni::any2any::minicpm_o_5_5

#endif  // MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_AUDIO_STAGE_H_
