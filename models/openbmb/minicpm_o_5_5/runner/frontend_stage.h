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

#ifndef MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_FRONTEND_STAGE_H_
#define MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_FRONTEND_STAGE_H_

#include <vector>

#include "models/openbmb/minicpm_o_5_5/runner/io_types.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "models/openbmb/minicpm_o_5_5/runner/text_stage.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "omni/any2any/io_types.h"
#include "omni/base/fan_in_stage.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"

namespace litert::omni::any2any::minicpm_o_5_5 {

// Sequences text, audio, and vision embedding segments into a single
// MiniCPM-o 5.5 ChatML multimodal turn (`Any2AnyFrontendOutput`).
class FrontendStage
    : public SingleThreadedStageWithDeque<Any2AnyFrontendOutput> {
 public:
  FrontendStage(
      TextStage* absl_nonnull text_stage,
      SingleThreadedStageWithDeque<
          Sequenced<MiniCpmO5_5EmbeddingSegment>>* absl_nullable audio_stage,
      SingleThreadedStageWithDeque<
          Sequenced<MiniCpmO5_5EmbeddingSegment>>* absl_nullable vision_stage,
      const MiniCpmO5_5ModelConfig& config);

  ~FrontendStage() override;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;
  void ResetInternal() override;

 private:
  absl::StatusOr<MiniCpmO5_5EmbeddingSegment> BuildTurnStartPrefix();
  absl::StatusOr<MiniCpmO5_5EmbeddingSegment> FrameAudioSegment(
      const MiniCpmO5_5EmbeddingSegment& audio);
  absl::StatusOr<MiniCpmO5_5EmbeddingSegment> FrameImageSegment(
      const MiniCpmO5_5EmbeddingSegment& image, int image_index);
  absl::Status ProcessSegment(const MiniCpmO5_5EmbeddingSegment& segment);
  void AppendRawSegment(const MiniCpmO5_5EmbeddingSegment& segment);
  void FlushTurn();
  void ResetTurn();

  TextStage& text_stage_;
  FanInStage<MiniCpmO5_5EmbeddingSegment> fan_in_;
  MiniCpmO5_5ModelConfig config_;
  int hidden_dim_;
  bool generate_audio_;
  bool is_first_turn_ = true;
  bool in_turn_ = false;
  int current_image_index_ = 0;
  std::vector<float> prompt_embeddings_;
  std::vector<int> token_ids_;
};

}  // namespace litert::omni::any2any::minicpm_o_5_5

#endif  // MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_FRONTEND_STAGE_H_
