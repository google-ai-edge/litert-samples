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

#ifndef MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_VISION_STAGE_H_
#define MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_VISION_STAGE_H_

#include <cstddef>
#include <deque>
#include <memory>
#include <vector>

#include "models/openbmb/minicpm_o_5_5/runner/io_types.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "omni/any2any/any2any_image_stage.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"

namespace litert::omni::any2any::minicpm_o_5_5 {

// Encodes RGB/compressed images with MiniCPM-o 5.5's `MiniCPMV4_7VisionModel`
// (SigLIP2 + layer-6 2x2 window-attention `vit_merger` + 2x2 `resampler` MLP,
// 16x total spatial downsampling). Automatically dispatches between:
//   - 1-input square `[1, 3, H, H]` (e.g. 448x448 -> 64 tokens), and
//   - 2-input (`pixel_values`, `position_ids`) or 3-input (`images`,
//     `positions_xy`, `vit_positions`) UHD multi-slice 4x4 superblock encoders.
class VisionStage : public SingleThreadedStageWithDeque<
                        Sequenced<MiniCpmO5_5EmbeddingSegment>> {
 public:
  // Resolved input tensor indices for multi-input UHD vision encoders.
  struct InputIndices {
    size_t images = 0;
    size_t positions_xy = 1;
    size_t vit_positions = 2;
  };

  static absl::StatusOr<std::unique_ptr<VisionStage>> Create(
      FanOutOutputQueue<OmniSession::Input, ImageInput>* absl_nonnull
          image_queue,
      std::unique_ptr<LiteRtRunner> absl_nonnull vision_encoder_runner,
      const MiniCpmO5_5ModelConfig& config,
      InputIndices input_indices = {0, 1, 2});

  ~VisionStage() override;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  void ResetInternal() override;

 private:
  VisionStage(
      std::unique_ptr<Any2AnyImageStage> absl_nonnull image_stage,
      std::shared_ptr<std::deque<std::vector<int>>> slice_token_counts_queue);

  std::unique_ptr<Any2AnyImageStage> image_stage_;
  std::shared_ptr<std::deque<std::vector<int>>> slice_token_counts_queue_;
};

}  // namespace litert::omni::any2any::minicpm_o_5_5

#endif  // MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_VISION_STAGE_H_
