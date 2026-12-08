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

#ifndef MODELS_COSMOS_COSMOS3_EDGE_RUNNER_IMAGE_STAGE_H_
#define MODELS_COSMOS_COSMOS3_EDGE_RUNNER_IMAGE_STAGE_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/any2any/any2any_image_stage.h"
#include "omni/any2any/io_types.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"

namespace litert::omni::any2any {

// Vision preprocessing and ViT encoding stage for Cosmos3-Edge Mode A:
// - Wraps `Any2AnyImageStage` to decode compressed PNG/JPEG or raw
//   RGB888/RGBA8888/grayscale `ImageInput` items and execute
//   `tf_lite_vision_encoder`.
// - Resizes RGB888 inputs to `vision_image_size` via `lm::PilResizeBicubicRgb`,
//   normalizes to `[-1, 1]`, and rearranges into `[1, 256, 768]` using 2x2
//   block-major outer order and HWC inner order.
class Cosmos3EdgeImageStage : public SingleThreadedStageWithDeque<
                                  Sequenced<Cosmos3EdgeEmbeddingSegment>> {
 public:
  static absl::StatusOr<std::unique_ptr<Cosmos3EdgeImageStage>> Create(
      FanOutOutputQueue<OmniSession::Input, ImageInput>* absl_nonnull
          image_queue,
      std::unique_ptr<LiteRtRunner> absl_nonnull vision_encoder_runner,
      const Cosmos3EdgeModelConfig& config = {});

  ~Cosmos3EdgeImageStage() override;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  void ResetInternal() override;

 private:
  friend class Cosmos3EdgeImageStageTestPeer;

  // Resizes interleaved RGB888 `[src_h, src_w, 3]` to `[dst_size, dst_size, 3]`
  // via `lm::PilResizeBicubicRgb` and normalizes to `[-1.0, 1.0]`.
  static absl::StatusOr<std::vector<float>> ResizeAndNormalizeRgbToHwc(
      absl::Span<const uint8_t> rgb_pixels, int src_w, int src_h, int dst_size);

  // Rearranges normalized HWC `[image_size, image_size, 3]` into
  // `[1, gh * gw, patch_size * patch_size * 3]` using 2x2 block-major outer
  // order (`bh, bw, mh, mw`) and HWC inner order (`ph, pw, c`).
  static absl::StatusOr<std::vector<float>> PatchifyBlockMajorHwc(
      absl::Span<const float> normalized_hwc, int image_size, int patch_size,
      int spatial_merge_size);

  static absl::StatusOr<Any2AnyImageStage::EncodeImageFn> InitVisionEncoder(
      const Cosmos3EdgeModelConfig& config,
      absl::Span<const TensorBuffer> input_buffers, int hidden_dim,
      int num_output_tokens);

  explicit Cosmos3EdgeImageStage(
      std::unique_ptr<Any2AnyImageStage> absl_nonnull image_stage);

  static Cosmos3EdgeEmbeddingSegment BuildEmbeddingSegment(
      Any2AnyImageEmbeddings encoded);

  std::unique_ptr<Any2AnyImageStage> image_stage_;
};

}  // namespace litert::omni::any2any

#endif  // MODELS_COSMOS_COSMOS3_EDGE_RUNNER_IMAGE_STAGE_H_
