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

#include "models/cosmos/cosmos3_edge/runner/image_stage.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/functional/bind_front.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/any2any/any2any_image_stage.h"
#include "omni/any2any/io_types.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/utils/image_utils.h"
#include "omni/utils/tensor_utils.h"
#include "runtime/components/preprocessor/pil_resize.h"

namespace litert::omni::any2any {

absl::StatusOr<std::vector<float>>
Cosmos3EdgeImageStage::ResizeAndNormalizeRgbToHwc(
    absl::Span<const uint8_t> rgb_pixels, int src_w, int src_h, int dst_size) {
  if (src_w <= 0 || src_h <= 0 || dst_size <= 0) {
    return absl::InvalidArgumentError(
        "ResizeAndNormalizeRgbToHwc: src_w, src_h, and dst_size must be "
        "positive.");
  }
  const uint64_t src_pixels_u64 =
      static_cast<uint64_t>(src_w) * static_cast<uint64_t>(src_h);
  if (src_pixels_u64 > std::numeric_limits<size_t>::max() / 3) {
    return absl::InvalidArgumentError(
        "ResizeAndNormalizeRgbToHwc: source image dimensions overflow size_t.");
  }
  const uint64_t expected_src = src_pixels_u64 * 3;
  if (static_cast<uint64_t>(rgb_pixels.size()) != expected_src) {
    return absl::InvalidArgumentError(
        absl::StrCat("ResizeAndNormalizeRgbToHwc: expected ", expected_src,
                     " RGB bytes, got ", rgb_pixels.size(), "."));
  }
  const uint64_t dst_pixels_u64 =
      static_cast<uint64_t>(dst_size) * static_cast<uint64_t>(dst_size);
  const uint64_t max_dst_pixels = std::min<uint64_t>(
      std::numeric_limits<size_t>::max() / (3 * sizeof(float)),
      static_cast<uint64_t>(std::numeric_limits<int>::max()) / 3);
  if (dst_pixels_u64 > max_dst_pixels) {
    return absl::InvalidArgumentError(
        "ResizeAndNormalizeRgbToHwc: dst_size overflows image buffer bounds.");
  }

  std::vector<uint8_t> resized_storage;
  absl::Span<const uint8_t> target_rgb = rgb_pixels;
  if (src_w != dst_size || src_h != dst_size) {
    resized_storage = lm::PilResizeBicubicRgb(rgb_pixels.data(), src_w, src_h,
                                              dst_size, dst_size);
    target_rgb = resized_storage;
  }

  return NormalizeRgbToHwc(target_rgb, dst_size, dst_size);
}

absl::StatusOr<std::vector<float>> Cosmos3EdgeImageStage::PatchifyBlockMajorHwc(
    absl::Span<const float> normalized_hwc, int image_size, int patch_size,
    int spatial_merge_size) {
  if (image_size <= 0 || patch_size <= 0 || spatial_merge_size <= 0) {
    return absl::InvalidArgumentError(
        "PatchifyBlockMajorHwc: dimensions must be positive.");
  }
  const int64_t stride = static_cast<int64_t>(patch_size) *
                         static_cast<int64_t>(spatial_merge_size);
  if (stride > image_size || image_size % stride != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("PatchifyBlockMajorHwc: image_size (", image_size,
                     ") must be divisible by patch_size * spatial_merge_size (",
                     stride, ")."));
  }
  const uint64_t pixels_u64 =
      static_cast<uint64_t>(image_size) * static_cast<uint64_t>(image_size);
  if (pixels_u64 > std::numeric_limits<size_t>::max() / (3 * sizeof(float))) {
    return absl::InvalidArgumentError(
        "PatchifyBlockMajorHwc: image_size overflows float buffer bounds.");
  }
  const uint64_t expected_u64 = pixels_u64 * 3;
  if (static_cast<uint64_t>(normalized_hwc.size()) != expected_u64) {
    return absl::InvalidArgumentError(
        absl::StrCat("PatchifyBlockMajorHwc: expected ", expected_u64,
                     " floats, got ", normalized_hwc.size(), "."));
  }
  const size_t expected = static_cast<size_t>(expected_u64);

  const int grid = image_size / patch_size;
  const int llm_grid = grid / spatial_merge_size;
  std::vector<float> patches(expected);
  size_t dst = 0;
  for (int bh = 0; bh < llm_grid; ++bh) {
    for (int bw = 0; bw < llm_grid; ++bw) {
      for (int mh = 0; mh < spatial_merge_size; ++mh) {
        const int patch_row = bh * spatial_merge_size + mh;
        for (int mw = 0; mw < spatial_merge_size; ++mw) {
          const int patch_col = bw * spatial_merge_size + mw;
          for (int ph = 0; ph < patch_size; ++ph) {
            const int y = patch_row * patch_size + ph;
            for (int pw = 0; pw < patch_size; ++pw) {
              const int x = patch_col * patch_size + pw;
              const size_t src = (static_cast<size_t>(y) * image_size + x) * 3;
              patches[dst++] = normalized_hwc[src];
              patches[dst++] = normalized_hwc[src + 1];
              patches[dst++] = normalized_hwc[src + 2];
            }
          }
        }
      }
    }
  }
  return patches;
}

absl::StatusOr<Any2AnyImageStage::EncodeImageFn>
Cosmos3EdgeImageStage::InitVisionEncoder(
    const Cosmos3EdgeModelConfig& config,
    absl::Span<const TensorBuffer> input_buffers, int /*hidden_dim*/,
    int num_output_tokens) {
  if (num_output_tokens != config.num_vision_tokens()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Cosmos3EdgeImageStage: vision output token count (", num_output_tokens,
        ") does not match expected (", config.num_vision_tokens(), ")."));
  }
  const size_t expected_in_elems =
      static_cast<size_t>(config.vision_raw_patches()) *
      static_cast<size_t>(config.vision_patch_dim());
  ABSL_RETURN_IF_ERROR(
      ValidateTensorBuffer(input_buffers[0], ElementType::Float32,
                           expected_in_elems, "Cosmos3EdgeImageStage input"));

  const int image_size = config.vision_image_size;
  const int patch_size = config.vision_patch_size;
  const int merge_size = config.spatial_merge_size;
  return [image_size, patch_size, merge_size, num_output_tokens](
             const Any2AnyImageStage::RgbImageView& image,
             absl::Span<TensorBuffer> buffers,
             Any2AnyImageStage::RunEncoderFn run_encoder)
             -> absl::StatusOr<Any2AnyImageEmbeddings> {
    ABSL_ASSIGN_OR_RETURN(std::vector<float> norm_hwc,
                          ResizeAndNormalizeRgbToHwc(image.pixels, image.width,
                                                     image.height, image_size));
    ABSL_ASSIGN_OR_RETURN(
        std::vector<float> patches,
        PatchifyBlockMajorHwc(norm_hwc, image_size, patch_size, merge_size));
    LITERT_RETURN_IF_ERROR(
        buffers[0].Write<float>(absl::MakeConstSpan(patches)));
    ABSL_ASSIGN_OR_RETURN(std::vector<float> vision_emb, run_encoder());
    return Any2AnyImageEmbeddings{
        .embeddings = std::move(vision_emb),
        .num_tokens = num_output_tokens,
        .tokens_per_slice = num_output_tokens,
    };
  };
}

Cosmos3EdgeImageStage::Cosmos3EdgeImageStage(
    std::unique_ptr<Any2AnyImageStage> absl_nonnull image_stage)
    : image_stage_(std::move(image_stage)) {}

Cosmos3EdgeImageStage::~Cosmos3EdgeImageStage() = default;

absl::StatusOr<std::unique_ptr<Cosmos3EdgeImageStage>>
Cosmos3EdgeImageStage::Create(
    FanOutOutputQueue<OmniSession::Input, ImageInput>* absl_nonnull image_queue,
    std::unique_ptr<LiteRtRunner> absl_nonnull vision_encoder_runner,
    const Cosmos3EdgeModelConfig& config) {
  if (image_queue == nullptr || vision_encoder_runner == nullptr) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeImageStage: image_queue and vision_encoder_runner must not "
        "be null.");
  }
  const int64_t vision_stride = static_cast<int64_t>(config.vision_patch_size) *
                                static_cast<int64_t>(config.spatial_merge_size);
  if (config.hidden_size <= 0 || config.vision_image_size <= 0 ||
      config.vision_patch_size <= 0 || config.spatial_merge_size <= 0 ||
      vision_stride > config.vision_image_size ||
      config.vision_image_size % vision_stride != 0) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeImageStage: invalid vision configuration.");
  }

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Any2AnyImageStage> image_stage,
      Any2AnyImageStage::Create(
          image_queue, std::move(vision_encoder_runner),
          Any2AnyImageStage::Options{.llm_hidden_size = config.hidden_size},
          absl::bind_front(&Cosmos3EdgeImageStage::InitVisionEncoder,
                           std::cref(config))));
  return absl::WrapUnique(new Cosmos3EdgeImageStage(std::move(image_stage)));
}

Cosmos3EdgeEmbeddingSegment Cosmos3EdgeImageStage::BuildEmbeddingSegment(
    Any2AnyImageEmbeddings encoded) {
  if (encoded.num_tokens == 0) {
    return Cosmos3EdgeEmbeddingSegment{};
  }
  return Cosmos3EdgeEmbeddingSegment{
      .embeddings = std::move(encoded.embeddings),
      .token_ids = std::vector<int>(static_cast<size_t>(encoded.num_tokens),
                                    cosmos3_edge::kImageEmbedSentinelTokenId),
      .is_image = true,
  };
}

bool Cosmos3EdgeImageStage::NeedScheduleInternal() const {
  return image_stage_->NeedSchedule() || image_stage_->HasOutput();
}

absl::Status Cosmos3EdgeImageStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };
  if (!NeedScheduleInternal()) {
    return absl::NotFoundError("Cosmos3EdgeImageStage queue has no input.");
  }
  if (image_stage_->NeedSchedule()) {
    ABSL_RETURN_IF_ERROR(image_stage_->Schedule());
  }
  while (image_stage_->HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(Sequenced<Any2AnyImageEmbeddings> encoded,
                          image_stage_->GetOutput());
    PushOutput(Sequenced<Cosmos3EdgeEmbeddingSegment>{
        .seqnum = encoded.seqnum,
        .item = BuildEmbeddingSegment(std::move(encoded.item)),
    });
  }
  return absl::OkStatus();
}

void Cosmos3EdgeImageStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  image_stage_->Reset();
}

}  // namespace litert::omni::any2any
