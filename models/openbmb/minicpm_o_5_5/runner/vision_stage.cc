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

#include "models/openbmb/minicpm_o_5_5/runner/vision_stage.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "models/openbmb/minicpm_o_5_5/runner/io_types.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/functional/bind_front.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_ranked_tensor_type.h"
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
#include "runtime/components/preprocessor/minicpmv_image_preprocess.h"
#include "runtime/components/preprocessor/pil_resize.h"

namespace litert::omni::any2any::minicpm_o_5_5 {
namespace {

struct VisionEncodeParams {
  int image_height = 0;
  int image_width = 0;
  int num_output_tokens = 0;
};

struct UhdSliceConfig {
  int scale_resolution = 448;
  int patch_size = lm::kMiniCpmVPatchSize;
  int max_slice_nums = 9;
  int num_patches_per_side = lm::kMiniCpmVNumPatchesPerSide;
  int size_divisor = 0;
  int max_patch_len = lm::kMiniCpmVMaxPatchLen;
  std::array<float, 3> norm_mean = {0.5f, 0.5f, 0.5f};
  std::array<float, 3> norm_std = {0.5f, 0.5f, 0.5f};
};

struct UhdVisionEncodeParams {
  UhdSliceConfig slice_config;
  VisionStage::InputIndices input_indices;
  int hidden_dim = 0;
  int num_output_tokens = 0;
  int padded_num_patches = 0;
  bool use_superblock_4x4 = true;
  std::shared_ptr<std::deque<std::vector<int>>> slice_token_counts_queue;
};

int EnsureDivide(int length, int divisor) {
  const int value =
      static_cast<int>(std::lrint(static_cast<double>(length) / divisor)) *
      divisor;
  return value > divisor ? value : divisor;
}

std::pair<int, int> FindBestResizeWithDivisor(int w, int h, int scale,
                                              int patch, bool allow_upscale,
                                              int size_divisor,
                                              int max_patch_len) {
  if (static_cast<int64_t>(w) * h > static_cast<int64_t>(scale) * scale ||
      allow_upscale) {
    const double ratio = static_cast<double>(w) / h;
    h = static_cast<int>(scale / std::sqrt(ratio));
    w = static_cast<int>(h * ratio);
  }
  const int step =
      (size_divisor > 0 && size_divisor % patch == 0) ? size_divisor : patch;
  const int patches_per_step = step / patch;
  int best_w = EnsureDivide(w, step);
  int best_h = EnsureDivide(h, step);
  while ((best_w / patch) * (best_h / patch) > max_patch_len) {
    if (best_w >= best_h && best_w > step) {
      const int max_w_steps =
          (max_patch_len / (best_h / patch)) / patches_per_step;
      best_w = std::max(step, max_w_steps * step);
    } else if (best_h > step) {
      const int max_h_steps =
          (max_patch_len / (best_w / patch)) / patches_per_step;
      best_h = std::max(step, max_h_steps * step);
    } else {
      break;
    }
  }
  return {best_w, best_h};
}

std::pair<int, int> GetRefineSizeWithDivisor(int w, int h, int grid_x,
                                             int grid_y, int scale, int patch,
                                             int size_divisor,
                                             int max_patch_len) {
  const int refine_w = EnsureDivide(w, grid_x);
  const int refine_h = EnsureDivide(h, grid_y);
  const auto best_grid = FindBestResizeWithDivisor(
      refine_w / grid_x, refine_h / grid_y, scale, patch,
      /*allow_upscale=*/true, size_divisor, max_patch_len);
  return {best_grid.first * grid_x, best_grid.second * grid_y};
}

std::pair<int, int> GetSlicedGrid(int w, int h, int scale, int max_slice) {
  const double log_ratio = std::log(static_cast<double>(w) / h);
  const double ratio =
      static_cast<double>(w) * h / (static_cast<double>(scale) * scale);
  const int multiple = std::min(static_cast<int>(std::ceil(ratio)), max_slice);
  if (multiple <= 1) return {0, 0};

  std::vector<int> candidate_nums;
  for (const int candidate : {multiple - 1, multiple, multiple + 1}) {
    if (candidate == 1 || candidate > max_slice) continue;
    candidate_nums.push_back(candidate);
  }
  std::vector<std::pair<int, int>> grids;
  for (const int n : candidate_nums) {
    for (int m = 1; m <= n; ++m) {
      if (n % m == 0) grids.push_back({m, n / m});
    }
  }
  std::pair<int, int> best = {1, 1};
  double min_error = std::numeric_limits<double>::max();
  for (const auto& grid : grids) {
    const double error = std::abs(
        log_ratio - std::log(static_cast<double>(grid.first) / grid.second));
    if (error < min_error) {
      best = grid;
      min_error = error;
    }
  }
  return best;
}

std::vector<float> NormalizeAndReshapeByPatch(
    const std::vector<uint8_t>& rgb, int width, int height, int patch,
    const std::array<float, 3>& mean, const std::array<float, 3>& std_dev) {
  const int tgt_w = width / patch;
  const int tgt_h = height / patch;
  const int num_patches = tgt_h * tgt_w;
  std::vector<float> strip(static_cast<size_t>(3) * patch * num_patches *
                           patch);
  const int strip_w = num_patches * patch;
  for (int patch_row = 0; patch_row < tgt_h; ++patch_row) {
    for (int patch_col = 0; patch_col < tgt_w; ++patch_col) {
      const int patch_index = patch_row * tgt_w + patch_col;
      for (int py = 0; py < patch; ++py) {
        for (int px = 0; px < patch; ++px) {
          const int img_y = patch_row * patch + py;
          const int img_x = patch_col * patch + px;
          const size_t pixel_base =
              (static_cast<size_t>(img_y) * width + img_x) * 3;
          const int col = patch_index * patch + px;
          for (int ch = 0; ch < 3; ++ch) {
            strip[(static_cast<size_t>(ch) * patch + py) * strip_w + col] =
                (static_cast<float>(rgb[pixel_base + ch]) / 255.0f - mean[ch]) /
                std_dev[ch];
          }
        }
      }
    }
  }
  return strip;
}

int BucketizeRight(const std::vector<float>& boundaries, float x) {
  int lo = 0;
  int hi = static_cast<int>(boundaries.size());
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (boundaries[mid] <= x) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

std::vector<int64_t> ComputePositionIds(int tgt_h, int tgt_w,
                                        int patches_per_side) {
  if (tgt_h <= 0 || tgt_w <= 0 || patches_per_side <= 0) {
    return {};
  }
  std::vector<float> boundaries;
  boundaries.reserve(patches_per_side - 1);
  for (int i = 1; i < patches_per_side; ++i) {
    boundaries.push_back(static_cast<float>(i) / patches_per_side);
  }
  std::vector<int> bucket_h(tgt_h);
  const float step_h = 1.0f / tgt_h;
  for (int i = 0; i < tgt_h; ++i) {
    bucket_h[i] = BucketizeRight(boundaries, static_cast<float>(i) * step_h);
  }
  std::vector<int> bucket_w(tgt_w);
  const float step_w = 1.0f / tgt_w;
  for (int j = 0; j < tgt_w; ++j) {
    bucket_w[j] = BucketizeRight(boundaries, static_cast<float>(j) * step_w);
  }
  std::vector<int64_t> positions;
  positions.reserve(static_cast<size_t>(tgt_h) * tgt_w);
  for (int i = 0; i < tgt_h; ++i) {
    for (int j = 0; j < tgt_w; ++j) {
      positions.push_back(static_cast<int64_t>(bucket_h[i]) * patches_per_side +
                          bucket_w[j]);
    }
  }
  return positions;
}

absl::StatusOr<lm::MiniCpmVSliced> PreprocessUhdImageSliced(
    const Any2AnyImageStage::RgbImageView& image,
    const UhdSliceConfig& config) {
  const int width = image.width;
  const int height = image.height;
  if (width <= 0 || height <= 0 ||
      image.pixels.size() != static_cast<size_t>(width) * height * 3) {
    return absl::InvalidArgumentError(
        "VisionStage received RGB pixels inconsistent with image dimensions.");
  }
  const int scale = config.scale_resolution;
  const int patch = config.patch_size;
  const int size_divisor = config.size_divisor;
  const int max_patch_len = config.max_patch_len;
  const std::pair<int, int> grid =
      GetSlicedGrid(width, height, scale, config.max_slice_nums);

  lm::MiniCpmVSliced result;
  result.grid_x = grid.first;
  result.grid_y = grid.second;

  std::vector<std::vector<uint8_t>> slice_rgb;
  std::vector<std::pair<int, int>> slice_wh;
  if (grid.first == 0) {
    const auto best_size = FindBestResizeWithDivisor(
        width, height, scale, patch, /*allow_upscale=*/true, size_divisor,
        max_patch_len);
    slice_rgb.push_back(lm::PilResizeBicubicRgb(
        image.pixels.data(), width, height, best_size.first, best_size.second));
    slice_wh.push_back(best_size);
  } else {
    const auto thumbnail_size = FindBestResizeWithDivisor(
        width, height, scale, patch, /*allow_upscale=*/false, size_divisor,
        max_patch_len);
    slice_rgb.push_back(lm::PilResizeBicubicRgb(image.pixels.data(), width,
                                                height, thumbnail_size.first,
                                                thumbnail_size.second));
    slice_wh.push_back(thumbnail_size);

    const auto refine_size =
        GetRefineSizeWithDivisor(width, height, grid.first, grid.second, scale,
                                 patch, size_divisor, max_patch_len);
    const std::vector<uint8_t> refine =
        lm::PilResizeBicubicRgb(image.pixels.data(), width, height,
                                refine_size.first, refine_size.second);
    const int refine_w = refine_size.first;
    const int refine_h = refine_size.second;
    const int cell_w = refine_w / grid.first;
    const int cell_h = refine_h / grid.second;
    for (int top = 0; top < refine_h; top += cell_h) {
      for (int left = 0; left < refine_w; left += cell_w) {
        std::vector<uint8_t> crop(static_cast<size_t>(cell_w) * cell_h * 3);
        for (int y = 0; y < cell_h; ++y) {
          for (int x = 0; x < cell_w; ++x) {
            for (int ch = 0; ch < 3; ++ch) {
              crop[(static_cast<size_t>(y) * cell_w + x) * 3 + ch] = refine
                  [(static_cast<size_t>(top + y) * refine_w + (left + x)) * 3 +
                   ch];
            }
          }
        }
        slice_rgb.push_back(std::move(crop));
        slice_wh.push_back({cell_w, cell_h});
      }
    }
  }

  for (size_t s = 0; s < slice_rgb.size(); ++s) {
    const int slice_w = slice_wh[s].first;
    const int slice_h = slice_wh[s].second;
    lm::MiniCpmVSlice slice;
    slice.tgt_w = slice_w / patch;
    slice.tgt_h = slice_h / patch;
    slice.num_patches = slice.tgt_h * slice.tgt_w;
    slice.strip =
        NormalizeAndReshapeByPatch(slice_rgb[s], slice_w, slice_h, patch,
                                   config.norm_mean, config.norm_std);
    slice.position_ids = ComputePositionIds(slice.tgt_h, slice.tgt_w,
                                            config.num_patches_per_side);
    result.slices.push_back(std::move(slice));
  }
  return result;
}

absl::StatusOr<std::vector<int>> ReorderSliceToSuperblock4x4(
    lm::MiniCpmVSlice& slice, int patch_size) {
  if (patch_size <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("patch_size must be positive, got ", patch_size));
  }
  if (slice.tgt_h <= 0 || slice.tgt_w <= 0 || slice.tgt_h % 4 != 0 ||
      slice.tgt_w % 4 != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("4x4 superblock reorder requires positive tgt_h and tgt_w "
                     "divisible by 4, got (",
                     slice.tgt_h, ", ", slice.tgt_w, ")."));
  }
  const int expected_patches = slice.tgt_h * slice.tgt_w;
  if (slice.num_patches != expected_patches ||
      static_cast<int>(slice.position_ids.size()) != expected_patches ||
      slice.strip.size() !=
          static_cast<size_t>(3) * patch_size * expected_patches * patch_size) {
    return absl::InvalidArgumentError(
        "Slice strip or position_ids size does not match tgt_h * tgt_w.");
  }

  const int h4 = slice.tgt_h / 4;
  const int w4 = slice.tgt_w / 4;
  std::vector<int> src_indices;
  src_indices.reserve(expected_patches);
  for (int by = 0; by < h4; ++by) {
    for (int bx = 0; bx < w4; ++bx) {
      for (int wy = 0; wy < 2; ++wy) {
        for (int wx = 0; wx < 2; ++wx) {
          for (int py = 0; py < 2; ++py) {
            for (int px = 0; px < 2; ++px) {
              const int row = by * 4 + wy * 2 + py;
              const int col = bx * 4 + wx * 2 + px;
              src_indices.push_back(row * slice.tgt_w + col);
            }
          }
        }
      }
    }
  }

  std::vector<int64_t> reordered_pos(expected_patches);
  for (int dst = 0; dst < expected_patches; ++dst) {
    reordered_pos[dst] = slice.position_ids[src_indices[dst]];
  }
  slice.position_ids = std::move(reordered_pos);

  const size_t strip_w = static_cast<size_t>(expected_patches) * patch_size;
  std::vector<float> reordered_strip(slice.strip.size(), 0.0f);
  for (int row = 0; row < 3 * patch_size; ++row) {
    const size_t row_base = static_cast<size_t>(row) * strip_w;
    for (int dst = 0; dst < expected_patches; ++dst) {
      const size_t src_off =
          row_base + static_cast<size_t>(src_indices[dst]) * patch_size;
      const size_t dst_off = row_base + static_cast<size_t>(dst) * patch_size;
      std::copy(
          slice.strip.begin() + static_cast<ptrdiff_t>(src_off),
          slice.strip.begin() + static_cast<ptrdiff_t>(src_off + patch_size),
          reordered_strip.begin() + static_cast<ptrdiff_t>(dst_off));
    }
  }
  slice.strip = std::move(reordered_strip);
  return src_indices;
}

absl::StatusOr<Any2AnyImageEmbeddings> EncodeImage(
    const VisionEncodeParams& params,
    const Any2AnyImageStage::RgbImageView& image,
    absl::Span<TensorBuffer> buffers,
    Any2AnyImageStage::RunEncoderFn run_encoder) {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<uint8_t> resized_rgb,
      PilResizeBilinearRgb(image.pixels, image.width, image.height,
                           params.image_width, params.image_height));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<float> nchw,
      NormalizeRgbToNchw(resized_rgb, params.image_width, params.image_height));
  ABSL_RETURN_IF_ERROR(WriteFloatVector(buffers[0], nchw, "VisionStage input"));
  ABSL_ASSIGN_OR_RETURN(std::vector<float> embeddings, run_encoder());
  return Any2AnyImageEmbeddings{
      .embeddings = std::move(embeddings),
      .num_tokens = params.num_output_tokens,
      .tokens_per_slice = params.num_output_tokens,
  };
}

absl::StatusOr<std::pair<std::vector<float>, int>> EncodeSingleUhdSlice(
    lm::MiniCpmVSlice& slice, const UhdVisionEncodeParams& params,
    absl::Span<TensorBuffer> buffers,
    Any2AnyImageStage::RunEncoderFn run_encoder) {
  int valid_tokens = params.num_output_tokens;
  std::vector<int> orig_indices;
  if (params.use_superblock_4x4) {
    ABSL_ASSIGN_OR_RETURN(
        orig_indices,
        ReorderSliceToSuperblock4x4(slice, params.slice_config.patch_size));
    valid_tokens = std::min(params.num_output_tokens,
                            (slice.tgt_h / 4) * (slice.tgt_w / 4));
  }
  if (slice.num_patches > params.padded_num_patches) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "VisionStage UHD slice has %d patches > encoder capacity %d.",
        slice.num_patches, params.padded_num_patches));
  }
  if (slice.num_patches != params.padded_num_patches) {
    lm::PadSliceToSignatureLength(slice, params.padded_num_patches,
                                  params.slice_config.patch_size);
  }
  const int tgt_w = slice.tgt_w > 0 ? slice.tgt_w : 1;
  if (buffers.size() >= 3) {
    lm::MiniCpmVPackedSlice packed =
        lm::PackSlicePatches(slice, params.slice_config.patch_size);
    if (!orig_indices.empty()) {
      for (int i = 0; i < params.padded_num_patches; ++i) {
        if (slice.position_ids[i] >= 0 &&
            i < static_cast<int>(orig_indices.size())) {
          const int orig_idx = orig_indices[i];
          packed.positions_xy[static_cast<size_t>(i) * 2 + 0] =
              orig_idx % tgt_w;
          packed.positions_xy[static_cast<size_t>(i) * 2 + 1] =
              orig_idx / tgt_w;
        }
      }
    }
    LITERT_RETURN_IF_ERROR(buffers[params.input_indices.images].Write<float>(
        absl::MakeConstSpan(packed.images)));
    LITERT_RETURN_IF_ERROR(
        buffers[params.input_indices.positions_xy].Write<int32_t>(
            absl::MakeConstSpan(packed.positions_xy)));
    LITERT_RETURN_IF_ERROR(
        buffers[params.input_indices.vit_positions].Write<int32_t>(
            absl::MakeConstSpan(packed.vit_positions)));
  } else {
    // 2-input UHD encoder (`pixel_values: [1, 3, P, P*N]`,
    // `position_ids: [1, N]`) matching `MiniCpmOImageStage`.
    constexpr int kPatchesPerSide = lm::kMiniCpmVNumPatchesPerSide;
    constexpr int32_t kResamplerPosMultiplier = 10000;
    std::vector<int32_t> position_ids(params.padded_num_patches, -1);
    for (int i = 0; i < params.padded_num_patches; ++i) {
      const int64_t vit_id = slice.position_ids[i];
      if (vit_id >= 0) {
        const int orig_idx =
            (!orig_indices.empty() && i < static_cast<int>(orig_indices.size()))
                ? orig_indices[i]
                : i;
        const int patch_col = orig_idx % tgt_w;
        const int patch_row = orig_idx / tgt_w;
        const int32_t resampler_pos_id =
            patch_row * kPatchesPerSide + patch_col;
        position_ids[i] = resampler_pos_id * kResamplerPosMultiplier +
                          static_cast<int32_t>(vit_id);
      }
    }
    LITERT_RETURN_IF_ERROR(buffers[params.input_indices.images].Write<float>(
        absl::MakeConstSpan(slice.strip)));
    LITERT_RETURN_IF_ERROR(
        buffers[params.input_indices.positions_xy].Write<int32_t>(
            absl::MakeConstSpan(position_ids)));
  }
  ABSL_ASSIGN_OR_RETURN(std::vector<float> slice_emb, run_encoder());
  if (params.use_superblock_4x4 && valid_tokens < params.num_output_tokens) {
    slice_emb.resize(static_cast<size_t>(valid_tokens) * params.hidden_dim);
  }
  return std::make_pair(std::move(slice_emb), valid_tokens);
}

absl::StatusOr<Any2AnyImageEmbeddings> EncodeUhdImage(
    const UhdVisionEncodeParams& params,
    const Any2AnyImageStage::RgbImageView& image,
    absl::Span<TensorBuffer> buffers,
    Any2AnyImageStage::RunEncoderFn run_encoder) {
  ABSL_ASSIGN_OR_RETURN(lm::MiniCpmVSliced sliced,
                        PreprocessUhdImageSliced(image, params.slice_config));
  if (sliced.slices.empty()) {
    return absl::InternalError("PreprocessUhdImageSliced produced no slices.");
  }

  ABSL_ASSIGN_OR_RETURN(
      auto overview_result,
      EncodeSingleUhdSlice(sliced.slices[0], params, buffers, run_encoder));
  std::vector<float> overview_emb = std::move(overview_result.first);
  const int overview_tokens = overview_result.second;

  const bool has_grid = sliced.grid_x > 0 && sliced.grid_y > 0 &&
                        static_cast<int>(sliced.slices.size()) >=
                            1 + sliced.grid_x * sliced.grid_y;
  if (!has_grid) {
    if (params.use_superblock_4x4 && overview_tokens > 0 &&
        params.slice_token_counts_queue != nullptr) {
      params.slice_token_counts_queue->push_back({overview_tokens});
    }
    return Any2AnyImageEmbeddings{
        .embeddings = std::move(overview_emb),
        .num_tokens = overview_tokens,
        .tokens_per_slice = overview_tokens,
    };
  }

  const int num_slices = 1 + sliced.grid_x * sliced.grid_y;
  std::vector<float> all_embeddings;
  all_embeddings.reserve(static_cast<size_t>(num_slices) *
                         params.num_output_tokens * params.hidden_dim);
  all_embeddings.insert(all_embeddings.end(), overview_emb.begin(),
                        overview_emb.end());
  std::vector<int> slice_token_counts;
  if (params.use_superblock_4x4) {
    slice_token_counts.reserve(num_slices);
    slice_token_counts.push_back(overview_tokens);
  }
  int total_tokens = overview_tokens;
  for (int slice_idx = 1; slice_idx < num_slices; ++slice_idx) {
    ABSL_ASSIGN_OR_RETURN(auto slice_result,
                          EncodeSingleUhdSlice(sliced.slices[slice_idx], params,
                                               buffers, run_encoder));
    all_embeddings.insert(all_embeddings.end(), slice_result.first.begin(),
                          slice_result.first.end());
    total_tokens += slice_result.second;
    if (params.use_superblock_4x4) {
      slice_token_counts.push_back(slice_result.second);
    }
  }
  if (params.use_superblock_4x4 && total_tokens > 0 &&
      params.slice_token_counts_queue != nullptr) {
    params.slice_token_counts_queue->push_back(std::move(slice_token_counts));
  }
  return Any2AnyImageEmbeddings{
      .embeddings = std::move(all_embeddings),
      .num_tokens = total_tokens,
      .tokens_per_slice = params.num_output_tokens,
      .grid_x = sliced.grid_x,
      .grid_y = sliced.grid_y,
  };
}

absl::StatusOr<Any2AnyImageStage::EncodeImageFn> InitUhdVisionEncoder(
    const MiniCpmO5_5ModelConfig& config,
    VisionStage::InputIndices input_indices,
    std::shared_ptr<std::deque<std::vector<int>>> slice_token_counts_queue,
    absl::Span<const TensorBuffer> vision_input_buffers, int hidden_dim,
    int num_output_tokens) {
  if (input_indices.images >= vision_input_buffers.size() ||
      (vision_input_buffers.size() >= 2 &&
       input_indices.positions_xy >= vision_input_buffers.size()) ||
      (vision_input_buffers.size() >= 3 &&
       input_indices.vit_positions >= vision_input_buffers.size())) {
    return absl::InvalidArgumentError(
        "VisionStage UHD input_indices exceed vision_input_buffers size.");
  }
  if ((vision_input_buffers.size() >= 2 &&
       input_indices.images == input_indices.positions_xy) ||
      (vision_input_buffers.size() >= 3 &&
       (input_indices.vit_positions == input_indices.images ||
        input_indices.vit_positions == input_indices.positions_xy))) {
    return absl::InvalidArgumentError(
        "VisionStage UHD input_indices must be pairwise distinct.");
  }
  LITERT_ASSIGN_OR_RETURN(
      RankedTensorType img_type,
      vision_input_buffers[input_indices.images].TensorType());
  if (img_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(
        "VisionStage UHD image input tensor must have Float32 element type.");
  }
  if (vision_input_buffers.size() >= 2) {
    LITERT_ASSIGN_OR_RETURN(
        RankedTensorType pos_type,
        vision_input_buffers[input_indices.positions_xy].TensorType());
    if (pos_type.ElementType() != ElementType::Int32) {
      return absl::InvalidArgumentError(
          "VisionStage UHD positions input tensor must have Int32 element "
          "type.");
    }
  }
  if (vision_input_buffers.size() >= 3) {
    LITERT_ASSIGN_OR_RETURN(
        RankedTensorType vit_pos_type,
        vision_input_buffers[input_indices.vit_positions].TensorType());
    if (vit_pos_type.ElementType() != ElementType::Int32) {
      return absl::InvalidArgumentError(
          "VisionStage UHD vit_positions input tensor must have Int32 element "
          "type.");
    }
  }

  const size_t patch_bytes = static_cast<size_t>(3) * config.vision_patch_size *
                             config.vision_patch_size * sizeof(float);
  LITERT_ASSIGN_OR_RETURN(size_t vision_in_bytes,
                          vision_input_buffers[input_indices.images].Size());
  if (vision_in_bytes == 0 || vision_in_bytes % patch_bytes != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "VisionStage UHD image input size (", vision_in_bytes,
        " bytes) must be a positive multiple of 3 * patch_size^2 * "
        "sizeof(float) (",
        patch_bytes, " bytes)."));
  }
  const int padded_num_patches =
      static_cast<int>(vision_in_bytes / patch_bytes);

  UhdSliceConfig slice_config;
  slice_config.scale_resolution = config.vision_scale_resolution;
  slice_config.patch_size = config.vision_patch_size;
  slice_config.max_slice_nums = config.vision_max_slice_nums;
  slice_config.size_divisor = config.vision_size_divisor;
  slice_config.max_patch_len =
      std::min(lm::kMiniCpmVMaxPatchLen, padded_num_patches);
  const int superblock_divisor = config.vision_patch_size * 4;
  const int step_patches =
      config.vision_patch_size > 0
          ? slice_config.size_divisor / config.vision_patch_size
          : 0;
  if (config.vision_use_superblock_4x4 &&
      (slice_config.size_divisor <= 0 ||
       slice_config.size_divisor % superblock_divisor != 0 ||
       static_cast<int64_t>(step_patches) * step_patches >
           slice_config.max_patch_len)) {
    slice_config.size_divisor = superblock_divisor;
  }
  const UhdVisionEncodeParams params{
      .slice_config = slice_config,
      .input_indices = input_indices,
      .hidden_dim = hidden_dim,
      .num_output_tokens = num_output_tokens,
      .padded_num_patches = padded_num_patches,
      .use_superblock_4x4 = config.vision_use_superblock_4x4,
      .slice_token_counts_queue = std::move(slice_token_counts_queue),
  };
  return absl::bind_front(EncodeUhdImage, params);
}

absl::StatusOr<Any2AnyImageStage::EncodeImageFn> InitVisionEncoder(
    const MiniCpmO5_5ModelConfig& config,
    VisionStage::InputIndices input_indices,
    std::shared_ptr<std::deque<std::vector<int>>> slice_token_counts_queue,
    absl::Span<const TensorBuffer> vision_input_buffers, int hidden_dim,
    int num_output_tokens) {
  if (vision_input_buffers.empty()) {
    return absl::InvalidArgumentError(
        "VisionStage requires at least one vision encoder input buffer.");
  }
  if (vision_input_buffers.size() >= 2) {
    return InitUhdVisionEncoder(
        config, input_indices, std::move(slice_token_counts_queue),
        vision_input_buffers, hidden_dim, num_output_tokens);
  }
  LITERT_ASSIGN_OR_RETURN(RankedTensorType in_type,
                          vision_input_buffers[0].TensorType());
  if (in_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(
        "VisionStage input tensor must have Float32 element type.");
  }
  const auto dims = in_type.Layout().Dimensions();
  if (dims.size() != 4 || dims[0] != 1 || dims[1] != 3 || dims[2] <= 0 ||
      dims[2] != dims[3] || dims[2] > kMaxResampleDimension) {
    return absl::InvalidArgumentError(
        "VisionStage expects a square Float32 [1, 3, H, H] input tensor.");
  }
  const int side = static_cast<int>(dims[2]);
  if (side % config.vision_patch_size != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("VisionStage input side (", side,
                     ") must be divisible by vision_patch_size (",
                     config.vision_patch_size, ")."));
  }
  ABSL_ASSIGN_OR_RETURN(
      const int64_t expected_elements,
      CheckedProductAtMost({3, side, side}, kMaxFloatBufferElements,
                           "VisionStage input"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      vision_input_buffers[0], ElementType::Float32,
      static_cast<size_t>(expected_elements), "VisionStage input"));
  const VisionEncodeParams params{
      .image_height = side,
      .image_width = side,
      .num_output_tokens = num_output_tokens,
  };
  return absl::bind_front(EncodeImage, params);
}

MiniCpmO5_5EmbeddingSegment BuildImageSegment(
    Any2AnyImageEmbeddings encoded,
    std::deque<std::vector<int>>& slice_token_counts_queue) {
  MiniCpmO5_5EmbeddingSegment segment;
  segment.kind = MiniCpmO5_5EmbeddingSegment::Kind::kImage;
  if (encoded.num_tokens == 0) {
    return segment;
  }
  std::vector<int> slice_token_counts;
  if (!slice_token_counts_queue.empty()) {
    slice_token_counts = std::move(slice_token_counts_queue.front());
    slice_token_counts_queue.pop_front();
  }
  const bool has_grid = encoded.grid_x > 0 && encoded.grid_y > 0;
  const int num_sub_slices = has_grid ? encoded.grid_x * encoded.grid_y : 0;
  const int total_slices = 1 + num_sub_slices;
  auto tokens_for_slice = [&](int slice_idx) -> int {
    if (slice_idx < static_cast<int>(slice_token_counts.size())) {
      return slice_token_counts[slice_idx];
    }
    return encoded.tokens_per_slice;
  };
  const size_t total_token_ids =
      static_cast<size_t>(encoded.num_tokens) +
      static_cast<size_t>(total_slices) * 2 +
      (has_grid ? static_cast<size_t>(encoded.grid_y - 1) : 0);
  segment.token_ids.reserve(total_token_ids);
  segment.token_ids.push_back(kImageStartTokenId);
  segment.token_ids.insert(segment.token_ids.end(), tokens_for_slice(0),
                           kImageEmbedPlaceholderTokenId);
  segment.token_ids.push_back(kImageEndTokenId);
  if (has_grid) {
    int slice_idx = 1;
    for (int gy = 0; gy < encoded.grid_y; ++gy) {
      for (int gx = 0; gx < encoded.grid_x; ++gx) {
        segment.token_ids.push_back(kSliceStartTokenId);
        segment.token_ids.insert(segment.token_ids.end(),
                                 tokens_for_slice(slice_idx++),
                                 kImageEmbedPlaceholderTokenId);
        segment.token_ids.push_back(kSliceEndTokenId);
      }
      if (gy + 1 < encoded.grid_y) {
        segment.token_ids.push_back(kImageSliceRowBreakTokenId);
      }
    }
  }
  segment.embeddings = std::move(encoded.embeddings);
  segment.num_tokens = encoded.num_tokens;
  return segment;
}

}  // namespace

VisionStage::VisionStage(
    std::unique_ptr<Any2AnyImageStage> absl_nonnull image_stage,
    std::shared_ptr<std::deque<std::vector<int>>> slice_token_counts_queue)
    : image_stage_(std::move(image_stage)),
      slice_token_counts_queue_(std::move(slice_token_counts_queue)) {}

VisionStage::~VisionStage() = default;

absl::StatusOr<std::unique_ptr<VisionStage>> VisionStage::Create(
    FanOutOutputQueue<OmniSession::Input, ImageInput>* absl_nonnull image_queue,
    std::unique_ptr<LiteRtRunner> absl_nonnull vision_encoder_runner,
    const MiniCpmO5_5ModelConfig& config, InputIndices input_indices) {
  if (config.vision_patch_size <= 0) {
    return absl::InvalidArgumentError(
        "VisionStage config.vision_patch_size must be positive.");
  }
  auto slice_token_counts_queue =
      std::make_shared<std::deque<std::vector<int>>>();
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Any2AnyImageStage> image_stage,
      Any2AnyImageStage::Create(
          image_queue, std::move(vision_encoder_runner),
          Any2AnyImageStage::Options{
              .llm_hidden_size = config.llm_hidden_size,
          },
          absl::bind_front(InitVisionEncoder, std::cref(config), input_indices,
                           slice_token_counts_queue)));
  return absl::WrapUnique(new VisionStage(std::move(image_stage),
                                          std::move(slice_token_counts_queue)));
}

bool VisionStage::NeedScheduleInternal() const {
  return image_stage_->NeedSchedule() || image_stage_->HasOutput();
}

absl::Status VisionStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };
  if (!NeedScheduleInternal()) {
    return absl::NotFoundError("Vision queue has no output.");
  }
  absl::Status schedule_status = absl::OkStatus();
  if (image_stage_->NeedSchedule()) {
    schedule_status = image_stage_->Schedule();
  }
  while (image_stage_->HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(Sequenced<Any2AnyImageEmbeddings> encoded,
                          image_stage_->GetOutput());
    PushOutput(Sequenced<MiniCpmO5_5EmbeddingSegment>{
        .seqnum = encoded.seqnum,
        .item = BuildImageSegment(std::move(encoded.item),
                                  *slice_token_counts_queue_),
    });
  }
  return schedule_status;
}

void VisionStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  slice_token_counts_queue_->clear();
  image_stage_->Reset();
}

}  // namespace litert::omni::any2any::minicpm_o_5_5
