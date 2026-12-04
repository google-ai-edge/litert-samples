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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_test_utils.h"
#include "models/cosmos/cosmos3_edge/runner/fan_out_stage.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/sequenced.h"
#include "omni/omni_session.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/components/preprocessor/pil_resize.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"

namespace litert::omni::any2any {

class Cosmos3EdgeImageStageTestPeer {
 public:
  static absl::StatusOr<std::vector<float>> ResizeAndNormalizeRgbToHwc(
      absl::Span<const uint8_t> rgb_pixels, int src_w, int src_h,
      int dst_size) {
    return Cosmos3EdgeImageStage::ResizeAndNormalizeRgbToHwc(rgb_pixels, src_w,
                                                             src_h, dst_size);
  }
  static absl::StatusOr<std::vector<float>> PatchifyBlockMajorHwc(
      absl::Span<const float> normalized_hwc, int image_size, int patch_size,
      int spatial_merge_size) {
    return Cosmos3EdgeImageStage::PatchifyBlockMajorHwc(
        normalized_hwc, image_size, patch_size, spatial_merge_size);
  }
};

namespace {

using ::absl_testing::StatusIs;
using ::testing::FloatNear;

TEST(Cosmos3EdgeImageStageTest, BicubicResizePreservesConstantRgbExtremes) {
  const std::vector<uint8_t> white(6 * 4 * 3, 255);
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> white_norm,
      Cosmos3EdgeImageStageTestPeer::ResizeAndNormalizeRgbToHwc(
          white, /*src_w=*/6, /*src_h=*/4, /*dst_size=*/8));
  ASSERT_EQ(white_norm.size(), 8u * 8u * 3u);
  for (float v : white_norm) {
    EXPECT_THAT(v, FloatNear(1.0f, 1e-5f));
  }

  const std::vector<uint8_t> black(6 * 4 * 3, 0);
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> black_norm,
      Cosmos3EdgeImageStageTestPeer::ResizeAndNormalizeRgbToHwc(
          black, /*src_w=*/6, /*src_h=*/4, /*dst_size=*/8));
  for (float v : black_norm) {
    EXPECT_THAT(v, FloatNear(-1.0f, 1e-5f));
  }

  // Non-uniform non-integer ratio (`5x3 -> 4x4`, downscale width + upscale
  // height) matches `PilResizeBicubicRgb` scaled to `[-1, 1]`.
  std::vector<uint8_t> gradient(5 * 3 * 3);
  for (size_t i = 0; i < gradient.size(); ++i) {
    gradient[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
  }
  const std::vector<uint8_t> expected_u8 =
      lm::PilResizeBicubicRgb(gradient.data(), 5, 3, 4, 4);
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> grad_norm,
      Cosmos3EdgeImageStageTestPeer::ResizeAndNormalizeRgbToHwc(gradient, 5, 3,
                                                                4));
  ASSERT_EQ(grad_norm.size(), expected_u8.size());
  for (size_t i = 0; i < grad_norm.size(); ++i) {
    EXPECT_THAT(
        grad_norm[i],
        FloatNear(static_cast<float>(expected_u8[i]) / 127.5f - 1.0f, 1e-6f));
  }
}

TEST(Cosmos3EdgeImageStageTest,
     PatchifiesWith2x2BlockMajorOuterAndHwcInnerOrder) {
  // 8x8 image, `patch_size = 2`, `spatial_merge_size = 2`:
  // - `gh = gw = 4` raw patches (`16` patches, each `2 * 2 * 3 = 12` floats).
  // - Block `(bh=0, bw=0)` covers raw patches `(0,0), (0,1), (1,0), (1,1)`.
  //   Patch index 2 is `(patch_row=1, patch_col=0)` (`y=2, x=0`), proving 2x2
  //   block-major outer order and `(ph, pw, c)` HWC inner order.
  std::vector<float> hwc(8 * 8 * 3);
  for (int y = 0; y < 8; ++y) {
    for (int x = 0; x < 8; ++x) {
      for (int c = 0; c < 3; ++c) {
        hwc[(y * 8 + x) * 3 + c] = static_cast<float>(y * 100 + x * 10 + c);
      }
    }
  }

  ASSERT_OK_AND_ASSIGN(
      std::vector<float> patches,
      Cosmos3EdgeImageStageTestPeer::PatchifyBlockMajorHwc(
          hwc, /*image_size=*/8, /*patch_size=*/2, /*spatial_merge_size=*/2));
  ASSERT_EQ(patches.size(), 16u * 12u);

  EXPECT_FLOAT_EQ(patches[0], 0.0f);
  EXPECT_FLOAT_EQ(patches[1], 1.0f);
  EXPECT_FLOAT_EQ(patches[2], 2.0f);
  EXPECT_FLOAT_EQ(patches[3], 10.0f);
  EXPECT_FLOAT_EQ(patches[6], 100.0f);
  EXPECT_FLOAT_EQ(patches[1 * 12 + 0], 20.0f);
  EXPECT_FLOAT_EQ(patches[2 * 12 + 0], 200.0f);
  EXPECT_FLOAT_EQ(patches[4 * 12 + 0], 40.0f);
}

TEST(Cosmos3EdgeImageStageTest, Rejects32BitSizeOverflowDimensions) {
  // 65536 * 65536 * 3 wraps to 0 on 32-bit size_t targets (e.g. armv7 Android).
  EXPECT_THAT(Cosmos3EdgeImageStageTestPeer::ResizeAndNormalizeRgbToHwc(
                  /*rgb_pixels=*/{}, /*src_w=*/65536, /*src_h=*/65536,
                  /*dst_size=*/8),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Valid source image with overflowing destination size is also rejected.
  const std::vector<uint8_t> valid_2x2(2 * 2 * 3, 128);
  EXPECT_THAT(Cosmos3EdgeImageStageTestPeer::ResizeAndNormalizeRgbToHwc(
                  valid_2x2, /*src_w=*/2, /*src_h=*/2, /*dst_size=*/65536),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // 65536x65536 patchification wraps to 0 on 32-bit size_t targets.
  EXPECT_THAT(Cosmos3EdgeImageStageTestPeer::PatchifyBlockMajorHwc(
                  /*normalized_hwc=*/{}, /*image_size=*/65536,
                  /*patch_size=*/2, /*spatial_merge_size=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Cosmos3EdgeImageStageTest, DecodesPngAndRunsVisionEncoderCompiledModel) {
  Cosmos3EdgeModelConfig cfg =
      MakeTinyTestModelConfig(/*generate_image=*/false);
  cfg.hidden_size = 4;
  std::vector<float> expected_vis(4 * 4, 0.75f);
  const std::string vis_tflite = BuildMinimalTfliteModelBuffer(
      {{"pixel_patches", {1, 16, 48}, tflite::TensorType_FLOAT32}},
      {{"image_embeds", {1, 4, 4}, tflite::TensorType_FLOAT32, expected_vis}});

  ASSERT_OK_AND_ASSIGN(CompiledCpuTestModel vis,
                       CompileCpuModelBuffer(vis_tflite, "test_vis"));

  PushInputSource source;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
                       Cosmos3EdgeInputFanOutStage::Create(&source, true, cfg));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeImageStage> image_stage,
      Cosmos3EdgeImageStage::Create(
          fan_out->image_queue(),
          std::make_unique<LiteRtRunnerImpl>(&vis.model), cfg));

  std::vector<uint8_t> rgb(8 * 8 * 3, 200);
  ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> png_bytes,
                       EncodePngBytes(rgb, /*width=*/8, /*height=*/8,
                                      /*channels=*/3));
  ASSERT_OK(source.PushInput(ImageInput{.image_bytes = std::move(png_bytes)}));
  source.Finish();

  while (fan_out->NeedSchedule()) {
    ASSERT_OK(fan_out->Schedule());
  }
  ASSERT_OK(image_stage->Schedule());
  ASSERT_TRUE(image_stage->HasOutput());
  ASSERT_OK_AND_ASSIGN(Sequenced<Cosmos3EdgeEmbeddingSegment> seg,
                       image_stage->GetOutput());
  EXPECT_TRUE(seg.item.is_image);
  EXPECT_EQ(seg.item.embeddings, expected_vis);
  EXPECT_EQ(seg.item.token_ids,
            std::vector<int>(4, cosmos3_edge::kImageEmbedSentinelTokenId));
}

}  // namespace
}  // namespace litert::omni::any2any
