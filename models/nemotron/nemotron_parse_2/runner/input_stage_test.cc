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

#include "models/nemotron/nemotron_parse_2/runner/input_stage.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/io_types.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "omni/base/io_types.h"
#include "omni/omni_session.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::any2any::nemotron_parse_2 {

class NemotronParse2InputStageTest : public ::testing::Test {
 protected:
  static absl::StatusOr<lm::DecodedImage> ResizeLongestMaxSizeHwBilinear(
      const lm::DecodedImage& decoded, int target_height, int target_width) {
    return NemotronParse2InputStage::ResizeLongestMaxSizeHwBilinear(
        decoded, target_height, target_width);
  }

  static absl::StatusOr<std::vector<float>> PreprocessDocumentImageToNchw(
      const lm::DecodedImage& decoded, int target_height, int target_width) {
    return NemotronParse2InputStage::PreprocessDocumentImageToNchw(
        decoded, target_height, target_width);
  }

  static absl::StatusOr<std::vector<int>> TokenizeDocumentPrompt(
      support::Tokenizer& tokenizer, absl::string_view prompt_text,
      const NemotronParse2ModelConfig& config) {
    return NemotronParse2InputStage::TokenizeDocumentPrompt(
        tokenizer, prompt_text, config);
  }
};

namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatNear;
using ::testing::HasSubstr;

TEST_F(NemotronParse2InputStageTest,
       ResizeLongestMaxSizeHwNeverUpscalesSmallerImages) {
  std::vector<uint8_t> pixels(20 * 10 * 3);
  for (size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<uint8_t>((i * 17) & 0xFF);
  }
  const lm::DecodedImage small{.pixels = pixels, .width = 10, .height = 20};

  ASSERT_OK_AND_ASSIGN(lm::DecodedImage out, ResizeLongestMaxSizeHwBilinear(
                                                 small, /*target_height=*/32,
                                                 /*target_width=*/64));
  EXPECT_EQ(out.width, 10);
  EXPECT_EQ(out.height, 20);
  EXPECT_EQ(out.pixels, pixels);
}

TEST_F(NemotronParse2InputStageTest,
       ResizeLongestMaxSizeHwDownscalesTallWideAndBothOversizedPages) {
  // 1. Tall page: 96x48 (`ar = 0.5`) -> `h = 32, w = 16`.
  const lm::DecodedImage tall{
      .pixels = std::vector<uint8_t>(96 * 48 * 3, 120),
      .width = 48,
      .height = 96,
  };
  ASSERT_OK_AND_ASSIGN(
      lm::DecodedImage tall_out,
      ResizeLongestMaxSizeHwBilinear(tall, /*target_height=*/32,
                                     /*target_width=*/64));
  EXPECT_EQ(tall_out.height, 32);
  EXPECT_EQ(tall_out.width, 16);
  for (uint8_t v : tall_out.pixels) {
    EXPECT_EQ(v, 120);
  }

  // 2. Wide page: 40x160 (`ar = 4.0`) -> first `32x128`, then `16x64`.
  const lm::DecodedImage wide{
      .pixels = std::vector<uint8_t>(40 * 160 * 3, 210),
      .width = 160,
      .height = 40,
  };
  ASSERT_OK_AND_ASSIGN(
      lm::DecodedImage wide_out,
      ResizeLongestMaxSizeHwBilinear(wide, /*target_height=*/32,
                                     /*target_width=*/64));
  EXPECT_EQ(wide_out.height, 16);
  EXPECT_EQ(wide_out.width, 64);
  for (uint8_t v : wide_out.pixels) {
    EXPECT_EQ(v, 210);
  }

  // 3. Separable Pillow BILINEAR 2x tent downscale (`support = 1.0 * scale =
  //    2.0` on `4x4 -> 2x2`) on a vertical split image (`x < 2` -> 0, `x >= 2`
  //    -> 200): normalized weights `[3/7, 3/7, 1/7]` yield `round(200/7) = 29`
  //    on column 0 and `round(1200/7) = 171` on column 1.
  std::vector<uint8_t> split(4 * 4 * 3, 0);
  for (int y = 0; y < 4; ++y) {
    for (int x = 2; x < 4; ++x) {
      for (int c = 0; c < 3; ++c) {
        split[(y * 4 + x) * 3 + c] = 200;
      }
    }
  }
  ASSERT_OK_AND_ASSIGN(
      lm::DecodedImage split_out,
      ResizeLongestMaxSizeHwBilinear(
          lm::DecodedImage{.pixels = split, .width = 4, .height = 4},
          /*target_height=*/2, /*target_width=*/2));
  ASSERT_EQ(split_out.width, 2);
  ASSERT_EQ(split_out.height, 2);
  EXPECT_EQ(split_out.pixels[0], 29);
  EXPECT_EQ(split_out.pixels[3], 171);

  // 4. Non-uniform RGB image with non-integer horizontal and vertical ratios
  //    (`8x6 -> 5x4`, `w_scale = 1.6`, `h_scale = 1.5`), pinned byte-for-byte
  //    against Pillow `Image.frombytes("RGB", (8, 6), ...).resize((5, 4),
  //    Image.Resampling.BILINEAR)`.
  constexpr uint8_t kSource8x6[] = {
      0,   0,   0,   31,  13,  97,  62,  26,  194, 93,  39,  35,  124, 52,  132,
      155, 65,  229, 186, 78,  70,  217, 91,  167, 7,   53,  3,   38,  66,  100,
      69,  79,  197, 100, 92,  38,  131, 105, 135, 162, 118, 232, 193, 131, 73,
      224, 144, 170, 14,  106, 6,   45,  119, 103, 76,  132, 200, 107, 145, 41,
      138, 158, 138, 169, 171, 235, 200, 184, 76,  231, 197, 173, 21,  159, 9,
      52,  172, 106, 83,  185, 203, 114, 198, 44,  145, 211, 141, 176, 224, 238,
      207, 237, 79,  238, 250, 176, 28,  212, 12,  59,  225, 109, 90,  238, 206,
      121, 251, 47,  152, 8,   144, 183, 21,  241, 214, 34,  82,  245, 47,  179,
      35,  9,   15,  66,  22,  112, 97,  35,  209, 128, 48,  50,  159, 61,  147,
      190, 74,  244, 221, 87,  85,  252, 100, 182,
  };
  constexpr uint8_t kExpectedBilinear5x4[] = {
      16, 25,  41, 63, 45,  140, 112, 66,  95,  160, 86,  171, 207, 106, 128,
      25, 99,  45, 72, 119, 144, 121, 140, 99,  169, 160, 175, 216, 180, 132,
      36, 176, 50, 83, 196, 149, 132, 174, 104, 180, 151, 180, 227, 171, 137,
      45, 90,  54, 92, 110, 153, 141, 83,  108, 189, 55,  184, 236, 75,  141,
  };
  ASSERT_OK_AND_ASSIGN(
      lm::DecodedImage non_uniform_out,
      ResizeLongestMaxSizeHwBilinear(
          lm::DecodedImage{
              .pixels = std::vector<uint8_t>(std::begin(kSource8x6),
                                             std::end(kSource8x6)),
              .width = 8,
              .height = 6,
          },
          /*target_height=*/4, /*target_width=*/5));
  EXPECT_EQ(non_uniform_out.width, 5);
  EXPECT_EQ(non_uniform_out.height, 4);
  EXPECT_THAT(non_uniform_out.pixels, ElementsAreArray(kExpectedBilinear5x4));
}

TEST_F(NemotronParse2InputStageTest,
       PreprocessDocumentImageCenterPadsWhite255AndAppliesClipNorm) {
  const lm::DecodedImage black_2x2{
      .pixels = std::vector<uint8_t>(2 * 2 * 3, 0),
      .width = 2,
      .height = 2,
  };
  ASSERT_OK_AND_ASSIGN(std::vector<float> nchw,
                       PreprocessDocumentImageToNchw(
                           black_2x2, /*target_height=*/4, /*target_width=*/8));
  ASSERT_EQ(nchw.size(), 3u * 4u * 8u);

  const float expected_white_r = (1.0f - kClipMeanR) / kClipStdR;
  const float expected_white_g = (1.0f - kClipMeanG) / kClipStdG;
  const float expected_white_b = (1.0f - kClipMeanB) / kClipStdB;
  const float expected_black_r = (0.0f - kClipMeanR) / kClipStdR;
  const float expected_black_g = (0.0f - kClipMeanG) / kClipStdG;
  const float expected_black_b = (0.0f - kClipMeanB) / kClipStdB;

  constexpr size_t kPlane = 4 * 8;
  for (int y = 0; y < 4; ++y) {
    for (int x = 0; x < 8; ++x) {
      const size_t idx = static_cast<size_t>(y) * 8 + x;
      const bool in_center = (y >= 1 && y < 3 && x >= 3 && x < 5);
      EXPECT_THAT(
          nchw[0 * kPlane + idx],
          FloatNear(in_center ? expected_black_r : expected_white_r, 1e-5f));
      EXPECT_THAT(
          nchw[1 * kPlane + idx],
          FloatNear(in_center ? expected_black_g : expected_white_g, 1e-5f));
      EXPECT_THAT(
          nchw[2 * kPlane + idx],
          FloatNear(in_center ? expected_black_b : expected_white_b, 1e-5f));
    }
  }
}

TEST_F(
    NemotronParse2InputStageTest,
    TokenizeDocumentPromptDefaultsPrependsDecoderPrefixAndStripsFixedPadding) {
  const NemotronParse2ModelConfig cfg = BuildTestModelConfig();

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> clean_tok,
                       CreateTestNemotronTokenizer(/*fixed_padding_len=*/0));
  ASSERT_OK_AND_ASSIGN(std::vector<int> default_ids,
                       TokenizeDocumentPrompt(*clean_tok, "", cfg));
  EXPECT_THAT(default_ids, ElementsAre(2, 0, 5, 6, 4, 7));

  ASSERT_OK_AND_ASSIGN(
      std::vector<int> bare_ids,
      TokenizeDocumentPrompt(*clean_tok, "<predict_bbox><output_plain>", cfg));
  EXPECT_THAT(bare_ids, ElementsAre(2, 0, 5, 9));

  ASSERT_OK_AND_ASSIGN(
      std::vector<int> bos_only_ids,
      TokenizeDocumentPrompt(*clean_tok, "<s><output_plain>", cfg));
  EXPECT_THAT(bos_only_ids, ElementsAre(2, 0, 9));

  ASSERT_OK_AND_ASSIGN(
      std::vector<int> full_prefix_ids,
      TokenizeDocumentPrompt(*clean_tok, "</s><s><output_plain>", cfg));
  EXPECT_THAT(full_prefix_ids, ElementsAre(2, 0, 9));

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> padded_tok,
                       CreateTestNemotronTokenizer(/*fixed_padding_len=*/9000));
  ASSERT_OK_AND_ASSIGN(std::vector<int> raw_padded,
                       padded_tok->TextToTokenIds(cfg.default_prompt));
  ASSERT_EQ(raw_padded.size(), 9000u);
  EXPECT_EQ(raw_padded.back(), 1);

  ASSERT_OK_AND_ASSIGN(std::vector<int> stripped_ids,
                       TokenizeDocumentPrompt(*padded_tok, "", cfg));
  EXPECT_THAT(stripped_ids, ElementsAre(2, 0, 5, 6, 4, 7));
}

TEST_F(NemotronParse2InputStageTest,
       ProcessesEncodedPngRawRgbaAndGrayscalePagesAndRejectsInvalidTurns) {
  const NemotronParse2ModelConfig cfg = BuildTestModelConfig();
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateTestNemotronTokenizer(/*fixed_padding_len=*/128));

  PushInputSource source;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<NemotronParse2InputStage> stage,
                       NemotronParse2InputStage::Create(&source, tok, cfg));

  ASSERT_OK_AND_ASSIGN(
      std::vector<uint8_t> png_bytes,
      EncodePngBytes(std::vector<uint8_t>(8 * 8 * 3, 255), /*width=*/8,
                     /*height=*/8, /*channels=*/3));
  ASSERT_OK(source.PushInput(ImageInput{.image_bytes = std::move(png_bytes)}));
  ASSERT_OK(source.PushInput(EndOfInputTurn{}));
  ASSERT_OK(source.Schedule());
  ASSERT_TRUE(stage->NeedSchedule());
  ASSERT_OK(stage->Schedule());
  ASSERT_TRUE(stage->HasOutput());
  ASSERT_OK_AND_ASSIGN(ParsedDocumentRequest req1, stage->GetOutput());
  EXPECT_EQ(req1.pixel_values.size(), 3u * 32u * 64u);
  EXPECT_THAT(req1.prompt_token_ids, ElementsAre(2, 0, 5, 6, 4, 7));

  ASSERT_OK(source.PushInput(ImageInput{
      .image_bytes = std::vector<uint8_t>(4 * 4 * 4, 128),
      .width = 4,
      .height = 4,
      .channels = 4,
  }));
  ASSERT_OK(source.PushInput(TextInput{.text = "<output_plain>"}));
  ASSERT_OK(source.PushInput(EndOfInput{}));
  ASSERT_OK(source.Schedule());
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(ParsedDocumentRequest req2, stage->GetOutput());
  EXPECT_EQ(req2.pixel_values.size(), 3u * 32u * 64u);
  EXPECT_THAT(req2.prompt_token_ids, ElementsAre(2, 0, 9));

  source.Reset();
  stage->Reset();
  ASSERT_OK(source.PushInput(TextInput{.text = "<output_plain>"}));
  ASSERT_OK(source.PushInput(EndOfInputTurn{}));
  ASSERT_OK(source.Schedule());
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInvalidArgument,
                                          HasSubstr("requires an ImageInput")));

  source.Reset();
  stage->Reset();
  ASSERT_OK(source.PushInput(ImageInput{
      .image_bytes = std::vector<uint8_t>(2 * 2, 64),
      .width = 2,
      .height = 2,
      .channels = 1,
  }));
  ASSERT_OK(source.PushInput(ImageInput{
      .image_bytes = std::vector<uint8_t>(2 * 2, 64),
      .width = 2,
      .height = 2,
      .channels = 1,
  }));
  ASSERT_OK(source.Schedule());
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInvalidArgument,
                                          HasSubstr("multiple ImageInputs")));

  source.Reset();
  stage->Reset();
  ASSERT_OK(source.PushInput(AudioInput{.pcm_samples = {0.1f, 0.2f}}));
  ASSERT_OK(source.Schedule());
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kUnimplemented));

  // Dimensions whose 32-bit `width * height * channels` product wraps (e.g.
  // 65536 * 65536 == 0 mod 2^32, or 1431655766 * 1 * 3 == 2 mod 2^32) must be
  // rejected with uint64_t arithmetic.
  for (int channels : {1, 3, 4}) {
    source.Reset();
    stage->Reset();
    ASSERT_OK(source.PushInput(ImageInput{
        .image_bytes = std::vector<uint8_t>(16, 0),
        .width = 65536,
        .height = 65536,
        .channels = channels,
    }));
    ASSERT_OK(source.PushInput(EndOfInputTurn{}));
    ASSERT_OK(source.Schedule());
    EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInvalidArgument))
        << "channels=" << channels;
  }

  source.Reset();
  stage->Reset();
  ASSERT_OK(source.PushInput(ImageInput{
      .image_bytes = std::vector<uint8_t>(2, 0),
      .width = 1431655766,
      .height = 1,
      .channels = 3,
  }));
  ASSERT_OK(source.PushInput(EndOfInputTurn{}));
  ASSERT_OK(source.Schedule());
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(ResizeLongestMaxSizeHwBilinear(
                  lm::DecodedImage{
                      .pixels = std::vector<uint8_t>(12, 0),
                      .width = 65536,
                      .height = 65536,
                  },
                  /*target_height=*/32, /*target_width=*/64),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Extreme single-axis dimensions (> INT_MAX / 4) that could overflow bilinear
  // resample `ksize` must be rejected cleanly.
  EXPECT_THAT(ResizeLongestMaxSizeHwBilinear(
                  lm::DecodedImage{
                      .pixels = std::vector<uint8_t>(2, 0),
                      .width = 1431655766,
                      .height = 1,
                  },
                  /*target_height=*/32, /*target_width=*/64),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResizeLongestMaxSizeHwBilinear(
                  lm::DecodedImage{
                      .pixels = std::vector<uint8_t>(4 * 4 * 3, 0),
                      .width = 4,
                      .height = 4,
                  },
                  /*target_height=*/32, /*target_width=*/1431655766),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::any2any::nemotron_parse_2
