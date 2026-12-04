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

#include "models/cosmos/cosmos3_edge/runner/fan_out_stage.h"

#include <memory>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "omni/base/io_types.h"
#include "omni/omni_session.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::any2any {
namespace {

using ::absl_testing::StatusIs;

TEST(Cosmos3EdgeFanOutStageTest, RoutesModeATextAndImageInputsInSequenceOrder) {
  PushInputSource source;
  Cosmos3EdgeModelConfig cfg;
  cfg.generate_image = false;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
                       Cosmos3EdgeInputFanOutStage::Create(
                           &source, /*has_vision_encoder=*/true, cfg));

  ASSERT_OK(source.PushInput(ImageInput{
      .image_bytes = {1, 2, 3}, .width = 1, .height = 1, .channels = 3}));
  ASSERT_OK(source.PushInput(TextInput{.text = "Describe"}));
  ASSERT_OK(source.PushInput(EndOfInputTurn{}));
  source.Finish();

  while (fan_out->NeedSchedule()) {
    ASSERT_OK(fan_out->Schedule());
  }
  ASSERT_FALSE(fan_out->image_queue()->Empty());
  ASSERT_FALSE(fan_out->text_queue()->Empty());
  ASSERT_FALSE(fan_out->end_of_turn_queue()->Empty());
  ASSERT_FALSE(fan_out->end_of_input_queue()->Empty());

  ASSERT_OK_AND_ASSIGN(auto img_item, fan_out->image_queue()->PopFront());
  ASSERT_OK_AND_ASSIGN(auto txt_item, fan_out->text_queue()->PopFront());
  ASSERT_OK_AND_ASSIGN(auto eot_item, fan_out->end_of_turn_queue()->PopFront());
  ASSERT_OK_AND_ASSIGN(auto eoi_item,
                       fan_out->end_of_input_queue()->PopFront());
  EXPECT_EQ(img_item.seqnum, 0u);
  EXPECT_EQ(txt_item.seqnum, 1u);
  EXPECT_EQ(eot_item.seqnum, 2u);
  EXPECT_EQ(eoi_item.seqnum, 3u);
}

TEST(Cosmos3EdgeFanOutStageTest,
     RejectsImageInputInModeBAndAudioInputsAndMissingVisionEncoder) {
  // 1. Mode B (`generate_image = true`) must reject `ImageInput` (`num_frames =
  //    1` has no I2I mode upstream).
  {
    PushInputSource source;
    Cosmos3EdgeModelConfig cfg;
    cfg.generate_image = true;
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
                         Cosmos3EdgeInputFanOutStage::Create(
                             &source, /*has_vision_encoder=*/true, cfg));
    ASSERT_OK(source.PushInput(ImageInput{
        .image_bytes = {1, 2, 3}, .width = 1, .height = 1, .channels = 3}));
    EXPECT_THAT(fan_out->Schedule(),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 2. Mode A without `vision_encoder` rejects `ImageInput` with
  //    `FailedPreconditionError`.
  {
    PushInputSource source;
    Cosmos3EdgeModelConfig cfg;
    cfg.generate_image = false;
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
                         Cosmos3EdgeInputFanOutStage::Create(
                             &source, /*has_vision_encoder=*/false, cfg));
    ASSERT_OK(source.PushInput(ImageInput{
        .image_bytes = {1, 2, 3}, .width = 1, .height = 1, .channels = 3}));
    EXPECT_THAT(fan_out->Schedule(),
                StatusIs(absl::StatusCode::kFailedPrecondition));
  }

  // 3. AudioInput is rejected with `UnimplementedError`.
  {
    PushInputSource source;
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
        Cosmos3EdgeInputFanOutStage::Create(&source,
                                            /*has_vision_encoder=*/true));
    ASSERT_OK(source.PushInput(AudioInput{.pcm_samples = {0.1f, -0.1f}}));
    EXPECT_THAT(fan_out->Schedule(),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
}

TEST(Cosmos3EdgeFanOutStageTest, ValidatesAndRoutesImageGenInputMetadata) {
  PushInputSource source;
  Cosmos3EdgeModelConfig cfg;
  cfg.generate_image = true;
  cfg.gen_image_size = 256;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
                       Cosmos3EdgeInputFanOutStage::Create(
                           &source, /*has_vision_encoder=*/true, cfg));

  ASSERT_OK(source.PushInput(ImageGenInputMetadata{
      .width = 256,
      .height = 256,
      .num_inference_steps = 8,
      .seed = 123,
  }));
  ASSERT_OK(fan_out->Schedule());
  ASSERT_OK_AND_ASSIGN(auto meta_item,
                       fan_out->image_gen_metadata_queue()->PopFront());
  EXPECT_EQ(meta_item.item.num_inference_steps, 8);
  EXPECT_EQ(meta_item.item.seed, 123u);

  // Mismatched resolution fails with `InvalidArgumentError`.
  ASSERT_OK(source.PushInput(ImageGenInputMetadata{
      .width = 512,
      .height = 512,
      .num_inference_steps = 8,
      .seed = 123,
  }));
  EXPECT_THAT(fan_out->Schedule(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::any2any
