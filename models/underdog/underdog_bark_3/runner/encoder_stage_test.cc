// Copyright 2027 The ODML Authors.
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

#include "models/underdog/underdog_bark_3/runner/encoder_stage.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/io_types.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/stage.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::asr::bark {
namespace {

using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

class FakeMelStage : public SingleThreadedStageWithDeque<MelWindow> {
 public:
  void Push(MelWindow window) { PushOutput(std::move(window)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

MelWindow MakeWindow(const UnderdogBark3ModelConfig& config, size_t index,
                     float value) {
  const size_t frames = static_cast<size_t>(config.window_mel_frames[index]);
  return MelWindow{
      .window_index = index,
      .features = std::vector<float>(
          frames * static_cast<size_t>(config.num_mel_bins), value),
      .mel_mask = std::vector<float>(frames, 1.0f),
      .valid_enc_frames = 1,
  };
}

TEST(EncoderStageTest, RunsTheSignatureOfEachWindow) {
  const UnderdogBark3ModelConfig config = BuildTinyTestModelConfig();
  FakeMelStage mel_stage;
  std::vector<std::string> signatures;
  // Encodes `features[0] + mel_mask[0]` into every output value.
  auto runner = std::make_unique<FakeRunner>(
      BuildTestSignatures(config),
      [&](absl::string_view signature, absl::Span<const TensorBuffer> inputs,
          absl::Span<const TensorBuffer> outputs) -> absl::Status {
        signatures.emplace_back(signature);
        LITERT_ASSIGN_OR_RETURN(
            const std::vector<float> features,
            support::CopyFromTensorBuffer<float>(inputs[0]));
        LITERT_ASSIGN_OR_RETURN(
            const std::vector<float> mask,
            support::CopyFromTensorBuffer<float>(inputs[1]));
        LITERT_ASSIGN_OR_RETURN(
            std::vector<float> enc,
            support::CopyFromTensorBuffer<float>(outputs[0]));
        enc.assign(enc.size(), features[0] + mask[0]);
        LITERT_RETURN_IF_ERROR(
            const_cast<TensorBuffer&>(outputs[0]).Write<float>(enc));
        return absl::OkStatus();
      });
  ASSERT_OK_AND_ASSIGN(
      auto stage,
      EncoderStage::Create(config, &mel_stage, std::move(runner), {{}, {}}));
  EXPECT_FALSE(stage->NeedSchedule());

  mel_stage.Push(MakeWindow(config, 1, 2.0f));
  mel_stage.Push(MakeWindow(config, 0, 5.0f));
  ASSERT_OK(stage->Schedule());
  ASSERT_OK(stage->Schedule());
  EXPECT_THAT(signatures, ElementsAre("encode_32", "encode_16"));

  ASSERT_OK_AND_ASSIGN(EncodedWindow first, stage->GetOutput());
  EXPECT_EQ(first.encoder_frames.size(), 4u * 4u);
  EXPECT_THAT(first.encoder_frames, Each(3.0f));
  EXPECT_EQ(first.valid_enc_frames, 1);
  ASSERT_OK_AND_ASSIGN(EncodedWindow second, stage->GetOutput());
  EXPECT_EQ(second.encoder_frames.size(), 2u * 4u);
  EXPECT_THAT(second.encoder_frames, Each(6.0f));
}

TEST(EncoderStageTest, RejectsMalformedWindowsAndArguments) {
  const UnderdogBark3ModelConfig config = BuildTinyTestModelConfig();
  FakeMelStage mel_stage;
  std::vector<std::string> signatures;
  auto make_runner = [&] {
    return std::make_unique<FakeRunner>(
        BuildTestSignatures(config),
        [&](absl::string_view signature, absl::Span<const TensorBuffer>,
            absl::Span<const TensorBuffer>) {
          signatures.emplace_back(signature);
          return absl::OkStatus();
        });
  };
  EXPECT_THAT(EncoderStage::Create(config, nullptr, make_runner(), {{}, {}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(EncoderStage::Create(config, &mel_stage, nullptr, {{}, {}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(EncoderStage::Create(config, &mel_stage, make_runner(), {{}}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_OK_AND_ASSIGN(
      auto stage,
      EncoderStage::Create(config, &mel_stage, make_runner(), {{}, {}}));
  MelWindow unknown_index = MakeWindow(config, 0, 0.0f);
  unknown_index.window_index = 2;
  MelWindow short_features = MakeWindow(config, 0, 0.0f);
  short_features.features.pop_back();
  MelWindow too_many_frames = MakeWindow(config, 0, 0.0f);
  too_many_frames.valid_enc_frames = 3;
  for (const MelWindow& bad :
       {unknown_index, short_features, too_many_frames}) {
    mel_stage.Push(bad);
    EXPECT_THAT(stage->Schedule(),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  EXPECT_THAT(signatures, IsEmpty());
}

}  // namespace
}  // namespace litert::omni::asr::bark
