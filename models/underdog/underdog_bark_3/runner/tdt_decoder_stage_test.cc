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

#include "models/underdog/underdog_bark_3/runner/tdt_decoder_stage.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/io_types.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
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
using ::testing::ElementsAre;

class FakeEncoderStage : public SingleThreadedStageWithDeque<EncodedWindow> {
 public:
  void Push(EncodedWindow window) { PushOutput(std::move(window)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

struct ScriptedStep {
  int32_t token_id = 0;
  int duration = 0;
};

// Plays back a joint script and records what the decoder asked for. The fake
// prediction network counts its steps in `h` and returns the count as
// `dec_out`.
class TdtDecoderStageTest : public ::testing::Test {
 protected:
  absl::StatusOr<std::unique_ptr<TdtDecoderStage>> CreateStage(
      std::vector<ScriptedStep> script) {
    script_ = std::move(script);
    auto runner = std::make_unique<FakeRunner>(
        BuildTestSignatures(config_),
        [this](absl::string_view signature,
               absl::Span<const TensorBuffer> inputs,
               absl::Span<const TensorBuffer> outputs) {
          return signature == kSigPredict ? Predict(inputs, outputs)
                                          : Joint(inputs, outputs);
        });
    return TdtDecoderStage::Create(config_, &encoder_stage_, std::move(runner),
                                   {}, {});
  }

  absl::Status Predict(absl::Span<const TensorBuffer> inputs,
                       absl::Span<const TensorBuffer> outputs) {
    LITERT_ASSIGN_OR_RETURN(const std::vector<int32_t> token,
                            support::CopyFromTensorBuffer<int32_t>(inputs[0]));
    LITERT_ASSIGN_OR_RETURN(std::vector<float> h,
                            support::CopyFromTensorBuffer<float>(inputs[1]));
    LITERT_ASSIGN_OR_RETURN(std::vector<float> c,
                            support::CopyFromTensorBuffer<float>(inputs[2]));
    predicted_tokens_.push_back(token[0]);
    h.assign(h.size(), h[0] + 1.0f);
    const std::vector<float> dec_out(
        static_cast<size_t>(config_.decoder_hidden_size), h[0]);
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(outputs[0]).Write<float>(dec_out));
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(outputs[1]).Write<float>(h));
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(outputs[2]).Write<float>(c));
    return absl::OkStatus();
  }

  absl::Status Joint(absl::Span<const TensorBuffer> inputs,
                     absl::Span<const TensorBuffer> outputs) {
    LITERT_ASSIGN_OR_RETURN(const std::vector<float> enc,
                            support::CopyFromTensorBuffer<float>(inputs[0]));
    LITERT_ASSIGN_OR_RETURN(const std::vector<float> dec,
                            support::CopyFromTensorBuffer<float>(inputs[1]));
    if (joint_frames_.size() >= script_.size()) {
      return absl::InternalError("The decoder ran past the joint script.");
    }
    const ScriptedStep step = script_[joint_frames_.size()];
    joint_frames_.push_back(static_cast<int>(enc[0]));
    joint_dec_out_.push_back(dec[0]);
    std::vector<float> logits(
        static_cast<size_t>(config_.vocab_size + config_.num_durations), 0.0f);
    logits[static_cast<size_t>(step.token_id)] = 1.0f;
    // Larger than every token logit: the two ranges are searched separately.
    logits[static_cast<size_t>(config_.vocab_size + step.duration)] = 9.0f;
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(outputs[0]).Write<float>(logits));
    return absl::OkStatus();
  }

  // Encoder window whose frame `t` holds the value `t`.
  EncodedWindow MakeWindow(int frames, int valid_frames) const {
    EncodedWindow window{.valid_enc_frames = valid_frames};
    for (int t = 0; t < frames; ++t) {
      window.encoder_frames.insert(
          window.encoder_frames.end(),
          static_cast<size_t>(config_.decoder_hidden_size),
          static_cast<float>(t));
    }
    return window;
  }

  const UnderdogBark3ModelConfig config_ = BuildTinyTestModelConfig();
  FakeEncoderStage encoder_stage_;
  std::vector<ScriptedStep> script_;
  std::vector<int32_t> predicted_tokens_;
  std::vector<int> joint_frames_;
  std::vector<float> joint_dec_out_;
};

TEST_F(TdtDecoderStageTest, AdvancesByPredictedDurationAndSkipsPadding) {
  ASSERT_OK_AND_ASSIGN(auto stage, CreateStage({{kTestTokenHello, 0},
                                                {kTestTokenWorld, 2},
                                                {kTestTokenBlank, 0},
                                                {kTestTokenPeriod, 1}}));
  encoder_stage_.Push(MakeWindow(/*frames=*/8, /*valid_frames=*/4));
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(DecodedWindow decoded, stage->GetOutput());

  EXPECT_THAT(decoded.token_ids,
              ElementsAre(kTestTokenHello, kTestTokenWorld, kTestTokenPeriod));
  // A blank with duration 0 still moves on by one frame.
  EXPECT_THAT(joint_frames_, ElementsAre(0, 0, 2, 3));
  // The prediction network starts from blank and ignores emitted blanks.
  EXPECT_THAT(predicted_tokens_,
              ElementsAre(kTestTokenBlank, kTestTokenHello, kTestTokenWorld,
                          kTestTokenPeriod));
  EXPECT_THAT(joint_dec_out_, ElementsAre(1.0f, 2.0f, 3.0f, 3.0f));
}

TEST_F(TdtDecoderStageTest, StopsWindowAtEndOfSequence) {
  ASSERT_OK_AND_ASSIGN(auto stage,
                       CreateStage({{kTestTokenHello, 1}, {kTestTokenEos, 1}}));
  encoder_stage_.Push(MakeWindow(4, 4));
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(DecodedWindow decoded, stage->GetOutput());
  EXPECT_THAT(decoded.token_ids, ElementsAre(kTestTokenHello));
}

TEST_F(TdtDecoderStageTest, LimitsSymbolsEmittedOnOneFrame) {
  // `max_symbols_per_step` is 3 in the tiny config.
  ASSERT_OK_AND_ASSIGN(auto stage, CreateStage({{kTestTokenHello, 0},
                                                {kTestTokenLy, 0},
                                                {kTestTokenLy, 0},
                                                {kTestTokenBlank, 1}}));
  encoder_stage_.Push(MakeWindow(2, 2));
  ASSERT_OK(stage->Schedule());
  EXPECT_THAT(joint_frames_, ElementsAre(0, 0, 0, 1));
}

TEST_F(TdtDecoderStageTest, RestartsPredictionNetworkOnEveryWindow) {
  ASSERT_OK_AND_ASSIGN(
      auto stage, CreateStage({{kTestTokenHello, 1}, {kTestTokenWorld, 1}}));
  encoder_stage_.Push(MakeWindow(1, 1));
  encoder_stage_.Push(MakeWindow(1, 1));
  ASSERT_OK(stage->Schedule());
  ASSERT_OK(stage->Schedule());
  EXPECT_THAT(predicted_tokens_, ElementsAre(kTestTokenBlank, kTestTokenHello,
                                             kTestTokenBlank, kTestTokenWorld));
  EXPECT_THAT(joint_dec_out_, ElementsAre(1.0f, 1.0f));
}

TEST_F(TdtDecoderStageTest, EmitsNothingForSilenceAndRejectsBadInput) {
  ASSERT_OK_AND_ASSIGN(auto stage, CreateStage({{kTestTokenBlank, 2}}));
  encoder_stage_.Push(MakeWindow(2, 2));
  ASSERT_OK(stage->Schedule());
  EXPECT_FALSE(stage->HasOutput());

  encoder_stage_.Push(MakeWindow(/*frames=*/1, /*valid_frames=*/2));
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(
      TdtDecoderStage::Create(config_, &encoder_stage_, nullptr, {}, {}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      TdtDecoderStage::Create(
          config_, nullptr,
          std::make_unique<FakeRunner>(BuildTestSignatures(config_), nullptr),
          {}, {}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      TdtDecoderStage::Create(
          config_, &encoder_stage_,
          std::make_unique<FakeRunner>(BuildTestSignatures(config_), nullptr),
          {.token = 1, .h = 1}, {}),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::asr::bark
