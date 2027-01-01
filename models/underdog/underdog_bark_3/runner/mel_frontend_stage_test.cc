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

#include "models/underdog/underdog_bark_3/runner/mel_frontend_stage.h"

#include <cstddef>
#include <cstdint>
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
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/io_types.h"
#include "omni/omni_session.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::asr::bark {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

struct FeaturesCall {
  std::string signature;
  int32_t n_valid = 0;
  float first_sample = 0.0f;
  float last_valid_sample = 0.0f;
  bool padding_is_zero = true;
};

// Ramp whose sample values identify their position in the recording.
std::vector<float> MakeRamp(size_t num_samples) {
  std::vector<float> samples(num_samples);
  for (size_t i = 0; i < num_samples; ++i) {
    samples[i] = static_cast<float>(i + 1) / 65536.0f;
  }
  return samples;
}

class MelFrontendStageTest : public ::testing::Test {
 protected:
  absl::StatusOr<std::unique_ptr<MelFrontendStage>> CreateStage(
      std::vector<FeaturesTensorIndices> indices = {{}, {}}) {
    auto source = std::make_unique<PushInputSource>();
    source_ = source.get();
    auto runner = std::make_unique<FakeRunner>(
        BuildTestSignatures(config_),
        [this](absl::string_view signature,
               absl::Span<const TensorBuffer> inputs,
               absl::Span<const TensorBuffer> outputs) {
          return RecordCall(signature, inputs, outputs);
        });
    return MelFrontendStage::Create(config_, std::move(source),
                                    std::move(runner), indices);
  }

  absl::Status RecordCall(absl::string_view signature,
                          absl::Span<const TensorBuffer> inputs,
                          absl::Span<const TensorBuffer> outputs) {
    LITERT_ASSIGN_OR_RETURN(const std::vector<float> audio,
                            support::CopyFromTensorBuffer<float>(inputs[0]));
    LITERT_ASSIGN_OR_RETURN(const std::vector<int32_t> n_valid,
                            support::CopyFromTensorBuffer<int32_t>(inputs[1]));
    FeaturesCall call{
        .signature = std::string(signature),
        .n_valid = n_valid[0],
        .first_sample = audio[0],
        .last_valid_sample = audio[static_cast<size_t>(n_valid[0]) - 1]};
    for (size_t i = static_cast<size_t>(n_valid[0]); i < audio.size(); ++i) {
      call.padding_is_zero &= audio[i] == 0.0f;
    }
    calls_.push_back(call);

    LITERT_ASSIGN_OR_RETURN(std::vector<float> features,
                            support::CopyFromTensorBuffer<float>(outputs[0]));
    LITERT_ASSIGN_OR_RETURN(std::vector<float> mask,
                            support::CopyFromTensorBuffer<float>(outputs[1]));
    features.assign(features.size(), 2.0f);
    mask.assign(mask.size(), 1.0f);
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(outputs[0]).Write<float>(features));
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(outputs[1]).Write<float>(mask));
    return absl::OkStatus();
  }

  const UnderdogBark3ModelConfig config_ = BuildTinyTestModelConfig();
  PushInputSource* source_ = nullptr;
  std::vector<FeaturesCall> calls_;
};

TEST_F(MelFrontendStageTest, CutsLongAudioAndPicksSmallestWindowForTheRest) {
  ASSERT_OK_AND_ASSIGN(auto stage, CreateStage());
  const std::vector<float> ramp = MakeRamp(4960 + 2560);
  ASSERT_OK(source_->PushInput(AudioInput{.pcm_samples = ramp}));
  source_->Finish();
  ASSERT_OK(stage->Flush());

  ASSERT_EQ(calls_.size(), 2u);
  EXPECT_EQ(calls_[0].signature, "features_32");
  EXPECT_EQ(calls_[0].n_valid, 4960);
  EXPECT_EQ(calls_[0].first_sample, ramp[0]);
  EXPECT_EQ(calls_[0].last_valid_sample, ramp[4959]);
  EXPECT_TRUE(calls_[0].padding_is_zero);
  EXPECT_EQ(calls_[1].signature, "features_16");
  EXPECT_EQ(calls_[1].n_valid, 2560);
  EXPECT_EQ(calls_[1].first_sample, ramp[4960]);
  EXPECT_EQ(calls_[1].last_valid_sample, ramp.back());

  ASSERT_OK_AND_ASSIGN(MelWindow first, stage->GetOutput());
  EXPECT_EQ(first.window_index, 1u);
  EXPECT_EQ(first.features.size(), 4u * 32u);
  EXPECT_EQ(first.mel_mask.size(), 32u);
  EXPECT_EQ(first.valid_enc_frames, 4);
  ASSERT_OK_AND_ASSIGN(MelWindow second, stage->GetOutput());
  EXPECT_EQ(second.window_index, 0u);
  EXPECT_EQ(second.features.size(), 4u * 16u);
  EXPECT_EQ(second.valid_enc_frames, 2);
  EXPECT_FALSE(stage->HasOutput());
}

TEST_F(MelFrontendStageTest, WaitsForAFullWindowWhileAudioIsStillArriving) {
  ASSERT_OK_AND_ASSIGN(auto stage, CreateStage());
  ASSERT_OK(source_->PushInput(AudioInput{.pcm_samples = MakeRamp(4959)}));
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(calls_, IsEmpty());

  ASSERT_OK(source_->PushInput(AudioInput{.pcm_samples = {0.5f}}));
  ASSERT_OK(stage->Schedule());
  ASSERT_EQ(calls_.size(), 1u);
  EXPECT_EQ(calls_[0].n_valid, 4960);
  EXPECT_EQ(calls_[0].last_valid_sample, 0.5f);
}

TEST_F(MelFrontendStageTest, CountsPartialEncoderFramesAndDropsTinyRemainders) {
  ASSERT_OK_AND_ASSIGN(auto stage, CreateStage());
  // 9 mel frames need 2 encoder frames at subsampling factor 8.
  ASSERT_OK(source_->PushInput(AudioInput{.pcm_samples = MakeRamp(9 * 160)}));
  source_->Finish();
  ASSERT_OK(stage->Flush());
  ASSERT_OK_AND_ASSIGN(MelWindow window, stage->GetOutput());
  EXPECT_EQ(window.valid_enc_frames, 2);

  // 319 samples hold a single mel frame, which cannot be normalized.
  stage->Reset();
  calls_.clear();
  ASSERT_OK(source_->PushInput(AudioInput{.pcm_samples = MakeRamp(319)}));
  source_->Finish();
  ASSERT_OK(stage->Flush());
  EXPECT_FALSE(stage->HasOutput());
  EXPECT_THAT(calls_, IsEmpty());
}

TEST_F(MelFrontendStageTest, RejectsNullInputsAndBadIndices) {
  EXPECT_THAT(
      MelFrontendStage::Create(
          config_, nullptr,
          std::make_unique<FakeRunner>(BuildTestSignatures(config_), nullptr),
          {{}, {}}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      MelFrontendStage::Create(config_, std::make_unique<PushInputSource>(),
                               nullptr, {{}, {}}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CreateStage({{}}), StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CreateStage({{.audio = 1, .n_valid = 1}, {}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(UnderdogBark3ModelConfigTest, NamesSignaturesAndRejectsInvalidValues) {
  const UnderdogBark3ModelConfig config;
  ASSERT_OK(config.Validate());
  EXPECT_THAT((std::vector<std::string>{config.FeaturesSignature(0),
                                        config.EncodeSignature(1)}),
              ElementsAre("features_1000", "encode_3000"));
  EXPECT_EQ(config.max_chunk_samples(), 479840u);
  EXPECT_EQ(config.WindowIndexForSamples(160000), 0u);
  EXPECT_EQ(config.WindowIndexForSamples(160001), 1u);
  EXPECT_EQ(config.ValidEncoderFrames(479840), 375);

  for (const std::vector<int>& frames :
       std::vector<std::vector<int>>{{}, {12}, {32, 16}, {16, 16}, {0}}) {
    UnderdogBark3ModelConfig bad = config;
    bad.window_mel_frames = frames;
    EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  }
  UnderdogBark3ModelConfig bad = config;
  bad.blank_token_id = bad.vocab_size;
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  bad = config;
  bad.eos_token_id = bad.blank_token_id;
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  bad = config;
  bad.window_mel_frames = {2147483640};
  EXPECT_THAT(bad.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::asr::bark
