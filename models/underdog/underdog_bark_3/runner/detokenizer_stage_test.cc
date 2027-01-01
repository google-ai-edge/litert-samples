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

#include "models/underdog/underdog_bark_3/runner/detokenizer_stage.h"

#include <memory>
#include <string>
#include <utility>
#include <variant>

#include "models/underdog/underdog_bark_3/runner/io_types.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "support/tokenizer/huggingface_tokenizer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::asr::bark {
namespace {

using ::absl_testing::StatusIs;

class FakeDecoderStage : public SingleThreadedStageWithDeque<DecodedWindow> {
 public:
  void Push(DecodedWindow window) { PushOutput(std::move(window)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

TEST(DetokenizerStageTest, EmitsOneTrimmedTextPerWindow) {
  const UnderdogBark3ModelConfig config = BuildTinyTestModelConfig();
  ASSERT_OK_AND_ASSIGN(auto tokenizer,
                       ::litert::support::HuggingFaceTokenizer::CreateFromJson(
                           std::string(MinimalTokenizerJson())));
  FakeDecoderStage decoder_stage;
  ASSERT_OK_AND_ASSIGN(
      auto stage,
      DetokenizerStage::Create(config, &decoder_stage, tokenizer.get()));

  decoder_stage.Push({.token_ids = {kTestTokenHello, kTestTokenLy,
                                    kTestTokenWorld, kTestTokenPeriod}});
  decoder_stage.Push({.token_ids = {kTestTokenWorld}});
  ASSERT_OK(stage->Schedule());
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(Output first, stage->GetOutput());
  EXPECT_EQ(std::get<TextOutput>(first).confirmed_text, "Helloly world.");
  ASSERT_OK_AND_ASSIGN(Output second, stage->GetOutput());
  EXPECT_EQ(std::get<TextOutput>(second).confirmed_text, "world");
}

TEST(DetokenizerStageTest, SkipsSpecialTokensAndRejectsUnknownIds) {
  const UnderdogBark3ModelConfig config = BuildTinyTestModelConfig();
  ASSERT_OK_AND_ASSIGN(auto tokenizer,
                       ::litert::support::HuggingFaceTokenizer::CreateFromJson(
                           std::string(MinimalTokenizerJson())));
  FakeDecoderStage decoder_stage;
  ASSERT_OK_AND_ASSIGN(
      auto stage,
      DetokenizerStage::Create(config, &decoder_stage, tokenizer.get()));

  decoder_stage.Push({.token_ids = {kTestTokenEos}});
  ASSERT_OK(stage->Schedule());
  EXPECT_FALSE(stage->HasOutput());

  decoder_stage.Push({.token_ids = {-1}});
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(DetokenizerStage::Create(config, nullptr, tokenizer.get()),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(DetokenizerStage::Create(config, &decoder_stage, nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::asr::bark
