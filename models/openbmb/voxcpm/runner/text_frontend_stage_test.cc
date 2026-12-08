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

#include "models/openbmb/voxcpm/runner/text_frontend_stage.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/openbmb/voxcpm/runner/io_types.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "models/openbmb/voxcpm/runner/voxcpm_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/mock_litert_runner.h"
#include "omni/base/stage.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/tokenizer/huggingface_tokenizer.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK
#include "tflite/schema/schema_generated.h"

namespace litert::omni::tts::voxcpm {

class TextFrontendStageTestPeer {
 public:
  static absl::StatusOr<std::vector<int32_t>> MaskMulticharChineseTokens(
      support::Tokenizer& tokenizer, absl::Span<const int> token_ids) {
    return TextFrontendStage::MaskMulticharChineseTokens(tokenizer, token_ids);
  }
};

namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::FloatEq;
using ::testing::NiceMock;

class StubTextSource : public SingleThreadedStageWithDeque<std::string> {
 public:
  void Push(std::string text) { PushOutput(std::move(text)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

class RecordingTokenizer : public support::Tokenizer {
 public:
  RecordingTokenizer(std::unique_ptr<support::Tokenizer> inner,
                     std::vector<std::string>& recorded_texts)
      : inner_(std::move(inner)), recorded_texts_(recorded_texts) {}

  support::TokenizerType GetTokenizerType() const override {
    return inner_->GetTokenizerType();
  }
  absl::StatusOr<support::TokenIds> TextToTokenIds(
      absl::string_view text) override {
    recorded_texts_.emplace_back(text);
    return inner_->TextToTokenIds(text);
  }
  absl::StatusOr<int> TokenToId(absl::string_view token) override {
    return inner_->TokenToId(token);
  }
  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> token_ids, bool skip_special_tokens) override {
    return inner_->TokenIdsToText(token_ids, skip_special_tokens);
  }
  std::vector<std::string> GetTokens() const override {
    return inner_->GetTokens();
  }
  int GetVocabSize() const override { return inner_->GetVocabSize(); }

 private:
  std::unique_ptr<support::Tokenizer> inner_;
  std::vector<std::string>& recorded_texts_;
};

absl::StatusOr<std::unique_ptr<support::Tokenizer>> CreateTestTokenizer() {
  return support::HuggingFaceTokenizer::CreateFromJson(
      std::string(MinimalVoxCpmTokenizerJson()));
}

TEST(MaskMulticharChineseTokensTest, SplitsPureCjkAndPreservesEdgeCases) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<support::Tokenizer> tokenizer,
                       CreateTestTokenizer());

  // Vocab IDs from `MinimalVoxCpmTokenizerJson()`:
  //  1="Hello", 8="你", 9="好", 10="世", 11="界", 12="你好", 13="▁世界"
  //  ("世界" absent from vocab), 14="你好world", 16="你好！",
  //  18="未见" ("见" missing), 19="▁你", 20="▁", 25="▁你好" ("你好" in vocab).
  const std::vector<int> input_ids = {1,  12, 25, 13, 14, 16,
                                      18, 19, 20, 8,  999};
  EXPECT_THAT(
      TextFrontendStageTestPeer::MaskMulticharChineseTokens(*tokenizer,
                                                            input_ids),
      IsOkAndHolds(ElementsAre(
          1,     // "Hello" unchanged
          8, 9,  // "你好" -> stripped "你好" in vocab -> "你", "好"
          8, 9,  // "▁你好" -> stripped "你好" in vocab -> "你", "好"
          13,    // "▁世界" -> stripped "世界" NOT in vocab -> kept unchanged
          14,    // "你好world" mixed ASCII unchanged
          16,    // "你好！" fullwidth punctuation outside U+4E00..U+9FFF
          18,    // "未见" missing single char "见" -> kept intact
          19,    // "▁你" single CJK char after stripping ▁ -> unchanged
          20,    // "▁" empty after stripping -> unchanged
          8,     // single CJK char unchanged
          999    // out-of-range ID preserved safely
          )));
}

TEST(TextFrontendStageTest,
     TokenizesMasksAppendsAudioStartAndEmbedsWithRealCompiledModel) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  Environment env = std::move(*env_or);

  const VoxCpmModelConfig config = MakeSmallVoxCpmModelConfig();
  const std::vector<float> expected_emb = {0.25f, -0.5f, 0.75f, 1.0f};
  const std::string tflite_buf = BuildMinimalTfliteModelBuffer(
      {{"token_ids", {1, 1}, tflite::TensorType_INT32}},
      {{"embeddings",
        {1, 1, config.hidden_size},
        tflite::TensorType_FLOAT32,
        expected_emb}});
  ASSERT_OK_AND_ASSIGN(CompiledModel compiled,
                       CompileTestCpuModel(env, tflite_buf));

  StubTextSource source;
  std::vector<std::string> recorded_texts;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<support::Tokenizer> inner_tokenizer,
                       CreateTestTokenizer());
  auto tokenizer = std::make_unique<RecordingTokenizer>(
      std::move(inner_tokenizer), recorded_texts);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TextFrontendStage> stage,
      TextFrontendStage::Create(&source, std::move(tokenizer),
                                std::make_unique<LiteRtRunnerImpl>(&compiled),
                                config));

  EXPECT_FALSE(stage->NeedSchedule());
  source.Push("  \t\r\n ");  // Whitespace-only chunk must be skipped.
  EXPECT_TRUE(stage->NeedSchedule());
  ASSERT_OK(stage->Schedule());
  EXPECT_FALSE(stage->HasOutput());
  EXPECT_TRUE(recorded_texts.empty());

  source.Push("  Hello  \t\n 你好   ▁你好 \r\n ▁世界  ");
  EXPECT_TRUE(stage->NeedSchedule());
  ASSERT_OK(stage->Schedule());
  ASSERT_TRUE(stage->HasOutput());

  EXPECT_THAT(recorded_texts, ElementsAre("Hello 你好 ▁你好 ▁世界"));
  ASSERT_OK_AND_ASSIGN(TextPrompt prompt, stage->GetOutput());
  // "Hello" (1), "你好" -> (8, 9), "▁你好" -> (8, 9), "▁世界" -> (13, stripped
  // form absent from vocab), plus audio_start (15).
  EXPECT_THAT(prompt.token_ids, ElementsAre(1, 8, 9, 8, 9, 13, 15));
  EXPECT_EQ(prompt.hidden_size, config.hidden_size);
  ASSERT_EQ(prompt.embeddings.size(),
            prompt.token_ids.size() * static_cast<size_t>(config.hidden_size));
  for (size_t i = 0; i < prompt.token_ids.size(); ++i) {
    for (int j = 0; j < config.hidden_size; ++j) {
      EXPECT_THAT(prompt.embeddings[i * config.hidden_size + j],
                  FloatEq(expected_emb[j]));
    }
  }
}

TEST(TextFrontendStageTest, PassesExactMaskedTokenIdsToEmbedderRunner) {
  const VoxCpmModelConfig config = MakeSmallVoxCpmModelConfig();
  std::vector<int32_t> observed_ids;
  auto runner = std::make_unique<NiceMock<MockLiteRtRunner>>();
  ON_CALL(*runner, CreateInputBuffers(absl::string_view("")))
      .WillByDefault(
          [](absl::string_view) -> absl::StatusOr<std::vector<TensorBuffer>> {
            LITERT_ASSIGN_OR_RETURN(
                TensorBuffer buf, support::CreateTensorBuffer<int32_t>({1, 1}));
            std::vector<TensorBuffer> bufs;
            bufs.push_back(std::move(buf));
            return bufs;
          });
  ON_CALL(*runner, CreateOutputBuffers(absl::string_view("")))
      .WillByDefault([h = config.hidden_size](absl::string_view)
                         -> absl::StatusOr<std::vector<TensorBuffer>> {
        LITERT_ASSIGN_OR_RETURN(TensorBuffer buf,
                                support::CreateTensorBuffer<float>({1, 1, h}));
        std::vector<TensorBuffer> bufs;
        bufs.push_back(std::move(buf));
        return bufs;
      });
  ON_CALL(*runner, Run(absl::string_view(""), _, _))
      .WillByDefault(
          [&observed_ids, h = config.hidden_size](
              absl::string_view, absl::Span<const TensorBuffer> inputs,
              absl::Span<const TensorBuffer> outputs) -> absl::Status {
            LITERT_ASSIGN_OR_RETURN(
                std::vector<int32_t> ids,
                support::CopyFromTensorBuffer<int32_t>(inputs[0]));
            observed_ids.push_back(ids[0]);
            std::vector<float> row(static_cast<size_t>(h),
                                   static_cast<float>(ids[0]));
            LITERT_RETURN_IF_ERROR(
                const_cast<TensorBuffer&>(outputs[0]).Write<float>(row));
            return absl::OkStatus();
          });

  StubTextSource source;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<support::Tokenizer> tokenizer,
                       CreateTestTokenizer());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TextFrontendStage> stage,
                       TextFrontendStage::Create(&source, std::move(tokenizer),
                                                 std::move(runner), config));

  source.Push("你好");
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(TextPrompt prompt, stage->GetOutput());
  EXPECT_THAT(observed_ids, ElementsAre(8, 9, 15));
  EXPECT_THAT(prompt.token_ids, ElementsAre(8, 9, 15));
  EXPECT_FLOAT_EQ(prompt.embeddings[0], 8.0f);
  EXPECT_FLOAT_EQ(prompt.embeddings[config.hidden_size], 9.0f);
  EXPECT_FLOAT_EQ(prompt.embeddings[2 * config.hidden_size], 15.0f);
}

TEST(TextFrontendStageTest, RejectsInvalidConfigAndBadBuffers) {
  const VoxCpmModelConfig config = MakeSmallVoxCpmModelConfig();
  StubTextSource source;

  VoxCpmModelConfig bad_config = config;
  bad_config.hidden_size = 0;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<support::Tokenizer> tok,
                       CreateTestTokenizer());
  EXPECT_THAT(TextFrontendStage::Create(&source, std::move(tok),
                                        std::make_unique<MockLiteRtRunner>(),
                                        bad_config),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Wrong output buffer size rejected at Create() time.
  auto bad_runner = std::make_unique<NiceMock<MockLiteRtRunner>>();
  ON_CALL(*bad_runner, CreateInputBuffers(absl::string_view("")))
      .WillByDefault(
          [](absl::string_view) -> absl::StatusOr<std::vector<TensorBuffer>> {
            LITERT_ASSIGN_OR_RETURN(
                TensorBuffer buf, support::CreateTensorBuffer<int32_t>({1, 1}));
            std::vector<TensorBuffer> bufs;
            bufs.push_back(std::move(buf));
            return bufs;
          });
  ON_CALL(*bad_runner, CreateOutputBuffers(absl::string_view("")))
      .WillByDefault([h = config.hidden_size](absl::string_view)
                         -> absl::StatusOr<std::vector<TensorBuffer>> {
        LITERT_ASSIGN_OR_RETURN(
            TensorBuffer buf,
            support::CreateTensorBuffer<float>({1, 1, h + 1}));
        std::vector<TensorBuffer> bufs;
        bufs.push_back(std::move(buf));
        return bufs;
      });
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<support::Tokenizer> tok4,
                       CreateTestTokenizer());
  EXPECT_THAT(TextFrontendStage::Create(&source, std::move(tok4),
                                        std::move(bad_runner), config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::tts::voxcpm
