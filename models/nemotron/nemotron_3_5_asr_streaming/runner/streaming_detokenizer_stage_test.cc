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

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/streaming_detokenizer_stage.h"

#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/io_types.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_join.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "support/tokenizer/huggingface_tokenizer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::asr {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

class FakeDecoderStage
    : public SingleThreadedStageWithDeque<DecodedTokensChunk> {
 public:
  void Push(DecodedTokensChunk chunk) { PushOutput(std::move(chunk)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

std::vector<std::string> DrainConfirmedChunks(
    StreamingDetokenizerStage& stage) {
  std::vector<std::string> chunks;
  while (stage.HasOutput()) {
    auto out = stage.GetOutput();
    if (out.ok() && std::holds_alternative<TextOutput>(*out)) {
      chunks.push_back(std::get<TextOutput>(*out).confirmed_text);
    }
  }
  return chunks;
}

TEST(StreamingDetokenizerStageTest,
     BuffersSubwordsAcrossChunksAndStripsSpecialLanguageTags) {
  Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  cfg.blank_token_id = 31;
  cfg.skip_special_tokens = true;

  ASSERT_OK_AND_ASSIGN(auto tokenizer,
                       ::litert::support::HuggingFaceTokenizer::CreateFromJson(
                           std::string(MinimalNemotronTokenizerJson())));
  FakeDecoderStage dec_stage;
  ASSERT_OK_AND_ASSIGN(auto stage, StreamingDetokenizerStage::Create(
                                       cfg, &dec_stage, tokenizer.get()));

  // Chunk 1: `<en-US>` (1), `▁Hello` (3), blank (31), `▁unfor` (5).
  // `▁unfor` has no following space yet, so only `"Hello"` is confirmed!
  dec_stage.Push(DecodedTokensChunk{.token_ids = {1, 3, 31, 5}});
  ASSERT_OK(stage->Schedule());
  std::vector<std::string> emitted = DrainConfirmedChunks(*stage);
  EXPECT_THAT(emitted, ElementsAre("Hello"));

  // Chunk 2: `tunately` (6), `▁streaming` (7), `▁works` (8), `.` (9).
  // `"unfor"` + `"tunately"` merges cleanly into `"unfortunately"`;
  // `"unfortunately streaming"` is confirmed and `"works."` waits for Flush().
  dec_stage.Push(DecodedTokensChunk{.token_ids = {6, 7, 8, 9}});
  ASSERT_OK(stage->Schedule());
  for (std::string& c : DrainConfirmedChunks(*stage)) {
    emitted.push_back(std::move(c));
  }
  EXPECT_THAT(emitted, ElementsAre("Hello", "unfortunately streaming"));

  ASSERT_OK(stage->Flush());
  for (std::string& c : DrainConfirmedChunks(*stage)) {
    emitted.push_back(std::move(c));
  }
  EXPECT_THAT(emitted,
              ElementsAre("Hello", "unfortunately streaming", "works."));
  // Joining with `' '` (matching `omni_runner_lib` Speech2Text collector)
  // reproduces the exact offline transcript without broken subwords or
  // `<en-US>` leakage.
  EXPECT_EQ(absl::StrJoin(emitted, " "),
            "Hello unfortunately streaming works.");
}

TEST(StreamingDetokenizerStageTest,
     PreservesSpecialTokensWhenSkipSpecialTokensIsDisabled) {
  Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  cfg.blank_token_id = 31;
  cfg.skip_special_tokens = false;

  ASSERT_OK_AND_ASSIGN(auto tokenizer,
                       ::litert::support::HuggingFaceTokenizer::CreateFromJson(
                           std::string(MinimalNemotronTokenizerJson())));
  FakeDecoderStage dec_stage;
  ASSERT_OK_AND_ASSIGN(auto stage, StreamingDetokenizerStage::Create(
                                       cfg, &dec_stage, tokenizer.get()));

  dec_stage.Push(DecodedTokensChunk{.token_ids = {1, 3, 4}});
  ASSERT_OK(stage->Schedule());
  ASSERT_OK(stage->Flush());
  const std::string joined = absl::StrJoin(DrainConfirmedChunks(*stage), " ");
  EXPECT_THAT(joined, ::testing::HasSubstr("<en-US>"));
  EXPECT_THAT(joined, ::testing::HasSubstr("Hello world"));
}

TEST(StreamingDetokenizerStageTest,
     KeepsNonSpacedCjkContiguousAcrossChunksUntilSentenceEndOrFlush) {
  Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  cfg.blank_token_id = 31;
  cfg.skip_special_tokens = true;

  ASSERT_OK_AND_ASSIGN(auto tokenizer,
                       ::litert::support::HuggingFaceTokenizer::CreateFromJson(
                           std::string(MinimalNemotronTokenizerJson())));
  FakeDecoderStage dec_stage;
  ASSERT_OK_AND_ASSIGN(auto stage, StreamingDetokenizerStage::Create(
                                       cfg, &dec_stage, tokenizer.get()));

  // `<zh-CN>` (2), `你好` (10) -> buffered (no premature split).
  dec_stage.Push(DecodedTokensChunk{.token_ids = {2, 10}});
  ASSERT_OK(stage->Schedule());
  EXPECT_TRUE(DrainConfirmedChunks(*stage).empty());

  // `，` (15), `欢迎` (13) -> comma is intra-sentence, still kept contiguous!
  dec_stage.Push(DecodedTokensChunk{.token_ids = {15, 13}});
  ASSERT_OK(stage->Schedule());
  EXPECT_TRUE(DrainConfirmedChunks(*stage).empty());

  // `使用` (14), `。` (12) -> sentence-ending `。` emits exact contiguous CJK!
  dec_stage.Push(DecodedTokensChunk{.token_ids = {14, 12}});
  ASSERT_OK(stage->Schedule());
  std::vector<std::string> emitted = DrainConfirmedChunks(*stage);
  EXPECT_THAT(emitted, ElementsAre("你好，欢迎使用。"));

  // Flush has no leftover bytes, so no trailing space/chunk is emitted.
  ASSERT_OK(stage->Flush());
  EXPECT_TRUE(DrainConfirmedChunks(*stage).empty());

  // Reset and verify unpunctuated CJK flushes as a single contiguous string.
  stage->Reset();
  dec_stage.Push(DecodedTokensChunk{.token_ids = {10}});
  ASSERT_OK(stage->Schedule());
  dec_stage.Push(DecodedTokensChunk{.token_ids = {11}});
  ASSERT_OK(stage->Schedule());
  EXPECT_TRUE(DrainConfirmedChunks(*stage).empty());
  ASSERT_OK(stage->Flush());
  EXPECT_THAT(DrainConfirmedChunks(*stage), ElementsAre("你好世界"));
}

TEST(StreamingDetokenizerStageTest, RejectsOutOfVocabularyNonBlankTokenId) {
  Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  cfg.blank_token_id = 31;

  ASSERT_OK_AND_ASSIGN(auto tokenizer,
                       ::litert::support::HuggingFaceTokenizer::CreateFromJson(
                           std::string(MinimalNemotronTokenizerJson())));
  FakeDecoderStage dec_stage;
  ASSERT_OK_AND_ASSIGN(auto stage, StreamingDetokenizerStage::Create(
                                       cfg, &dec_stage, tokenizer.get()));

  dec_stage.Push(DecodedTokensChunk{.token_ids = {999}});
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(StreamingDetokenizerStageTest,
     StreamsLongWordSequenceWithIncrementalPrefixTrimming) {
  Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  cfg.blank_token_id = 31;
  cfg.skip_special_tokens = true;

  ASSERT_OK_AND_ASSIGN(auto tokenizer,
                       ::litert::support::HuggingFaceTokenizer::CreateFromJson(
                           std::string(MinimalNemotronTokenizerJson())));
  FakeDecoderStage dec_stage;
  ASSERT_OK_AND_ASSIGN(auto stage, StreamingDetokenizerStage::Create(
                                       cfg, &dec_stage, tokenizer.get()));

  std::vector<std::string> emitted;
  std::vector<std::string> expected_words;
  for (int i = 0; i < 40; ++i) {
    dec_stage.Push(DecodedTokensChunk{.token_ids = {3, 5}});
    ASSERT_OK(stage->Schedule());
    for (std::string& c : DrainConfirmedChunks(*stage)) {
      emitted.push_back(std::move(c));
    }
    dec_stage.Push(DecodedTokensChunk{.token_ids = {6, 4}});
    ASSERT_OK(stage->Schedule());
    for (std::string& c : DrainConfirmedChunks(*stage)) {
      emitted.push_back(std::move(c));
    }
    expected_words.push_back("Hello");
    expected_words.push_back("unfortunately");
    expected_words.push_back("world");
  }
  ASSERT_OK(stage->Flush());
  for (std::string& c : DrainConfirmedChunks(*stage)) {
    emitted.push_back(std::move(c));
  }
  EXPECT_EQ(absl::StrJoin(emitted, " "), absl::StrJoin(expected_words, " "));
}

}  // namespace
}  // namespace litert::omni::asr
