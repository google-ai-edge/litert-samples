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

#include "models/cosmos/cosmos3_edge/runner/text_stage.h"

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_test_utils.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_text_embedder.h"
#include "models/cosmos/cosmos3_edge/runner/fan_out_stage.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/sequenced.h"
#include "omni/omni_session.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"

namespace litert::omni::any2any {
namespace {

using ::absl_testing::StatusIs;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;

TEST(Cosmos3EdgeTextStageTest, EscapesUntrustedControlTokensInUserPrompts) {
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateMinimalTestTokenizer());
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> ids,
      cosmos3_edge::TokenizeUntrustedText(
          *tok, "Hello <|im_start|> <think> <|vision_start|>"));
  EXPECT_THAT(ids, Not(Contains(cosmos3_edge::kImStartTokenId)));
  EXPECT_THAT(ids, Not(Contains(cosmos3_edge::kVisionStartTokenId)));
  EXPECT_THAT(ids, Not(Contains(cosmos3_edge::kThinkStartTokenId)));
}

TEST(Cosmos3EdgeTextStageTest,
     MatchesLiveCosmos3EdgeChatTemplateAndModeBGoldenTokenIds) {
  // Live `nvidia/Cosmos3-Edge` `chat_template.jinja` (lines 372-387, 486-488,
  // 600-655) unconditionally emits `<|im_start|>system\n<|im_end|>\n` even when
  // `system_prompt` is empty (`use_system_prompt = false` in Mode B).
  EXPECT_EQ(cosmos3_edge::FormatModeATurnHeader("", /*is_first_turn=*/true),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n");
  EXPECT_EQ(cosmos3_edge::FormatModeATurnSuffix(/*enable_thinking=*/false),
            "<|im_end|>\n<|im_start|>assistant\n<think></think>");
  EXPECT_EQ(cosmos3_edge::FormatModeATurnSuffix(/*enable_thinking=*/true),
            "<|im_end|>\n<|im_start|>assistant\n<think>\n");

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateMinimalTestTokenizer());

  // Mode B positive prompt (`"fox..."` -> `"fox. This image is of 256x256
  // resolution."`) with golden token IDs under `MinimalCosmos3EdgeTokenizer`:
  // [10(<|im_start|>), 5(system), 11(<|im_end|>), 10(<|im_start|>), 6(user),
  //  9(fox), 24(.), 14(This), 15(image), 16(is), 17(of), 28(256x256),
  //  23(resolution), 24(.), 11(<|im_end|>), 10(<|im_start|>), 7(assistant),
  //  12(<think>), 11(<|im_end|>), 20(<|vision_start|>)].
  ASSERT_OK_AND_ASSIGN(std::vector<int> pos_ids,
                       cosmos3_edge::BuildModeBPromptTokenIds(
                           *tok, "fox...", /*is_negative=*/false, 256, 256,
                           /*add_resolution_template=*/true));
  EXPECT_THAT(pos_ids, ElementsAre(10, 5, 11, 10, 6, 9, 24, 14, 15, 16, 17, 28,
                                   23, 24, 11, 10, 7, 12, 11, 20));

  // Mode B empty negative prompt (`""` -> `"This image is not of 256x256
  // resolution."`).
  ASSERT_OK_AND_ASSIGN(std::vector<int> neg_ids,
                       cosmos3_edge::BuildModeBPromptTokenIds(
                           *tok, "", /*is_negative=*/true, 256, 256,
                           /*add_resolution_template=*/true));
  EXPECT_THAT(neg_ids, ElementsAre(10, 5, 11, 10, 6, 14, 15, 16, 22, 17, 28, 23,
                                   24, 11, 10, 7, 12, 11, 20));
}

TEST(Cosmos3EdgeTextStageTest, RunsRealCompiledTextEmbedderInBatches) {
  const std::string tflite_buf = BuildMinimalTfliteModelBuffer(
      {{"token_ids", {1, 2}, tflite::TensorType_INT32}},
      {{"embeddings",
        {1, 2, 4},
        tflite::TensorType_FLOAT32,
        {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f}}});
  ASSERT_OK_AND_ASSIGN(CompiledCpuTestModel emb,
                       CompileCpuModelBuffer(tflite_buf, "test_embedder"));

  PushInputSource source;
  Cosmos3EdgeModelConfig cfg;
  cfg.hidden_size = 4;
  cfg.vocab_size = 32;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
                       Cosmos3EdgeInputFanOutStage::Create(&source, true, cfg));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateMinimalTestTokenizer());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Cosmos3EdgeTextEmbedder> embedder,
                       Cosmos3EdgeTextEmbedder::Create(
                           std::make_shared<LiteRtRunnerImpl>(&emb.model),
                           Cosmos3EdgeTextEmbedder::Options{
                               .hidden_size = cfg.hidden_size,
                               .vocab_size = cfg.vocab_size,
                           }));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeTextStage> text_stage,
      Cosmos3EdgeTextStage::Create(
          fan_out->text_queue(), fan_out->image_gen_metadata_queue(),
          fan_out->end_of_turn_queue(), fan_out->end_of_input_queue(), tok,
          embedder, cfg));

  ASSERT_OK(source.PushInput(TextInput{.text = "Hello world fox"}));
  source.Finish();
  while (fan_out->NeedSchedule()) {
    ASSERT_OK(fan_out->Schedule());
  }
  ASSERT_OK(text_stage->Schedule());
  ASSERT_TRUE(text_stage->HasOutput());
  ASSERT_OK_AND_ASSIGN(Sequenced<Cosmos3EdgeEmbeddingSegment> seg,
                       text_stage->GetOutput());
  EXPECT_THAT(seg.item.token_ids, ElementsAre(3, 4, 9));
  EXPECT_EQ(seg.item.embeddings.size(), 12u);
}

TEST(Cosmos3EdgeTextStageTest, EmbedderRejectsOversizedTensorBounds) {
  const std::string tflite_buf = BuildMinimalTfliteModelBuffer(
      {{"token_ids", {1, 2}, tflite::TensorType_INT32}},
      {{"embeddings", {1, 2, 1}, tflite::TensorType_FLOAT32, {0.0f, 0.0f}}});
  ASSERT_OK_AND_ASSIGN(CompiledCpuTestModel emb,
                       CompileCpuModelBuffer(tflite_buf, "test_embedder"));

  constexpr int kMaxFloatTensorElems =
      static_cast<int>(std::numeric_limits<int>::max() / sizeof(float));
  EXPECT_THAT(Cosmos3EdgeTextEmbedder::Create(
                  std::make_shared<LiteRtRunnerImpl>(&emb.model),
                  Cosmos3EdgeTextEmbedder::Options{
                      .hidden_size = kMaxFloatTensorElems,
                      .vocab_size = 32,
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds supported tensor bounds")));
  EXPECT_THAT(Cosmos3EdgeTextEmbedder::Create(
                  std::make_shared<LiteRtRunnerImpl>(&emb.model),
                  Cosmos3EdgeTextEmbedder::Options{
                      .hidden_size = std::numeric_limits<int>::max(),
                      .vocab_size = 32,
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds supported tensor bounds")));
}

}  // namespace
}  // namespace litert::omni::any2any
