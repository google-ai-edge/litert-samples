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

#include "models/cosmos/cosmos3_edge/runner/frontend_stage.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_test_utils.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_text_embedder.h"
#include "models/cosmos/cosmos3_edge/runner/fan_out_stage.h"
#include "models/cosmos/cosmos3_edge/runner/image_stage.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include "models/cosmos/cosmos3_edge/runner/text_stage.h"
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
#include "omni/base/mock_litert_runner.h"
#include "omni/omni_session.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::any2any {
namespace {

using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::NiceMock;

std::shared_ptr<NiceMock<MockLiteRtRunner>> MakeEmbedderMock(int hidden_size) {
  auto runner = std::make_shared<NiceMock<MockLiteRtRunner>>();
  ON_CALL(*runner, CreateInputBuffers(_))
      .WillByDefault(
          [](absl::string_view) -> absl::StatusOr<std::vector<TensorBuffer>> {
            LITERT_ASSIGN_OR_RETURN(
                TensorBuffer b, support::CreateTensorBuffer<int32_t>({1, 1}));
            std::vector<TensorBuffer> v;
            v.push_back(std::move(b));
            return v;
          });
  ON_CALL(*runner, CreateOutputBuffers(_))
      .WillByDefault([hidden_size](absl::string_view)
                         -> absl::StatusOr<std::vector<TensorBuffer>> {
        LITERT_ASSIGN_OR_RETURN(
            TensorBuffer b,
            support::CreateTensorBuffer<float>({1, 1, hidden_size}));
        std::vector<TensorBuffer> v;
        v.push_back(std::move(b));
        return v;
      });
  ON_CALL(*runner, Run(_, _, _))
      .WillByDefault(
          [hidden_size](
              absl::string_view, absl::Span<const TensorBuffer> inputs,
              absl::Span<const TensorBuffer> outputs) -> absl::Status {
            LITERT_ASSIGN_OR_RETURN(
                std::vector<int32_t> id,
                support::CopyFromTensorBuffer<int32_t>(inputs[0]));
            std::vector<float> emb(hidden_size, static_cast<float>(id[0]));
            auto& out = const_cast<TensorBuffer&>(outputs[0]);
            LITERT_RETURN_IF_ERROR(out.Write<float>(absl::MakeConstSpan(emb)));
            return absl::OkStatus();
          });
  return runner;
}

std::unique_ptr<NiceMock<MockLiteRtRunner>> MakeVisionMock(int raw_patches,
                                                           int patch_dim,
                                                           int vis_tokens,
                                                           int hidden_size) {
  auto runner = std::make_unique<NiceMock<MockLiteRtRunner>>();
  ON_CALL(*runner, CreateInputBuffers(_))
      .WillByDefault([raw_patches, patch_dim](absl::string_view)
                         -> absl::StatusOr<std::vector<TensorBuffer>> {
        LITERT_ASSIGN_OR_RETURN(
            TensorBuffer b,
            support::CreateTensorBuffer<float>({1, raw_patches, patch_dim}));
        std::vector<TensorBuffer> v;
        v.push_back(std::move(b));
        return v;
      });
  ON_CALL(*runner, CreateOutputBuffers(_))
      .WillByDefault([vis_tokens, hidden_size](absl::string_view)
                         -> absl::StatusOr<std::vector<TensorBuffer>> {
        LITERT_ASSIGN_OR_RETURN(
            TensorBuffer b,
            support::CreateTensorBuffer<float>({1, vis_tokens, hidden_size}));
        std::vector<TensorBuffer> v;
        v.push_back(std::move(b));
        return v;
      });
  ON_CALL(*runner, Run(_, _, _))
      .WillByDefault(
          [vis_tokens, hidden_size](
              absl::string_view, absl::Span<const TensorBuffer>,
              absl::Span<const TensorBuffer> outputs) -> absl::Status {
            std::vector<float> emb(vis_tokens * hidden_size, 99.0f);
            auto& out = const_cast<TensorBuffer&>(outputs[0]);
            LITERT_RETURN_IF_ERROR(out.Write<float>(absl::MakeConstSpan(emb)));
            return absl::OkStatus();
          });
  return runner;
}

TEST(Cosmos3EdgeFrontendStageTest,
     AssemblesModeAMultimodalPromptWithVisionFramingAnd3dMropeIds) {
  Cosmos3EdgeModelConfig cfg =
      MakeTinyTestModelConfig(/*generate_image=*/false);
  cfg.hidden_size = 4;

  PushInputSource source;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
                       Cosmos3EdgeInputFanOutStage::Create(&source, true, cfg));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateMinimalTestTokenizer());
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Cosmos3EdgeTextEmbedder> embedder,
      Cosmos3EdgeTextEmbedder::Create(MakeEmbedderMock(cfg.hidden_size),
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
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeImageStage> image_stage,
      Cosmos3EdgeImageStage::Create(
          fan_out->image_queue(),
          MakeVisionMock(cfg.vision_raw_patches(), cfg.vision_patch_dim(),
                         cfg.num_vision_tokens(), cfg.hidden_size),
          cfg));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeFrontendStage> frontend,
      Cosmos3EdgeFrontendStage::Create(text_stage.get(), image_stage.get(), tok,
                                       embedder, cfg));

  ASSERT_OK(source.PushInput(ImageInput{
      .image_bytes = std::vector<uint8_t>(12, 128),
      .width = 2,
      .height = 2,
      .channels = 3,
  }));
  ASSERT_OK(source.PushInput(TextInput{.text = "Describe"}));
  source.Finish();

  while (fan_out->NeedSchedule()) ASSERT_OK(fan_out->Schedule());
  while (image_stage->NeedSchedule()) ASSERT_OK(image_stage->Schedule());
  while (text_stage->NeedSchedule()) ASSERT_OK(text_stage->Schedule());
  while (frontend->NeedSchedule()) ASSERT_OK(frontend->Schedule());
  ASSERT_OK(frontend->Flush());
  ASSERT_TRUE(frontend->HasOutput());
  ASSERT_OK_AND_ASSIGN(Cosmos3EdgeFrontendChunk chunk, frontend->GetOutput());

  EXPECT_FALSE(chunk.generate_image);
  // 4 vision tokens advance M-RoPE by `max(2, 2) = 2`, so `vlm_next_mrope_pos`
  // is `prompt_len - 2`.
  EXPECT_EQ(chunk.vlm_next_mrope_pos, chunk.prompt_len - 2);
  EXPECT_EQ(chunk.vlm_position_ids.size(),
            3u * static_cast<size_t>(chunk.prompt_len));
}

TEST(Cosmos3EdgeFrontendStageTest, RejectsEmptyExplicitEndOfInputTurn) {
  Cosmos3EdgeModelConfig cfg =
      MakeTinyTestModelConfig(/*generate_image=*/false);
  cfg.hidden_size = 4;

  PushInputSource source;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
      Cosmos3EdgeInputFanOutStage::Create(&source, false, cfg));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateMinimalTestTokenizer());
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Cosmos3EdgeTextEmbedder> embedder,
      Cosmos3EdgeTextEmbedder::Create(MakeEmbedderMock(cfg.hidden_size),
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
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeFrontendStage> frontend,
      Cosmos3EdgeFrontendStage::Create(
          text_stage.get(), /*image_stage=*/nullptr, tok, embedder, cfg));

  ASSERT_OK(source.PushInput(EndOfInputTurn{}));
  source.Finish();
  while (fan_out->NeedSchedule()) ASSERT_OK(fan_out->Schedule());
  while (text_stage->NeedSchedule()) ASSERT_OK(text_stage->Schedule());
  EXPECT_THAT(frontend->Schedule(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Cosmos3EdgeFrontendStageTest,
     AssemblesModeBCondAndUncondPromptsWithTemporalMargin) {
  Cosmos3EdgeModelConfig cfg = MakeTinyTestModelConfig(/*generate_image=*/true);
  cfg.hidden_size = 4;
  cfg.default_steps = 5;

  PushInputSource source;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
      Cosmos3EdgeInputFanOutStage::Create(&source, false, cfg));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateMinimalTestTokenizer());
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Cosmos3EdgeTextEmbedder> embedder,
      Cosmos3EdgeTextEmbedder::Create(MakeEmbedderMock(cfg.hidden_size),
                                      Cosmos3EdgeTextEmbedder::Options{
                                          .hidden_size = cfg.hidden_size,
                                          .vocab_size = cfg.vocab_size,
                                      }));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeTextStage> text_stage,
      Cosmos3EdgeTextStage::Create(
          fan_out->text_queue(), fan_out->image_gen_metadata_queue(),
          fan_out->end_of_turn_queue(), fan_out->end_of_input_queue(), tok,
          /*text_embedder=*/nullptr, cfg));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeFrontendStage> frontend,
      Cosmos3EdgeFrontendStage::Create(
          text_stage.get(), /*image_stage=*/nullptr, tok, embedder, cfg));

  ASSERT_OK(source.PushInput(ImageGenInputMetadata{
      .width = 32, .height = 32, .num_inference_steps = 7, .seed = 99}));
  ASSERT_OK(source.PushInput(TextInput{.text = "red fox"}));
  source.Finish();

  while (fan_out->NeedSchedule()) ASSERT_OK(fan_out->Schedule());
  while (text_stage->NeedSchedule()) ASSERT_OK(text_stage->Schedule());
  while (frontend->NeedSchedule()) ASSERT_OK(frontend->Schedule());
  ASSERT_OK(frontend->Flush());
  ASSERT_TRUE(frontend->HasOutput());
  ASSERT_OK_AND_ASSIGN(Cosmos3EdgeFrontendChunk chunk, frontend->GetOutput());

  EXPECT_TRUE(chunk.generate_image);
  EXPECT_EQ(chunk.cond_embeddings.size(), 32u * 4u);
  EXPECT_EQ(chunk.uncond_embeddings.size(), 32u * 4u);
  EXPECT_GT(chunk.cond_und_len, 0);
  EXPECT_GT(chunk.uncond_und_len, 0);
  EXPECT_EQ(chunk.cond_vision_position_ids[0], chunk.cond_und_len + 15000);
  EXPECT_EQ(chunk.uncond_vision_position_ids[0], chunk.uncond_und_len + 15000);
  EXPECT_EQ(chunk.num_inference_steps, 7);
  EXPECT_EQ(chunk.seed, 99u);
}

TEST(Cosmos3EdgeFrontendStageTest,
     ModeBPerTurnMetadataOverridesDoNotPersistAcrossTurns) {
  Cosmos3EdgeModelConfig cfg = MakeTinyTestModelConfig(/*generate_image=*/true);
  cfg.hidden_size = 4;
  cfg.default_steps = 5;
  cfg.seed = 42;

  PushInputSource source;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
      Cosmos3EdgeInputFanOutStage::Create(&source, false, cfg));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateMinimalTestTokenizer());
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Cosmos3EdgeTextEmbedder> embedder,
      Cosmos3EdgeTextEmbedder::Create(MakeEmbedderMock(cfg.hidden_size),
                                      Cosmos3EdgeTextEmbedder::Options{
                                          .hidden_size = cfg.hidden_size,
                                          .vocab_size = cfg.vocab_size,
                                      }));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeTextStage> text_stage,
      Cosmos3EdgeTextStage::Create(
          fan_out->text_queue(), fan_out->image_gen_metadata_queue(),
          fan_out->end_of_turn_queue(), fan_out->end_of_input_queue(), tok,
          /*text_embedder=*/nullptr, cfg));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeFrontendStage> frontend,
      Cosmos3EdgeFrontendStage::Create(
          text_stage.get(), /*image_stage=*/nullptr, tok, embedder, cfg));

  // Turn 1 sets per-turn steps/seed overrides.
  ASSERT_OK(source.PushInput(ImageGenInputMetadata{
      .width = 32, .height = 32, .num_inference_steps = 7, .seed = 99}));
  ASSERT_OK(source.PushInput(TextInput{.text = "red fox"}));
  ASSERT_OK(source.PushInput(EndOfInputTurn{}));
  // Turn 2 omits ImageGenInputMetadata and must revert to config defaults.
  ASSERT_OK(source.PushInput(TextInput{.text = "Hello"}));
  source.Finish();

  while (fan_out->NeedSchedule()) ASSERT_OK(fan_out->Schedule());
  while (text_stage->NeedSchedule()) ASSERT_OK(text_stage->Schedule());
  while (frontend->NeedSchedule()) ASSERT_OK(frontend->Schedule());
  ASSERT_OK(frontend->Flush());

  ASSERT_TRUE(frontend->HasOutput());
  ASSERT_OK_AND_ASSIGN(Cosmos3EdgeFrontendChunk turn1, frontend->GetOutput());
  EXPECT_EQ(turn1.num_inference_steps, 7);
  EXPECT_EQ(turn1.seed, 99u);

  ASSERT_TRUE(frontend->HasOutput());
  ASSERT_OK_AND_ASSIGN(Cosmos3EdgeFrontendChunk turn2, frontend->GetOutput());
  EXPECT_EQ(turn2.num_inference_steps, 5);
  EXPECT_EQ(turn2.seed, 42u);
  EXPECT_FALSE(frontend->HasOutput());
}

}  // namespace
}  // namespace litert::omni::any2any
