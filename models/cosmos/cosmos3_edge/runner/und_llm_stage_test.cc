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

#include "models/cosmos/cosmos3_edge/runner/und_llm_stage.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_test_utils.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_text_embedder.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_macros.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"

namespace litert::omni::any2any {

class Cosmos3EdgeUndLlmStageTestPeer {
 public:
  static absl::Status VerifyLayer10PrecedesLayer2(const CompiledModel& model,
                                                  int num_layers) {
    auto res = Cosmos3EdgeUndLlmStage::ResolveSignatureIndices(
        model, num_layers, /*generate_image=*/false);
    if (!res.ok()) return res.status();
    if (!res->prefill.has_value() || !res->decode.has_value()) {
      return absl::InternalError("missing resolved VLM signatures");
    }
    if (!(res->prefill->kv_k_in[10] < res->prefill->kv_k_in[2] &&
          res->decode->kv_k_out[10] < res->decode->kv_k_out[2])) {
      return absl::InternalError("expected lexicographical KV order");
    }
    return absl::OkStatus();
  }

  static bool HasVlmBuffers(const Cosmos3EdgeUndLlmStage& stage) {
    return stage.vlm_buffers_.has_value();
  }

  static absl::StatusOr<std::vector<int32_t>> ReadLastDecodePositionIds(
      Cosmos3EdgeUndLlmStage& stage) {
    std::vector<int32_t> pos(3);
    LITERT_RETURN_IF_ERROR(
        stage.vlm_buffers_->decode_pos_ids.Read<int32_t>(absl::MakeSpan(pos)));
    return pos;
  }

  static absl::Status RunPrefillPrefixForTest(
      Cosmos3EdgeUndLlmStage& stage, const Cosmos3EdgeFrontendChunk& prompt) {
    return stage.PrefillPromptPrefix(prompt);
  }

  static void SetKvCachePosForTest(Cosmos3EdgeUndLlmStage& stage,
                                   int32_t cache_pos) {
    stage.kv_cache_pos_ = cache_pos;
  }
};

namespace {

using ::testing::ElementsAre;

TEST(Cosmos3EdgeUndLlmStageTest,
     ResolvesMultiLayerSortedSignatureNamesWithoutPositionalScramble) {
  Cosmos3EdgeTestBundleOptions opts;
  opts.num_hidden_layers = 12;
  const std::string tflite_bytes = BuildSyntheticCosmos3EdgeLlmBackbone(opts);
  ASSERT_OK_AND_ASSIGN(CompiledCpuTestModel llm,
                       CompileCpuModelBuffer(tflite_bytes, "llm_12_layers"));

  ASSERT_OK(Cosmos3EdgeUndLlmStageTestPeer::VerifyLayer10PrecedesLayer2(
      llm.model, /*num_layers=*/12));
}

TEST(Cosmos3EdgeUndLlmStageTest,
     RunsModeAChunkedPrefillPingPongDecodeAndCacheLimitStop) {
  Cosmos3EdgeTestBundleOptions bundle_opts;
  bundle_opts.preferred_decode_token_id = 3;
  const std::string llm_bytes =
      BuildSyntheticCosmos3EdgeLlmBackbone(bundle_opts);
  const std::string emb_bytes = BuildMinimalTfliteModelBuffer(
      {{"token_ids", {1, 1}, tflite::TensorType_INT32}},
      {{"embeddings", {1, 1, 8}, tflite::TensorType_FLOAT32}});

  ASSERT_OK_AND_ASSIGN(CompiledCpuTestModel llm,
                       CompileCpuModelBuffer(llm_bytes, "llm"));
  ASSERT_OK_AND_ASSIGN(CompiledCpuTestModel emb,
                       CompileCpuModelBuffer(emb_bytes, "emb"));

  FakeUpstreamStage<Cosmos3EdgeFrontendChunk> frontend;
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateMinimalTestTokenizer());
  Cosmos3EdgeModelConfig cfg =
      MakeTinyTestModelConfig(/*generate_image=*/false);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Cosmos3EdgeTextEmbedder> embedder,
                       Cosmos3EdgeTextEmbedder::Create(
                           std::make_shared<LiteRtRunnerImpl>(&emb.model),
                           Cosmos3EdgeTextEmbedder::Options{
                               .hidden_size = cfg.hidden_size,
                               .vocab_size = cfg.vocab_size,
                           }));
  auto shared_llm = std::make_shared<CompiledModel>(std::move(llm.model));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Cosmos3EdgeUndLlmStage> stage,
                       Cosmos3EdgeUndLlmStage::Create(&frontend, tok, embedder,
                                                      shared_llm, cfg));

  std::vector<int> tok_ids(20, 3);
  ASSERT_OK_AND_ASSIGN(
      cosmos3_edge::VlmMropeResult mrope,
      cosmos3_edge::BuildVlmMropePositionIds(tok_ids, 2, 2, 0));
  frontend.Push(Cosmos3EdgeFrontendChunk{
      .generate_image = false,
      .vlm_embeddings = std::vector<float>(20 * 8, 0.2f),
      .vlm_position_ids = std::move(mrope.position_ids),
      .prompt_len = 20,
      .vlm_next_mrope_pos = mrope.next_pos,
  });

  ASSERT_TRUE(stage->NeedSchedule());
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(Output first, stage->GetOutput());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(first));
  EXPECT_EQ(std::get<TextOutput>(first).confirmed_text, "Hello Hello");
  ASSERT_OK_AND_ASSIGN(Output second, stage->GetOutput());
  EXPECT_TRUE(std::holds_alternative<EndOfOutputTurn>(second));

  // Verify in-generation KV cache limit break (`cache_length = 32` with a
  // 31-token prompt stops cleanly after 2 tokens despite `max_new_tokens=10`).
  Cosmos3EdgeTestBundleOptions short_cache_opts = bundle_opts;
  short_cache_opts.cache_length = 32;
  ASSERT_OK_AND_ASSIGN(
      CompiledCpuTestModel short_llm,
      CompileCpuModelBuffer(
          BuildSyntheticCosmos3EdgeLlmBackbone(short_cache_opts),
          "llm_short_cache"));
  Cosmos3EdgeModelConfig short_cfg = cfg;
  short_cfg.cache_length = 32;
  short_cfg.max_new_tokens = 10;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeUndLlmStage> short_stage,
      Cosmos3EdgeUndLlmStage::Create(
          &frontend, tok, embedder,
          std::make_shared<CompiledModel>(std::move(short_llm.model)),
          short_cfg));
  std::vector<int> tok_ids_short(31, 3);
  ASSERT_OK_AND_ASSIGN(
      cosmos3_edge::VlmMropeResult mrope_short,
      cosmos3_edge::BuildVlmMropePositionIds(tok_ids_short, 2, 2, 0));
  frontend.Push(Cosmos3EdgeFrontendChunk{
      .generate_image = false,
      .vlm_embeddings = std::vector<float>(31 * 8, 0.2f),
      .vlm_position_ids = std::move(mrope_short.position_ids),
      .prompt_len = 31,
      .vlm_next_mrope_pos = mrope_short.next_pos,
  });
  ASSERT_OK(short_stage->Schedule());
  ASSERT_OK_AND_ASSIGN(Output short_out, short_stage->GetOutput());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(short_out));
  EXPECT_EQ(std::get<TextOutput>(short_out).confirmed_text, "Hello Hello");
}

TEST(Cosmos3EdgeUndLlmStageTest,
     PreservesAllThreeMropeAxesInPrefillDecodeFallback) {
  Cosmos3EdgeTestBundleOptions opts;
  opts.cache_length = 32;
  ASSERT_OK_AND_ASSIGN(
      CompiledCpuTestModel llm,
      CompileCpuModelBuffer(BuildSyntheticCosmos3EdgeLlmBackbone(opts),
                            "llm_fallback"));
  const std::string emb_bytes = BuildMinimalTfliteModelBuffer(
      {{"token_ids", {1, 1}, tflite::TensorType_INT32}},
      {{"embeddings", {1, 1, 8}, tflite::TensorType_FLOAT32}});
  ASSERT_OK_AND_ASSIGN(CompiledCpuTestModel emb,
                       CompileCpuModelBuffer(emb_bytes, "emb_fallback"));

  FakeUpstreamStage<Cosmos3EdgeFrontendChunk> frontend;
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateMinimalTestTokenizer());
  Cosmos3EdgeModelConfig cfg =
      MakeTinyTestModelConfig(/*generate_image=*/false);
  cfg.cache_length = 32;
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Cosmos3EdgeTextEmbedder> embedder,
                       Cosmos3EdgeTextEmbedder::Create(
                           std::make_shared<LiteRtRunnerImpl>(&emb.model),
                           Cosmos3EdgeTextEmbedder::Options{
                               .hidden_size = cfg.hidden_size,
                               .vocab_size = cfg.vocab_size,
                           }));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeUndLlmStage> stage,
      Cosmos3EdgeUndLlmStage::Create(
          &frontend, tok, embedder,
          std::make_shared<CompiledModel>(std::move(llm.model)), cfg));

  // Place `kv_cache_pos = 20` so `20 + prefill_chunk_size(16) > 32`: every
  // token in the prefix goes through the 1-token `decode` fallback. The 4th
  // image sentinel (`r = 1, c = 1` at `s = 10`) is at index 4 (`prefill_limit -
  // 1`), so `decode_pos_ids` must retain `{10, 11, 11}` rather than `{10, 10,
  // 10}`.
  Cosmos3EdgeUndLlmStageTestPeer::SetKvCachePosForTest(*stage, 20);
  const std::vector<int> img_prompt = {
      10,
      cosmos3_edge::kImageEmbedSentinelTokenId,
      cosmos3_edge::kImageEmbedSentinelTokenId,
      cosmos3_edge::kImageEmbedSentinelTokenId,
      cosmos3_edge::kImageEmbedSentinelTokenId,
      11,
  };
  ASSERT_OK_AND_ASSIGN(cosmos3_edge::VlmMropeResult mrope,
                       cosmos3_edge::BuildVlmMropePositionIds(img_prompt, 2, 2,
                                                              /*start_pos=*/9));
  Cosmos3EdgeFrontendChunk chunk{
      .generate_image = false,
      .vlm_embeddings = std::vector<float>(img_prompt.size() * 8, 0.1f),
      .vlm_position_ids = std::move(mrope.position_ids),
      .prompt_len = static_cast<int>(img_prompt.size()),
      .vlm_next_mrope_pos = mrope.next_pos,
  };
  ASSERT_OK(
      Cosmos3EdgeUndLlmStageTestPeer::RunPrefillPrefixForTest(*stage, chunk));
  ASSERT_OK_AND_ASSIGN(
      std::vector<int32_t> last_pos,
      Cosmos3EdgeUndLlmStageTestPeer::ReadLastDecodePositionIds(*stage));
  EXPECT_THAT(last_pos, ElementsAre(10, 11, 11));
}

TEST(Cosmos3EdgeUndLlmStageTest,
     RunsModeBEncodeForGenWithoutAllocatingVlmKvBanks) {
  Cosmos3EdgeTestBundleOptions bundle_opts;
  const std::string llm_bytes =
      BuildSyntheticCosmos3EdgeLlmBackbone(bundle_opts);
  ASSERT_OK_AND_ASSIGN(CompiledCpuTestModel llm,
                       CompileCpuModelBuffer(llm_bytes, "llm_gen"));

  FakeUpstreamStage<Cosmos3EdgeFrontendChunk> frontend;
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateMinimalTestTokenizer());
  auto shared_llm = std::make_shared<CompiledModel>(std::move(llm.model));
  Cosmos3EdgeModelConfig cfg = MakeTinyTestModelConfig(/*generate_image=*/true);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeUndLlmStage> stage,
      Cosmos3EdgeUndLlmStage::Create(&frontend, tok, /*text_embedder=*/nullptr,
                                     shared_llm, cfg));
  EXPECT_FALSE(Cosmos3EdgeUndLlmStageTestPeer::HasVlmBuffers(*stage));

  ASSERT_OK_AND_ASSIGN(
      std::vector<int32_t> cond_txt_pos,
      cosmos3_edge::BuildGenTextMropePositionIds(10, cfg.gen_seq_len));
  ASSERT_OK_AND_ASSIGN(
      std::vector<int32_t> uncond_txt_pos,
      cosmos3_edge::BuildGenTextMropePositionIds(8, cfg.gen_seq_len));
  ASSERT_OK_AND_ASSIGN(
      std::vector<int32_t> cond_vis_pos,
      cosmos3_edge::BuildGenVisionMropePositionIds(10, 2, 2, 15000));
  ASSERT_OK_AND_ASSIGN(
      std::vector<int32_t> uncond_vis_pos,
      cosmos3_edge::BuildGenVisionMropePositionIds(8, 2, 2, 15000));

  frontend.Push(Cosmos3EdgeFrontendChunk{
      .generate_image = true,
      .cond_embeddings = std::vector<float>(32 * 8, 0.1f),
      .uncond_embeddings = std::vector<float>(32 * 8, -0.1f),
      .cond_text_position_ids = std::move(cond_txt_pos),
      .uncond_text_position_ids = std::move(uncond_txt_pos),
      .cond_vision_position_ids = std::move(cond_vis_pos),
      .uncond_vision_position_ids = std::move(uncond_vis_pos),
      .cond_und_len = 10,
      .uncond_und_len = 8,
      .num_inference_steps = 3,
      .seed = 77,
  });

  ASSERT_OK(stage->Schedule());
  ASSERT_TRUE(stage->gen_conditioning_output()->HasOutput());
  ASSERT_OK_AND_ASSIGN(Cosmos3EdgeGenConditioning out,
                       stage->gen_conditioning_output()->GetOutput());
  const size_t expected_kv = 2u * 1u * 32u * 6u;
  EXPECT_EQ(out.cond_k_und_for_gen.size(), expected_kv);
  EXPECT_EQ(out.uncond_k_und_for_gen.size(), expected_kv);
  EXPECT_FLOAT_EQ(out.cond_k_und_for_gen[0], 0.25f);
  EXPECT_FLOAT_EQ(out.cond_v_und[0], -0.25f);
}

}  // namespace
}  // namespace litert::omni::any2any
