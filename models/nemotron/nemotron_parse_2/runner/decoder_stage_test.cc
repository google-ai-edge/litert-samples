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

#include "models/nemotron/nemotron_parse_2/runner/decoder_stage.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/io_types.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::any2any::nemotron_parse_2 {

class NemotronParse2DecoderStageTest : public ::testing::Test {
 protected:
  static void ApplyRepetitionPenalty(absl::Span<float> logits,
                                     absl::Span<const uint8_t> seen_tokens_mask,
                                     float penalty) {
    NemotronParse2DecoderStage::ApplyRepetitionPenalty(logits, seen_tokens_mask,
                                                       penalty);
  }

  static absl::Status CopyOrDuplicateCrossKvBuffer(
      const TensorBuffer& src, TensorBuffer& template_dst, size_t num_floats,
      TensorBuffer& out_slot, bool force_host_copy = false) {
    return NemotronParse2DecoderStage::CopyOrDuplicateCrossKvBuffer(
        src, template_dst, num_floats, out_slot, force_host_copy);
  }
};

namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::Not;

class FakeEncodedFeaturesStage
    : public SingleThreadedStageWithDeque<EncodedDocumentFeatures> {
 public:
  void Push(EncodedDocumentFeatures feat) { PushOutput(std::move(feat)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

absl::StatusOr<std::vector<TensorBuffer>> MakeTestCrossKvBuffers(
    const NemotronParse2ModelConfig& cfg) {
  std::vector<TensorBuffer> buffers;
  buffers.reserve(static_cast<size_t>(2) * cfg.decoder_num_layers);
  for (int i = 0; i < 2 * cfg.decoder_num_layers; ++i) {
    auto buf = support::CreateTensorBuffer<float>({1, cfg.decoder_num_heads,
                                                   cfg.num_encoder_tokens,
                                                   cfg.decoder_head_dim});
    if (!buf.HasValue()) {
      return absl::InternalError("Failed to create test Cross-KV TensorBuffer");
    }
    buffers.push_back(std::move(*buf));
  }
  return buffers;
}

TEST_F(NemotronParse2DecoderStageTest,
       ApplyRepetitionPenaltyFollowsHuggingFaceSignAwareFormula) {
  std::vector<float> logits = {6.0f, -6.0f, 0.0f, 5.0f, -4.0f};
  const std::vector<uint8_t> seen_mask = {1, 1, 1, 0, 0};

  ApplyRepetitionPenalty(absl::MakeSpan(logits), seen_mask, /*penalty=*/1.0f);
  EXPECT_THAT(logits[0], FloatNear(6.0f, 1e-6f));
  EXPECT_THAT(logits[1], FloatNear(-6.0f, 1e-6f));

  ApplyRepetitionPenalty(absl::MakeSpan(logits), seen_mask, /*penalty=*/1.5f);
  EXPECT_THAT(logits[0], FloatNear(4.0f, 1e-6f));
  EXPECT_THAT(logits[1], FloatNear(-9.0f, 1e-6f));
  EXPECT_THAT(logits[2], FloatNear(0.0f, 1e-6f));
  EXPECT_THAT(logits[3], FloatNear(5.0f, 1e-6f));
  EXPECT_THAT(logits[4], FloatNear(-4.0f, 1e-6f));
}

TEST_F(NemotronParse2DecoderStageTest,
       DecodesScrambledInputsPreservesSpatialTokensAndStopsOnEos) {
  const NemotronParse2ModelConfig cfg = BuildTestModelConfig();
  Expected<Environment> env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateTestNemotronTokenizer(/*fixed_padding_len=*/0));

  StatefulDecoderTestSpec spec;
  spec.decoder_num_layers = cfg.decoder_num_layers;
  spec.decoder_num_heads = cfg.decoder_num_heads;
  spec.num_encoder_tokens = cfg.num_encoder_tokens;
  spec.decoder_head_dim = cfg.decoder_head_dim;
  spec.max_cache_length = cfg.max_cache_length;
  spec.vocab_size = cfg.vocab_size;
  spec.scramble_non_state_inputs = true;
  spec.logits_values.assign(cfg.vocab_size, -5.0f);
  spec.logits_values[2] = 9.9f;    // "</s>" (in prompt -> 9.0)
  spec.logits_values[4] = 9.85f;   // "<output_markdown>" (in prompt -> 8.9545)
  spec.logits_values[0] = 9.84f;   // "<s>" (special=true, in prompt -> 8.945)
  spec.logits_values[8] = 9.82f;   // "<predict_text_in_pic>" (special=true!)
  spec.logits_values[10] = 9.80f;  // "<x_0.10>" (special=false)
  spec.logits_values[11] = 9.70f;  // "<y_0.20>" (special=false)
  spec.logits_values[16] = 9.60f;  // "Invoice"
  spec.logits_values[14] = 9.50f;  // "<class_Text>" (special=false)

  // Keep `dec_buf` alive for the lifetime of `dec_model` because
  // `CompiledModel::Create` borrows the backing FlatBuffer memory zero-copy.
  const std::string dec_buf = BuildMinimalStatefulDecoderTfliteBuffer(spec);
  ASSERT_OK_AND_ASSIGN(CompiledModel dec_model,
                       CompileTestCpuModel(*env, dec_buf));

  FakeEncodedFeaturesStage upstream;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<NemotronParse2DecoderStage> stage,
      NemotronParse2DecoderStage::Create(&upstream, tok, &dec_model, cfg));

  ASSERT_OK_AND_ASSIGN(std::vector<TensorBuffer> kv1,
                       MakeTestCrossKvBuffers(cfg));
  upstream.Push(EncodedDocumentFeatures{
      .cross_kv_buffers = std::move(kv1),
      .prompt_token_ids = {2, 0, 5, 6, 4, 7},
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(Output out1, stage->GetOutput());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(out1));
  const std::string& text1 = std::get<TextOutput>(out1).confirmed_text;
  EXPECT_THAT(text1, AllOf(HasSubstr("<x_0.10>"), HasSubstr("<y_0.20>"),
                           HasSubstr("Invoice"), HasSubstr("<class_Text>")));
  EXPECT_THAT(text1, Not(HasSubstr("<predict_text_in_pic>")));
  EXPECT_THAT(text1, Not(HasSubstr("<s>")));
  EXPECT_THAT(text1, Not(HasSubstr("</s>")));
  ASSERT_OK_AND_ASSIGN(Output eot1, stage->GetOutput());
  EXPECT_TRUE(std::holds_alternative<EndOfOutputTurn>(eot1));

  // Page 2 verifies state & repetition-penalty reset across consecutive pages.
  ASSERT_OK_AND_ASSIGN(std::vector<TensorBuffer> kv2,
                       MakeTestCrossKvBuffers(cfg));
  upstream.Push(EncodedDocumentFeatures{
      .cross_kv_buffers = std::move(kv2),
      .prompt_token_ids = {2, 0, 5, 6, 4, 7},
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(Output out2, stage->GetOutput());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(out2));
  EXPECT_EQ(std::get<TextOutput>(out2).confirmed_text, text1);

  // Alphabetically ordered state slots (`[self_k_0, self_k_1, self_v_0,
  // self_v_1, step]`) must pair by name and produce identical output.
  StatefulDecoderTestSpec alpha_spec = spec;
  alpha_spec.reorder_state_alphabetical = true;
  const std::string alpha_buf =
      BuildMinimalStatefulDecoderTfliteBuffer(alpha_spec);
  ASSERT_OK_AND_ASSIGN(CompiledModel alpha_model,
                       CompileTestCpuModel(*env, alpha_buf));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<NemotronParse2DecoderStage> alpha_stage,
      NemotronParse2DecoderStage::Create(&upstream, tok, &alpha_model, cfg));
  ASSERT_OK_AND_ASSIGN(std::vector<TensorBuffer> kv_alpha,
                       MakeTestCrossKvBuffers(cfg));
  upstream.Push(EncodedDocumentFeatures{
      .cross_kv_buffers = std::move(kv_alpha),
      .prompt_token_ids = {2, 0, 5, 6, 4, 7},
  });
  ASSERT_OK(alpha_stage->Schedule());
  ASSERT_OK_AND_ASSIGN(Output alpha_out, alpha_stage->GetOutput());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(alpha_out));
  EXPECT_EQ(std::get<TextOutput>(alpha_out).confirmed_text, text1);
}

TEST_F(NemotronParse2DecoderStageTest,
       EnforcesMaxNewTokensMaxCacheLengthDeterministicSeedAndStatePairing) {
  NemotronParse2ModelConfig cfg = BuildTestModelConfig();
  cfg.max_new_tokens = 2;
  cfg.max_cache_length = 8;

  Expected<Environment> env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<support::Tokenizer> tok,
                       CreateTestNemotronTokenizer(/*fixed_padding_len=*/0));

  StatefulDecoderTestSpec spec;
  spec.decoder_num_layers = cfg.decoder_num_layers;
  spec.decoder_num_heads = cfg.decoder_num_heads;
  spec.num_encoder_tokens = cfg.num_encoder_tokens;
  spec.decoder_head_dim = cfg.decoder_head_dim;
  spec.max_cache_length = cfg.max_cache_length;
  spec.vocab_size = cfg.vocab_size;
  spec.logits_values.assign(cfg.vocab_size, -20.0f);
  spec.logits_values[16] = 10.0f;  // "Invoice"
  spec.logits_values[17] = 9.9f;   // "Total"
  spec.logits_values[18] = 9.8f;   // "100"

  const std::string dec_buf = BuildMinimalStatefulDecoderTfliteBuffer(spec);
  ASSERT_OK_AND_ASSIGN(CompiledModel dec_model,
                       CompileTestCpuModel(*env, dec_buf));

  FakeEncodedFeaturesStage upstream;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<NemotronParse2DecoderStage> stage,
      NemotronParse2DecoderStage::Create(&upstream, tok, &dec_model, cfg));
  ASSERT_OK_AND_ASSIGN(std::vector<TensorBuffer> kv,
                       MakeTestCrossKvBuffers(cfg));
  upstream.Push(EncodedDocumentFeatures{
      .cross_kv_buffers = std::move(kv),
      .prompt_token_ids = {2, 0, 9},
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(Output out, stage->GetOutput());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(out));
  EXPECT_EQ(std::get<TextOutput>(out).confirmed_text, "Invoice Total");
  (void)stage->GetOutput();

  ASSERT_OK_AND_ASSIGN(std::vector<TensorBuffer> kv_long,
                       MakeTestCrossKvBuffers(cfg));
  upstream.Push(EncodedDocumentFeatures{
      .cross_kv_buffers = std::move(kv_long),
      .prompt_token_ids = {2, 0, 9, 9, 9, 9, 9, 9, 9},
  });
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInvalidArgument));

  NemotronParse2ModelConfig sampled_cfg = cfg;
  sampled_cfg.do_sample = true;
  sampled_cfg.temperature = 0.7f;
  sampled_cfg.top_k = 3;
  sampled_cfg.seed = 42;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<NemotronParse2DecoderStage> sampled_a,
                       NemotronParse2DecoderStage::Create(
                           &upstream, tok, &dec_model, sampled_cfg));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<NemotronParse2DecoderStage> sampled_b,
                       NemotronParse2DecoderStage::Create(
                           &upstream, tok, &dec_model, sampled_cfg));
  ASSERT_OK_AND_ASSIGN(std::vector<TensorBuffer> kv_a,
                       MakeTestCrossKvBuffers(cfg));
  upstream.Push(EncodedDocumentFeatures{
      .cross_kv_buffers = std::move(kv_a),
      .prompt_token_ids = {2, 0, 9},
  });
  ASSERT_OK(sampled_a->Schedule());
  ASSERT_OK_AND_ASSIGN(Output out_a, sampled_a->GetOutput());

  ASSERT_OK_AND_ASSIGN(std::vector<TensorBuffer> kv_b,
                       MakeTestCrossKvBuffers(cfg));
  upstream.Push(EncodedDocumentFeatures{
      .cross_kv_buffers = std::move(kv_b),
      .prompt_token_ids = {2, 0, 9},
  });
  ASSERT_OK(sampled_b->Schedule());
  ASSERT_OK_AND_ASSIGN(Output out_b, sampled_b->GetOutput());
  EXPECT_EQ(std::get<TextOutput>(out_a).confirmed_text,
            std::get<TextOutput>(out_b).confirmed_text);

  StatefulDecoderTestSpec bad_state_spec = spec;
  bad_state_spec.step_output_name = "wrong_next_step";
  const std::string bad_state_buf =
      BuildMinimalStatefulDecoderTfliteBuffer(bad_state_spec);
  ASSERT_OK_AND_ASSIGN(CompiledModel bad_state_model,
                       CompileTestCpuModel(*env, bad_state_buf));
  EXPECT_THAT(
      NemotronParse2DecoderStage::Create(&upstream, tok, &bad_state_model, cfg),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // In-generation `max_cache_length` break (`max_cache_length = 4`,
  // `max_new_tokens = 10`): 3-token prompt `{2, 0, 9}` fills cache slots 0..2,
  // steps token #0 ("Invoice") into slot 3, emits token #1 ("Total"), and
  // stops cleanly at `current_step == 4` without stepping out of bounds.
  NemotronParse2ModelConfig cache_limit_cfg = cfg;
  cache_limit_cfg.max_cache_length = 4;
  cache_limit_cfg.max_new_tokens = 10;
  StatefulDecoderTestSpec cache_limit_spec = spec;
  cache_limit_spec.max_cache_length = 4;
  const std::string cache_limit_buf =
      BuildMinimalStatefulDecoderTfliteBuffer(cache_limit_spec);
  ASSERT_OK_AND_ASSIGN(CompiledModel cache_limit_model,
                       CompileTestCpuModel(*env, cache_limit_buf));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<NemotronParse2DecoderStage> cache_stage,
      NemotronParse2DecoderStage::Create(&upstream, tok, &cache_limit_model,
                                         cache_limit_cfg));
  ASSERT_OK_AND_ASSIGN(std::vector<TensorBuffer> kv_cache_lim,
                       MakeTestCrossKvBuffers(cache_limit_cfg));
  upstream.Push(EncodedDocumentFeatures{
      .cross_kv_buffers = std::move(kv_cache_lim),
      .prompt_token_ids = {2, 0, 9},
  });
  ASSERT_OK(cache_stage->Schedule());
  ASSERT_OK_AND_ASSIGN(Output cache_out, cache_stage->GetOutput());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(cache_out));
  EXPECT_EQ(std::get<TextOutput>(cache_out).confirmed_text, "Invoice Total");
  cache_stage->Reset();
}

TEST_F(NemotronParse2DecoderStageTest,
       CopyOrDuplicateCrossKvBufferSupportsZeroCopyAndHostCopyFallback) {
  auto src = support::CreateTensorBuffer<float>({1, 2, 2, 1});
  auto dst_template = support::CreateTensorBuffer<float>({1, 2, 2, 1});
  ASSERT_TRUE(src.HasValue());
  ASSERT_TRUE(dst_template.HasValue());

  const std::vector<float> initial = {1.5f, -2.5f, 3.25f, 4.75f};
  ASSERT_TRUE(src->Write<float>(absl::MakeConstSpan(initial)).HasValue());

  TensorBuffer aliased_slot;
  ASSERT_OK(CopyOrDuplicateCrossKvBuffer(*src, *dst_template,
                                         /*num_floats=*/4, aliased_slot,
                                         /*force_host_copy=*/false));
  EXPECT_EQ(aliased_slot.Get(), src->Get());

  TensorBuffer copied_slot;
  ASSERT_OK(CopyOrDuplicateCrossKvBuffer(*src, *dst_template,
                                         /*num_floats=*/4, copied_slot,
                                         /*force_host_copy=*/true));
  EXPECT_EQ(copied_slot.Get(), dst_template->Get());
  EXPECT_NE(copied_slot.Get(), src->Get());

  // Mutating `src` must not alter `copied_slot` when staged via host copy.
  const std::vector<float> mutated = {9.0f, 9.0f, 9.0f, 9.0f};
  ASSERT_TRUE(src->Write<float>(absl::MakeConstSpan(mutated)).HasValue());
  std::vector<float> read_back(4, 0.0f);
  ASSERT_TRUE(copied_slot.Read<float>(absl::MakeSpan(read_back)).HasValue());
  EXPECT_THAT(read_back, ElementsAre(1.5f, -2.5f, 3.25f, 4.75f));
}

}  // namespace
}  // namespace litert::omni::any2any::nemotron_parse_2
