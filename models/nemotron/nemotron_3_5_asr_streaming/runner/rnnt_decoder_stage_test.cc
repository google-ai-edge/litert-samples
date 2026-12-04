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

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/rnnt_decoder_stage.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/io_types.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_test_utils.h"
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
#include "omni/base/stage.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK
#include "tflite/schema/schema_generated.h"

namespace litert::omni::asr {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

class FakeEncoderStage : public SingleThreadedStageWithDeque<EncoderChunk> {
 public:
  void Push(EncoderChunk chunk) { PushOutput(std::move(chunk)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

class ScriptedPredictRunner : public LiteRtRunner {
 public:
  explicit ScriptedPredictRunner(const Nemotron35AsrStreamingModelConfig& cfg)
      : cfg_(cfg) {}

  absl::StatusOr<std::vector<TensorBuffer>> CreateInputBuffers(
      absl::string_view signature_name) override {
    if (signature_name != kSigPredict) {
      return absl::InvalidArgumentError("Unexpected signature.");
    }
    std::vector<TensorBuffer> bufs;
    LITERT_ASSIGN_OR_RETURN(auto tok,
                            support::CreateTensorBuffer<int32_t>({1, 1}));
    bufs.push_back(std::move(tok));
    for (int i = 0; i < 2; ++i) {
      LITERT_ASSIGN_OR_RETURN(
          auto state,
          support::CreateTensorBuffer<float>({2, 1, cfg_.decoder_hidden_size}));
      bufs.push_back(std::move(state));
    }
    return bufs;
  }

  absl::StatusOr<std::vector<TensorBuffer>> CreateOutputBuffers(
      absl::string_view signature_name) override {
    if (signature_name != kSigPredict) {
      return absl::InvalidArgumentError("Unexpected signature.");
    }
    std::vector<TensorBuffer> bufs;
    LITERT_ASSIGN_OR_RETURN(auto dec, support::CreateTensorBuffer<float>(
                                          {1, cfg_.decoder_hidden_size}));
    bufs.push_back(std::move(dec));
    for (int i = 0; i < 2; ++i) {
      LITERT_ASSIGN_OR_RETURN(
          auto state,
          support::CreateTensorBuffer<float>({2, 1, cfg_.decoder_hidden_size}));
      bufs.push_back(std::move(state));
    }
    return bufs;
  }

  absl::Status Run(absl::string_view signature_name,
                   absl::Span<const TensorBuffer> inputs,
                   absl::Span<const TensorBuffer> outputs) override {
    if (signature_name != kSigPredict) {
      return absl::InvalidArgumentError("Unexpected signature.");
    }
    LITERT_ASSIGN_OR_RETURN(auto tok_vec,
                            support::CopyFromTensorBuffer<int32_t>(inputs[0]));
    LITERT_ASSIGN_OR_RETURN(auto h_in,
                            support::CopyFromTensorBuffer<float>(inputs[1]));
    LITERT_ASSIGN_OR_RETURN(auto c_in,
                            support::CopyFromTensorBuffer<float>(inputs[2]));

    seen_tokens_.push_back(tok_vec[0]);
    seen_h0_.push_back(h_in[0]);

    const float new_h = h_in[0] + 1.0f;
    const float new_c = c_in[0] + 2.0f;
    std::vector<float> dec_out(static_cast<size_t>(cfg_.decoder_hidden_size),
                               static_cast<float>(tok_vec[0]));
    dec_out[0] = new_h;
    std::vector<float> h_out(h_in.size(), new_h);
    std::vector<float> c_out(c_in.size(), new_c);

    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(outputs[0]).Write<float>(dec_out));
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(outputs[1]).Write<float>(h_out));
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(outputs[2]).Write<float>(c_out));
    return absl::OkStatus();
  }

  const std::vector<int32_t>& seen_tokens() const { return seen_tokens_; }
  const std::vector<float>& seen_h0() const { return seen_h0_; }

 private:
  Nemotron35AsrStreamingModelConfig cfg_;
  std::vector<int32_t> seen_tokens_;
  std::vector<float> seen_h0_;
};

class CallbackJointRunner : public LiteRtRunner {
 public:
  using StepFn =
      std::function<int32_t(float enc0, float dec0, size_t call_index)>;

  CallbackJointRunner(const Nemotron35AsrStreamingModelConfig& cfg,
                      StepFn step_fn)
      : cfg_(cfg), step_fn_(std::move(step_fn)) {}

  absl::StatusOr<std::vector<TensorBuffer>> CreateInputBuffers(
      absl::string_view signature_name) override {
    if (signature_name != kSigJoint) {
      return absl::InvalidArgumentError("Unexpected signature.");
    }
    std::vector<TensorBuffer> bufs;
    for (int i = 0; i < 2; ++i) {
      LITERT_ASSIGN_OR_RETURN(auto t, support::CreateTensorBuffer<float>(
                                          {1, cfg_.decoder_hidden_size}));
      bufs.push_back(std::move(t));
    }
    return bufs;
  }

  absl::StatusOr<std::vector<TensorBuffer>> CreateOutputBuffers(
      absl::string_view signature_name) override {
    if (signature_name != kSigJoint) {
      return absl::InvalidArgumentError("Unexpected signature.");
    }
    std::vector<TensorBuffer> bufs;
    LITERT_ASSIGN_OR_RETURN(
        auto logits, support::CreateTensorBuffer<float>({1, cfg_.vocab_size}));
    bufs.push_back(std::move(logits));
    return bufs;
  }

  absl::Status Run(absl::string_view signature_name,
                   absl::Span<const TensorBuffer> inputs,
                   absl::Span<const TensorBuffer> outputs) override {
    if (signature_name != kSigJoint) {
      return absl::InvalidArgumentError("Unexpected signature.");
    }
    LITERT_ASSIGN_OR_RETURN(auto enc,
                            support::CopyFromTensorBuffer<float>(inputs[0]));
    LITERT_ASSIGN_OR_RETURN(auto dec,
                            support::CopyFromTensorBuffer<float>(inputs[1]));
    const int32_t chosen = step_fn_(enc[0], dec[0], num_calls_++);
    std::vector<float> logits(static_cast<size_t>(cfg_.vocab_size), -10.0f);
    logits[static_cast<size_t>(chosen)] = 10.0f;
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(outputs[0]).Write<float>(logits));
    return absl::OkStatus();
  }

  size_t num_calls() const { return num_calls_; }

 private:
  Nemotron35AsrStreamingModelConfig cfg_;
  StepFn step_fn_;
  size_t num_calls_ = 0;
};

TEST(RnntDecoderStageTest,
     PrimesWithBlankSkipsPredictOnBlankRespectsValidFramesAndPersistsState) {
  Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  cfg.max_symbols_per_step = 10;
  cfg.blank_token_id = 31;

  FakeEncoderStage enc_stage;
  auto pred = std::make_unique<ScriptedPredictRunner>(cfg);
  ScriptedPredictRunner* raw_pred = pred.get();

  // Frame tag 1.0 -> emits [3, 4] then blank (31)
  // Frame tag 2.0 -> emits blank (31) immediately (skips predict!)
  // Frame tag 3.0 -> padded tail frame beyond valid_enc_frames (must NEVER
  // run!) Chunk 2, Frame tag 4.0 -> emits [7] then blank (31), reusing LSTM
  // state!
  int step_on_f1 = 0;
  int step_on_f4 = 0;
  auto joint = std::make_unique<CallbackJointRunner>(
      cfg, [&](float enc0, float /*dec0*/, size_t /*call_idx*/) -> int32_t {
        if (enc0 == 1.0f) {
          const int s = step_on_f1++;
          if (s == 0) return 3;
          if (s == 1) return 4;
          return 31;
        }
        if (enc0 == 2.0f) {
          return 31;
        }
        if (enc0 == 4.0f) {
          return (step_on_f4++ == 0) ? 7 : 31;
        }
        ADD_FAILURE() << "Unexpected encoder frame decoded: " << enc0;
        return 31;
      });
  CallbackJointRunner* raw_joint = joint.get();

  ASSERT_OK_AND_ASSIGN(auto stage,
                       RnntDecoderStage::Create(
                           cfg, &enc_stage, std::move(pred), std::move(joint),
                           RnntDecoderStage::PredictInputIndices{},
                           RnntDecoderStage::PredictOutputIndices{},
                           RnntDecoderStage::JointInputIndices{},
                           RnntDecoderStage::JointOutputIndices{}));

  const size_t h = static_cast<size_t>(cfg.decoder_hidden_size);
  std::vector<float> chunk1_frames(3 * h, 0.0f);
  chunk1_frames[0 * h] = 1.0f;
  chunk1_frames[1 * h] = 2.0f;
  chunk1_frames[2 * h] = 3.0f;  // Padded tail frame (`valid_enc_frames = 2`).
  enc_stage.Push(EncoderChunk{
      .encoder_frames = std::move(chunk1_frames),
      .valid_enc_frames = 2,
  });

  ASSERT_OK(stage->Schedule());
  ASSERT_TRUE(stage->HasOutput());
  ASSERT_OK_AND_ASSIGN(DecodedTokensChunk out1, stage->GetOutput());
  EXPECT_THAT(out1.token_ids, ElementsAre(3, 4));

  // `predict` ran 3 times: initial priming (31) + token 3 + token 4.
  // Frame 2.0 predicted blank (31), so `predict` was NOT called!
  EXPECT_THAT(raw_pred->seen_tokens(), ElementsAre(31, 3, 4));
  EXPECT_THAT(raw_pred->seen_h0(), ElementsAre(0.0f, 1.0f, 2.0f));
  EXPECT_EQ(raw_joint->num_calls(), 4u);

  // Chunk 2 continues from LSTM state h0 = 3.0f WITHOUT re-priming.
  std::vector<float> chunk2_frames(2 * h, 0.0f);
  chunk2_frames[0 * h] = 4.0f;
  enc_stage.Push(EncoderChunk{
      .encoder_frames = std::move(chunk2_frames),
      .valid_enc_frames = 1,
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(DecodedTokensChunk out2, stage->GetOutput());
  EXPECT_THAT(out2.token_ids, ElementsAre(7));
  EXPECT_THAT(raw_pred->seen_tokens(), ElementsAre(31, 3, 4, 7));
  EXPECT_THAT(raw_pred->seen_h0(), ElementsAre(0.0f, 1.0f, 2.0f, 3.0f));

  // Reset clears LSTM state and forces blank re-priming on the next stream.
  stage->Reset();
  step_on_f4 = 0;
  std::vector<float> chunk3_frames(2 * h, 0.0f);
  chunk3_frames[0 * h] = 4.0f;
  enc_stage.Push(EncoderChunk{
      .encoder_frames = std::move(chunk3_frames),
      .valid_enc_frames = 1,
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(DecodedTokensChunk out3, stage->GetOutput());
  EXPECT_THAT(out3.token_ids, ElementsAre(7));
  EXPECT_THAT(raw_pred->seen_tokens(), ElementsAre(31, 3, 4, 7, 31, 7));
  EXPECT_THAT(raw_pred->seen_h0(),
              ElementsAre(0.0f, 1.0f, 2.0f, 3.0f, 0.0f, 1.0f));
}

TEST(RnntDecoderStageTest, CapsNonBlankEmissionsAtMaxSymbolsPerStep) {
  Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  cfg.max_symbols_per_step = 10;
  cfg.blank_token_id = 31;

  FakeEncoderStage enc_stage;
  auto pred = std::make_unique<ScriptedPredictRunner>(cfg);
  // Always emit non-blank token 5 to verify `max_symbols_per_step = 10` bounds
  // the inner loop on every encoder frame.
  auto joint = std::make_unique<CallbackJointRunner>(
      cfg, [](float, float, size_t) -> int32_t { return 5; });

  ASSERT_OK_AND_ASSIGN(auto stage,
                       RnntDecoderStage::Create(
                           cfg, &enc_stage, std::move(pred), std::move(joint),
                           RnntDecoderStage::PredictInputIndices{},
                           RnntDecoderStage::PredictOutputIndices{},
                           RnntDecoderStage::JointInputIndices{},
                           RnntDecoderStage::JointOutputIndices{}));

  enc_stage.Push(EncoderChunk{
      .encoder_frames = std::vector<float>(
          static_cast<size_t>(2 * cfg.decoder_hidden_size), 0.0f),
      .valid_enc_frames = 2,
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(DecodedTokensChunk out, stage->GetOutput());
  EXPECT_EQ(out.token_ids.size(), 20u);  // 2 frames * 10 max_symbols_per_step.
}

TEST(RnntDecoderStageTest,
     ResolvesNamedPredictAndJointTensorsOnRealCompiledModel) {
  const Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  const std::string tflite_bytes =
      BuildTestEncoderDecoderTfliteBuffer(cfg, /*emitted_token_id=*/3);

  auto env_res = Environment::Create({});
  ASSERT_TRUE(env_res.HasValue());
  Environment env = std::move(*env_res);
  ASSERT_OK_AND_ASSIGN(CompiledModel compiled,
                       CompileTestCpuModel(env, tflite_bytes));

  ASSERT_OK_AND_ASSIGN(auto p_in,
                       RnntDecoderStage::ResolvePredictInputIndices(compiled));
  ASSERT_OK_AND_ASSIGN(auto p_out,
                       RnntDecoderStage::ResolvePredictOutputIndices(compiled));
  ASSERT_OK_AND_ASSIGN(auto j_in,
                       RnntDecoderStage::ResolveJointInputIndices(compiled));
  ASSERT_OK_AND_ASSIGN(auto j_out,
                       RnntDecoderStage::ResolveJointOutputIndices(compiled));

  FakeEncoderStage enc_stage;
  auto pred_runner = std::make_unique<LiteRtRunnerImpl>(&compiled);
  auto joint_runner = std::make_unique<LiteRtRunnerImpl>(&compiled);
  ASSERT_OK_AND_ASSIGN(auto stage,
                       RnntDecoderStage::Create(
                           cfg, &enc_stage, std::move(pred_runner),
                           std::move(joint_runner), p_in, p_out, j_in, j_out));

  enc_stage.Push(EncoderChunk{
      .encoder_frames = std::vector<float>(
          static_cast<size_t>(2 * cfg.decoder_hidden_size), 0.0f),
      .valid_enc_frames = 2,
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(DecodedTokensChunk out, stage->GetOutput());
  EXPECT_THAT(out.token_ids, ElementsAre(3, 3));

  // Missing `joint` signature must fail strict resolution.
  TestSignatureSpec only_predict{
      .key = std::string(kSigPredict),
      .inputs = {{std::string(kPredictInTokenId),
                  {1, 1},
                  tflite::TensorType_INT32}},
      .outputs = {{std::string(kPredictOutDecOut),
                   {1, cfg.decoder_hidden_size},
                   tflite::TensorType_FLOAT32}},
  };
  const std::string incomplete_bytes =
      BuildMultiSignatureTfliteModelBuffer({only_predict});
  ASSERT_OK_AND_ASSIGN(CompiledModel incomplete_model,
                       CompileTestCpuModel(env, incomplete_bytes));
  EXPECT_THAT(RnntDecoderStage::ResolveJointInputIndices(incomplete_model),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::asr
