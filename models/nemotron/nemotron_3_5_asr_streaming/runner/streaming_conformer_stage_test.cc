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

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/streaming_conformer_stage.h"

#include <cstddef>
#include <cstdint>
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
#include "absl/status/status_macros.h"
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

class FakeMelStage : public SingleThreadedStageWithDeque<MelChunk> {
 public:
  void Push(MelChunk chunk) { PushOutput(std::move(chunk)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

struct RecordedEncodeCall {
  float is_first_chunk = 0.0f;
  int32_t cache_len = -1;
  std::vector<float> prompt_one_hot;
  float cache_k_first = 0.0f;
  float cache_v_first = 0.0f;
  float cache_conv_first = 0.0f;
  float sub0_first = 0.0f;
  float sub1_first = 0.0f;
  float sub2_first = 0.0f;
};

// Stateful test LiteRtRunner verifying cache ping-ponging, `is_first_chunk`,
// `cache_len` clamping, and `prompt_one_hot` conditioning.
class RecordingEncodeRunner : public LiteRtRunner {
 public:
  explicit RecordingEncodeRunner(const Nemotron35AsrStreamingModelConfig& cfg)
      : cfg_(cfg) {}

  absl::StatusOr<std::vector<TensorBuffer>> CreateInputBuffers(
      absl::string_view signature_name) override {
    if (signature_name != kSigEncode) {
      return absl::InvalidArgumentError("Unexpected signature.");
    }
    std::vector<TensorBuffer> bufs;
    LITERT_ASSIGN_OR_RETURN(
        auto mel, support::CreateTensorBuffer<float>(
                      {1, cfg_.mel_frames_per_chunk(), cfg_.num_mel_bins}));
    bufs.push_back(std::move(mel));
    LITERT_ASSIGN_OR_RETURN(auto is_first,
                            support::CreateTensorBuffer<float>({1}));
    bufs.push_back(std::move(is_first));
    LITERT_ASSIGN_OR_RETURN(auto ck, support::CreateTensorBuffer<float>(
                                         {2, 2, cfg_.left_context_frames, 4}));
    bufs.push_back(std::move(ck));
    LITERT_ASSIGN_OR_RETURN(auto cv, support::CreateTensorBuffer<float>(
                                         {2, 2, cfg_.left_context_frames, 4}));
    bufs.push_back(std::move(cv));
    LITERT_ASSIGN_OR_RETURN(auto cc,
                            support::CreateTensorBuffer<float>({2, 1, 8, 4}));
    bufs.push_back(std::move(cc));
    for (int f : {19, 12, 8}) {
      LITERT_ASSIGN_OR_RETURN(auto sc,
                              support::CreateTensorBuffer<float>({1, 4, 1, f}));
      bufs.push_back(std::move(sc));
    }
    LITERT_ASSIGN_OR_RETURN(auto cl, support::CreateTensorBuffer<int32_t>({1}));
    bufs.push_back(std::move(cl));
    LITERT_ASSIGN_OR_RETURN(
        auto prompt, support::CreateTensorBuffer<float>({1, cfg_.num_prompts}));
    bufs.push_back(std::move(prompt));
    return bufs;
  }

  absl::StatusOr<std::vector<TensorBuffer>> CreateOutputBuffers(
      absl::string_view signature_name) override {
    if (signature_name != kSigEncode) {
      return absl::InvalidArgumentError("Unexpected signature.");
    }
    std::vector<TensorBuffer> bufs;
    LITERT_ASSIGN_OR_RETURN(auto enc, support::CreateTensorBuffer<float>(
                                          {1, cfg_.encoder_chunk_frames(),
                                           cfg_.decoder_hidden_size}));
    bufs.push_back(std::move(enc));
    LITERT_ASSIGN_OR_RETURN(auto ck, support::CreateTensorBuffer<float>(
                                         {2, 2, cfg_.left_context_frames, 4}));
    bufs.push_back(std::move(ck));
    LITERT_ASSIGN_OR_RETURN(auto cv, support::CreateTensorBuffer<float>(
                                         {2, 2, cfg_.left_context_frames, 4}));
    bufs.push_back(std::move(cv));
    LITERT_ASSIGN_OR_RETURN(auto cc,
                            support::CreateTensorBuffer<float>({2, 1, 8, 4}));
    bufs.push_back(std::move(cc));
    for (int f : {19, 12, 8}) {
      LITERT_ASSIGN_OR_RETURN(auto sc,
                              support::CreateTensorBuffer<float>({1, 4, 1, f}));
      bufs.push_back(std::move(sc));
    }
    return bufs;
  }

  absl::Status Run(absl::string_view signature_name,
                   absl::Span<const TensorBuffer> inputs,
                   absl::Span<const TensorBuffer> outputs) override {
    if (signature_name != kSigEncode) {
      return absl::InvalidArgumentError("Unexpected signature.");
    }
    RecordedEncodeCall rec;
    LITERT_ASSIGN_OR_RETURN(auto first_vec,
                            support::CopyFromTensorBuffer<float>(inputs[1]));
    rec.is_first_chunk = first_vec[0];
    LITERT_ASSIGN_OR_RETURN(auto len_vec,
                            support::CopyFromTensorBuffer<int32_t>(inputs[8]));
    rec.cache_len = len_vec[0];
    LITERT_ASSIGN_OR_RETURN(rec.prompt_one_hot,
                            support::CopyFromTensorBuffer<float>(inputs[9]));
    LITERT_ASSIGN_OR_RETURN(auto ck_in,
                            support::CopyFromTensorBuffer<float>(inputs[2]));
    LITERT_ASSIGN_OR_RETURN(auto cv_in,
                            support::CopyFromTensorBuffer<float>(inputs[3]));
    LITERT_ASSIGN_OR_RETURN(auto cc_in,
                            support::CopyFromTensorBuffer<float>(inputs[4]));
    LITERT_ASSIGN_OR_RETURN(auto s0_in,
                            support::CopyFromTensorBuffer<float>(inputs[5]));
    LITERT_ASSIGN_OR_RETURN(auto s1_in,
                            support::CopyFromTensorBuffer<float>(inputs[6]));
    LITERT_ASSIGN_OR_RETURN(auto s2_in,
                            support::CopyFromTensorBuffer<float>(inputs[7]));
    rec.cache_k_first = ck_in[0];
    rec.cache_v_first = cv_in[0];
    rec.cache_conv_first = cc_in[0];
    rec.sub0_first = s0_in[0];
    rec.sub1_first = s1_in[0];
    rec.sub2_first = s2_in[0];
    calls_.push_back(std::move(rec));

    const float step_tag = static_cast<float>(calls_.size());
    std::vector<float> enc_vals(
        static_cast<size_t>(cfg_.encoder_chunk_frames() *
                            cfg_.decoder_hidden_size),
        step_tag);
    LITERT_RETURN_IF_ERROR(
        const_cast<TensorBuffer&>(outputs[0]).Write<float>(enc_vals));

    auto write_fill = [](const TensorBuffer& tb, float val) -> absl::Status {
      LITERT_ASSIGN_OR_RETURN(size_t bytes, tb.PackedSize());
      std::vector<float> v(bytes / sizeof(float), val);
      LITERT_RETURN_IF_ERROR(const_cast<TensorBuffer&>(tb).Write<float>(v));
      return absl::OkStatus();
    };
    ABSL_RETURN_IF_ERROR(write_fill(outputs[1], 10.0f + step_tag));
    ABSL_RETURN_IF_ERROR(write_fill(outputs[2], 20.0f + step_tag));
    ABSL_RETURN_IF_ERROR(write_fill(outputs[3], 30.0f + step_tag));
    ABSL_RETURN_IF_ERROR(write_fill(outputs[4], 40.0f + step_tag));
    ABSL_RETURN_IF_ERROR(write_fill(outputs[5], 50.0f + step_tag));
    ABSL_RETURN_IF_ERROR(write_fill(outputs[6], 60.0f + step_tag));
    return absl::OkStatus();
  }

  const std::vector<RecordedEncodeCall>& calls() const { return calls_; }

 private:
  Nemotron35AsrStreamingModelConfig cfg_;
  std::vector<RecordedEncodeCall> calls_;
};

TEST(StreamingConformerStageTest,
     PingPongsAllSixCachesClampsCacheLenAndResetsCleanly) {
  Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  // Set left_context_frames = 5 and C = r + 1 = 2 so cache_len advances
  // 0 -> 2 -> 4 -> 5 (clamped) -> 5.
  cfg.left_context_frames = 5;
  cfg.num_lookahead_tokens = 1;

  FakeMelStage mel_stage;
  auto runner = std::make_unique<RecordingEncodeRunner>(cfg);
  RecordingEncodeRunner* raw_runner = runner.get();

  ASSERT_OK_AND_ASSIGN(auto stage,
                       StreamingConformerStage::Create(
                           cfg, /*prompt_id=*/14, &mel_stage, std::move(runner),
                           StreamingConformerStage::InputIndices{},
                           StreamingConformerStage::OutputIndices{}));

  const size_t mel_elems =
      static_cast<size_t>(cfg.mel_frames_per_chunk() * cfg.num_mel_bins);
  for (int i = 0; i < 4; ++i) {
    mel_stage.Push(MelChunk{
        .mel_features = std::vector<float>(mel_elems, 0.1f * i),
        .is_first_chunk = (i == 0),
        .valid_enc_frames = (i == 3) ? 1 : 2,
    });
    ASSERT_TRUE(stage->NeedSchedule());
    ASSERT_OK(stage->Schedule());
    ASSERT_OK_AND_ASSIGN(EncoderChunk out, stage->GetOutput());
    EXPECT_EQ(out.valid_enc_frames, (i == 3) ? 1 : 2);
    EXPECT_EQ(out.encoder_frames.size(),
              static_cast<size_t>(2 * cfg.decoder_hidden_size));
    EXPECT_FLOAT_EQ(out.encoder_frames[0], static_cast<float>(i + 1));
  }

  const auto& calls = raw_runner->calls();
  ASSERT_EQ(calls.size(), 4u);
  EXPECT_FLOAT_EQ(calls[0].is_first_chunk, 1.0f);
  EXPECT_FLOAT_EQ(calls[1].is_first_chunk, 0.0f);
  EXPECT_FLOAT_EQ(calls[2].is_first_chunk, 0.0f);
  EXPECT_FLOAT_EQ(calls[3].is_first_chunk, 0.0f);

  EXPECT_EQ(calls[0].cache_len, 0);
  EXPECT_EQ(calls[1].cache_len, 2);
  EXPECT_EQ(calls[2].cache_len, 4);
  EXPECT_EQ(calls[3].cache_len, 5);  // Clamped at left_context_frames = 5.

  // Verify initial zeroed caches and subsequent ping-ponged state values.
  EXPECT_FLOAT_EQ(calls[0].cache_k_first, 0.0f);
  EXPECT_FLOAT_EQ(calls[1].cache_k_first, 11.0f);
  EXPECT_FLOAT_EQ(calls[1].cache_v_first, 21.0f);
  EXPECT_FLOAT_EQ(calls[1].cache_conv_first, 31.0f);
  EXPECT_FLOAT_EQ(calls[1].sub0_first, 41.0f);
  EXPECT_FLOAT_EQ(calls[1].sub1_first, 51.0f);
  EXPECT_FLOAT_EQ(calls[1].sub2_first, 61.0f);
  EXPECT_FLOAT_EQ(calls[2].cache_k_first, 12.0f);

  // Verify exact prompt_one_hot conditioning (`prompt_id = 14`).
  for (int p = 0; p < cfg.num_prompts; ++p) {
    EXPECT_FLOAT_EQ(calls[0].prompt_one_hot[static_cast<size_t>(p)],
                    (p == 14) ? 1.0f : 0.0f);
  }

  // Reset clears all caches lazily on the next Schedule() and resets cache_len
  // to 0, then resumes normal ping-ponging on subsequent chunks.
  stage->Reset();
  mel_stage.Push(MelChunk{
      .mel_features = std::vector<float>(mel_elems, 0.0f),
      .is_first_chunk = true,
      .valid_enc_frames = 2,
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(EncoderChunk post_reset_out0, stage->GetOutput());
  EXPECT_EQ(post_reset_out0.valid_enc_frames, 2);
  ASSERT_EQ(calls.size(), 5u);
  EXPECT_FLOAT_EQ(calls[4].is_first_chunk, 1.0f);
  EXPECT_EQ(calls[4].cache_len, 0);
  EXPECT_FLOAT_EQ(calls[4].cache_k_first, 0.0f);
  EXPECT_FLOAT_EQ(calls[4].cache_v_first, 0.0f);
  EXPECT_FLOAT_EQ(calls[4].cache_conv_first, 0.0f);
  EXPECT_FLOAT_EQ(calls[4].sub0_first, 0.0f);
  EXPECT_FLOAT_EQ(calls[4].sub1_first, 0.0f);
  EXPECT_FLOAT_EQ(calls[4].sub2_first, 0.0f);
  EXPECT_FLOAT_EQ(calls[4].prompt_one_hot[14], 1.0f);

  mel_stage.Push(MelChunk{
      .mel_features = std::vector<float>(mel_elems, 0.2f),
      .is_first_chunk = false,
      .valid_enc_frames = 2,
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_EQ(calls.size(), 6u);
  EXPECT_FLOAT_EQ(calls[5].is_first_chunk, 0.0f);
  EXPECT_EQ(calls[5].cache_len, 2);
  EXPECT_FLOAT_EQ(calls[5].cache_k_first, 15.0f);
  EXPECT_FLOAT_EQ(calls[5].sub2_first, 65.0f);
}

TEST(StreamingConformerStageTest,
     ResolvesPermutedSignatureTensorNamesOnRealCompiledModelAndRejectsMissing) {
  const Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  const std::vector<int32_t> kv_dims = {2, 2, cfg.left_context_frames, 4};
  const std::vector<int32_t> conv_dims = {2, 1, 8, 4};

  // Build an `encode` TFLite model with deliberately reversed input and output
  // signature tensor orders to prove strict named lookup.
  TestSignatureSpec permuted_encode{
      .key = std::string(kSigEncode),
      .inputs =
          {
              {std::string(kEncodeInPromptOneHot),
               {1, cfg.num_prompts},
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeInCacheLen), {1}, tflite::TensorType_INT32},
              {std::string(kEncodeInSubCache2),
               {1, 4, 1, 8},
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeInSubCache1),
               {1, 4, 1, 12},
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeInSubCache0),
               {1, 1, 1, 19},
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeInCacheConv), conv_dims,
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeInCacheV), kv_dims,
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeInCacheK), kv_dims,
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeInIsFirstChunk),
               {1},
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeInMelChunk),
               {1, cfg.mel_frames_per_chunk(), cfg.num_mel_bins},
               tflite::TensorType_FLOAT32},
          },
      .outputs =
          {
              {std::string(kEncodeOutSubCache2),
               {1, 4, 1, 8},
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeOutSubCache1),
               {1, 4, 1, 12},
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeOutSubCache0),
               {1, 1, 1, 19},
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeOutCacheConv), conv_dims,
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeOutCacheV), kv_dims,
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeOutCacheK), kv_dims,
               tflite::TensorType_FLOAT32},
              {std::string(kEncodeOutEncOut),
               {1, cfg.encoder_chunk_frames(), cfg.decoder_hidden_size},
               tflite::TensorType_FLOAT32,
               std::vector<float>(
                   static_cast<size_t>(cfg.encoder_chunk_frames() *
                                       cfg.decoder_hidden_size),
                   2.5f)},
          },
  };

  auto env_res = Environment::Create({});
  ASSERT_TRUE(env_res.HasValue());
  Environment env = std::move(*env_res);
  const std::string tflite_bytes =
      BuildMultiSignatureTfliteModelBuffer({permuted_encode});
  ASSERT_OK_AND_ASSIGN(CompiledModel compiled,
                       CompileTestCpuModel(env, tflite_bytes));

  ASSERT_OK_AND_ASSIGN(auto in_idx,
                       StreamingConformerStage::ResolveInputIndices(compiled));
  ASSERT_OK_AND_ASSIGN(auto out_idx,
                       StreamingConformerStage::ResolveOutputIndices(compiled));
  EXPECT_EQ(in_idx.mel_chunk, 9u);
  EXPECT_EQ(in_idx.prompt_one_hot, 0u);
  EXPECT_EQ(out_idx.enc_out, 6u);

  FakeMelStage mel_stage;
  auto runner = std::make_unique<LiteRtRunnerImpl>(
      std::make_unique<CompiledModel>(std::move(compiled)));
  ASSERT_OK_AND_ASSIGN(auto stage, StreamingConformerStage::Create(
                                       cfg, cfg.default_prompt_id, &mel_stage,
                                       std::move(runner), in_idx, out_idx));

  mel_stage.Push(MelChunk{
      .mel_features = std::vector<float>(
          static_cast<size_t>(cfg.mel_frames_per_chunk() * cfg.num_mel_bins),
          0.0f),
      .is_first_chunk = true,
      .valid_enc_frames = 2,
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(EncoderChunk out, stage->GetOutput());
  EXPECT_FLOAT_EQ(out.encoder_frames[0], 2.5f);

  // Renaming a tensor in `encode` must fail strict named lookup.
  permuted_encode.inputs[0].name = "wrong_prompt_tensor_name";
  const std::string bad_bytes =
      BuildMultiSignatureTfliteModelBuffer({permuted_encode});
  ASSERT_OK_AND_ASSIGN(CompiledModel bad_compiled,
                       CompileTestCpuModel(env, bad_bytes));
  EXPECT_THAT(StreamingConformerStage::ResolveInputIndices(bad_compiled),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::asr
