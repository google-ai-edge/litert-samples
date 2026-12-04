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

#include "models/voxtral/voxtral_mini_4b_realtime/runner/causal_audio_encoder_stage.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/io_types.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "omni/base/stage.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"

namespace litert::omni::speech2text {
namespace {

using ::absl_testing::StatusIs;
using ::testing::FloatNear;

class FakeMelStage : public SingleThreadedStageWithDeque<VoxtralMelChunk> {
 public:
  void Push(VoxtralMelChunk chunk) { PushOutput(std::move(chunk)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

TEST(CausalAudioEncoderStageTest,
     PingPongStatefulStreamingReversedSignatureOrderAndReset) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  Environment env = std::move(env_or.Value());

  VoxtralRealtimeModelConfig cfg = BuildCompactTestConfig();
  cfg.n_mels = 4;
  cfg.mel_frames_per_token = 2;
  cfg.llm_hidden_size = 4;

  // Reverse the SignatureDef map order to prove strict name-based lookup.
  const std::string flatbuffer = BuildSyntheticVoxtralEncoderFlatBuffer(
      cfg, SyntheticEncoderFlatBufferOptions{
               .stateful_arithmetic = true,
               .base_embed_value = 10.0f,
               .reverse_signature_map_order = true,
           });
  ASSERT_OK_AND_ASSIGN(CompiledModel model,
                       CompileTestCpuModel(env, flatbuffer));

  FakeMelStage mel_stage;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CausalAudioEncoderStage> stage,
      CausalAudioEncoderStage::Create(cfg, &mel_stage, &model));

  // Each step `s = 0, 1, 2` advances:
  // conv1_mean = 1.0*s, conv2_mean = 2.0*s, cache_k_mean = 0.5*s,
  // cache_v_mean = 0.25*s, pos = 4*s => total state+pos offset = 7.75 * s.
  for (int s = 0; s < 3; ++s) {
    const float mel_val = static_cast<float>(s + 1);
    mel_stage.Push(VoxtralMelChunk{
        .mel_features = std::vector<float>(8, mel_val),
        .token_index = s,
        .is_last = (s == 2),
    });
    ASSERT_OK(stage->Schedule());
    ASSERT_OK_AND_ASSIGN(VoxtralAudioToken out, stage->GetOutput());
    EXPECT_EQ(out.token_index, s);
    EXPECT_EQ(out.is_last, (s == 2));
    const float expected = 10.0f + mel_val + 7.75f * static_cast<float>(s);
    ASSERT_EQ(out.embedding.size(), 4u);
    for (float v : out.embedding) {
      EXPECT_THAT(v, FloatNear(expected, 1e-4f));
    }
  }

  // Explicit `Reset()` zeros all ping-pong state buffers and resets `pos` to 0.
  stage->Reset();
  mel_stage.Push(VoxtralMelChunk{
      .mel_features = std::vector<float>(8, 2.0f),
      .token_index = 0,
      .is_last = false,
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(VoxtralAudioToken after_reset, stage->GetOutput());
  for (float v : after_reset.embedding) {
    EXPECT_THAT(v, FloatNear(12.0f, 1e-4f));
  }
}

TEST(CausalAudioEncoderStageTest,
     RejectsMissingEncodeSignatureAndShapeMismatch) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  Environment env = std::move(env_or.Value());
  FakeMelStage mel_stage;
  VoxtralRealtimeModelConfig cfg = BuildCompactTestConfig();
  cfg.n_mels = 4;
  cfg.mel_frames_per_token = 2;

  // 1. Model with only `serving_default` (missing `encode` signature).
  {
    const std::string wrong_sig = BuildMinimalTfliteModelBuffer(
        {
            {"mel", {1, 4, 2}, tflite::TensorType_FLOAT32},
            {"conv1_state", {1, 4, 2}, tflite::TensorType_FLOAT32},
            {"conv2_state", {1, 8, 1}, tflite::TensorType_FLOAT32},
            {"cache_k", {1, 4, 16, 4}, tflite::TensorType_FLOAT32},
            {"cache_v", {1, 4, 16, 4}, tflite::TensorType_FLOAT32},
            {"pos", {1}, tflite::TensorType_INT32},
        },
        {
            {"audio_embeds", {1, 1, 4}, tflite::TensorType_FLOAT32},
            {"conv1_state_out", {1, 4, 2}, tflite::TensorType_FLOAT32},
            {"conv2_state_out", {1, 8, 1}, tflite::TensorType_FLOAT32},
            {"cache_k_out", {1, 4, 16, 4}, tflite::TensorType_FLOAT32},
            {"cache_v_out", {1, 4, 16, 4}, tflite::TensorType_FLOAT32},
        });
    ASSERT_OK_AND_ASSIGN(CompiledModel model,
                         CompileTestCpuModel(env, wrong_sig));
    EXPECT_THAT(CausalAudioEncoderStage::Create(cfg, &mel_stage, &model),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 2. Model built for `encoder_sliding_window = 8` when config expects `16`.
  {
    VoxtralRealtimeModelConfig mismatched_cfg = cfg;
    mismatched_cfg.encoder_sliding_window = 8;
    const std::string bad_shape =
        BuildSyntheticVoxtralEncoderFlatBuffer(mismatched_cfg);
    ASSERT_OK_AND_ASSIGN(CompiledModel model,
                         CompileTestCpuModel(env, bad_shape));
    EXPECT_THAT(CausalAudioEncoderStage::Create(cfg, &mel_stage, &model),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

}  // namespace
}  // namespace litert::omni::speech2text
