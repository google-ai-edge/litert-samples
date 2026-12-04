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

#include "models/openbmb/voxcpm/runner/latent_generator_stage.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <random>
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
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/mock_litert_runner.h"
#include "omni/base/stage.h"
#include "omni/testing/test_bundle_utils.h"
#include "omni/utils/diffusion_utils.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK
#include "tflite/schema/schema_generated.h"

namespace litert::omni::tts::voxcpm {

class LatentGeneratorStageTestPeer {
 public:
  static std::vector<float> BuildSwayTimeSchedule(int num_timesteps,
                                                  float sway_coef) {
    return LatentGeneratorStage::BuildSwayTimeSchedule(num_timesteps,
                                                       sway_coef);
  }
  static std::vector<float> SampleDeterministicGaussian(size_t count,
                                                        std::mt19937_64& rng) {
    return LatentGeneratorStage::SampleDeterministicGaussian(count, rng);
  }
};

namespace {

using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::NiceMock;

class StubPromptSource : public SingleThreadedStageWithDeque<TextPrompt> {
 public:
  void Push(TextPrompt prompt) { PushOutput(std::move(prompt)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

struct MockBufferSpec {
  Dimensions dims;
  bool is_int32 = false;
};

absl::StatusOr<std::vector<TensorBuffer>> CreateMockBuffers(
    absl::Span<const MockBufferSpec> specs) {
  std::vector<TensorBuffer> bufs;
  bufs.reserve(specs.size());
  for (const MockBufferSpec& spec : specs) {
    if (spec.is_int32) {
      LITERT_ASSIGN_OR_RETURN(
          TensorBuffer b,
          support::CreateTensorBuffer<int32_t>(Dimensions(spec.dims)));
      bufs.push_back(std::move(b));
    } else {
      LITERT_ASSIGN_OR_RETURN(
          TensorBuffer b,
          support::CreateTensorBuffer<float>(Dimensions(spec.dims)));
      bufs.push_back(std::move(b));
    }
  }
  return bufs;
}

using MockRunFn = std::function<absl::Status(absl::Span<const TensorBuffer>,
                                             absl::Span<const TensorBuffer>)>;

void BindMockSignature(MockLiteRtRunner& runner, absl::string_view sig,
                       std::vector<MockBufferSpec> in_specs,
                       std::vector<MockBufferSpec> out_specs,
                       MockRunFn run_fn = nullptr) {
  ON_CALL(runner, CreateInputBuffers(sig))
      .WillByDefault([in_specs = std::move(in_specs)](absl::string_view) {
        return CreateMockBuffers(in_specs);
      });
  ON_CALL(runner, CreateOutputBuffers(sig))
      .WillByDefault([out_specs = std::move(out_specs)](absl::string_view) {
        return CreateMockBuffers(out_specs);
      });
  if (run_fn != nullptr) {
    ON_CALL(runner, Run(sig, _, _))
        .WillByDefault([run_fn = std::move(run_fn)](
                           absl::string_view,
                           absl::Span<const TensorBuffer> inputs,
                           absl::Span<const TensorBuffer> outputs) {
          return run_fn(inputs, outputs);
        });
  }
}

struct RecordedCalls {
  std::vector<std::vector<int32_t>> tslm_prefill_positions;
  std::vector<int32_t> tslm_decode_positions;
  std::vector<float> tslm_decode_fsq;
  std::vector<float> tslm_prefill_k_in_first;
  std::vector<float> tslm_prefill_v_in_first;
  std::vector<float> tslm_decode_k_in_first;
  std::vector<float> tslm_decode_v_in_first;
  std::vector<std::vector<int32_t>> ralm_prefill_positions;
  std::vector<int32_t> ralm_decode_positions;
  std::vector<std::vector<float>> ralm_decode_embeds;
  std::vector<float> ralm_prefill_k_in_first;
  std::vector<float> ralm_prefill_v_in_first;
  std::vector<float> ralm_decode_k_in_first;
  std::vector<float> ralm_decode_v_in_first;
  std::vector<std::vector<float>> loc_enc_inputs;
  std::vector<std::vector<float>> loc_dit_x;
  std::vector<std::vector<float>> loc_dit_mu;
  std::vector<std::vector<float>> loc_dit_t;
  std::vector<std::vector<float>> loc_dit_cond;
};

LatentGeneratorStage::Runners MakeRecordingMockRunners(
    const VoxCpmModelConfig& cfg, bool stop_head_fires,
    absl::Span<const float> dit_pos_vel, absl::Span<const float> dit_neg_vel,
    RecordedCalls& calls) {
  const int h = cfg.hidden_size;
  const int d = cfg.feat_dim;
  const int p = cfg.patch_size;
  const int t_p = cfg.prefill_chunk_size;
  const int c_max = cfg.max_cache_length;
  auto tslm_step = std::make_shared<int>(0);
  auto ralm_step = std::make_shared<int>(0);

  auto tslm = std::make_unique<NiceMock<MockLiteRtRunner>>();
  auto bind_tslm = [&](absl::string_view sig, int seq_len, bool is_prefill) {
    const Dimensions seq_shape =
        seq_len == 1 ? Dimensions{1} : Dimensions{1, seq_len};
    BindMockSignature(
        *tslm, sig,
        {{{1, seq_len, h}},
         {seq_shape, /*is_int32=*/true},
         {seq_shape},
         {{1, 2, c_max, 2}},
         {{1, 2, c_max, 2}}},
        {{{1, seq_len, h}},
         {{1, seq_len, h}},
         {{1, seq_len, 2}},
         {{1, 2, c_max, 2}},
         {{1, 2, c_max, 2}}},
        [&calls, tslm_step, h, seq_len, c_max, stop_head_fires, is_prefill](
            absl::Span<const TensorBuffer> inputs,
            absl::Span<const TensorBuffer> outputs) -> absl::Status {
          LITERT_ASSIGN_OR_RETURN(
              std::vector<int32_t> pos,
              support::CopyFromTensorBuffer<int32_t>(inputs[1]));
          LITERT_ASSIGN_OR_RETURN(
              std::vector<float> k_in,
              support::CopyFromTensorBuffer<float>(inputs[3]));
          LITERT_ASSIGN_OR_RETURN(
              std::vector<float> v_in,
              support::CopyFromTensorBuffer<float>(inputs[4]));
          if (is_prefill) {
            calls.tslm_prefill_positions.push_back(std::move(pos));
            calls.tslm_prefill_k_in_first.push_back(k_in[0]);
            calls.tslm_prefill_v_in_first.push_back(v_in[0]);
          } else {
            LITERT_ASSIGN_OR_RETURN(
                std::vector<float> fsq,
                support::CopyFromTensorBuffer<float>(inputs[2]));
            calls.tslm_decode_positions.push_back(pos[0]);
            calls.tslm_decode_fsq.push_back(fsq[0]);
            calls.tslm_decode_k_in_first.push_back(k_in[0]);
            calls.tslm_decode_v_in_first.push_back(v_in[0]);
          }

          std::vector<float> lm_h(static_cast<size_t>(seq_len) * h, 0.25f);
          std::vector<float> dit_c(static_cast<size_t>(seq_len) * h, 1.0f);
          std::vector<float> stop(static_cast<size_t>(seq_len) * 2, 0.0f);
          for (int i = 0; i < seq_len; ++i) {
            stop[static_cast<size_t>(i) * 2 + 0] =
                stop_head_fires ? -2.0f : 2.0f;
            stop[static_cast<size_t>(i) * 2 + 1] =
                stop_head_fires ? 2.0f : -2.0f;
          }
          const float tag = static_cast<float>(++(*tslm_step));
          std::vector<float> k_out(static_cast<size_t>(4) * c_max, tag);
          std::vector<float> v_out(static_cast<size_t>(4) * c_max, -tag);
          LITERT_RETURN_IF_ERROR(
              const_cast<TensorBuffer&>(outputs[0]).Write<float>(lm_h));
          LITERT_RETURN_IF_ERROR(
              const_cast<TensorBuffer&>(outputs[1]).Write<float>(dit_c));
          LITERT_RETURN_IF_ERROR(
              const_cast<TensorBuffer&>(outputs[2]).Write<float>(stop));
          LITERT_RETURN_IF_ERROR(
              const_cast<TensorBuffer&>(outputs[3]).Write<float>(k_out));
          LITERT_RETURN_IF_ERROR(
              const_cast<TensorBuffer&>(outputs[4]).Write<float>(v_out));
          return absl::OkStatus();
        });
  };
  bind_tslm(kSignatureDecode, /*seq_len=*/1, /*is_prefill=*/false);
  bind_tslm(kSignaturePrefill, /*seq_len=*/t_p, /*is_prefill=*/true);

  auto ralm = std::make_unique<NiceMock<MockLiteRtRunner>>();
  auto bind_ralm = [&](absl::string_view sig, int seq_len, bool is_prefill) {
    const Dimensions seq_shape =
        seq_len == 1 ? Dimensions{1} : Dimensions{1, seq_len};
    BindMockSignature(
        *ralm, sig,
        {{{1, seq_len, h}},
         {seq_shape, /*is_int32=*/true},
         {{1, 2, c_max, 2}},
         {{1, 2, c_max, 2}}},
        {{{1, seq_len, h}}, {{1, 2, c_max, 2}}, {{1, 2, c_max, 2}}},
        [&calls, ralm_step, h, seq_len, c_max, is_prefill](
            absl::Span<const TensorBuffer> inputs,
            absl::Span<const TensorBuffer> outputs) -> absl::Status {
          LITERT_ASSIGN_OR_RETURN(
              std::vector<int32_t> pos,
              support::CopyFromTensorBuffer<int32_t>(inputs[1]));
          LITERT_ASSIGN_OR_RETURN(
              std::vector<float> k_in,
              support::CopyFromTensorBuffer<float>(inputs[2]));
          LITERT_ASSIGN_OR_RETURN(
              std::vector<float> v_in,
              support::CopyFromTensorBuffer<float>(inputs[3]));
          if (is_prefill) {
            calls.ralm_prefill_positions.push_back(std::move(pos));
            calls.ralm_prefill_k_in_first.push_back(k_in[0]);
            calls.ralm_prefill_v_in_first.push_back(v_in[0]);
          } else {
            LITERT_ASSIGN_OR_RETURN(
                std::vector<float> emb,
                support::CopyFromTensorBuffer<float>(inputs[0]));
            calls.ralm_decode_embeds.push_back(std::move(emb));
            calls.ralm_decode_positions.push_back(pos[0]);
            calls.ralm_decode_k_in_first.push_back(k_in[0]);
            calls.ralm_decode_v_in_first.push_back(v_in[0]);
          }

          const float tag = static_cast<float>(++(*ralm_step));
          std::vector<float> dit_c(static_cast<size_t>(seq_len) * h, 0.5f);
          std::vector<float> k_out(static_cast<size_t>(4) * c_max, tag);
          std::vector<float> v_out(static_cast<size_t>(4) * c_max, -tag);
          LITERT_RETURN_IF_ERROR(
              const_cast<TensorBuffer&>(outputs[0]).Write<float>(dit_c));
          LITERT_RETURN_IF_ERROR(
              const_cast<TensorBuffer&>(outputs[1]).Write<float>(k_out));
          LITERT_RETURN_IF_ERROR(
              const_cast<TensorBuffer&>(outputs[2]).Write<float>(v_out));
          return absl::OkStatus();
        });
  };
  bind_ralm(kSignatureDecode, /*seq_len=*/1, /*is_prefill=*/false);
  bind_ralm(kSignaturePrefill, /*seq_len=*/t_p, /*is_prefill=*/true);

  auto loc_enc = std::make_unique<NiceMock<MockLiteRtRunner>>();
  BindMockSignature(
      *loc_enc, "", {{{1, p, d}}}, {{{1, 1, h}}},
      [&calls, h](absl::Span<const TensorBuffer> inputs,
                  absl::Span<const TensorBuffer> outputs) -> absl::Status {
        LITERT_ASSIGN_OR_RETURN(
            std::vector<float> feat,
            support::CopyFromTensorBuffer<float>(inputs[0]));
        calls.loc_enc_inputs.push_back(std::move(feat));
        std::vector<float> emb(static_cast<size_t>(h), 0.75f);
        LITERT_RETURN_IF_ERROR(
            const_cast<TensorBuffer&>(outputs[0]).Write<float>(emb));
        return absl::OkStatus();
      });

  std::vector<float> vel(static_cast<size_t>(2) * d * p, 0.0f);
  for (size_t i = 0; i < dit_pos_vel.size(); ++i) {
    vel[i] = dit_pos_vel[i];
  }
  for (size_t i = 0; i < dit_neg_vel.size(); ++i) {
    vel[static_cast<size_t>(d) * p + i] = dit_neg_vel[i];
  }
  auto loc_dit = std::make_unique<NiceMock<MockLiteRtRunner>>();
  BindMockSignature(
      *loc_dit, "", {{{2, d, p}}, {{2, h}}, {{2}}, {{2, d, p}}}, {{{2, d, p}}},
      [&calls, vel](absl::Span<const TensorBuffer> inputs,
                    absl::Span<const TensorBuffer> outputs) -> absl::Status {
        LITERT_ASSIGN_OR_RETURN(
            std::vector<float> x,
            support::CopyFromTensorBuffer<float>(inputs[0]));
        LITERT_ASSIGN_OR_RETURN(
            std::vector<float> mu,
            support::CopyFromTensorBuffer<float>(inputs[1]));
        LITERT_ASSIGN_OR_RETURN(
            std::vector<float> t,
            support::CopyFromTensorBuffer<float>(inputs[2]));
        LITERT_ASSIGN_OR_RETURN(
            std::vector<float> cond,
            support::CopyFromTensorBuffer<float>(inputs[3]));
        calls.loc_dit_x.push_back(std::move(x));
        calls.loc_dit_mu.push_back(std::move(mu));
        calls.loc_dit_t.push_back(std::move(t));
        calls.loc_dit_cond.push_back(std::move(cond));
        LITERT_RETURN_IF_ERROR(
            const_cast<TensorBuffer&>(outputs[0]).Write<float>(vel));
        return absl::OkStatus();
      });

  return LatentGeneratorStage::Runners{
      .tslm = std::move(tslm),
      .ralm = std::move(ralm),
      .loc_enc = std::move(loc_enc),
      .loc_dit = std::move(loc_dit),
  };
}

TEST(UnifiedCfmMathTest, SwayTimeScheduleMatchesExactFormula) {
  const std::vector<float> linear =
      LatentGeneratorStageTestPeer::BuildSwayTimeSchedule(
          /*num_timesteps=*/4, /*sway_coef=*/0.0f);
  ASSERT_EQ(linear.size(), 5u);
  EXPECT_THAT(linear[0], FloatNear(1.0f, 1e-6f));
  EXPECT_THAT(linear[1], FloatNear(0.75f, 1e-6f));
  EXPECT_THAT(linear[2], FloatNear(0.5f, 1e-6f));
  EXPECT_THAT(linear[3], FloatNear(0.25f, 1e-6f));
  EXPECT_THAT(linear[4], FloatNear(0.0f, 1e-6f));

  const std::vector<float> swayed =
      LatentGeneratorStageTestPeer::BuildSwayTimeSchedule(
          /*num_timesteps=*/4, /*sway_coef=*/1.0f);
  ASSERT_EQ(swayed.size(), 5u);
  EXPECT_THAT(swayed[0], FloatNear(1.0f, 1e-6f));
  EXPECT_THAT(swayed[4], FloatNear(0.0f, 1e-6f));
  const double mid_expected =
      0.5 + 1.0 * (std::cos(std::numbers::pi * 0.25) - 1.0 + 0.5);
  EXPECT_THAT(swayed[2], FloatNear(static_cast<float>(mid_expected), 1e-6f));
}

TEST(UnifiedCfmMathTest, SwayTimeScheduleHandlesInvalidAndLargeTimesteps) {
  EXPECT_TRUE(LatentGeneratorStageTestPeer::BuildSwayTimeSchedule(
                  /*num_timesteps=*/0, /*sway_coef=*/1.0f)
                  .empty());
  EXPECT_TRUE(LatentGeneratorStageTestPeer::BuildSwayTimeSchedule(
                  /*num_timesteps=*/-5, /*sway_coef=*/1.0f)
                  .empty());

  const std::vector<float> capped =
      LatentGeneratorStageTestPeer::BuildSwayTimeSchedule(
          std::numeric_limits<int>::max(), /*sway_coef=*/0.0f);
  ASSERT_EQ(capped.size(), static_cast<size_t>(kMaxCfmNumTimesteps) + 1);
  EXPECT_THAT(capped.front(), FloatNear(1.0f, 1e-6f));
  EXPECT_THAT(capped.back(), FloatNear(0.0f, 1e-6f));
}

TEST(UnifiedCfmMathTest, CfgZeroStarScaleAndInitStepsMatchUpstream) {
  EXPECT_THAT(ComputeCfgZeroStarScale({2.0f, 4.0f}, {1.0f, 2.0f}),
              FloatNear(2.0f, 1e-6f));
  EXPECT_THAT(ComputeCfgZeroStarScale({1.0f, 2.0f}, {0.0f, 0.0f}),
              FloatNear(0.0f, 1e-6f));
  EXPECT_EQ(ComputeCfgZeroInitSteps(10), 1);
  EXPECT_EQ(ComputeCfgZeroInitSteps(50), 2);
}

TEST(UnifiedCfmMathTest, DeterministicGaussianIsReproducible) {
  std::mt19937_64 rng_a(12345);
  std::mt19937_64 rng_b(12345);
  std::mt19937_64 rng_c(99999);
  const std::vector<float> a =
      LatentGeneratorStageTestPeer::SampleDeterministicGaussian(17, rng_a);
  const std::vector<float> b =
      LatentGeneratorStageTestPeer::SampleDeterministicGaussian(17, rng_b);
  const std::vector<float> c =
      LatentGeneratorStageTestPeer::SampleDeterministicGaussian(17, rng_c);
  EXPECT_EQ(a, b);
  EXPECT_NE(a, c);
  for (float v : a) {
    EXPECT_TRUE(std::isfinite(v));
  }
}

TEST(LatentGeneratorStageTest,
     VerifiesChunkedPrefillCfgZeroStarEulerLoopStopHeadAndKvReset) {
  VoxCpmModelConfig cfg = MakeSmallVoxCpmModelConfig();
  cfg.hidden_size = 2;
  cfg.feat_dim = 2;
  cfg.patch_size = 2;
  cfg.prefill_chunk_size = 4;
  cfg.max_cache_length = 32;
  cfg.min_patches = 2;
  cfg.max_patches = 10;
  cfg.cfm_num_timesteps = 4;
  cfg.cfm_cfg_value = 2.0f;
  cfg.cfm_sway_coef = 0.0f;  // Linear schedule: dt = 0.25 per step.
  cfg.use_cfg_zero_star = true;
  cfg.default_seed = 7;

  // pos = [2, 2, 2, 2], neg = [1, 1, 1, 1] -> st_star = 2.0
  // dphi_dt = neg*2 + 2*(pos - neg*2) = 2.0 on every active step.
  // With n=4 and zero_init_steps=1, step 0 is skipped (dt=0.25) and steps 1..3
  // integrate 3 * 0.25 * 2.0 = 1.5 subtracted from initial noise x0.
  const std::vector<float> pos_vel(4, 2.0f);
  const std::vector<float> neg_vel(4, 1.0f);
  RecordedCalls calls;
  StubPromptSource prompt_source;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LatentGeneratorStage> stage,
      LatentGeneratorStage::Create(
          &prompt_source, cfg,
          MakeRecordingMockRunners(cfg, /*stop_head_fires=*/true, pos_vel,
                                   neg_vel, calls)));

  // Utterance 1: 5 tokens => 1 full prefill chunk [0..3] + 1 decode tail [4].
  prompt_source.Push(TextPrompt{
      .token_ids = {1, 2, 3, 4, 15},
      .embeddings = std::vector<float>(10, 0.1f),
      .hidden_size = 2,
  });

  std::mt19937_64 expected_rng(cfg.default_seed);
  const std::vector<float> x0_patch0 =
      LatentGeneratorStageTestPeer::SampleDeterministicGaussian(4,
                                                                expected_rng);

  // Stop head always fires, `min_patches = 2` -> emits steps 0, 1, 2, 3.
  std::vector<LatentPatch> patches;
  while (stage->NeedSchedule()) {
    ASSERT_OK(stage->Schedule());
    ASSERT_OK_AND_ASSIGN(LatentPatch patch, stage->GetOutput());
    patches.push_back(std::move(patch));
  }
  ASSERT_EQ(patches.size(), 4u);
  EXPECT_FALSE(patches[0].is_last_patch);
  EXPECT_FALSE(patches[1].is_last_patch);
  EXPECT_FALSE(patches[2].is_last_patch);
  EXPECT_TRUE(patches[3].is_last_patch);

  for (size_t i = 0; i < 4; ++i) {
    EXPECT_THAT(patches[0].latents[i], FloatNear(x0_patch0[i] - 1.5f, 1e-5f));
  }

  ASSERT_EQ(calls.tslm_prefill_positions.size(), 1u);
  EXPECT_THAT(calls.tslm_prefill_positions[0], ElementsAre(0, 1, 2, 3));
  EXPECT_THAT(calls.tslm_decode_positions, ElementsAre(4, 5, 6, 7));
  EXPECT_THAT(calls.tslm_decode_fsq, ElementsAre(0.0f, 1.0f, 1.0f, 1.0f));
  ASSERT_EQ(calls.ralm_prefill_positions.size(), 1u);
  EXPECT_THAT(calls.ralm_prefill_positions[0], ElementsAre(0, 1, 2, 3));
  EXPECT_THAT(calls.ralm_decode_positions, ElementsAre(4, 5, 6, 7));

  EXPECT_THAT(calls.tslm_prefill_k_in_first, ElementsAre(0.0f));
  EXPECT_THAT(calls.tslm_prefill_v_in_first, ElementsAre(0.0f));
  EXPECT_THAT(calls.tslm_decode_k_in_first,
              ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
  EXPECT_THAT(calls.tslm_decode_v_in_first,
              ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
  EXPECT_THAT(calls.ralm_prefill_k_in_first, ElementsAre(0.0f));
  EXPECT_THAT(calls.ralm_prefill_v_in_first, ElementsAre(0.0f));
  EXPECT_THAT(calls.ralm_decode_k_in_first,
              ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
  EXPECT_THAT(calls.ralm_decode_v_in_first,
              ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));

  ASSERT_EQ(calls.ralm_decode_embeds.size(), 4u);
  EXPECT_THAT(calls.ralm_decode_embeds[0], ElementsAre(0.25f, 0.25f));
  for (size_t k = 1; k < 4u; ++k) {
    EXPECT_THAT(calls.ralm_decode_embeds[k], ElementsAre(1.0f, 1.0f));
  }

  const std::vector<float> expected_t =
      LatentGeneratorStageTestPeer::BuildSwayTimeSchedule(cfg.cfm_num_timesteps,
                                                          cfg.cfm_sway_coef);
  ASSERT_EQ(calls.loc_dit_t.size(), 12u);
  for (size_t patch_idx = 0; patch_idx < 4u; ++patch_idx) {
    for (size_t active_step = 0; active_step < 3u; ++active_step) {
      const size_t call_idx = patch_idx * 3u + active_step;
      const float t_val = expected_t[active_step + 1];
      EXPECT_THAT(
          calls.loc_dit_t[call_idx],
          ElementsAre(FloatNear(t_val, 1e-6f), FloatNear(t_val, 1e-6f)));
      EXPECT_THAT(calls.loc_dit_mu[call_idx],
                  ElementsAre(1.5f, 1.5f, 0.0f, 0.0f));
      ASSERT_EQ(calls.loc_dit_x[call_idx].size(), 8u);
      ASSERT_EQ(calls.loc_dit_cond[call_idx].size(), 8u);
      for (size_t i = 0; i < 4u; ++i) {
        EXPECT_FLOAT_EQ(calls.loc_dit_x[call_idx][i],
                        calls.loc_dit_x[call_idx][4u + i]);
        const float expected_cond =
            patch_idx == 0 ? 0.0f : patches[patch_idx - 1].latents[i];
        EXPECT_THAT(calls.loc_dit_cond[call_idx][i],
                    FloatNear(expected_cond, 1e-6f));
        EXPECT_THAT(calls.loc_dit_cond[call_idx][4u + i],
                    FloatNear(expected_cond, 1e-6f));
      }
    }
  }
  for (size_t i = 0; i < 4u; ++i) {
    EXPECT_THAT(calls.loc_dit_x[0][i], FloatNear(x0_patch0[i], 1e-6f));
    EXPECT_THAT(calls.loc_dit_x[0][4u + i], FloatNear(x0_patch0[i], 1e-6f));
  }

  ASSERT_EQ(calls.loc_enc_inputs.size(), 3u);
  EXPECT_THAT(calls.loc_enc_inputs[0][0],
              FloatNear(patches[0].latents[0], 1e-6f));
  EXPECT_THAT(calls.loc_enc_inputs[0][1],
              FloatNear(patches[0].latents[2], 1e-6f));
  EXPECT_THAT(calls.loc_enc_inputs[0][2],
              FloatNear(patches[0].latents[1], 1e-6f));
  EXPECT_THAT(calls.loc_enc_inputs[0][3],
              FloatNear(patches[0].latents[3], 1e-6f));

  // Utterance 2 (4 tokens) must reset TSLM and RALM KV caches back to 0.
  prompt_source.Push(TextPrompt{
      .token_ids = {1, 2, 3, 15},
      .embeddings = std::vector<float>(8, 0.1f),
      .hidden_size = 2,
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_EQ(calls.tslm_prefill_k_in_first.size(), 2u);
  EXPECT_FLOAT_EQ(calls.tslm_prefill_k_in_first[1], 0.0f);
  EXPECT_FLOAT_EQ(calls.tslm_prefill_v_in_first[1], 0.0f);
  ASSERT_EQ(calls.ralm_prefill_k_in_first.size(), 2u);
  EXPECT_FLOAT_EQ(calls.ralm_prefill_k_in_first[1], 0.0f);
  EXPECT_FLOAT_EQ(calls.ralm_prefill_v_in_first[1], 0.0f);
  EXPECT_THAT(calls.tslm_prefill_positions[1], ElementsAre(0, 1, 2, 3));
}

TEST(LatentGeneratorStageTest,
     StandardCfgWithSwayScheduleRunsAllTimestepsAndRespectsMaxPatches) {
  VoxCpmModelConfig cfg = MakeSmallVoxCpmModelConfig();
  cfg.hidden_size = 2;
  cfg.feat_dim = 2;
  cfg.patch_size = 2;
  cfg.prefill_chunk_size = 4;
  cfg.min_patches = 0;
  cfg.max_patches = 2;
  cfg.cfm_num_timesteps = 4;
  cfg.cfm_cfg_value = 3.0f;
  cfg.cfm_sway_coef = 1.0f;
  cfg.use_cfg_zero_star = false;
  cfg.default_seed = 42;

  const std::vector<float> pos_vel(4, 2.0f);
  const std::vector<float> neg_vel(4, 1.0f);
  RecordedCalls calls;
  StubPromptSource prompt_source;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LatentGeneratorStage> stage,
      LatentGeneratorStage::Create(
          &prompt_source, cfg,
          MakeRecordingMockRunners(cfg, /*stop_head_fires=*/false, pos_vel,
                                   neg_vel, calls)));

  prompt_source.Push(TextPrompt{
      .token_ids = {1, 15},
      .embeddings = std::vector<float>(4, 0.1f),
      .hidden_size = 2,
  });

  std::mt19937_64 expected_rng(cfg.default_seed);
  const std::vector<float> x0 =
      LatentGeneratorStageTestPeer::SampleDeterministicGaussian(4,
                                                                expected_rng);

  std::vector<LatentPatch> patches;
  while (stage->NeedSchedule()) {
    ASSERT_OK(stage->Schedule());
    ASSERT_OK_AND_ASSIGN(LatentPatch patch, stage->GetOutput());
    patches.push_back(std::move(patch));
  }
  ASSERT_EQ(patches.size(), 2u);
  EXPECT_FALSE(patches[0].is_last_patch);
  EXPECT_TRUE(patches[1].is_last_patch);

  const std::vector<float> expected_sway_t =
      LatentGeneratorStageTestPeer::BuildSwayTimeSchedule(cfg.cfm_num_timesteps,
                                                          cfg.cfm_sway_coef);
  ASSERT_EQ(calls.loc_dit_t.size(), 8u);
  for (size_t k = 0; k < 8u; ++k) {
    const float t_val = expected_sway_t[k % 4u];
    EXPECT_THAT(calls.loc_dit_t[k],
                ElementsAre(FloatNear(t_val, 1e-6f), FloatNear(t_val, 1e-6f)));
  }
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_THAT(patches[0].latents[i], FloatNear(x0[i] - 4.0f, 1e-5f));
  }
}

TEST(LatentGeneratorStageTest, EnforcesUpstreamRunawayCapAndKvCacheLimit) {
  // 1. Upstream per-utterance runaway cap: `min(target_text_len * 6 + 10,
  // max_patches)` => 16 patches for 1 text token + `<|audio_start|>`.
  {
    VoxCpmModelConfig cfg = MakeSmallVoxCpmModelConfig();
    cfg.hidden_size = 2;
    cfg.feat_dim = 2;
    cfg.patch_size = 2;
    cfg.prefill_chunk_size = 4;
    cfg.max_cache_length = 64;
    cfg.min_patches = 2;
    cfg.max_patches = 100;
    cfg.cfm_num_timesteps = 2;

    const std::vector<float> zero_vel(4, 0.0f);
    RecordedCalls calls;
    StubPromptSource prompt_source;
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LatentGeneratorStage> stage,
        LatentGeneratorStage::Create(
            &prompt_source, cfg,
            MakeRecordingMockRunners(cfg, /*stop_head_fires=*/false, zero_vel,
                                     zero_vel, calls)));
    prompt_source.Push(TextPrompt{
        .token_ids = {1, 15},
        .embeddings = std::vector<float>(4, 0.1f),
        .hidden_size = 2,
    });

    std::vector<LatentPatch> patches;
    while (stage->NeedSchedule()) {
      ASSERT_OK(stage->Schedule());
      ASSERT_OK_AND_ASSIGN(LatentPatch patch, stage->GetOutput());
      patches.push_back(std::move(patch));
    }
    ASSERT_EQ(patches.size(), 16u);
    for (size_t i = 0; i + 1 < patches.size(); ++i) {
      EXPECT_FALSE(patches[i].is_last_patch);
    }
    EXPECT_TRUE(patches.back().is_last_patch);
  }

  // 2. KV-cache limit termination: prompt length 3 with `max_cache_length = 5`
  // stops cleanly after 3 patches without writing past slot 4.
  {
    VoxCpmModelConfig cfg = MakeSmallVoxCpmModelConfig();
    cfg.hidden_size = 2;
    cfg.feat_dim = 2;
    cfg.patch_size = 2;
    cfg.prefill_chunk_size = 4;
    cfg.max_cache_length = 5;
    cfg.min_patches = 2;
    cfg.max_patches = 50;
    cfg.cfm_num_timesteps = 2;

    const std::vector<float> zero_vel(4, 0.0f);
    RecordedCalls calls;
    StubPromptSource prompt_source;
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<LatentGeneratorStage> stage,
        LatentGeneratorStage::Create(
            &prompt_source, cfg,
            MakeRecordingMockRunners(cfg, /*stop_head_fires=*/false, zero_vel,
                                     zero_vel, calls)));
    prompt_source.Push(TextPrompt{
        .token_ids = {1, 2, 15},
        .embeddings = std::vector<float>(6, 0.1f),
        .hidden_size = 2,
    });

    std::vector<LatentPatch> patches;
    while (stage->NeedSchedule()) {
      ASSERT_OK(stage->Schedule());
      ASSERT_OK_AND_ASSIGN(LatentPatch patch, stage->GetOutput());
      patches.push_back(std::move(patch));
    }
    ASSERT_EQ(patches.size(), 3u);
    EXPECT_FALSE(patches[0].is_last_patch);
    EXPECT_FALSE(patches[1].is_last_patch);
    EXPECT_TRUE(patches[2].is_last_patch);
    EXPECT_THAT(calls.tslm_decode_positions, ElementsAre(0, 1, 2, 3, 4));
    EXPECT_THAT(calls.ralm_decode_positions, ElementsAre(0, 1, 2, 3, 4));
  }
}

TEST(LatentGeneratorStageTest, RunsEndToEndWithRealCompiledModels) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  Environment env = std::move(*env_or);

  const VoxCpmTestBundleOptions opts;
  const VoxCpmModelConfig cfg = MakeSmallVoxCpmModelConfig(opts);
  const int h = cfg.hidden_size;
  const int d = cfg.feat_dim;
  const int p = cfg.patch_size;

  const std::string tslm_buf = BuildTslmTestModelBuffer(opts);
  const std::string ralm_buf = BuildRalmTestModelBuffer(opts);
  const std::string loc_enc_buf = BuildMinimalTfliteModelBuffer(
      {{"feat", {1, p, d}, tflite::TensorType_FLOAT32}},
      {{"curr_embed", {1, 1, h}, tflite::TensorType_FLOAT32}});
  const std::string loc_dit_buf = BuildMinimalTfliteModelBuffer(
      {{"x", {2, d, p}, tflite::TensorType_FLOAT32},
       {"mu", {2, h}, tflite::TensorType_FLOAT32},
       {"t", {2}, tflite::TensorType_FLOAT32},
       {"cond", {2, d, p}, tflite::TensorType_FLOAT32}},
      {{"velocity", {2, d, p}, tflite::TensorType_FLOAT32}});

  ASSERT_OK_AND_ASSIGN(CompiledModel tslm_cm,
                       CompileTestCpuModel(env, tslm_buf));
  ASSERT_OK_AND_ASSIGN(CompiledModel ralm_cm,
                       CompileTestCpuModel(env, ralm_buf));
  ASSERT_OK_AND_ASSIGN(CompiledModel loc_enc_cm,
                       CompileTestCpuModel(env, loc_enc_buf));
  ASSERT_OK_AND_ASSIGN(CompiledModel loc_dit_cm,
                       CompileTestCpuModel(env, loc_dit_buf));

  StubPromptSource prompt_source;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LatentGeneratorStage> stage,
      LatentGeneratorStage::Create(
          &prompt_source, cfg,
          LatentGeneratorStage::Runners{
              .tslm = std::make_unique<LiteRtRunnerImpl>(&tslm_cm),
              .ralm = std::make_unique<LiteRtRunnerImpl>(&ralm_cm),
              .loc_enc = std::make_unique<LiteRtRunnerImpl>(&loc_enc_cm),
              .loc_dit = std::make_unique<LiteRtRunnerImpl>(&loc_dit_cm),
          }));

  prompt_source.Push(TextPrompt{
      .token_ids = {1, 2, 3, 4, 15},
      .embeddings = std::vector<float>(static_cast<size_t>(5) * h, 0.2f),
      .hidden_size = h,
  });

  int count = 0;
  bool saw_last = false;
  while (stage->NeedSchedule()) {
    ASSERT_OK(stage->Schedule());
    ASSERT_OK_AND_ASSIGN(LatentPatch patch, stage->GetOutput());
    EXPECT_EQ(patch.feat_dim, d);
    EXPECT_EQ(patch.patch_size, p);
    EXPECT_EQ(patch.latents.size(), static_cast<size_t>(d * p));
    saw_last = patch.is_last_patch;
    ++count;
  }
  EXPECT_EQ(count, cfg.min_patches + 2);
  EXPECT_TRUE(saw_last);
}

TEST(LatentGeneratorStageTest, RejectsInvalidConfigRunnersAndOversizedPrompts) {
  const VoxCpmModelConfig cfg = MakeSmallVoxCpmModelConfig();
  StubPromptSource prompt_source;

  EXPECT_THAT(LatentGeneratorStage::Create(&prompt_source, cfg,
                                           LatentGeneratorStage::Runners{}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  VoxCpmModelConfig bad_cfg = cfg;
  bad_cfg.cfm_num_timesteps = 0;
  EXPECT_THAT(LatentGeneratorStage::Create(&prompt_source, bad_cfg,
                                           LatentGeneratorStage::Runners{}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  bad_cfg.cfm_num_timesteps = kMaxCfmNumTimesteps + 1;
  EXPECT_THAT(LatentGeneratorStage::Create(&prompt_source, bad_cfg,
                                           LatentGeneratorStage::Runners{}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  bad_cfg.cfm_num_timesteps = std::numeric_limits<int>::max();
  EXPECT_THAT(LatentGeneratorStage::Create(&prompt_source, bad_cfg,
                                           LatentGeneratorStage::Runners{}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  VoxCpmModelConfig max_steps_cfg = cfg;
  max_steps_cfg.cfm_num_timesteps = kMaxCfmNumTimesteps;
  EXPECT_OK(ValidateVoxCpmModelConfig(max_steps_cfg));

  RecordedCalls calls;
  const std::vector<float> zero_vel(
      static_cast<size_t>(cfg.feat_dim) * cfg.patch_size, 0.0f);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LatentGeneratorStage> stage,
      LatentGeneratorStage::Create(
          &prompt_source, cfg,
          MakeRecordingMockRunners(cfg, true, zero_vel, zero_vel, calls)));

  // Prompt longer than `max_cache_length` rejected on Schedule().
  const int over_len = cfg.max_cache_length + 1;
  prompt_source.Push(TextPrompt{
      .token_ids = std::vector<int32_t>(static_cast<size_t>(over_len), 1),
      .embeddings = std::vector<float>(
          static_cast<size_t>(over_len) * cfg.hidden_size, 0.0f),
      .hidden_size = cfg.hidden_size,
  });
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInvalidArgument));

  // Non-rank-4 KV cache buffer must be rejected at Create() time.
  auto bad_tslm = std::make_unique<NiceMock<MockLiteRtRunner>>();
  BindMockSignature(*bad_tslm, kSignatureDecode,
                    {{{1, 1, cfg.hidden_size}},
                     {{1}, /*is_int32=*/true},
                     {{1}},
                     {{2, cfg.max_cache_length, 2}},
                     {{2, cfg.max_cache_length, 2}}},
                    {{{1, 1, cfg.hidden_size}},
                     {{1, 1, cfg.hidden_size}},
                     {{1, 1, 2}},
                     {{2, cfg.max_cache_length, 2}},
                     {{2, cfg.max_cache_length, 2}}});
  LatentGeneratorStage::Runners bad_kv_runners =
      MakeRecordingMockRunners(cfg, true, zero_vel, zero_vel, calls);
  bad_kv_runners.tslm = std::move(bad_tslm);
  LatentGeneratorStage::Signatures decode_only_sigs;
  decode_only_sigs.tslm_prefill = "";
  decode_only_sigs.ralm_prefill = "";
  EXPECT_THAT(
      LatentGeneratorStage::Create(&prompt_source, cfg,
                                   std::move(bad_kv_runners), decode_only_sigs),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::tts::voxcpm
