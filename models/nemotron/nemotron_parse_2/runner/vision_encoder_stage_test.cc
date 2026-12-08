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

#include "models/nemotron/nemotron_parse_2/runner/vision_encoder_stage.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/io_types.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "omni/base/stage.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"

namespace litert::omni::any2any::nemotron_parse_2 {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::FloatEq;

class FakeParsedRequestStage
    : public SingleThreadedStageWithDeque<ParsedDocumentRequest> {
 public:
  void Push(ParsedDocumentRequest req) { PushOutput(std::move(req)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

TEST(NemotronParse2VisionEncoderStageTest,
     RunsTwoShardPipelineAndReordersScrambledCrossKvOutputsByName) {
  const NemotronParse2ModelConfig cfg = BuildTestModelConfig();
  Expected<Environment> env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());

  const std::string stage0_buf =
      BuildMinimalTfliteModelBuffer({{std::string(kTensorPixelValues),
                                      {1, 3, cfg.image_height, cfg.image_width},
                                      tflite::TensorType_FLOAT32}},
                                    {{std::string(kTensorVitHiddenStates),
                                      {1, 5, 12},
                                      tflite::TensorType_FLOAT32}});
  const std::string stage1_buf = BuildMinimalTfliteModelBuffer(
      {{std::string(kTensorVitHiddenStates),
        {1, 5, 12},
        tflite::TensorType_FLOAT32}},
      {{std::string(kTensorEncoderHiddenStates),
        {1, cfg.num_encoder_tokens, cfg.hidden_size},
        tflite::TensorType_FLOAT32}});

  const size_t kv_elems = static_cast<size_t>(cfg.decoder_num_heads) *
                          cfg.num_encoder_tokens * cfg.decoder_head_dim;
  const std::vector<int32_t> kv_dims = {
      1, cfg.decoder_num_heads, cfg.num_encoder_tokens, cfg.decoder_head_dim};
  // Intentionally scramble signature output order to verify strict named tensor
  // lookup (`cross_v_1`, `cross_k_0`, `cross_v_0`, `cross_k_1`).
  const std::string proj_buf = BuildMinimalTfliteModelBuffer(
      {{std::string(kTensorEncoderHiddenStates),
        {1, cfg.num_encoder_tokens, cfg.hidden_size},
        tflite::TensorType_FLOAT32}},
      {
          {"cross_v_1", kv_dims, tflite::TensorType_FLOAT32,
           std::vector<float>(kv_elems, 40.0f)},
          {"cross_k_0", kv_dims, tflite::TensorType_FLOAT32,
           std::vector<float>(kv_elems, 10.0f)},
          {"cross_v_0", kv_dims, tflite::TensorType_FLOAT32,
           std::vector<float>(kv_elems, 20.0f)},
          {"cross_k_1", kv_dims, tflite::TensorType_FLOAT32,
           std::vector<float>(kv_elems, 30.0f)},
      });

  ASSERT_OK_AND_ASSIGN(CompiledModel stage0_model,
                       CompileTestCpuModel(*env, stage0_buf));
  ASSERT_OK_AND_ASSIGN(CompiledModel stage1_model,
                       CompileTestCpuModel(*env, stage1_buf));
  ASSERT_OK_AND_ASSIGN(CompiledModel proj_model,
                       CompileTestCpuModel(*env, proj_buf));

  FakeParsedRequestStage upstream;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<NemotronParse2VisionEncoderStage> stage,
      NemotronParse2VisionEncoderStage::Create(
          &upstream, &stage0_model, &stage1_model, &proj_model, cfg));

  upstream.Push(ParsedDocumentRequest{
      .pixel_values = std::vector<float>(3u * 32u * 64u, 0.25f),
      .prompt_token_ids = {2, 0, 5, 6, 4, 7},
  });
  ASSERT_TRUE(stage->NeedSchedule());
  ASSERT_OK(stage->Schedule());
  ASSERT_TRUE(stage->HasOutput());
  ASSERT_OK_AND_ASSIGN(EncodedDocumentFeatures out, stage->GetOutput());

  EXPECT_THAT(out.prompt_token_ids, ElementsAre(2, 0, 5, 6, 4, 7));
  ASSERT_EQ(out.cross_kv_buffers.size(), 4u);

  const float expected_vals[4] = {10.0f, 20.0f, 30.0f, 40.0f};
  for (size_t i = 0; i < 4; ++i) {
    std::vector<float> host(kv_elems, 0.0f);
    ASSERT_TRUE(
        out.cross_kv_buffers[i].Read<float>(absl::MakeSpan(host)).HasValue());
    EXPECT_THAT(host[0], FloatEq(expected_vals[i]));
    EXPECT_THAT(host.back(), FloatEq(expected_vals[i]));
  }
}

TEST(NemotronParse2VisionEncoderStageTest,
     RunsSingleShardVisionEncoderAndRejectsMisnamedOrMisshapenTensors) {
  const NemotronParse2ModelConfig cfg = BuildTestModelConfig();
  Expected<Environment> env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());

  const std::string single_vision_buf = BuildMinimalTfliteModelBuffer(
      {{std::string(kTensorPixelValues),
        {1, 3, cfg.image_height, cfg.image_width},
        tflite::TensorType_FLOAT32}},
      {{std::string(kTensorEncoderHiddenStates),
        {1, cfg.num_encoder_tokens, cfg.hidden_size},
        tflite::TensorType_FLOAT32}});

  const std::vector<int32_t> kv_dims = {
      1, cfg.decoder_num_heads, cfg.num_encoder_tokens, cfg.decoder_head_dim};
  const std::string proj_buf = BuildMinimalTfliteModelBuffer(
      {{std::string(kTensorEncoderHiddenStates),
        {1, cfg.num_encoder_tokens, cfg.hidden_size},
        tflite::TensorType_FLOAT32}},
      {
          {"cross_k_0", kv_dims, tflite::TensorType_FLOAT32},
          {"cross_v_0", kv_dims, tflite::TensorType_FLOAT32},
          {"cross_k_1", kv_dims, tflite::TensorType_FLOAT32},
          {"cross_v_1", kv_dims, tflite::TensorType_FLOAT32},
      });

  ASSERT_OK_AND_ASSIGN(CompiledModel single_vision_model,
                       CompileTestCpuModel(*env, single_vision_buf));
  ASSERT_OK_AND_ASSIGN(CompiledModel proj_model,
                       CompileTestCpuModel(*env, proj_buf));

  FakeParsedRequestStage upstream;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<NemotronParse2VisionEncoderStage> stage,
                       NemotronParse2VisionEncoderStage::Create(
                           &upstream, &single_vision_model,
                           /*stage1_model=*/nullptr, &proj_model, cfg));

  upstream.Push(ParsedDocumentRequest{
      .pixel_values = std::vector<float>(3u * 32u * 64u, 0.5f),
      .prompt_token_ids = {2, 0, 9},
  });
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(EncodedDocumentFeatures out, stage->GetOutput());
  EXPECT_EQ(out.cross_kv_buffers.size(), 4u);

  // Misnamed vision input tensor -> `kNotFound`.
  const std::string bad_name_buf = BuildMinimalTfliteModelBuffer(
      {{"wrong_pixel_input",
        {1, 3, cfg.image_height, cfg.image_width},
        tflite::TensorType_FLOAT32}},
      {{std::string(kTensorEncoderHiddenStates),
        {1, cfg.num_encoder_tokens, cfg.hidden_size},
        tflite::TensorType_FLOAT32}});
  ASSERT_OK_AND_ASSIGN(CompiledModel bad_name_model,
                       CompileTestCpuModel(*env, bad_name_buf));
  EXPECT_THAT(NemotronParse2VisionEncoderStage::Create(
                  &upstream, &bad_name_model, /*stage1_model=*/nullptr,
                  &proj_model, cfg),
              StatusIs(absl::StatusCode::kNotFound));

  // Mismatched encoder token count -> `kInvalidArgument`.
  NemotronParse2ModelConfig wrong_shape_cfg = cfg;
  wrong_shape_cfg.num_encoder_tokens = 99;
  EXPECT_THAT(NemotronParse2VisionEncoderStage::Create(
                  &upstream, &single_vision_model, /*stage1_model=*/nullptr,
                  &proj_model, wrong_shape_cfg),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::any2any::nemotron_parse_2
