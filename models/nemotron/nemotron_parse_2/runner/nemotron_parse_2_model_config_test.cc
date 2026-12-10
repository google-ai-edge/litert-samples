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

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"

#include <limits>

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2.pb.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"

namespace litert::omni::any2any::nemotron_parse_2 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

TEST(NemotronParse2ModelConfigTest, DefaultConfigIsValidAndComputesTokens) {
  NemotronParse2ModelConfig config;
  EXPECT_THAT(ValidateNemotronParse2ModelConfig(config), IsOk());
  EXPECT_EQ(config.num_encoder_tokens, 1281);
  EXPECT_EQ(ComputeExpectedEncoderTokens(1280, 1024, 16), 1281);
  EXPECT_EQ(ComputeExpectedEncoderTokens(2048, 1664, 16), 3329);
}

TEST(NemotronParse2ModelConfigTest,
     ComputeExpectedEncoderTokensHandlesNonPositiveAndOverflow) {
  constexpr int kMaxInt = std::numeric_limits<int>::max();
  EXPECT_EQ(ComputeExpectedEncoderTokens(0, 1024, 16), 0);
  EXPECT_EQ(ComputeExpectedEncoderTokens(1280, 0, 16), 0);
  EXPECT_EQ(ComputeExpectedEncoderTokens(1280, 1024, 0), 0);
  EXPECT_EQ(ComputeExpectedEncoderTokens(-16, 64, 16), 0);
  // `patch_size * 4` would overflow signed int32 without int64 arithmetic.
  EXPECT_EQ(ComputeExpectedEncoderTokens(1280, 1024, (kMaxInt / 4) + 1), 0);
  EXPECT_EQ(ComputeExpectedEncoderTokens(1280, 1024, 1 << 30), 0);
  // `(H / 1) * (W / 4) + 1` overflows int32.
  EXPECT_EQ(ComputeExpectedEncoderTokens(100000, 100000, 1), 0);
}

TEST(NemotronParse2ModelConfigTest,
     PopulateFromProtoOverridesFieldsAndRejectsOverflowingProtos) {
  constexpr int kMaxInt = std::numeric_limits<int>::max();

  lm::proto::NemotronParse2 valid_proto;
  valid_proto.set_image_height(2048);
  valid_proto.set_image_width(1664);
  valid_proto.set_patch_size(16);
  valid_proto.set_max_new_tokens(512);
  NemotronParse2ModelConfig config;
  PopulateNemotronParse2ConfigFromProto(valid_proto, config);
  EXPECT_EQ(config.num_encoder_tokens, 3329);
  EXPECT_EQ(config.max_new_tokens, 512);
  EXPECT_THAT(ValidateNemotronParse2ModelConfig(config), IsOk());

  // Malformed proto with `patch_size = 1 << 30` must not overflow or divide by
  // zero during population and must be rejected by validation.
  lm::proto::NemotronParse2 bad_patch_proto;
  bad_patch_proto.set_patch_size(1 << 30);
  NemotronParse2ModelConfig bad_patch_cfg;
  PopulateNemotronParse2ConfigFromProto(bad_patch_proto, bad_patch_cfg);
  EXPECT_EQ(bad_patch_cfg.num_encoder_tokens, 0);
  EXPECT_THAT(ValidateNemotronParse2ModelConfig(bad_patch_cfg),
              StatusIs(absl::StatusCode::kInvalidArgument));

  lm::proto::NemotronParse2 huge_dim_proto;
  huge_dim_proto.set_image_height(kMaxInt);
  huge_dim_proto.set_image_width(kMaxInt - 3);
  huge_dim_proto.set_patch_size(1);
  NemotronParse2ModelConfig huge_dim_cfg;
  PopulateNemotronParse2ConfigFromProto(huge_dim_proto, huge_dim_cfg);
  EXPECT_EQ(huge_dim_cfg.num_encoder_tokens, 0);
  EXPECT_THAT(ValidateNemotronParse2ModelConfig(huge_dim_cfg),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(NemotronParse2ModelConfigTest, RejectsOverflowingDimensionsAndBadValues) {
  constexpr int kMaxInt = std::numeric_limits<int>::max();

  {
    NemotronParse2ModelConfig cfg;
    cfg.patch_size = (kMaxInt / kNeckHorizontalStride) + 1;
    EXPECT_THAT(ValidateNemotronParse2ModelConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    NemotronParse2ModelConfig cfg;
    // Divisible by 16 and 64, but 3 * H * W > INT_MAX / sizeof(float).
    cfg.image_height = 16384;
    cfg.image_width = 16384;
    EXPECT_THAT(ValidateNemotronParse2ModelConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    NemotronParse2ModelConfig cfg;
    cfg.decoder_num_layers = (kMaxInt / 2) + 1;
    EXPECT_THAT(ValidateNemotronParse2ModelConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    NemotronParse2ModelConfig cfg;
    cfg.num_encoder_tokens = 1 << 20;
    cfg.hidden_size = 1 << 12;
    EXPECT_THAT(ValidateNemotronParse2ModelConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    NemotronParse2ModelConfig cfg;
    cfg.decoder_num_heads = kMaxInt;
    cfg.num_encoder_tokens = kMaxInt;
    cfg.decoder_head_dim = kMaxInt;
    EXPECT_THAT(ValidateNemotronParse2ModelConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    NemotronParse2ModelConfig cfg;
    cfg.decoder_num_heads = kMaxInt;
    cfg.max_cache_length = kMaxInt;
    cfg.decoder_head_dim = kMaxInt;
    EXPECT_THAT(ValidateNemotronParse2ModelConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    NemotronParse2ModelConfig cfg;
    cfg.vocab_size = (kMaxInt / 4) + 1;
    EXPECT_THAT(ValidateNemotronParse2ModelConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    NemotronParse2ModelConfig cfg;
    cfg.repetition_penalty = std::numeric_limits<float>::infinity();
    EXPECT_THAT(ValidateNemotronParse2ModelConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    NemotronParse2ModelConfig cfg;
    cfg.default_prompt.clear();
    EXPECT_THAT(ValidateNemotronParse2ModelConfig(cfg),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    NemotronParse2ModelConfig cfg;
    cfg.generate_audio = true;
    EXPECT_THAT(ValidateNemotronParse2ModelConfig(cfg),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
  {
    NemotronParse2ModelConfig cfg;
    cfg.generate_image = true;
    EXPECT_THAT(ValidateNemotronParse2ModelConfig(cfg),
                StatusIs(absl::StatusCode::kUnimplemented));
  }
}

}  // namespace
}  // namespace litert::omni::any2any::nemotron_parse_2
