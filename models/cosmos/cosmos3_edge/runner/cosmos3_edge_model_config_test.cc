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

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"

#include <cstdint>
#include <limits>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge.pb.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::any2any {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

TEST(Cosmos3EdgeModelConfigTest, DefaultConfigValidatesAndMatchesHuggingFace) {
  Cosmos3EdgeModelConfig config;
  ASSERT_OK(ValidateCosmos3EdgeModelConfig(config));
  EXPECT_EQ(config.hidden_size, 2048);
  EXPECT_EQ(config.vocab_size, 131072);
  EXPECT_EQ(config.num_hidden_layers, 28);
  EXPECT_EQ(config.num_key_value_heads, 8);
  EXPECT_EQ(config.head_dim, 128);
  EXPECT_EQ(config.vision_grid_size(), 16);
  EXPECT_EQ(config.vision_raw_patches(), 256);
  EXPECT_EQ(config.vision_patch_dim(), 768);
  EXPECT_EQ(config.vision_llm_grid_size(), 8);
  EXPECT_EQ(config.num_vision_tokens(), 64);
  EXPECT_EQ(config.gen_latent_size(), 16);
  EXPECT_EQ(config.gen_patch_grid_size(), 8);
  EXPECT_EQ(config.num_gen_tokens(), 64);
  EXPECT_EQ(config.patch_latent_dim(), 192);
  EXPECT_EQ(config.vae_latents_mean.size(), 48u);
  EXPECT_EQ(config.vae_latents_std.size(), 48u);
}

TEST(Cosmos3EdgeModelConfigTest, RejectsInvalidDivisibilityAndHeadDim) {
  Cosmos3EdgeModelConfig bad_head;
  bad_head.head_dim = 127;
  EXPECT_THAT(ValidateCosmos3EdgeModelConfig(bad_head),
              StatusIs(absl::StatusCode::kInvalidArgument));

  Cosmos3EdgeModelConfig bad_vision;
  bad_vision.vision_image_size = 250;
  EXPECT_THAT(ValidateCosmos3EdgeModelConfig(bad_vision),
              StatusIs(absl::StatusCode::kInvalidArgument));

  Cosmos3EdgeModelConfig bad_gen;
  bad_gen.gen_image_size = 240;
  EXPECT_THAT(ValidateCosmos3EdgeModelConfig(bad_gen),
              StatusIs(absl::StatusCode::kInvalidArgument));

  Cosmos3EdgeModelConfig bad_cache;
  bad_cache.cache_length = 300;
  bad_cache.prefill_chunk_size = 128;
  EXPECT_THAT(ValidateCosmos3EdgeModelConfig(bad_cache),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Cosmos3EdgeModelConfigTest, PopulatesFromCustomProto) {
  lm::proto::Cosmos3Edge proto;
  proto.set_hidden_size(16);
  proto.set_vocab_size(64);
  proto.set_num_hidden_layers(2);
  proto.set_num_key_value_heads(2);
  proto.set_head_dim(12);
  proto.set_vision_image_size(32);
  proto.set_gen_image_size(32);
  proto.set_latent_channels(4);
  proto.set_default_steps(4);
  proto.set_use_karras_sigmas(false);
  proto.set_flow_shift(2.0f);
  proto.set_generate_image(true);

  Cosmos3EdgeModelConfig config;
  PopulateCosmos3EdgeConfigFromProto(proto, config);
  ASSERT_OK(ValidateCosmos3EdgeModelConfig(config));
  EXPECT_EQ(config.hidden_size, 16);
  EXPECT_EQ(config.latent_channels, 4);
  EXPECT_EQ(config.vae_latents_mean.size(), 4u);
  EXPECT_EQ(config.vae_latents_std.size(), 4u);
  EXPECT_FALSE(config.use_karras_sigmas);
  EXPECT_FLOAT_EQ(config.flow_shift, 2.0f);
  EXPECT_TRUE(config.generate_image);
}

TEST(Cosmos3EdgeModelConfigTest, BuildsVlmMropePositionIdsWithImageGrid) {
  // 2 prefix tokens (`0, 1`), 2x2 = 4 image sentinel tokens (`s = 2`, grid
  // `(r, c)` in `{0,1}x{0,1}` -> advances `s + max(2, 2) = 4`), then 2 suffix
  // tokens (`4, 5`).
  const std::vector<int> tokens = {
      10,
      20,
      cosmos3_edge::kImageEmbedSentinelTokenId,
      cosmos3_edge::kImageEmbedSentinelTokenId,
      cosmos3_edge::kImageEmbedSentinelTokenId,
      cosmos3_edge::kImageEmbedSentinelTokenId,
      21,
      11,
  };
  ASSERT_OK_AND_ASSIGN(cosmos3_edge::VlmMropeResult res,
                       cosmos3_edge::BuildVlmMropePositionIds(
                           tokens, /*llm_grid_h=*/2, /*llm_grid_w=*/2));
  EXPECT_EQ(res.next_pos, 6);
  ASSERT_EQ(res.position_ids.size(), 24u);

  EXPECT_THAT(std::vector<int32_t>(res.position_ids.begin(),
                                   res.position_ids.begin() + 8),
              ElementsAre(0, 1, 2, 2, 2, 2, 4, 5));
  EXPECT_THAT(std::vector<int32_t>(res.position_ids.begin() + 8,
                                   res.position_ids.begin() + 16),
              ElementsAre(0, 1, 2, 2, 3, 3, 4, 5));
  EXPECT_THAT(std::vector<int32_t>(res.position_ids.begin() + 16,
                                   res.position_ids.begin() + 24),
              ElementsAre(0, 1, 2, 3, 2, 3, 4, 5));
}

TEST(Cosmos3EdgeModelConfigTest, BuildsGenMropeIdsWithTemporalModalityMargin) {
  ASSERT_OK_AND_ASSIGN(
      std::vector<int32_t> txt_ids,
      cosmos3_edge::BuildGenTextMropePositionIds(/*active_und_len=*/3,
                                                 /*gen_seq_len=*/5));
  EXPECT_THAT(txt_ids,
              ElementsAre(0, 1, 2, 0, 0, 0, 1, 2, 0, 0, 0, 1, 2, 0, 0));

  ASSERT_OK_AND_ASSIGN(
      std::vector<int32_t> vis_ids,
      cosmos3_edge::BuildGenVisionMropePositionIds(
          /*active_und_len=*/23, /*patch_grid_h=*/2, /*patch_grid_w=*/2,
          /*temporal_modality_margin=*/15000));
  EXPECT_THAT(vis_ids,
              ElementsAre(15023, 15023, 15023, 15023, 0, 0, 1, 1, 0, 1, 0, 1));
}

TEST(Cosmos3EdgeModelConfigTest,
     RejectsInt32OverflowAndHugePreValidationProto) {
  // 1. Stride multiplication overflow (would wrap to 0 in 32-bit int).
  Cosmos3EdgeModelConfig bad_vision_stride;
  bad_vision_stride.vision_patch_size = 65536;
  bad_vision_stride.spatial_merge_size = 65536;
  EXPECT_THAT(ValidateCosmos3EdgeModelConfig(bad_vision_stride),
              StatusIs(absl::StatusCode::kInvalidArgument));

  Cosmos3EdgeModelConfig bad_gen_stride;
  bad_gen_stride.vae_scale_factor_spatial = 65536;
  bad_gen_stride.latent_patch_size = 65536;
  EXPECT_THAT(ValidateCosmos3EdgeModelConfig(bad_gen_stride),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // 2. Unbounded pre-validation vector allocation in PopulateFromProto.
  lm::proto::Cosmos3Edge huge_latent_proto;
  huge_latent_proto.set_latent_channels(2000000000);
  Cosmos3EdgeModelConfig populated;
  PopulateCosmos3EdgeConfigFromProto(huge_latent_proto, populated);
  EXPECT_EQ(populated.vae_latents_mean.size(), 48u);
  EXPECT_THAT(ValidateCosmos3EdgeModelConfig(populated),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // 3. Derived tensor element count & sum overflows.
  Cosmos3EdgeModelConfig bad_kv;
  bad_kv.num_hidden_layers = 100000;
  bad_kv.num_key_value_heads = 1000;
  bad_kv.gen_seq_len = 1000;
  bad_kv.head_dim = 128;
  EXPECT_THAT(ValidateCosmos3EdgeModelConfig(bad_kv),
              StatusIs(absl::StatusCode::kInvalidArgument));

  Cosmos3EdgeModelConfig bad_margin;
  bad_margin.gen_seq_len = 128;
  bad_margin.temporal_modality_margin = std::numeric_limits<int>::max();
  EXPECT_THAT(ValidateCosmos3EdgeModelConfig(bad_margin),
              StatusIs(absl::StatusCode::kInvalidArgument));

  Cosmos3EdgeModelConfig bad_image;
  bad_image.vision_image_size = 32768;
  bad_image.vision_patch_size = 16;
  bad_image.spatial_merge_size = 2;
  EXPECT_THAT(ValidateCosmos3EdgeModelConfig(bad_image),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(cosmos3_edge::BuildGenVisionMropePositionIds(
                  10, 2, 2, std::numeric_limits<int32_t>::max()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // 4. 32-bit size_t wrap guard on M-RoPE helpers.
  const std::vector<int> sentinel = {cosmos3_edge::kImageEmbedSentinelTokenId};
  EXPECT_THAT(cosmos3_edge::BuildVlmMropePositionIds(sentinel, 65536, 65536, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::any2any
