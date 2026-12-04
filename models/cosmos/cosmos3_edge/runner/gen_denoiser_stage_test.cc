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

#include "models/cosmos/cosmos3_edge/runner/gen_denoiser_stage.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_test_utils.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/statusor.h"
#include "litert/cc/litert_compiled_model.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/testing/test_bundle_utils.h"
#include "omni/text2image/io_types.h"
#include "omni/text2image/text2image_math.h"
#include "omni/text2image/vae_decoder_stage.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"

namespace litert::omni::any2any {
namespace {

TEST(Cosmos3EdgeGenDenoiserStageTest,
     RunsUniPcCfgLoopAndFeedsMainlineVaeDecoderStage) {
  Cosmos3EdgeTestBundleOptions opts;
  const std::string dit_bytes = BuildSyntheticCosmos3EdgeGenDit(opts);
  ASSERT_OK_AND_ASSIGN(CompiledCpuTestModel dit,
                       CompileCpuModelBuffer(dit_bytes, "dit"));
  auto shared_dit = std::make_shared<CompiledModel>(std::move(dit.model));

  FakeUpstreamStage<Cosmos3EdgeGenConditioning> und;
  Cosmos3EdgeModelConfig cfg = MakeTinyTestModelConfig(/*generate_image=*/true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Cosmos3EdgeGenDenoiserStage> stage,
      Cosmos3EdgeGenDenoiserStage::Create(&und, shared_dit, cfg));

  const size_t und_kv_elems = 2u * 1u * 32u * 6u;
  ASSERT_OK_AND_ASSIGN(
      std::vector<int32_t> vis_pos,
      cosmos3_edge::BuildGenVisionMropePositionIds(10, 2, 2, 15000));
  auto make_cond = [&](uint64_t seed) {
    Cosmos3EdgeGenConditioning c;
    c.cond_k_und_for_gen.assign(und_kv_elems, 0.2f);
    c.cond_v_und.assign(und_kv_elems, -0.2f);
    c.uncond_k_und_for_gen.assign(und_kv_elems, 0.1f);
    c.uncond_v_und.assign(und_kv_elems, -0.1f);
    c.cond_vision_position_ids = vis_pos;
    c.uncond_vision_position_ids = vis_pos;
    c.cond_und_len = 10;
    c.uncond_und_len = 8;
    c.num_inference_steps = 3;
    c.seed = seed;
    return c;
  };

  und.Push(make_cond(42));
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(text2image::DenoisedLatents out_a, stage->GetOutput());
  EXPECT_EQ(out_a.metadata.width, 32);
  EXPECT_EQ(out_a.metadata.height, 32);
  EXPECT_EQ(out_a.metadata.num_inference_steps, 3);
  EXPECT_EQ(out_a.metadata.seed, 42u);
  ASSERT_EQ(out_a.packed_latents.size(), 4u * 2u * 2u);
  bool has_variance = false;
  for (float v : out_a.packed_latents) {
    EXPECT_TRUE(std::isfinite(v));
    if (v != out_a.packed_latents[0]) has_variance = true;
  }
  EXPECT_TRUE(has_variance);

  // Same seed is deterministic on the same platform.
  und.Push(make_cond(42));
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(text2image::DenoisedLatents out_b, stage->GetOutput());
  EXPECT_EQ(out_a.packed_latents, out_b.packed_latents);

  // Wire directly into mainline `text2image::VaeDecoderStage` with Wan2.2
  // unpack + denormalization callback.
  const size_t plane = 32u * 32u;
  std::vector<float> nchw_img(3 * plane, 0.0f);
  for (size_t i = 0; i < plane; ++i) {
    nchw_img[i] = 1.0f;
    nchw_img[plane + i] = 0.0f;
    nchw_img[2 * plane + i] = -1.0f;
  }
  const std::string vae_bytes = BuildMinimalTfliteModelBuffer(
      {{"latents", {1, 4, 2, 2}, tflite::TensorType_FLOAT32}},
      {{"image", {1, 3, 32, 32}, tflite::TensorType_FLOAT32, nchw_img}});
  ASSERT_OK_AND_ASSIGN(CompiledCpuTestModel vae,
                       CompileCpuModelBuffer(vae_bytes, "vae"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<text2image::VaeDecoderStage> vae_stage,
                       text2image::VaeDecoderStage::Create(
                           stage.get(),
                           text2image::VaeDecoderStage::Config{
                               .image_width = 32,
                               .image_height = 32,
                               .expected_latent_elements = 16,
                               .stage_name = "Cosmos3EdgeVaeDecoderStage",
                           },
                           std::make_unique<LiteRtRunnerImpl>(&vae.model),
                           [cfg](const text2image::DenoisedLatents& denoised)
                               -> absl::StatusOr<std::vector<float>> {
                             return text2image::UnpackPatchLatents(
                                 denoised.packed_latents, cfg.latent_channels,
                                 2, 2, cfg.latent_patch_size,
                                 cfg.vae_latents_mean, cfg.vae_latents_std);
                           }));

  und.Push(make_cond(42));
  ASSERT_OK(stage->Schedule());
  ASSERT_OK(vae_stage->Schedule());
  ASSERT_OK_AND_ASSIGN(Output out_img, vae_stage->GetOutput());
  ASSERT_TRUE(std::holds_alternative<ImageOutput>(out_img));
  const auto& img = std::get<ImageOutput>(out_img);
  EXPECT_EQ(img.width, 32);
  EXPECT_EQ(img.height, 32);
  EXPECT_EQ(img.rgb_data[0], 255);
  EXPECT_EQ(img.rgb_data[1], 128);
  EXPECT_EQ(img.rgb_data[2], 0);
}

}  // namespace
}  // namespace litert::omni::any2any
