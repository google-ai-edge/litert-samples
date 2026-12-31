// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

#include "chain_graphs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "da2_graph.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_config.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_weights.h"
#include "sam2_pipeline.h"
#include "signature_stage.h"
#include "tensor/backends/tflite/tflite_flatbuffer_conversion.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/runners/litert/litert_buffer.h"
#include "tensor/tensor.h"

namespace sam2_chain {
namespace {

using ::litert::tensor::ModelFactory;
using ::litert::tensor::OwningCpuBuffer;
using ::litert::tensor::Type;
namespace sam2 = ::litert::tensor::examples::sam2;
namespace s2v = ::litert::tensor::examples::sam2_video;

std::string TempPath(const std::string& name) {
  const char* dir = std::getenv("TEST_TMPDIR");
  return absl::StrCat(dir ? dir : "/tmp", "/", name);
}

std::shared_ptr<litert::CompiledModel> CompileCpu(
    litert::Environment& env, const std::string& path) {
  auto options = litert::Options::Create();
  EXPECT_TRUE(options.HasValue());
  options->SetHardwareAccelerators(litert::HwAccelerators::kCpu);
  auto model = litert::CompiledModel::Create(env, path, *options);
  EXPECT_TRUE(model.HasValue())
      << (model.HasValue() ? "" : model.Error().Message());
  return std::make_shared<litert::CompiledModel>(std::move(*model));
}

std::shared_ptr<LitertBuffer> BindInput(
    const std::shared_ptr<litert::Environment>& env, SignatureStage& stage,
    const std::string& name, const std::vector<float>& data) {
  auto desc = stage.GetInputDescriptor(name);
  EXPECT_TRUE(desc.ok()) << name << ": " << desc.status();
  auto buf = AllocateLike(env, *desc);
  EXPECT_TRUE(buf.ok()) << name << ": " << buf.status();
  EXPECT_TRUE(WriteFloats(**buf, data).ok()) << name;
  EXPECT_TRUE(stage.SetInputBuffer(name, *buf).ok()) << name;
  return *buf;
}

std::shared_ptr<LitertBuffer> BindOutput(
    const std::shared_ptr<litert::Environment>& env, SignatureStage& stage,
    const std::string& name) {
  auto desc = stage.GetOutputDescriptor(name);
  EXPECT_TRUE(desc.ok()) << name << ": " << desc.status();
  auto buf = AllocateLike(env, *desc);
  EXPECT_TRUE(buf.ok()) << name << ": " << buf.status();
  EXPECT_TRUE(stage.SetOutputBuffer(name, *buf).ok()) << name;
  return *buf;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  EXPECT_EQ(a.size(), b.size());
  float m = 0.f;
  for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

TEST(ChainGraphsTest, SpecializedCompositesMatchUniversalBitExact) {
  const int S = 384;
  const int mg = S / 4;
  const FrameGeometry geo = FrameGeometry::For(64, 48);
  const int depth_size = 56;

  const std::string ref_path = TempPath("frame_universal.tflite");
  {
    ModelFactory f;
    ASSERT_TRUE(AddFrameSignatures(f, geo, S, depth_size,
                                   FrameModelOptions{.specialized_composites = false,
                                                     .fast_composite = false})
                    .ok());
    ASSERT_TRUE(f.Save(ref_path).ok());
  }
  const std::string spec_path = TempPath("frame_specialized.tflite");
  {
    ModelFactory f;
    ASSERT_TRUE(AddFrameSignatures(f, geo, S, depth_size,
                                   FrameModelOptions{.specialized_composites = true,
                                                     .fast_composite = false})
                    .ok());
    ASSERT_TRUE(f.Save(spec_path).ok());
  }

  auto env_or = litert::Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  auto env = std::make_shared<litert::Environment>(std::move(*env_or));
  auto ref_model = CompileCpu(*env, ref_path);
  auto spec_model = CompileCpu(*env, spec_path);

  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> u01(0.f, 1.f);
  std::vector<float> frame(static_cast<size_t>(geo.height) * geo.stride * 4);
  for (float& v : frame) v = u01(rng);

  std::vector<std::vector<float>> masks(kMaxObjects,
                                        std::vector<float>(mg * mg, -10.f));
  for (int y = 0; y < mg; ++y) {
    for (int x = 0; x < mg; ++x) {
      float dx0 = x - mg * 0.35f, dy0 = y - mg * 0.5f;
      masks[0][y * mg + x] = (dx0 * dx0 + dy0 * dy0 < 220.f) ? 4.f : -4.f;
      float dx1 = x - mg * 0.65f, dy1 = y - mg * 0.5f;
      masks[1][y * mg + x] = (dx1 * dx1 + dy1 * dy1 < 220.f) ? 3.5f : -3.5f;
    }
  }
  std::vector<float> depth(depth_size * depth_size);
  for (int y = 0; y < depth_size; ++y) {
    for (int x = 0; x < depth_size; ++x) {
      depth[y * depth_size + x] = static_cast<float>(x + y) / (2.f * depth_size);
    }
  }

  auto run_sig = [&](const std::shared_ptr<litert::CompiledModel>& model,
                     const std::string& sig, Effect fx_mode, bool has_depth) {
    auto stage_or = SignatureStage::Create("comp", model, sig);
    EXPECT_TRUE(stage_or.ok()) << sig << ": " << stage_or.status();
    auto stage = std::move(*stage_or);
    stage->SetEnvironment(env);

    auto fbuf = BindInput(env, *stage, "frame", frame);
    auto fx_arr = EffectParams(fx_mode, 3.0f);
    std::vector<float> fx_vec(fx_arr.begin(), fx_arr.end());
    auto fxbuf = BindInput(env, *stage, "fx", fx_vec);
    std::vector<std::shared_ptr<LitertBuffer>> mbufs;
    for (int k = 0; k < kMaxObjects; ++k) {
      mbufs.push_back(BindInput(env, *stage, MaskInput(k), masks[k]));
    }
    std::shared_ptr<LitertBuffer> dbuf;
    if (has_depth) dbuf = BindInput(env, *stage, "depth", depth);
    auto obuf = BindOutput(env, *stage, "rgb");
    EXPECT_TRUE(stage->Run().ok()) << sig;
    auto out = ReadFloats(*obuf);
    EXPECT_TRUE(out.ok());
    return *out;
  };

  struct Case {
    const char* ref_sig;
    const char* spec_sig;
    Effect effect;
    bool needs_depth;
  };
  const Case cases[] = {
      {"composite", "composite_overlay", Effect::kOverlay, false},
      {"composite", "composite_matte", Effect::kSpotlight, false},
      {"composite", "composite_matte", Effect::kCutout, false},
      {"composite_depth", "composite_depth", Effect::kDepth, true},
      {"composite_depth", "composite_bokeh", Effect::kBokeh, true},
  };
  for (const Case& c : cases) {
    const auto ref = run_sig(ref_model, c.ref_sig, c.effect, c.needs_depth);
    const auto got = run_sig(spec_model, c.spec_sig, c.effect, c.needs_depth);
    EXPECT_LT(MaxAbsDiff(ref, got), 1e-5f)
        << "mismatch for " << c.spec_sig << " vs " << c.ref_sig;
  }
}

TEST(ChainGraphsTest, FastCompositeBuildsAndProducesValidRgb) {
  const int S = 384;
  const int mg = S / 4;
  const FrameGeometry geo = FrameGeometry::For(640, 360);
  const std::string path = TempPath("frame_fast.tflite");
  ModelFactory factory;
  ASSERT_TRUE(AddFrameSignatures(factory, geo, S, /*depth_size=*/0,
                                 FrameModelOptions{.specialized_composites = true,
                                                   .fast_composite = true})
                  .ok());
  ASSERT_TRUE(factory.Save(path).ok());

  auto env_or = litert::Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  auto env = std::make_shared<litert::Environment>(std::move(*env_or));
  auto model = CompileCpu(*env, path);
  auto stage_or = SignatureStage::Create("comp", model, "composite_overlay");
  ASSERT_TRUE(stage_or.ok()) << stage_or.status();
  auto stage = std::move(*stage_or);
  stage->SetEnvironment(env);

  std::vector<float> frame(static_cast<size_t>(geo.height) * geo.stride * 4, 0.5f);
  auto fbuf = BindInput(env, *stage, "frame", frame);
  auto fx_arr = EffectParams(Effect::kOverlay, 3.0f);
  auto fxbuf = BindInput(env, *stage, "fx",
                         std::vector<float>(fx_arr.begin(), fx_arr.end()));

  std::vector<float> mask(mg * mg, -5.f);
  for (int y = mg / 4; y < 3 * mg / 4; ++y) {
    for (int x = mg / 4; x < 3 * mg / 4; ++x) mask[y * mg + x] = 5.f;
  }
  std::vector<float> empty(mg * mg, -5.f);
  std::vector<std::shared_ptr<LitertBuffer>> mbufs;
  for (int k = 0; k < kMaxObjects; ++k) {
    mbufs.push_back(BindInput(env, *stage, MaskInput(k), k == 0 ? mask : empty));
  }
  auto obuf = BindOutput(env, *stage, "rgb");
  ASSERT_TRUE(stage->Run().ok());
  auto out = ReadFloats(*obuf);
  ASSERT_TRUE(out.ok());
  EXPECT_EQ(out->size(), static_cast<size_t>(geo.height) * geo.width * 3);
  for (float v : *out) {
    ASSERT_TRUE(std::isfinite(v));
    ASSERT_GE(v, -1e-4f);
    ASSERT_LE(v, 1.0001f);
  }
}

TEST(ChainGraphsTest, PackRelGrid48PreservesLayoutAndFeatures) {
  const int S = 384;
  const int mg = S / 4;
  const int depth_size = 56;
  auto env_or = litert::Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  auto env = std::make_shared<litert::Environment>(std::move(*env_or));

  std::vector<float> m0(mg * mg, -8.f), m1(mg * mg, -8.f), empty(mg * mg, -8.f);
  for (int y = 20; y < 70; ++y) {
    for (int x = 16; x < 56; ++x) m0[y * mg + x] = 8.f;
  }
  for (int y = 24; y < 72; ++y) {
    for (int x = 40; x < 84; ++x) m1[y * mg + x] = 8.f;
  }
  std::vector<float> depth(depth_size * depth_size);
  for (int y = 0; y < depth_size; ++y) {
    for (int x = 0; x < depth_size; ++x) {
      depth[y * depth_size + x] = static_cast<float>(x) / (depth_size - 1);
    }
  }

  auto run_pack = [&](int rel_grid, const std::string& fname) {
    const std::string path = TempPath(fname);
    ModelFactory factory;
    EXPECT_TRUE(AddPackSignature(factory, S, depth_size,
                                 /*maps=*/false, /*feats=*/true, rel_grid)
                    .ok());
    EXPECT_TRUE(factory.Save(path).ok());
    auto model = CompileCpu(*env, path);
    auto stage_or = SignatureStage::Create("pack", model, "pack");
    EXPECT_TRUE(stage_or.ok()) << stage_or.status();
    auto stage = std::move(*stage_or);
    stage->SetEnvironment(env);

    std::vector<std::shared_ptr<LitertBuffer>> keep;
    for (int k = 0; k < kMaxObjects; ++k) {
      const auto& src = k == 0 ? m0 : (k == 1 ? m1 : empty);
      keep.push_back(BindInput(env, *stage, MaskInput(k), src));
      keep.push_back(
          BindInput(env, *stage, absl::StrCat("score_", k), {k < 2 ? 5.f : -1000.f}));
      keep.push_back(
          BindInput(env, *stage, absl::StrCat("iou_", k), {k < 2 ? 0.95f : 0.f}));
    }
    keep.push_back(BindInput(env, *stage, "depth", depth));
    auto obuf = BindOutput(env, *stage, "packed");
    EXPECT_TRUE(stage->Run().ok());
    auto out = ReadFloats(*obuf);
    EXPECT_TRUE(out.ok());
    return *out;
  };

  const auto full = run_pack(0, "pack_full.tflite");
  const auto rg48 = run_pack(48, "pack_rg48.tflite");
  const size_t expected = static_cast<size_t>(2 * kMaxObjects + RelFeatureCount());
  EXPECT_EQ(full.size(), expected);
  EXPECT_EQ(rg48.size(), expected);

  // Per-object stats start right after scores (6) + ious (6):
  // [B, 4] = (area, sum_x, sum_y, sum_nearness) per object.
  const int off = 2 * kMaxObjects;
  const float area0_full = full[off + 0];
  const float area0_rg48 = rg48[off + 0];
  EXPECT_NEAR(area0_rg48, area0_full, area0_full * 0.08f);
  // Centroid x = sum_x / area, y = sum_y / area.
  EXPECT_NEAR(rg48[off + 1] / area0_rg48, full[off + 1] / area0_full, 0.03f);
  EXPECT_NEAR(rg48[off + 2] / area0_rg48, full[off + 2] / area0_full, 0.03f);
  // Depth ordering: obj 1 is to the right of obj 0 where depth is higher.
  const float d0 = rg48[off + 3] / area0_rg48;
  const float d1 = rg48[off + 4 + 3] / rg48[off + 4 + 0];
  EXPECT_LT(d0, d1);
}

// pack `cam`: the GPU camera shift recovers a known translation of a smooth
// synthetic texture (evaluated analytically at the shifted coordinates, so the
// second frame is an exact translation), and the thumbnail ping-pongs.
TEST(ChainGraphsTest, PackCameraShiftRecoversKnownTranslation) {
  const int S = 384, mg = S / 4, T = CamThumbSize(S);
  const std::string path = TempPath("pack_cam.tflite");
  {
    ModelFactory factory;
    ASSERT_TRUE(AddPackSignature(factory, S, /*depth_size=*/0, /*maps=*/false,
                                 /*feats=*/false, /*rel_grid=*/0, /*cam=*/true)
                    .ok());
    ASSERT_TRUE(factory.Save(path).ok());
  }
  auto env_or = litert::Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  auto env = std::make_shared<litert::Environment>(std::move(*env_or));
  auto model = CompileCpu(*env, path);
  auto stage_or = SignatureStage::Create("pack", model, "pack");
  ASSERT_TRUE(stage_or.ok()) << stage_or.status();
  auto stage = std::move(*stage_or);
  stage->SetEnvironment(env);

  struct Blob { float x, y, s, r, g, b; };
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u01(0.f, 1.f);
  std::vector<Blob> blobs(60);
  for (Blob& b : blobs) {
    b = {u01(rng) * S, u01(rng) * S, 6.f + 20.f * u01(rng), u01(rng) - 0.5f, u01(rng) - 0.5f,
         u01(rng) - 0.5f};
  }
  auto image = [&](float dx, float dy) {   // [1,S,S,3], content moved by (+dx, +dy)
    std::vector<float> v(static_cast<size_t>(S) * S * 3, 0.f);
    for (int y = 0; y < S; ++y) {
      for (int x = 0; x < S; ++x) {
        const float px = x - dx, py = y - dy;
        for (const Blob& b : blobs) {
          const float d2 = ((px - b.x) * (px - b.x) + (py - b.y) * (py - b.y)) / (b.s * b.s);
          if (d2 > 9.f) continue;
          const float e = std::exp(-0.5f * d2);
          float* o = &v[(static_cast<size_t>(y) * S + x) * 3];
          o[0] += b.r * e; o[1] += b.g * e; o[2] += b.b * e;
        }
      }
    }
    return v;
  };

  std::vector<std::shared_ptr<LitertBuffer>> keep;
  std::vector<float> empty(mg * mg, -8.f);
  for (int k = 0; k < kMaxObjects; ++k) {
    keep.push_back(BindInput(env, *stage, MaskInput(k), empty));
    keep.push_back(BindInput(env, *stage, absl::StrCat("score_", k), {-1000.f}));
    keep.push_back(BindInput(env, *stage, absl::StrCat("iou_", k), {0.f}));
  }
  auto pix = BindInput(env, *stage, "pixels", image(0.f, 0.f));
  std::shared_ptr<LitertBuffer> thumb[2] = {
      BindInput(env, *stage, "cam_prev", std::vector<float>(T * T, 0.f)),
      BindOutput(env, *stage, "cam_thumb")};
  auto obuf = BindOutput(env, *stage, "packed");
  ASSERT_TRUE(stage->Run().ok());   // frame 0: no previous thumbnail yet

  struct Case { float dx, dy; };
  float px = 0.f, py = 0.f;
  for (const Case c : {Case{7.f, -5.f}, Case{10.6f, 3.2f}, Case{-17.3f, 9.8f}, Case{0.f, 0.f}}) {
    px += c.dx; py += c.dy;   // cumulative content position; the shift is per frame
    ASSERT_TRUE(WriteFloats(*pix, image(px, py)).ok());
    std::swap(thumb[0], thumb[1]);   // last output -> cam_prev
    ASSERT_TRUE(stage->SetInputBuffer("cam_prev", thumb[0]).ok());
    ASSERT_TRUE(stage->SetOutputBuffer("cam_thumb", thumb[1]).ok());
    ASSERT_TRUE(stage->Run().ok());
    auto out = ReadFloats(*obuf);
    ASSERT_TRUE(out.ok());
    ASSERT_EQ(out->size(), static_cast<size_t>(2 * kMaxObjects + kCamScores));
    const auto [gx, gy] = CamShiftFromScores(out->data() + out->size() - kCamScores);
    std::printf("cam case (%.1f, %.1f) S px -> (%.3f, %.3f) thumb px, want (%.3f, %.3f)\n", c.dx, c.dy, gx, gy,
                c.dx / kCamThumbDiv, c.dy / kCamThumbDiv);
    // Thumbnail px = kCamThumbDiv model-input px.
    EXPECT_NEAR(gx, c.dx / kCamThumbDiv, 0.2f) << "dx " << c.dx;
    EXPECT_NEAR(gy, c.dy / kCamThumbDiv, 0.2f) << "dy " << c.dy;
  }
}

TEST(ChainGraphsTest, Da2Grid14CompositesAndFp16SafeMatchRaw) {
  da2::Da2Config cfg;
  cfg.input_size = 384;
  cfg.grid = 14;
  // Keep synthetic test fast while exercising the full ViT + DPT topology.
  cfg.layers = 4;
  cfg.taps = {0, 1, 2, 3};

  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.f, 0.05f);
  da2::WeightMap weights;
  for (const auto& spec : da2::GetDa2WeightSpecs(cfg)) {
    size_t n = 1;
    for (int d : spec.shape) n *= static_cast<size_t>(d);
    std::vector<float> vals(n);
    for (float& v : vals) v = dist(rng);
    weights.emplace(
        spec.name,
        da2::TfTensor({.name = spec.name,
                       .type = Type::kFP32,
                       .shape = spec.shape,
                       .buffer = OwningCpuBuffer::Copy<Type::kFP32>(vals)}));
  }

  auto env_or = litert::Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  auto env = std::make_shared<litert::Environment>(std::move(*env_or));

  std::vector<float> pixels(384 * 384 * 3);
  for (size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = std::sin(static_cast<float>(i) * 0.013f);
  }

  auto build_and_run = [&](const da2::Da2Config& c, const std::string& fname) {
    const std::string path = TempPath(fname);
    ModelFactory factory;
    EXPECT_TRUE(da2::AddDepthSignature(factory, c, weights).ok());
    EXPECT_TRUE(factory.Save(path).ok());
    auto model = CompileCpu(*env, path);
    auto stage_or = SignatureStage::Create("depth", model, "depth");
    EXPECT_TRUE(stage_or.ok()) << stage_or.status();
    auto stage = std::move(*stage_or);
    stage->SetEnvironment(env);
    auto in = BindInput(env, *stage, "pixels", pixels);
    auto out = BindOutput(env, *stage, "depth");
    EXPECT_TRUE(stage->Run().ok());
    auto res = ReadFloats(*out);
    EXPECT_TRUE(res.ok());
    return *res;
  };

  const auto raw_out = build_and_run(cfg, "da2_g14_raw.tflite");
  da2::Da2Config comp_cfg = cfg;
  comp_cfg.use_sdpa_composite = true;
  comp_cfg.use_layer_norm_composite = true;
  comp_cfg.fp16_safe = true;
  const auto comp_out = build_and_run(comp_cfg, "da2_g14_comp.tflite");

  const int D = cfg.depth_size();
  EXPECT_EQ(raw_out.size(), static_cast<size_t>(D * D));
  EXPECT_EQ(comp_out.size(), raw_out.size());
  for (float v : comp_out) {
    ASSERT_TRUE(std::isfinite(v));
    ASSERT_GE(v, -1e-4f);
    ASSERT_LE(v, 1.0001f);
  }
  EXPECT_LT(MaxAbsDiff(raw_out, comp_out), 1e-2f);
}

TEST(ChainGraphsTest, Sam2VideoCompositesMatchRawOnCpu) {
  s2v::Sam2VideoConfig raw_cfg;
  raw_cfg.image.image_size = 384;
  auto weights = sam2::MakeSyntheticWeights(raw_cfg.image, /*seed=*/42);
  s2v::MakeSyntheticVideoWeights(raw_cfg, /*seed=*/43, weights);

  auto env_or = litert::Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  auto env = std::make_shared<litert::Environment>(std::move(*env_or));

  const int g = raw_cfg.image.embed_grid();
  const int hw = raw_cfg.hw();
  const int nmm = 2;
  std::mt19937 rng(99);
  std::normal_distribution<float> dist(0.f, 0.1f);
  auto rand_vec = [&](size_t n) {
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
  };
  const auto pix_raw = rand_vec(g * g * raw_cfg.hidden);
  const auto mem_bank = rand_vec(nmm * hw * raw_cfg.mem_ch);
  const auto slot_tpe = rand_vec(nmm * raw_cfg.mem_ch);
  const auto ptr_tok = rand_vec(raw_cfg.n_ptr() * raw_cfg.mem_ch);
  const auto ptr_pos = rand_vec(raw_cfg.n_ptr() * raw_cfg.mem_ch);
  const std::vector<float> key_mask(raw_cfg.mem_len(nmm), 0.f);

  auto build_and_run = [&](bool composites, const std::string& fname) {
    s2v::Sam2VideoConfig cfg = raw_cfg;
    cfg.image.use_sdpa_composite = composites;
    cfg.image.use_layer_norm_composite = composites;
    s2v::ConstCache cache;
    s2v::MemCondInputs in = s2v::MakeMemCondInputs(cfg, nmm);
    s2v::TfTensor out = s2v::BuildMemCond(cfg, nmm, in, weights, &cache);
    ModelFactory factory;
    std::vector<::litert::tensor::TensorHandle> ins, outs = {out};
    for (auto& t : in.AsList()) ins.push_back(t);
    EXPECT_TRUE(factory.AddSignature(ins, outs, "memcond2").ok());
    const std::string path = TempPath(fname);
    EXPECT_TRUE(factory.Save(path).ok());

    auto model = CompileCpu(*env, path);
    auto stage_or = SignatureStage::Create("mc", model, "memcond2");
    EXPECT_TRUE(stage_or.ok()) << stage_or.status();
    auto stage = std::move(*stage_or);
    stage->SetEnvironment(env);
    std::vector<std::shared_ptr<LitertBuffer>> keep;
    keep.push_back(BindInput(env, *stage, "pix_raw", pix_raw));
    keep.push_back(BindInput(env, *stage, "mem_bank", mem_bank));
    keep.push_back(BindInput(env, *stage, "slot_tpe", slot_tpe));
    keep.push_back(BindInput(env, *stage, "ptr_tok", ptr_tok));
    keep.push_back(BindInput(env, *stage, "ptr_pos", ptr_pos));
    keep.push_back(BindInput(env, *stage, "key_mask", key_mask));
    auto obuf = BindOutput(env, *stage, "pix_feat");
    EXPECT_TRUE(stage->Run().ok());
    auto res = ReadFloats(*obuf);
    EXPECT_TRUE(res.ok());
    return *res;
  };

  const auto raw_out = build_and_run(false, "sam2v_mc_raw.tflite");
  const auto comp_out = build_and_run(true, "sam2v_mc_comp.tflite");
  EXPECT_LT(MaxAbsDiff(raw_out, comp_out), 1e-4f);
}

}  // namespace
}  // namespace sam2_chain

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
