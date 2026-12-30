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

// Direct Tensor API -> ML Drift Metal runner for SAM 2.1 Hiera-Tiny video.
// Zero .tflite serialization, zero LiteRT CompiledModel / LiteRT.js overhead:
// builds encode + batched trackb{B}_{n} straight into ml_drift::GpuModel,
// shares one MlDriftMetalEnvironment + SharedWeightsCache, and binds encode's
// MetalSpatialTensors (pix_raw, feat_s1, feat_s0) directly into trackb{B}_{n}
// via zero-copy external_mutable_tensors inside a single MTLCommandBuffer.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/task/profiling_info.h"  // from @ml_drift
#include "ml_drift/metal/metal_spatial_tensor.h"  // from @ml_drift
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_config.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_weights.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_weights.h"
#include "models/sam2/sam2_hiera_tiny_video/web_demo/cc/host_plan.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner.h"
#include "tensor/runners/ml_drift/ml_drift_metal_model_runner.h"
#include "tensor/tensor.h"

ABSL_FLAG(std::string, weights, "",
          "sam2_tiny_{S}_video.safetensors (empty = synthetic weights)");
ABSL_FLAG(std::string, host_consts, "", "sam2_host_consts.safetensors (optional)");
ABSL_FLAG(int, image_size, 384, "SAM 2 input side (384 | 512 | 1024)");
ABSL_FLAG(int, batch, 7, "Number of objects batched in trackb{B}_{n}");
ABSL_FLAG(int, nmm, 1, "Memory slots (1 | 2 | 7)");
ABSL_FLAG(std::string, precision, "fp16", "fp16 | fp32");
ABSL_FLAG(int, warmup, 5, "Warmup iterations");
ABSL_FLAG(int, frames, 60, "Timed iterations");
ABSL_FLAG(bool, profile, false, "Run ML Drift per-shader Metal GPU profiler");

namespace {

using ::litert::tensor::CompiledMlDriftModelRunner;
using ::litert::tensor::MlDriftMetalBackend;
using ::litert::tensor::MlDriftMetalEnvironment;
using ::litert::tensor::OwningCpuBuffer;
using ::litert::tensor::TensorHandle;
using ::litert::tensor::Type;
namespace sam2 = ::litert::tensor::examples::sam2;
namespace s2v = ::litert::tensor::examples::sam2_video;
using Clock = std::chrono::steady_clock;

class DirectMetalRunner
    : public CompiledMlDriftModelRunner<MlDriftMetalBackend> {
 public:
  using CompiledMlDriftModelRunner<MlDriftMetalBackend>::
      CompiledMlDriftModelRunner;

  absl::StatusOr<ml_drift::metal::MetalSpatialTensor*> GetMetalTensor(
      const std::string& name) {
    auto id = GetTensorValueId(name);
    if (!id.ok()) return id.status();
    auto* t = inference_context_.GetTensor(*id);
    if (!t) return absl::NotFoundError(absl::StrCat("null Metal tensor: ", name));
    return t;
  }

  absl::Status BindExternalTensor(const std::string& name,
                                  ml_drift::metal::MetalSpatialTensor* tensor) {
    auto id = GetTensorValueId(name);
    if (!id.ok()) return id.status();
    return inference_context_.SetTensor(*id, tensor);
  }
};

double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

double Pct(std::vector<double> v, double p) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t idx = std::min(v.size() - 1, static_cast<size_t>(v.size() * p));
  return v[idx];
}

std::vector<TensorHandle> ToHandles(const std::vector<sam2::TfTensor>& ts) {
  return std::vector<TensorHandle>(ts.begin(), ts.end());
}

absl::Status Run() {
  const int S = absl::GetFlag(FLAGS_image_size);
  const int B = absl::GetFlag(FLAGS_batch);
  const int nmm = absl::GetFlag(FLAGS_nmm);
  const std::string prec_str = absl::GetFlag(FLAGS_precision);
  const ml_drift::CalculationsPrecision prec =
      (prec_str == "fp32") ? ml_drift::CalculationsPrecision::kF32
                           : ml_drift::CalculationsPrecision::kF16;

  s2v::Sam2VideoConfig cfg;
  cfg.image.image_size = S;
  cfg.image.fold_no_mem_embed = false;
  cfg.image.use_sdpa_composite = true;
  cfg.image.use_layer_norm_composite = true;

  sam2::WeightMap weights;
  const std::string weights_path = absl::GetFlag(FLAGS_weights);
  if (weights_path.empty()) {
    weights = sam2::MakeSyntheticWeights(cfg.image, /*seed=*/42);
    s2v::MakeSyntheticVideoWeights(cfg, /*seed=*/43, weights);
    std::cout << "weights: synthetic (" << weights.size() << " tensors)" << std::endl;
  } else {
    std::vector<sam2::WeightSpec> specs = sam2::GetWeightSpecs(cfg.image);
    std::vector<sam2::WeightSpec> vspecs = s2v::GetVideoWeightSpecs(cfg);
    specs.insert(specs.end(), vspecs.begin(), vspecs.end());
    if (auto st = sam2::LoadWeightSpecs(weights_path, specs, weights); !st.ok()) {
      return st;
    }
    std::cout << "weights: " << weights_path << " (" << weights.size()
              << " tensors)" << std::endl;
  }

  std::vector<float> track_sparse(2 * cfg.hidden, 0.f);
  if (const std::string hc = absl::GetFlag(FLAGS_host_consts); !hc.empty()) {
    auto consts = sam2_chain::HostConsts::Load(hc);
    if (!consts.ok()) return consts.status();
    track_sparse = consts->track_sparse;
  }

  MlDriftMetalEnvironment env;
  if (auto st = env.Init(); !st.ok()) return st;
  DirectMetalRunner::SharedWeightsCache shared_weights;

  // ---- 1. Build & compile `encode` directly into ML Drift Metal.
  const auto t_build0 = Clock::now();
  auto enc_in = sam2::MakeEncoderInputs(cfg.image);
  auto enc_out = sam2::BuildEncoder(cfg.image, enc_in, weights);
  enc_out.image_embeddings.SetName("pix_raw");
  DirectMetalRunner encode(ToHandles(enc_in.AsList()),
                           ToHandles(enc_out.AsList()), prec, &env,
                           &shared_weights);
  if (auto st = encode.BuildModel(); !st.ok()) return st;

  // ---- 2. Build & compile `trackb{B}_{n}` sharing encode's GPU output tensors!
  s2v::ConstCache cache;
  const int hw = cfg.hw();
  s2v::MemCondInputs mc = s2v::MakeMemCondInputs(cfg, nmm);
  mc.mem_bank = sam2::TfTensor(
      {.name = "mem_bank",
       .type = Type::kFP32,
       .shape = {1, B * nmm, hw, cfg.mem_ch}});
  mc.slot_tpe = sam2::TfTensor(
      {.name = "slot_tpe",
       .type = Type::kFP32,
       .shape = {1, B * nmm, 1, cfg.mem_ch}});
  mc.ptr_tok = sam2::TfTensor(
      {.name = "ptr_tok",
       .type = Type::kFP32,
       .shape = {1, B, cfg.n_ptr(), cfg.mem_ch}});
  mc.ptr_pos = sam2::TfTensor(
      {.name = "ptr_pos",
       .type = Type::kFP32,
       .shape = {1, B, cfg.n_ptr(), cfg.mem_ch}});
  mc.key_mask = sam2::TfTensor(
      {.name = "key_mask",
       .type = Type::kFP32,
       .shape = {1, B, 1, cfg.mem_len(nmm)}});

  auto dec_in = s2v::MakeVideoDecoderInputs(cfg);
  dec_in.pix_feat = s2v::BuildMemCond(cfg, nmm, mc, weights, &cache, B);
  dec_in.sparse = sam2::TfTensor(
      {.type = Type::kFP32,
       .shape = {1, 2, cfg.hidden},
       .buffer = OwningCpuBuffer::Copy<Type::kFP32>(track_sparse)});
  auto step_out = s2v::BuildStep(cfg, dec_in, mc.pix_raw, weights,
                                 /*multimask=*/true, /*binarize_mode=*/0,
                                 &cache, B);
  std::vector<sam2::TfTensor> track_ins = mc.AsList();
  track_ins.push_back(dec_in.feat_s1);
  track_ins.push_back(dec_in.feat_s0);
  track_ins.push_back(dec_in.nomem);

  DirectMetalRunner track(ToHandles(track_ins), ToHandles(step_out.AsList()),
                          prec, &env, &shared_weights);
  if (auto st = track.Prepare(); !st.ok()) return st;

  // Wire encode outputs directly into track inputs (zero-copy MTLBuffer sharing).
  ml_drift::ExternalTensorsInfo ext;
  std::vector<std::pair<std::string, ml_drift::metal::MetalSpatialTensor*>> shared_io;
  for (const char* name : {"pix_raw", "feat_s1", "feat_s0"}) {
    auto enc_t = encode.GetMetalTensor(name);
    if (!enc_t.ok()) return enc_t.status();
    auto trk_id = track.GetTensorValueId(name);
    if (!trk_id.ok()) return trk_id.status();
    ext.mutable_tensors[*trk_id] = (*enc_t)->GetDescriptor();
    shared_io.emplace_back(name, *enc_t);
  }
  if (auto st = track.BuildModel(ext); !st.ok()) return st;
  for (const auto& [name, tensor] : shared_io) {
    if (auto st = track.BindExternalTensor(name, tensor); !st.ok()) return st;
  }
  const double compile_s =
      std::chrono::duration<double>(Clock::now() - t_build0).count();
  std::cout << "Direct ML Drift Metal compiled (S=" << S << ", B=" << B
            << ", nmm=" << nmm << ", " << prec_str << ") in " << compile_s
            << " s (zero .tflite, zero-copy encode->track MTLBuffers)"
            << std::endl;

  // Populate realistic non-zero inputs once.
  auto make_input = [](const std::string& name, std::vector<int> shape,
                       float val) {
    size_t n = 1;
    for (int d : shape) n *= static_cast<size_t>(d);
    std::vector<float> data(n, val);
    sam2::TfTensor t({.name = name,
                      .type = Type::kFP32,
                      .shape = std::move(shape),
                      .buffer = OwningCpuBuffer::Copy<Type::kFP32>(data)});
    return TensorHandle(t);
  };
  auto pixels = make_input("pixels", {1, S, S, 3}, 0.25f);
  auto mem_bank = make_input("mem_bank", {1, B * nmm, hw, cfg.mem_ch}, 0.05f);
  auto slot_tpe = make_input("slot_tpe", {1, B * nmm, 1, cfg.mem_ch}, 0.01f);
  auto ptr_tok = make_input("ptr_tok", {1, B, cfg.n_ptr(), cfg.mem_ch}, 0.02f);
  auto ptr_pos = make_input("ptr_pos", {1, B, cfg.n_ptr(), cfg.mem_ch}, 0.01f);
  auto key_mask = make_input("key_mask", {1, B, 1, cfg.mem_len(nmm)}, 0.0f);
  auto nomem = make_input("nomem", {1, 1, 1, 1}, 0.0f);

  if (auto st = encode.SetInput("pixels", pixels); !st.ok()) return st;
  if (auto st = track.SetInput("mem_bank", mem_bank); !st.ok()) return st;
  if (auto st = track.SetInput("slot_tpe", slot_tpe); !st.ok()) return st;
  if (auto st = track.SetInput("ptr_tok", ptr_tok); !st.ok()) return st;
  if (auto st = track.SetInput("ptr_pos", ptr_pos); !st.ok()) return st;
  if (auto st = track.SetInput("key_mask", key_mask); !st.ok()) return st;
  if (auto st = track.SetInput("nomem", nomem); !st.ok()) return st;

  const int warmup = absl::GetFlag(FLAGS_warmup);
  const int frames = absl::GetFlag(FLAGS_frames);
  for (int i = 0; i < warmup; ++i) {
    if (auto st = encode.Enqueue(); !st.ok()) return st;
    if (auto st = track.Enqueue(); !st.ok()) return st;
    if (auto st = env.WaitForCompletion(); !st.ok()) return st;
  }

  // Time encode alone, track alone, and fused encode+track in one MTLCommandBuffer.
  std::vector<double> enc_ms, trk_ms, e2e_ms;
  for (int i = 0; i < frames; ++i) {
    auto t0 = Clock::now();
    if (auto st = encode.Run(); !st.ok()) return st;
    enc_ms.push_back(
        std::chrono::duration<double, std::milli>(Clock::now() - t0).count());

    auto t1 = Clock::now();
    if (auto st = track.Run(); !st.ok()) return st;
    trk_ms.push_back(
        std::chrono::duration<double, std::milli>(Clock::now() - t1).count());

    auto t2 = Clock::now();
    if (auto st = encode.Enqueue(); !st.ok()) return st;
    if (auto st = track.Enqueue(); !st.ok()) return st;
    if (auto st = env.WaitForCompletion(); !st.ok()) return st;
    e2e_ms.push_back(
        std::chrono::duration<double, std::milli>(Clock::now() - t2).count());
  }

  // Sanity-check finite output.
  auto scores = track.GetFloatOutput("object_score");
  if (!scores.ok()) return scores.status();
  bool all_finite = true;
  for (float v : *scores) all_finite = all_finite && std::isfinite(v);

  const double med_e2e = Median(e2e_ms);
  std::cout << "Direct ML Drift Metal (" << frames << " frames, B=" << B
            << ", nmm=" << nmm << ", " << prec_str << "):" << std::endl;
  std::cout << "  encode median:        " << Median(enc_ms) << " ms" << std::endl;
  std::cout << "  trackb" << B << "_" << nmm << " median:    " << Median(trk_ms)
            << " ms (" << Median(trk_ms) / B << " ms/obj)" << std::endl;
  std::cout << "  combined 1-CB median: " << med_e2e << " ms ("
            << 1000.0 / med_e2e << " fps) · p95 " << Pct(e2e_ms, 0.95)
            << " ms · outputs finite=" << (all_finite ? "yes" : "NO")
            << std::endl;

  if (absl::GetFlag(FLAGS_profile)) {
    auto ep = encode.Profile();
    if (ep.ok()) std::cout << "\n=== encode profile ===\n" << ep->GetDetailedReport();
    auto tp = track.Profile();
    if (tp.ok()) std::cout << "\n=== track profile ===\n" << tp->GetDetailedReport();
  }
  return absl::OkStatus();
}

}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  @autoreleasepool {
    if (auto st = Run(); !st.ok()) {
      std::cerr << "error: " << st << std::endl;
      return 1;
    }
  }
  return 0;
}
