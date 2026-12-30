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

// EdgeTAM CPU parity gate: builds the encode / memorize / memcond2 graphs from
// the exported weights, runs them on LiteRT CPU against the HF reference
// tensors written by verify/export_edgetam_weights.py --parity, and reports
// correlation and max |diff| per output.
//
//   bazel run //models/sam2/sam2_hiera_tiny_video/tensor_api/edgetam_video:edgetam_parity_main -- \
//     --weights=/tmp/edgetam/edgetam_512_video.safetensors \
//     --parity=/tmp/edgetam/edgetam_512_parity.safetensors

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/edgetam_video/edgetam_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_weights.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_graph.h"
#include "tensor/backends/tflite/tflite_flatbuffer_conversion.h"
#include "tensor/runners/litert/litert_dynamic_runner.h"
#include "tensor/tensor.h"

ABSL_FLAG(std::string, weights, "", "edgetam_<S>_video.safetensors");
ABSL_FLAG(std::string, parity, "", "edgetam_<S>_parity.safetensors");
ABSL_FLAG(int, image_size, 512, "Input side (multiple of 256)");
ABSL_FLAG(std::string, tflite_path, "/tmp/edgetam_parity.tflite", "");
ABSL_FLAG(bool, composites, false,
          "Emit the composites the Direct ML Drift build uses (sdpa / rope / "
          "pad_conv / layer_norm); TFLite CPU runs their decompositions");

namespace {

using ::litert::tensor::Create;
using ::litert::tensor::LitertDynamicRunner;
using ::litert::tensor::ModelFactory;
using ::litert::tensor::Type;
namespace sam2 = ::litert::tensor::examples::sam2;
namespace s2v = ::litert::tensor::examples::sam2_video;
namespace et = ::litert::tensor::examples::edgetam;

std::vector<float> Host(const sam2::WeightMap& m, const std::string& name) {
  auto it = m.find(name);
  if (it == m.end()) return {};
  auto buffer = it->second.GetBuffer();
  auto lock = buffer->Lock();
  const float* d = reinterpret_cast<const float*>(lock.data());
  return std::vector<float>(d, d + lock.size() / sizeof(float));
}

absl::Status Feed(LitertDynamicRunner& runner, const std::string& sig,
                  const std::string& name, const sam2::WeightMap& parity,
                  const std::string& key, std::vector<int> shape) {
  return runner.SetInput(sig, name,
                         Create(name, Type::kFP32, shape, Host(parity, key)));
}

bool Compare(LitertDynamicRunner& runner, const std::string& sig,
             const std::string& name, const std::vector<float>& ref,
             double min_corr) {
  auto t = runner.GetOutput(sig, name);
  if (!t.ok()) {
    std::cout << sig << "/" << name << ": " << t.status() << std::endl;
    return false;
  }
  auto buffer = t->GetBuffer();
  auto lock = buffer->Lock();
  const float* got = reinterpret_cast<const float*>(lock.data());
  const size_t n = lock.size() / sizeof(float);
  if (n != ref.size()) {
    std::cout << sig << "/" << name << ": size " << n << " vs ref " << ref.size()
              << std::endl;
    return false;
  }
  double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, max_abs = 0, max_ref = 0;
  for (size_t i = 0; i < n; ++i) {
    const double a = got[i], b = ref[i];
    sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b;
    max_abs = std::max(max_abs, std::abs(a - b));
    max_ref = std::max(max_ref, std::abs(b));
  }
  const double cov = sab / n - (sa / n) * (sb / n);
  const double corr = cov / std::sqrt((saa / n - (sa / n) * (sa / n)) *
                                      (sbb / n - (sb / n) * (sb / n)));
  const bool ok = corr >= min_corr;
  std::cout << (ok ? "PASS " : "FAIL ") << sig << "/" << name << ": corr=" << corr
            << " max|diff|=" << max_abs << " (max|ref|=" << max_ref << ")"
            << std::endl;
  return ok;
}

absl::Status Run() {
  const int S = absl::GetFlag(FLAGS_image_size);
  s2v::Sam2VideoConfig config = et::MakeEdgeTamConfig(S);
  sam2::Sam2Config& img = config.image;
  img.use_sdpa_composite = absl::GetFlag(FLAGS_composites);
  img.use_layer_norm_composite = absl::GetFlag(FLAGS_composites);
  const int g = img.embed_grid();

  sam2::WeightMap weights, parity;
  auto st = sam2::LoadAllWeights(absl::GetFlag(FLAGS_weights), weights);
  if (!st.ok()) return st;
  st = sam2::LoadAllWeights(absl::GetFlag(FLAGS_parity), parity);
  if (!st.ok()) return st;
  std::cout << "weights: " << weights.size() << " tensors, parity: "
            << parity.size() << std::endl;

  s2v::ConstCache cache;
  sam2::EncoderInputs enc_in = sam2::MakeEncoderInputs(img);
  sam2::EncoderOutputs enc_out = et::BuildEdgeTamEncoder(img, enc_in, weights);
  enc_out.image_embeddings.SetName("pix_raw");
  s2v::MemorizeInputs mem_in = s2v::MakeMemorizeInputs(config);
  s2v::TfTensor mem_out = s2v::BuildMemorize(config, mem_in, weights, &cache);
  s2v::MemCondInputs mc_in = s2v::MakeMemCondInputs(config, 2);
  s2v::TfTensor mc_out = s2v::BuildMemCond(config, 2, mc_in, weights, &cache);

  ModelFactory factory;
  auto add_sig = [&](std::vector<s2v::TfTensor> ins,
                     std::vector<s2v::TfTensor> outs, const std::string& name) {
    std::vector<::litert::tensor::TensorHandle> ih, oh;
    for (auto& t : ins) ih.push_back(t);
    for (auto& t : outs) oh.push_back(t);
    return factory.AddSignature(ih, oh, name);
  };
  if (st = add_sig(enc_in.AsList(), enc_out.AsList(), "encode"); !st.ok()) return st;
  if (st = add_sig(mem_in.AsList(), {mem_out}, "memorize"); !st.ok()) return st;
  if (st = add_sig(mc_in.AsList(), {mc_out}, "memcond2"); !st.ok()) return st;
  const std::string path = absl::GetFlag(FLAGS_tflite_path);
  if (st = factory.Save(path); !st.ok()) return st;
  std::cout << "Serialized: " << path << std::endl;

  auto env = ::litert::Environment::Create({});
  if (!env) return absl::InternalError("Environment::Create failed");
  auto options = ::litert::Options::Create();
  if (!options) return absl::InternalError("Options::Create failed");
  options->SetHardwareAccelerators(::litert::HwAccelerators::kCpu);
  auto runner_or = LitertDynamicRunner::Create(*env, path, *options);
  if (!runner_or.ok()) return runner_or.status();
  auto runner = std::move(*runner_or);

  bool all = true;
  // encode
  if (st = Feed(runner, "encode", "pixels", parity, "pixels", {1, S, S, 3}); !st.ok()) return st;
  if (st = runner.Run("encode"); !st.ok()) return st;
  all &= Compare(runner, "encode", "pix_raw", Host(parity, "pix_raw"), 0.9999);
  all &= Compare(runner, "encode", "feat_s1", Host(parity, "feat_s1"), 0.9999);
  all &= Compare(runner, "encode", "feat_s0", Host(parity, "feat_s0"), 0.9999);
  // memorize (memory encoder + perceiver), fed the HF features
  for (int i = 0; i < 2; ++i) {
    if (st = Feed(runner, "memorize", "pix_raw", parity, "pix_raw", {1, g, g, 256}); !st.ok()) return st;
    if (st = Feed(runner, "memorize", "mask_for_mem", parity,
                  absl::StrCat("mask_for_mem", i), {1, S, S, 1}); !st.ok()) return st;
    if (st = runner.SetInput("memorize", "occ",
                             Create("occ", Type::kFP32, {1, 1, 1}, std::vector<float>{0.0f}));
        !st.ok()) return st;
    if (st = runner.Run("memorize"); !st.ok()) return st;
    all &= Compare(runner, "memorize", "mem", Host(parity, absl::StrCat("mem", i)), 0.9999);
  }
  // memcond2 over the HF bank
  const int L = config.mem_len(2);
  if (st = Feed(runner, "memcond2", "pix_raw", parity, "pix_raw", {1, g, g, 256}); !st.ok()) return st;
  if (st = Feed(runner, "memcond2", "mem_bank", parity, "mem_bank", {1, 2, config.slot_len(), 64}); !st.ok()) return st;
  if (st = Feed(runner, "memcond2", "slot_tpe", parity, "slot_tpe", {1, 2, 1, 64}); !st.ok()) return st;
  if (st = Feed(runner, "memcond2", "ptr_tok", parity, "ptr_tok", {1, 1, 64, 64}); !st.ok()) return st;
  if (st = Feed(runner, "memcond2", "ptr_pos", parity, "ptr_pos", {1, 1, 64, 64}); !st.ok()) return st;
  if (st = Feed(runner, "memcond2", "key_mask", parity, "key_mask", {1, 1, 1, L}); !st.ok()) return st;
  if (st = runner.Run("memcond2"); !st.ok()) return st;
  all &= Compare(runner, "memcond2", "pix_feat", Host(parity, "pix_feat"), 0.9999);

  std::cout << (all ? "ALL PASS" : "SOME FAILED") << std::endl;
  return all ? absl::OkStatus() : absl::InternalError("parity failed");
}

}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::Status status = Run();
  if (!status.ok()) {
    std::cerr << status << std::endl;
    return 1;
  }
  return 0;
}
