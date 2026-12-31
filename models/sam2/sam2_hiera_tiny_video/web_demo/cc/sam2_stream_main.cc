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

// Persistent real-time analysis server: SAM 2 (+ Depth Anything V2)
// as LiteRT ModelChains, driven frame by frame over
// stdin / stdout. Models are compiled once; every frame is
//
//   upload RGBA -> preprocess + encode (+ depth) -> prompts -> ONE batched
//   track step for all objects -> pack -> ONE readback
//
// Protocol (requests are text lines; F carries a binary payload):
//   G <w> <h>                   set the frame geometry (re-authors the frame
//                               model) and reset -> "OK <packed floats>"
//   P <obj> <t> <x> <y> <label> [<x> <y> <label> ...]
//                               prompt object <obj> on frame t (coordinates
//                               normalized to the frame; label 1 / 0 click,
//                               2 / 3 box corners); applied when frame t runs
//   C <obj>                     forget object <obj>
//   R                           reset (new clip): objects, caches, prompts
//   F <t> <flags>\n<w*h*4 bytes RGBA>
//                               analyse frame t; flags: 1 = depth
//                               -> "D <t> <depth frame> <bytes>\n" + packed
//                               float32 (AddPackSignature layout)
//   Q                           quit
// Logs go to stderr; stdout carries only the protocol.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "chain_graphs.h"
#include "host_plan.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_weights.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_weights.h"
#include "sam2_pipeline.h"
#include "tensor/backends/tflite/tflite_flatbuffer_conversion.h"

ABSL_FLAG(std::string, weights, "", "sam2_tiny_{S}_video.safetensors");
ABSL_FLAG(int, image_size, 384, "Model input side");
ABSL_FLAG(std::string, host_consts, "", "sam2_host_consts.safetensors");
ABSL_FLAG(std::string, sam2_tflite, "/tmp/sam2_stream.tflite",
          "Where the SAM 2 model is serialized (rebuilt unless --reuse_tflite)");
ABSL_FLAG(bool, reuse_tflite, true, "Load --sam2_tflite if it exists");
ABSL_FLAG(std::string, accelerator, "gpu", "cpu | gpu");
ABSL_FLAG(std::string, gpu_precision, "fp32", "SAM 2: fp16 | fp32");
ABSL_FLAG(std::string, gpu_buffer_storage, "default",
          "default | buffer | texture2d");
ABSL_FLAG(std::string, attention, "raw", "raw | sdpa (SAM 2 build)");
ABSL_FLAG(std::string, norms, "raw", "raw | composite (SAM 2 build)");
ABSL_FLAG(int, rel_grid, 0,
          "RelFeatures grid size (0 = mask_grid, e.g. 48 for faster GPU pack)");
ABSL_FLAG(std::string, depth_tflite, "", "Depth Anything model (optional)");
ABSL_FLAG(std::string, depth_precision, "fp16", "Depth model GPU precision");
ABSL_FLAG(int, nmm, 7, "Memory slots: 2 | 7");
ABSL_FLAG(std::string, track_batches, "2,3,4,5,6,7,8",
          "Batch sizes with a trackb{B} signature");
ABSL_FLAG(std::string, track_nmms, "2,7", "Memory sizes exported as track{n} (must hold 7)");
ABSL_FLAG(int, max_clicks, 8, "Export prompt{1..max_clicks}");
ABSL_FLAG(bool, pack_maps, true, "Pack mask logits + depth maps");
ABSL_FLAG(bool, pack_feats, false, "Pack GPU relation features (RelFeatures)");
ABSL_FLAG(std::string, scratch_dir, "/tmp", "Frame model scratch directory");

namespace {

using namespace sam2_chain;  // NOLINT
namespace sam2 = ::litert::tensor::examples::sam2;
using Clock = std::chrono::steady_clock;

std::vector<int> ParseInts(const std::string& spec) {
  std::vector<int> out;
  for (absl::string_view s : absl::StrSplit(spec, ',', absl::SkipEmpty())) {
    int v;
    if (absl::SimpleAtoi(s, &v)) out.push_back(v);
  }
  return out;
}

absl::StatusOr<litert::Options> MakeOptions(const std::string& precision) {
  auto options = litert::Options::Create();
  if (!options) return absl::InternalError("Options::Create failed");
  const bool gpu = absl::GetFlag(FLAGS_accelerator) == "gpu";
  options->SetHardwareAccelerators(gpu ? litert::HwAccelerators::kGpu
                                       : litert::HwAccelerators::kCpu);
  if (gpu) {
    auto gpu_options = options->GetGpuOptions();
    if (gpu_options) {
      if (precision == "fp32") {
        gpu_options->SetPrecision(litert::GpuOptions::Precision::kFp32);
      } else if (precision != "fp16") {
        return absl::InvalidArgumentError("--gpu_precision must be fp16|fp32");
      }
      const std::string storage = absl::GetFlag(FLAGS_gpu_buffer_storage);
      if (storage == "buffer") {
        gpu_options->SetBufferStorageType(
            litert::GpuOptions::BufferStorageType::kBuffer);
      } else if (storage == "texture2d") {
        gpu_options->SetBufferStorageType(
            litert::GpuOptions::BufferStorageType::kTexture2D);
      } else if (storage != "default") {
        return absl::InvalidArgumentError(
            "--gpu_buffer_storage must be default|buffer|texture2d");
      }
    }
  }
  return std::move(*options);
}

struct PendingPrompt {
  int object, frame;
  std::vector<Click> clicks;
};

absl::Status Run() {
  const int S = absl::GetFlag(FLAGS_image_size);
  auto consts = HostConsts::Load(absl::GetFlag(FLAGS_host_consts));
  if (!consts.ok()) return consts.status();
  const std::vector<int> batches = ParseInts(absl::GetFlag(FLAGS_track_batches));

  const std::string tflite = absl::GetFlag(FLAGS_sam2_tflite);
  if (!(absl::GetFlag(FLAGS_reuse_tflite) && std::ifstream(tflite).good())) {
    s2v::Sam2VideoConfig config;
    config.image.image_size = S;
    const std::string attention = absl::GetFlag(FLAGS_attention);
    const std::string norms = absl::GetFlag(FLAGS_norms);
    if (attention != "raw" && attention != "sdpa") {
      return absl::InvalidArgumentError("--attention must be raw|sdpa");
    }
    if (norms != "raw" && norms != "composite") {
      return absl::InvalidArgumentError("--norms must be raw|composite");
    }
    config.image.use_sdpa_composite = attention == "sdpa";
    config.image.use_layer_norm_composite = norms == "composite";
    std::vector<sam2::WeightSpec> specs = sam2::GetWeightSpecs(config.image);
    std::vector<sam2::WeightSpec> vspecs = s2v::GetVideoWeightSpecs(config);
    specs.insert(specs.end(), vspecs.begin(), vspecs.end());
    WeightMap weights;
    if (auto st = sam2::LoadWeightSpecs(absl::GetFlag(FLAGS_weights), specs, weights);
        !st.ok()) {
      return st;
    }
    ModelFactory factory;
    if (auto st = AddSam2Signatures(factory, config, weights, consts->track_sparse,
                                    batches, ParseInts(absl::GetFlag(FLAGS_track_nmms)),
                                    absl::GetFlag(FLAGS_max_clicks));
        !st.ok()) {
      return st;
    }
    if (auto st = factory.Save(tflite); !st.ok()) return st;
    std::cerr << "built " << tflite << std::endl;
  }

  auto env_or = litert::Environment::Create({});
  if (!env_or) return absl::InternalError("Environment::Create failed");
  auto env = std::make_shared<litert::Environment>(std::move(*env_or));
  auto compile = [&](const std::string& path, const std::string& precision)
      -> absl::StatusOr<std::shared_ptr<litert::CompiledModel>> {
    auto options = MakeOptions(precision);
    if (!options.ok()) return options.status();
    auto model = litert::CompiledModel::Create(*env, path, *options);
    if (!model) {
      return absl::InternalError(
          absl::StrCat("compile ", path, ": ", model.Error().Message()));
    }
    return std::make_shared<litert::CompiledModel>(std::move(*model));
  };
  const std::string prec = absl::GetFlag(FLAGS_gpu_precision);
  const auto t0 = Clock::now();
  auto sam2_model = compile(tflite, prec);
  if (!sam2_model.ok()) return sam2_model.status();

  PipelineOptions popts;
  popts.nmm = absl::GetFlag(FLAGS_nmm);
  popts.track_batches = batches;
  popts.pack_maps = absl::GetFlag(FLAGS_pack_maps);
  popts.pack_feats = absl::GetFlag(FLAGS_pack_feats);
  popts.rel_grid = absl::GetFlag(FLAGS_rel_grid);
  popts.composite = false;
  popts.scratch_dir = absl::GetFlag(FLAGS_scratch_dir);
  auto pipeline = Sam2Pipeline::Create(
      env, *sam2_model, *std::move(consts),
      [&](const std::string& path) { return compile(path, prec); }, popts);
  if (!pipeline.ok()) return pipeline.status();
  Sam2Pipeline& p = **pipeline;
  if (const std::string dt = absl::GetFlag(FLAGS_depth_tflite); !dt.empty()) {
    auto m = compile(dt, absl::GetFlag(FLAGS_depth_precision));
    if (!m.ok()) return m.status();
    if (auto st = p.SetDepthModel(*m); !st.ok()) return st;
  }
  std::cerr << "models compiled in "
            << std::chrono::duration<double>(Clock::now() - t0).count() << " s"
            << std::endl;
  std::cout << "READY {\"image_size\": " << S << ", \"mask_grid\": " << S / 4
            << ", \"objects\": " << kMaxObjects << ", \"depth\": "
            << (p.has_depth() ? 1 : 0) << "}" << std::endl;

  int W = 0, H = 0;
  std::vector<uint8_t> rgba;
  std::vector<float> frame;
  std::vector<PendingPrompt> pending;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    if (cmd == "Q") break;
    if (cmd == "G") {
      in >> W >> H;
      if (auto st = p.SetGeometry(W, H); !st.ok()) return st;
      p.SetResultRetention(8);
      pending.clear();
      rgba.assign(static_cast<size_t>(W) * H * 4, 0);
      frame.assign(static_cast<size_t>(H) * p.geometry().stride * 4, 0.f);
      auto n = p.packed()->PackedSize();
      std::cout << "OK " << (n.ok() ? *n / 4 : 0) << std::endl;
    } else if (cmd == "R") {
      p.Reset();
      pending.clear();
    } else if (cmd == "C") {
      int k;
      in >> k;
      if (k >= 0 && k < kMaxObjects) p.ClearObject(k);
      pending.erase(std::remove_if(pending.begin(), pending.end(),
                                   [&](const PendingPrompt& q) { return q.object == k; }),
                    pending.end());
    } else if (cmd == "P") {
      PendingPrompt q;
      in >> q.object >> q.frame;
      float x, y;
      int l;
      while (in >> x >> y >> l) {
        q.clicks.push_back({std::clamp(x * S, 0.f, S - 1.f),
                            std::clamp(y * S, 0.f, S - 1.f), l});
      }
      if (q.object >= 0 && q.object < kMaxObjects && !q.clicks.empty() &&
          q.clicks.size() <= kMaxClicks) {
        pending.push_back(std::move(q));
      } else {
        std::cerr << "bad prompt: " << line << std::endl;
      }
    } else if (cmd == "F") {
      int t = 0, flags = 0;
      in >> t >> flags;
      if (W == 0) return absl::FailedPreconditionError("F before G");
      if (!std::cin.read(reinterpret_cast<char*>(rgba.data()), rgba.size())) break;
      const int stride = p.geometry().stride;
      for (int y = 0; y < H; ++y) {
        const uint8_t* src = rgba.data() + static_cast<size_t>(y) * W * 4;
        float* dst = frame.data() + static_cast<size_t>(y) * stride * 4;
        for (int x = 0; x < W * 4; ++x) dst[x] = src[x] * (1.f / 255.f);
      }
      if (auto st = WriteFloats(*p.frame(), frame); !st.ok()) return st;
      if (auto st = p.Encode(t, (flags & 1) && p.has_depth()); !st.ok()) return st;
      for (auto it = pending.begin(); it != pending.end();) {
        if (it->frame <= t) {
          if (auto st = p.Prompt(it->object, t, it->clicks); !st.ok()) return st;
          it = pending.erase(it);
        } else {
          ++it;
        }
      }
      if (auto st = p.Track(t); !st.ok()) return st;
      if (auto st = p.Pack(t); !st.ok()) return st;
      auto packed = ReadFloats(*p.packed());
      if (!packed.ok()) return packed.status();
      if (getenv("SAM2_STREAM_DEBUG")) {
        double sum = 0;
        for (float v : *packed) sum += v;
        std::cerr << "frame " << t << " packed " << packed->size() << " sum " << sum;
        for (int k = 0; k < kMaxObjects; ++k) {
          if (const FrameResult* r = p.Result(k, t)) {
            auto s = ReadFloats(*r->object_score);
            std::cerr << " obj" << k << " score " << (s.ok() ? (*s)[0] : -1);
          }
        }
        std::cerr << std::endl;
      }
      std::cout << "D " << t << " " << p.packed_depth_frame() << " "
                << packed->size() * 4 << "\n";
      std::cout.write(reinterpret_cast<const char*>(packed->data()),
                      packed->size() * 4);
      std::cout.flush();
    } else if (!cmd.empty()) {
      std::cerr << "unknown command: " << line << std::endl;
    }
  }
  return absl::OkStatus();
}

}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  std::ios::sync_with_stdio(false);
  if (auto st = Run(); !st.ok()) {
    std::cerr << "error: " << st << std::endl;
    return 1;
  }
  return 0;
}
