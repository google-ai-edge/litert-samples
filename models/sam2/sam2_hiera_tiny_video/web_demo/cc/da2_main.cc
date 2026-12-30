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

// Authors the Depth Anything V2 Small "depth" model with the Tensor API.
//
//   da2_main --weights=artifacts/da2_small.safetensors --input_size=384 \
//     --grid=27 --out=app/public/models/da2_s384_d378.tflite

#include <chrono>
#include <iostream>
#include <string>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "da2_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_weights.h"
#include "tensor/backends/tflite/tflite_flatbuffer_conversion.h"

ABSL_FLAG(std::string, weights, "", "da2_small.safetensors (tools/export_da2.py)");
ABSL_FLAG(int, input_size, 384, "S: side of the SAM 2 pixels tensor");
ABSL_FLAG(int, grid, 27, "Patches per side (depth side = 14 * grid)");
ABSL_FLAG(std::string, out, "/tmp/da2.tflite", "Output .tflite");
ABSL_FLAG(bool, emit_disparity, false, "Also output raw disparity (verify)");
ABSL_FLAG(std::string, attention, "raw", "raw | sdpa");
ABSL_FLAG(std::string, norms, "raw", "raw | composite");
ABSL_FLAG(bool, fp16_safe, false,
          "Clamp LayerNorm & disparity eps >= 1e-4 for FP16 GPU safety");

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  namespace da2 = sam2_chain::da2;
  const auto t0 = std::chrono::steady_clock::now();
  da2::Da2Config cfg;
  cfg.input_size = absl::GetFlag(FLAGS_input_size);
  cfg.grid = absl::GetFlag(FLAGS_grid);
  cfg.emit_disparity = absl::GetFlag(FLAGS_emit_disparity);
  const std::string attention = absl::GetFlag(FLAGS_attention);
  const std::string norms = absl::GetFlag(FLAGS_norms);
  if (attention != "raw" && attention != "sdpa") {
    std::cerr << "error: --attention must be raw|sdpa" << std::endl;
    return 1;
  }
  if (norms != "raw" && norms != "composite") {
    std::cerr << "error: --norms must be raw|composite" << std::endl;
    return 1;
  }
  cfg.use_sdpa_composite = attention == "sdpa";
  cfg.use_layer_norm_composite = norms == "composite";
  cfg.fp16_safe = absl::GetFlag(FLAGS_fp16_safe);
  da2::WeightMap weights;
  if (auto st = ::litert::tensor::examples::sam2::LoadWeightSpecs(
          absl::GetFlag(FLAGS_weights), da2::GetDa2WeightSpecs(cfg), weights);
      !st.ok()) {
    std::cerr << "error: " << st << std::endl;
    return 1;
  }
  ::litert::tensor::ModelFactory factory;
  if (auto st = da2::AddDepthSignature(factory, cfg, weights); !st.ok()) {
    std::cerr << "error: " << st << std::endl;
    return 1;
  }
  if (auto st = factory.Save(absl::GetFlag(FLAGS_out)); !st.ok()) {
    std::cerr << "error: " << st << std::endl;
    return 1;
  }
  std::cout << "built " << absl::GetFlag(FLAGS_out) << " (S=" << cfg.input_size
            << ", D=" << cfg.depth_size() << ") in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
            << " s" << std::endl;
  return 0;
}
