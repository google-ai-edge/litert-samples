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

// Depth Anything V2 Small (DINOv2 ViT-S/14 + DPT head) authored with the
// LiteRT Tensor API, built to sit inside the SAM 2 ModelChain:
//
//   depth   pixels [1,S,S,3] -> depth [1,D,D,1]      (D = 14 * grid)
//
// `pixels` is the SAME tensor the SAM 2 `preprocess` signature writes (both
// models use ImageNet normalization), so in the pipeline the depth stage is a
// second consumer of that buffer: no upload, no extra preprocessing. The graph
// resizes S -> D itself and emits depth already min/max-normalized to [0,1]
// (1 = nearest), so the composite binds it directly with no readback.
//
// Build-time rewrites (exact up to float rounding, checked against HF by
// tools/verify_da2.py):
//   - LayerScale folded into attention o_proj and mlp.fc2 rows.
//   - 1/sqrt(head_dim) folded into the Q rows; Q, K, V merged into one FC.
//   - The backbone's final LayerNorm affine folded into each reassemble
//     projection (the graph only normalizes).
//   - Reassemble 1x1 projection + ConvTranspose(k=s) fused into one
//     FullyConnected + DepthToSpace (taps never overlap, so the projection's
//     bias becomes a per-tap bias).
//   - Fusion-block 1x1 projections moved before their bilinear upsample (a
//     1x1 conv commutes with bilinear interpolation): 4x fewer MACs.
//   - The unused first-layer residual unit is dropped.

#ifndef SAM2_WEB_TENSORAPI_CC_DA2_GRAPH_H_
#define SAM2_WEB_TENSORAPI_CC_DA2_GRAPH_H_

#include <algorithm>
#include <array>
#include <functional>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_graph.h"
#include "tensor/backends/tflite/tflite_flatbuffer_conversion.h"

namespace sam2_chain::da2 {

using TfTensor = ::litert::tensor::examples::sam2::TfTensor;
using WeightMap = ::litert::tensor::examples::sam2::WeightMap;
using WeightSpec = ::litert::tensor::examples::sam2::WeightSpec;

struct Da2Config {
  int input_size = 384;  // S: the SAM 2 pixels tensor this model reads
  int grid = 27;         // patches per side; depth side D = 14 * grid
  int dim = 384;
  int heads = 6;
  int layers = 12;
  int mlp = 1536;
  std::array<int, 4> taps = {2, 5, 8, 11};          // out_indices - 1
  std::array<int, 4> neck = {48, 96, 192, 384};
  std::array<int, 4> factor = {4, 2, 1, 0};         // 0 = stride-2 conv
  int fusion = 64;
  int head_hidden = 32;
  float ln_eps = 1e-6f;
  // Also output the raw relative disparity ("disparity") for verification.
  bool emit_disparity = false;
  // Emit fused StableHLOComposite ops for GPU delegates (odml.layer_norm,
  // odml.scaled_dot_product_attention). Exact decompositions keep CPU/raw
  // paths numerically identical.
  bool use_sdpa_composite = false;
  bool use_layer_norm_composite = false;
  // Clamp LayerNorm and disparity normalization epsilons above FP16 min normal
  // (6.1e-5) so FP16 GPU delegates (e.g. Apple Metal WebGPU) do not flush 1e-6
  // to 0 and produce Inf/NaN.
  bool fp16_safe = false;

  int patch() const { return 14; }
  int depth_size() const { return 14 * grid; }
  int tokens() const { return grid * grid + 1; }
  float effective_ln_eps() const {
    return fp16_safe ? std::max(ln_eps, 1e-4f) : ln_eps;
  }
  float effective_disp_eps() const { return fp16_safe ? 1e-4f : 1e-6f; }
};

// Every weight the graph reads (names as written by tools/export_da2.py).
std::vector<WeightSpec> GetDa2WeightSpecs(const Da2Config& config);

using DepthSignatureSink = std::function<absl::Status(
    const std::string& name, const std::vector<TfTensor>& inputs,
    const std::vector<TfTensor>& outputs)>;

// Adds the "depth" signature directly to a SignatureSink (e.g. ML Drift).
absl::Status AddDepthSignature(const DepthSignatureSink& sink,
                               const Da2Config& config,
                               const WeightMap& weights);

// Adds the "depth" signature.
absl::Status AddDepthSignature(::litert::tensor::ModelFactory& factory,
                               const Da2Config& config,
                               const WeightMap& weights);

}  // namespace sam2_chain::da2

#endif  // SAM2_WEB_TENSORAPI_CC_DA2_GRAPH_H_
