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

// EdgeTAM (facebook/EdgeTAM, "EdgeTAM: On-Device Track Anything Model")
// authored on the C++ Tensor API.
//
// EdgeTAM keeps SAM 2's prompt encoder, mask decoder and memory encoder and
// changes three things, so this example reuses the SAM 2 video graphs in
// ../sam2_video and only adds what is new:
//   * Image encoder: a RepViT-M1 backbone (BuildEdgeTamEncoder, below; the
//     export re-parameterizes it, so it is plain 3x3 depthwise / dense convs,
//     squeeze-excite and 1x1 GELU MLPs) under the unchanged SAM 2 FPN neck
//     (sam2::BuildFpnNeck).
//   * Memory encoder output: compressed by the Spatial Perceiver to 512
//     tokens per frame (sam2_video::BuildPerceiver, enabled by
//     Sam2VideoConfig::perceiver).
//   * Memory attention: 2 layers instead of 4, cross-attending to those 512
//     tokens per slot with a per-slot key RoPE table (Sam2VideoConfig::
//     slot_tokens + the export's tables.rope_{cos,sin}_k).
//
// Weights: verify/export_edgetam_weights.py (SAM 2 checkpoint naming for the
// shared parts, so every SAM 2 graph builder consumes the file unchanged).
// The input side must be a multiple of 256 px (16x16 perceiver windows).

#ifndef MODELS_SAM2_SAM2_HIERA_TINY_VIDEO_TENSOR_API_EDGETAM_VIDEO_EDGETAM_GRAPH_H_
#define MODELS_SAM2_SAM2_HIERA_TINY_VIDEO_TENSOR_API_EDGETAM_VIDEO_EDGETAM_GRAPH_H_

#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_config.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_graph.h"

namespace litert::tensor::examples::edgetam {

using ::litert::tensor::examples::sam2::TfTensor;
using ::litert::tensor::examples::sam2::WeightMap;

// Video config for EdgeTAM at `image_size` (multiple of 256): 2 memory-
// attention layers, 512-token perceiver slots, raw (no no_mem fold) encoder
// output like the SAM 2 video pipeline.
sam2_video::Sam2VideoConfig MakeEdgeTamConfig(int image_size);

// pixels [1, S, S, 3] (ImageNet-normalized NHWC) -> the SAM 2 encoder
// contract: image_embeddings [1, S/16, S/16, 256] (raw top-level map),
// feat_s1 [1, S/8, S/8, 64], feat_s0 [1, S/4, S/4, 32].
sam2::EncoderOutputs BuildEdgeTamEncoder(const sam2::Sam2Config& config,
                                         const sam2::EncoderInputs& inputs,
                                         const WeightMap& weights);

}  // namespace litert::tensor::examples::edgetam

#endif  // MODELS_SAM2_SAM2_HIERA_TINY_VIDEO_TENSOR_API_EDGETAM_VIDEO_EDGETAM_GRAPH_H_
