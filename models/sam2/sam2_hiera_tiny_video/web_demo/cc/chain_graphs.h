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

// Tensor API graphs for the SAM 2 ModelChain pipeline.
//
// Two models, both authored here with the LiteRT Tensor API and serialized by
// ModelFactory (no converter):
//
//   SAM 2 model (per input size, shared weights across signatures):
//     encode          pixels -> pix_raw, feat_s1, feat_s0 (Hiera + FPN)
//     prompt{1..8}    decode k clicks + in-graph post + memory encoder
//     track{2,7}      memory attention over N memory slots + 16 object
//                     pointers, each bound as its OWN input tensor (the bank
//                     is concatenated in-graph), then decode + post + memorize
//
//   Frame model (per video geometry, built at run time):
//     preprocess      RGBA frame [1,H,stride,4] in [0,1] -> pixels [1,S,S,3]
//                     (crop, anti-alias average pool, bilinear resize,
//                     ImageNet normalization)
//     composite       frame + up to kMaxObjects low-res mask logits + effect
//                     parameters -> display RGB [1,H,W,3] (bilinear upsample,
//                     signed distance to the boundary, fill / outline over the
//                     frame, or a union matte for spotlight / green cutout)
//
// Taking every memory slot as a separate input makes the memory bank pure
// buffer binding: the host points mem_k / ptr_k at buffers earlier steps
// wrote, with no copies.

#ifndef SAM2_WEB_TENSORAPI_CC_CHAIN_GRAPHS_H_
#define SAM2_WEB_TENSORAPI_CC_CHAIN_GRAPHS_H_

#include <array>
#include <functional>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_graph.h"
#include "tensor/backends/tflite/tflite_flatbuffer_conversion.h"

namespace sam2_chain {

namespace s2v = ::litert::tensor::examples::sam2_video;
using TfTensor = ::litert::tensor::examples::sam2::TfTensor;
using WeightMap = ::litert::tensor::examples::sam2::WeightMap;
using ::litert::tensor::ModelFactory;

inline constexpr int kMaxObjects = 8;
inline constexpr int kMaxClicks = 8;
inline constexpr int kNumPtrFrames = 16;
inline constexpr int kPtrSplit = 4;
inline constexpr int kMemCh = 64;
inline constexpr int kHidden = 256;

using Rgb = std::array<float, 3>;  // 0..1

// Object colours (the web demo's palette) and the cutout background.
inline constexpr std::array<Rgb, kMaxObjects> kPalette = {{
    {76 / 255.f, 141 / 255.f, 255 / 255.f},
    {255 / 255.f, 158 / 255.f, 44 / 255.f},
    {62 / 255.f, 207 / 255.f, 142 / 255.f},
    {240 / 255.f, 82 / 255.f, 156 / 255.f},
    {170 / 255.f, 110 / 255.f, 255 / 255.f},
    {250 / 255.f, 204 / 255.f, 21 / 255.f},
    {56 / 255.f, 217 / 255.f, 232 / 255.f},
    {248 / 255.f, 113 / 255.f, 113 / 255.f},
}};
inline constexpr Rgb kCutoutGreen = {0.f, 177 / 255.f, 64 / 255.f};

// Row layout of the RGBA frame tensor. stride >= width: WebGPU texture ->
// buffer copies need 256-byte rows (16 rgba32float texels), so the browser
// passes padded rows and the graph crops them.
struct FrameGeometry {
  int width = 0;
  int height = 0;
  int stride = 0;
  static FrameGeometry For(int width, int height) {
    return {width, height, (width + 15) / 16 * 16};
  }
};

// Anti-alias average-pool factors applied before the bilinear resize to S.
struct PoolFactors {
  int ky = 1, kx = 1;
};
PoolFactors PreprocessPool(const FrameGeometry& geo, int image_size);

// composite's `fx` input [1,1,1,kFxCount], one parameter per entry.
enum FxIndex {
  kFxFill = 0,    // overlay fill opacity (0.5), 0 in matte modes
  kFxRing = 1,    // outline opacity (0.95), 0 = no outline
  kFxStroke = 2,  // outline width, display px
  kFxMatte = 3,   // 1 = spotlight / cutout (union matte), 0 = overlay
  kFxSpot = 4,    // matte background: 1 = dimmed grey frame, 0 = green
  kFxDepth = 5,   // composite_depth: depth colormap mix under the overlay
  kFxBokeh = 6,   // composite_depth: depth-of-field blur around the objects
  kFxCount = 8,
};
enum class Effect { kOverlay, kSpotlight, kCutout, kDepth, kBokeh };
std::array<float, kFxCount> EffectParams(Effect effect, float stroke_px);
// Effects rendered by composite_depth (they need the Depth Anything model).
inline bool UsesDepth(Effect e) {
  return e == Effect::kDepth || e == Effect::kBokeh;
}

// Encode, prompt{1..max_clicks} and track{n} for n in `track_nmms` (must hold
// 7: the pipeline probes track7). Every signature costs LiteRT.js a staged copy
// of its constants, so the browser exports only what it runs. `track_sparse` is the baked
// sparse prompt row pair for tracked frames (host consts "track_sparse").
// For each B in `track_batches` (>= 2) also trackb{B}_{2,7}: B objects in one
// graph (inputs m{i}_{k} / p{i}_{k}, outputs mem{i} / ptr{i} / low_mask{i} /
// object_score{i} / iou{i}; tables slot_tpe [1,B*n,1,64], ptr_pos
// [1,B,64,64], key_mask [1,B,1,n*hw+64], object-major).
// Callback that consumes one authored Tensor API signature (inputs, outputs)
// without forcing .tflite serialization. Both ModelFactory (.tflite) and direct
// ML Drift lowering (GpuModel -> Metal / WebGPU) implement this sink.
using SignatureSink = std::function<absl::Status(
    const std::string& name, const std::vector<TfTensor>& inputs,
    const std::vector<TfTensor>& outputs)>;

absl::Status AddSam2Signatures(const SignatureSink& sink,
                               const s2v::Sam2VideoConfig& config,
                               const WeightMap& weights,
                               const std::vector<float>& track_sparse,
                               const std::vector<int>& track_batches = {},
                               const std::vector<int>& track_nmms = {2, 7},
                               int max_clicks = kMaxClicks);

absl::Status AddSam2Signatures(ModelFactory& factory,
                               const s2v::Sam2VideoConfig& config,
                               const WeightMap& weights,
                               const std::vector<float>& track_sparse,
                               const std::vector<int>& track_batches = {},
                               const std::vector<int>& track_nmms = {2, 7},
                               int max_clicks = kMaxClicks);

struct FrameModelOptions {
  // Emit dedicated lightweight composite signatures per effect
  // (composite_overlay, composite_matte, composite_depth, composite_bokeh) so
  // unused branches never execute on the GPU.
  bool specialized_composites = true;
  // Compute mask signed-distance gradients at min(H, 2*mg) x min(W, 2*mg)
  // instead of full display resolution (up to 25x fewer SDF pixels at 720p).
  bool fast_composite = false;
  // Pack(t) also estimates the global camera shift on the GPU (see
  // AddPackSignature `cam`), so the host never reads frame pixels back.
  bool pack_cam = false;
};

// Preprocess + composite for one frame geometry. With depth_size > 0 also
// composite_depth (and composite_bokeh when specialized_composites is true):
// composite + a `depth` input [1,D,D,1] in [0,1] (the Depth Anything output,
// 1 = nearest) for the depth view and the depth-of-field effect.
absl::Status AddFrameSignatures(const SignatureSink& sink,
                                const FrameGeometry& geo, int image_size,
                                int depth_size = 0,
                                FrameModelOptions options = {});

absl::Status AddFrameSignatures(ModelFactory& factory,
                                const FrameGeometry& geo, int image_size,
                                int depth_size = 0,
                                FrameModelOptions options = {});

// Relation features (RelFeatures), computed on the accelerator from the 6
// mask logit maps [1,mg,mg] and the nearness map [1,mg,mg,1] (1 = nearest;
// null: no depth). Coordinates are in [0,1] of the mask grid. Layout:
//   [B,4]    per object: area (cells), sum x, sum y, sum nearness
//   4 x [B]  per object, x / y cell indices: (xmax+1)/mg, 1 - xmin/mg,
//            (ymax+1)/mg, 1 - ymin/mg (0 when the mask is empty)
//   [2B, G*B] pair sums: row i < B: sum mask_i * col; row B+i: sum mask_i*y*col;
//            column g*B+j, group g: 0 mask_j, 1..8 mask_j dilated by
//            kRelDilations (Chebyshev), 9 = cells within 3 of j whose
//            nearness matches j's local nearness (|d| < 0.06), 10 = j's
//            orthogonal convex hull
//   [2]      nearness normalisation lo, hi (2nd / 98th percentile of the
//            depth rescaled to [0,1] by its min / max)
// B = kMaxObjects, G = kRelPairGroups.
inline constexpr int kRelObjStats = 4;
inline constexpr int kRelDilations[] = {1, 2, 3, 4, 6, 8, 12, 16};
inline constexpr int kRelPairGroups = 11;
inline constexpr int kRelDepthBins = 64;  // nearness percentile histogram
int RelFeatureCount();
int EffectiveRelGrid(int image_size, int rel_grid);
TfTensor RelFeatures(const std::vector<TfTensor>& logits, const TfTensor* depth,
                     int mg, int rel_grid = 0);

// pack: everything the host reads per analysed frame in ONE buffer (one
// readback / sync): packed [1, 6*mg*mg (mask logits, if maps) + 6 (object
// scores) + 6 (ious) + mg*mg (depth resized to the mask grid, if depth_size
// > 0 and maps) + RelFeatureCount() (if feats)], mg = image_size / 4.
// `rel_grid`: optional downsampled grid for RelFeatures (0 = full mg; e.g. 48
// cuts OrthoHull FLOPs by ~16x and depth histogram memory by 8x).
// `cam`: + (2R+1)^2 floats: normalized cross-correlation of this frame's
// thumbnail with the previous Pack's at every shift (dy, dx) in [-R, R]^2,
// row-major in dy; CamShiftFromScores turns them into the camera shift in
// thumbnail pixels (x: frame width / T, y: frame height / T per unit, T =
// CamThumbSize). Extra inputs `pixels` [1,S,S,3] (the preprocess output) and
// `cam_prev` [1,T,T]; extra output `cam_thumb` [1,T,T] that the host binds as
// the next Pack's `cam_prev` (ping-pong buffers).
inline constexpr int kCamThumbDiv = 4;   // T = image_size / 4 (96 at 384 px)
inline constexpr int kCamRange = 6;      // exhaustive search over +-6 thumbnail px
inline int CamThumbSize(int image_size) { return image_size / kCamThumbDiv; }
inline constexpr int kCamScores = (2 * kCamRange + 1) * (2 * kCamRange + 1);
TfTensor CameraShift(const TfTensor& pixels, const TfTensor& prev, int image_size,
                     TfTensor* thumb_out);
// (dx, dy) in thumbnail px from the kCamScores pack floats: the peak plus a
// parabola through its 4 neighbours (live/main.ts camShift mirrors it).
std::array<float, 2> CamShiftFromScores(const float* ncc);

absl::Status AddPackSignature(const SignatureSink& sink, int image_size,
                              int depth_size, bool maps = true, bool feats = false,
                              int rel_grid = 0, bool cam = false);

absl::Status AddPackSignature(ModelFactory& factory, int image_size,
                              int depth_size, bool maps = true, bool feats = false,
                              int rel_grid = 0, bool cam = false);

// Signature names.
std::string PromptSignature(int clicks);   // "prompt{k}"
std::string TrackSignature(int nmm);       // "track{n}"
std::string MemInput(int slot);            // "mem_{k}"
std::string PtrInput(int slot);            // "ptr_{k}"
std::string MaskInput(int object);         // "mask_{k}"
std::string TrackBatchSignature(int batch, int nmm);  // "trackb{B}_{n}"
std::string BatchMemInput(int object, int slot);      // "m{i}_{k}"
std::string BatchPtrInput(int object, int slot);      // "p{i}_{k}"

}  // namespace sam2_chain

#endif  // SAM2_WEB_TENSORAPI_CC_CHAIN_GRAPHS_H_
