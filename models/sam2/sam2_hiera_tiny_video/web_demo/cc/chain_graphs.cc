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
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/edgetam_video/edgetam_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_graph.h"
#include "tensor/arithmetic.h"
#ifdef SAM2_ENABLE_ML_DRIFT
#include "ml_drift_extra_ops.h"
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#endif
#include "tensor/backends/tflite/arithmetic_tflite.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"

namespace sam2_chain {
namespace {

using ::litert::tensor::OwningCpuBuffer;
using ::litert::tensor::TensorHandle;
using ::litert::tensor::Type;
namespace sam2 = ::litert::tensor::examples::sam2;
namespace edgetam = ::litert::tensor::examples::edgetam;

TfTensor Const(const std::vector<float>& values, std::vector<int> shape) {
  return TfTensor({.type = Type::kFP32,
                   .shape = std::move(shape),
                   .buffer = OwningCpuBuffer::Copy<Type::kFP32>(values)});
}
TfTensor Scalar(float v) { return Const({v}, {1}); }
TfTensor Input(const std::string& name, std::vector<int> shape) {
  return TfTensor(
      {.name = name, .type = Type::kFP32, .shape = std::move(shape)});
}
TfTensor Clamp01(const TfTensor& x) {
  return Minimum(Maximum(x, Scalar(0.f)), Scalar(1.f));
}

SignatureSink FactorySink(ModelFactory& factory) {
  return [&factory](const std::string& name, const std::vector<TfTensor>& ins,
                    const std::vector<TfTensor>& outs) -> absl::Status {
    std::vector<TensorHandle> in_handles(ins.begin(), ins.end());
    std::vector<TensorHandle> out_handles(outs.begin(), outs.end());
    return factory.AddSignature(in_handles, out_handles, name);
  };
}

absl::Status AddSig(const SignatureSink& sink, const std::vector<TfTensor>& ins,
                    const std::vector<TfTensor>& outs,
                    const std::string& name) {
  return sink(name, ins, outs);
}

std::vector<TfTensor> StepInputs(const s2v::VideoDecoderInputs& dec,
                                 const TfTensor& pix_raw) {
  return {pix_raw, dec.feat_s1, dec.feat_s0, dec.nomem};
}

}  // namespace

std::string PromptSignature(int clicks) { return absl::StrCat("prompt", clicks); }
std::string TrackSignature(int nmm) { return absl::StrCat("track", nmm); }
std::string MemInput(int slot) { return absl::StrCat("mem_", slot); }
std::string PtrInput(int slot) { return absl::StrCat("ptr_", slot); }
std::string MaskInput(int object) { return absl::StrCat("mask_", object); }
std::string TrackBatchSignature(int batch, int nmm) {
  return absl::StrCat("trackb", batch, "_", nmm);
}
std::string BatchMemInput(int object, int slot) {
  return absl::StrCat("m", object, "_", slot);
}
std::string BatchPtrInput(int object, int slot) {
  return absl::StrCat("p", object, "_", slot);
}

PoolFactors PreprocessPool(const FrameGeometry& geo, int image_size) {
  return {std::max(1, geo.height / image_size),
          std::max(1, geo.width / image_size)};
}

std::array<float, kFxCount> EffectParams(Effect effect, float stroke_px) {
  std::array<float, kFxCount> fx{};
  fx[kFxStroke] = stroke_px;
  switch (effect) {
    case Effect::kOverlay:
      fx[kFxFill] = 0.5f;
      fx[kFxRing] = stroke_px > 0 ? 0.95f : 0.f;
      break;
    case Effect::kSpotlight:
      fx[kFxMatte] = 1.f;
      fx[kFxSpot] = 1.f;
      break;
    case Effect::kCutout:
      fx[kFxMatte] = 1.f;
      break;
    case Effect::kDepth:
      fx[kFxDepth] = 1.f;
      fx[kFxFill] = 0.25f;
      fx[kFxRing] = stroke_px > 0 ? 0.95f : 0.f;
      break;
    case Effect::kBokeh:
      fx[kFxBokeh] = 1.f;
      break;
  }
  return fx;
}

absl::Status AddSam2Signatures(ModelFactory& factory,
                               const s2v::Sam2VideoConfig& video_config,
                               const WeightMap& weights,
                               const std::vector<float>& track_sparse,
                               const std::vector<int>& track_batches,
                               const std::vector<int>& track_nmms,
                               int max_clicks) {
  return AddSam2Signatures(FactorySink(factory), video_config, weights,
                           track_sparse, track_batches, track_nmms, max_clicks);
}

absl::Status AddSam2Signatures(const SignatureSink& factory,
                               const s2v::Sam2VideoConfig& video_config,
                               const WeightMap& weights,
                               const std::vector<float>& track_sparse,
                               const std::vector<int>& track_batches,
                               const std::vector<int>& track_nmms,
                               int max_clicks) {
  // The encoder emits the raw top-level map; the decoder adds the no-memory
  // row itself on the conditioning frame (nomem input).
  s2v::Sam2VideoConfig config = video_config;
  config.image.fold_no_mem_embed = false;
  const sam2::Sam2Config& img = config.image;
  const int g = img.embed_grid();
  // Tokens per memory slot: (S/16)^2 for SAM 2, 512 perceiver latents for
  // EdgeTAM (config.perceiver).
  const int hw = config.slot_len();
  // One cache for the whole model: signatures share each baked constant.
  s2v::ConstCache cache;

  sam2::EncoderInputs enc_in = sam2::MakeEncoderInputs(img);
  sam2::EncoderOutputs enc_out =
      config.perceiver ? edgetam::BuildEdgeTamEncoder(img, enc_in, weights)
                       : sam2::BuildEncoder(img, enc_in, weights);
  enc_out.image_embeddings.SetName("pix_raw");
  if (auto st = AddSig(factory, enc_in.AsList(), enc_out.AsList(), "encode");
      !st.ok()) {
    return st;
  }

  // prompt{k}: k positive / negative clicks + the not-a-point pad. SAM 2's
  // multimask rule: best of tokens 1..3 for one click, token 0 (unless
  // unstable) for 2+.
  for (int k = 1; k <= std::min(max_clicks, kMaxClicks); ++k) {
    s2v::VideoDecoderInputs in = s2v::MakeVideoDecoderInputs(config);
    TfTensor raw = Input("pix_raw", {1, g, g, img.d_model});
    in.pix_feat = raw;
    in.sparse = Input("sparse", {1, k + 1, kHidden});
    s2v::StepOutputs out =
        s2v::BuildStep(config, in, raw, weights, /*multimask=*/k == 1,
                       /*binarize_mode=*/1, &cache);
    std::vector<TfTensor> ins = StepInputs(in, raw);
    ins.push_back(in.sparse);
    if (auto st = AddSig(factory, ins, out.AsList(), PromptSignature(k));
        !st.ok()) {
      return st;
    }
  }

  // track{n}: memory slots / pointers as separate inputs, bank built in-graph.
  // Concatenate first along axis 1 and Reshape once (saves n+14 Reshape ops).
  for (int n : track_nmms) {
    s2v::MemCondInputs mc = s2v::MakeMemCondInputs(config, n);
    std::vector<TfTensor> mems, ptrs;
    mems.reserve(n);
    ptrs.reserve(kNumPtrFrames);
    for (int k = 0; k < n; ++k) {
      mems.push_back(Input(MemInput(k), {1, hw, kMemCh}));
    }
    for (int k = 0; k < kNumPtrFrames; ++k) {
      ptrs.push_back(Input(PtrInput(k), {1, kHidden}));
    }
    mc.mem_bank = Reshape(
        mems.size() == 1 ? mems[0] : Concatenation(absl::MakeSpan(mems), /*axis=*/1),
        {1, n, hw, kMemCh});
    mc.ptr_tok = Reshape(Concatenation(absl::MakeSpan(ptrs), /*axis=*/1),
                         {1, 1, kNumPtrFrames * kPtrSplit, kMemCh});

    s2v::VideoDecoderInputs dec = s2v::MakeVideoDecoderInputs(config);
    dec.pix_feat = s2v::BuildMemCond(config, n, mc, weights, &cache);
    dec.sparse = Const(track_sparse, {1, 2, kHidden});
    s2v::StepOutputs out = s2v::BuildStep(config, dec, mc.pix_raw, weights,
                                          /*multimask=*/true,
                                          /*binarize_mode=*/0, &cache);

    std::vector<TfTensor> ins = StepInputs(dec, mc.pix_raw);
    ins.insert(ins.end(), mems.begin(), mems.end());
    ins.insert(ins.end(), ptrs.begin(), ptrs.end());
    ins.push_back(mc.slot_tpe);
    ins.push_back(mc.ptr_pos);
    ins.push_back(mc.key_mask);
    if (auto st = AddSig(factory, ins, out.AsList(), TrackSignature(n));
        !st.ok()) {
      return st;
    }
  }

  // trackb{B}_{n}: B objects stepped in ONE graph (same frame). Per object i
  // the bank is still bound slot by slot (m{i}_{k}, p{i}_{k}) and every output
  // is its own tensor (mem{i}, ptr{i}, low_mask{i}, ...), so the host keeps
  // per-object buffers exactly as with track{n}.
  for (int B : track_batches) {
    if (B < 2) continue;
    for (int n : track_nmms) {
      const int np = kNumPtrFrames * kPtrSplit;
      std::vector<TfTensor> mems, ptrs;
      for (int i = 0; i < B; ++i) {
        for (int k = 0; k < n; ++k) {
          mems.push_back(Input(BatchMemInput(i, k), {1, hw, kMemCh}));
        }
      }
      for (int i = 0; i < B; ++i) {
        for (int k = 0; k < kNumPtrFrames; ++k) {
          ptrs.push_back(Input(BatchPtrInput(i, k), {1, kHidden}));
        }
      }
      s2v::MemCondInputs mc = s2v::MakeMemCondInputs(config, n);
      mc.mem_bank = Reshape(Concatenation(absl::MakeSpan(mems), /*axis=*/0),
                            {1, B * n, hw, kMemCh});
      mc.ptr_tok = Reshape(Concatenation(absl::MakeSpan(ptrs), /*axis=*/0),
                           {1, B, np, kMemCh});
      mc.slot_tpe = Input("slot_tpe", {1, B * n, 1, kMemCh});
      mc.ptr_pos = Input("ptr_pos", {1, B, np, kMemCh});
      mc.key_mask = Input("key_mask", {1, B, 1, config.mem_len(n)});

      s2v::VideoDecoderInputs dec = s2v::MakeVideoDecoderInputs(config);
      dec.pix_feat = s2v::BuildMemCond(config, n, mc, weights, &cache, B);
      dec.sparse = Const(track_sparse, {1, 2, kHidden});
      s2v::StepOutputs out = s2v::BuildStep(config, dec, mc.pix_raw, weights,
                                            /*multimask=*/true,
                                            /*binarize_mode=*/0, &cache, B);
      std::vector<TfTensor> outs;
      for (int i = 0; i < B; ++i) {
        auto take = [&](const TfTensor& t, const std::string& name) {
          std::vector<int> begin(t.GetShape().size(), 0), size = t.GetShape();
          begin[0] = i;
          size[0] = 1;
          TfTensor s = Slice(t, begin, size);
          s.SetName(absl::StrCat(name, i));
          outs.push_back(s);
        };
        take(out.mem, "mem");
        take(out.ptr, "ptr");
        take(out.low_mask, "low_mask");
        take(out.object_score, "object_score");
        take(out.iou, "iou");
      }
      std::vector<TfTensor> ins = StepInputs(dec, mc.pix_raw);
      ins.insert(ins.end(), mems.begin(), mems.end());
      ins.insert(ins.end(), ptrs.begin(), ptrs.end());
      ins.push_back(mc.slot_tpe);
      ins.push_back(mc.ptr_pos);
      ins.push_back(mc.key_mask);
      if (auto st = AddSig(factory, ins, outs, TrackBatchSignature(B, n));
          !st.ok()) {
        return st;
      }
    }
  }
  return absl::OkStatus();
}

enum class CompositeMode {
  kAll,       // Legacy universal composite (overlay + matte)
  kOverlay,   // Specialized overlay only (no matte/dim/cutout)
  kMatte,     // Specialized spotlight / cutout only (no 6-object outline loop)
  kDepth,     // Specialized depth Turbo LUT + overlay (no bokeh blur)
  kBokeh,     // Specialized depth-of-field bokeh + overlay (no Turbo LUT)
};

absl::Status AddCompositeMode(const SignatureSink& factory,
                              const FrameGeometry& geo, int image_size,
                              int depth_size, CompositeMode mode,
                              bool fast_composite, const std::string& sig_name);

absl::Status AddFrameSignatures(ModelFactory& factory,
                                const FrameGeometry& geo, int image_size,
                                int depth_size, FrameModelOptions options) {
  return AddFrameSignatures(FactorySink(factory), geo, image_size, depth_size,
                            options);
}

absl::Status AddFrameSignatures(const SignatureSink& factory,
                                const FrameGeometry& geo, int image_size,
                                int depth_size, FrameModelOptions options) {
  const int H = geo.height, W = geo.width, S = image_size;

  // ---- preprocess
  {
    TfTensor frame = Input("frame", {1, H, geo.stride, 4});
    TfTensor rgb = Slice(frame, {0, 0, 0, 0}, {1, H, W, 3});
    const PoolFactors pool = PreprocessPool(geo, S);
    if (pool.ky > 1 || pool.kx > 1) {
      rgb = AveragePool2D(rgb, pool.ky, pool.kx, pool.ky, pool.kx,
                          ::litert::tensor::kPaddingValid);
    }
    TfTensor resized = ResizeBilinear(rgb, {S, S}, /*align_corners=*/false,
                                      /*half_pixel_centers=*/true);
    // (x - mean) / std with x in [0,1]: one multiply-add per channel.
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float std_[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> scale(3), bias(3);
    for (int c = 0; c < 3; ++c) {
      scale[c] = 1.f / std_[c];
      bias[c] = -mean[c] / std_[c];
    }
    TfTensor pixels = Add(Mul(resized, Const(scale, {3})), Const(bias, {3}));
    pixels.SetName("pixels");
    if (auto st = AddSig(factory, {frame}, {pixels}, "preprocess"); !st.ok()) {
      return st;
    }
  }

  if (auto st = AddCompositeMode(factory, geo, S, 0, CompositeMode::kAll,
                                 options.fast_composite, "composite");
      !st.ok()) {
    return st;
  }
  if (options.specialized_composites) {
    if (auto st = AddCompositeMode(factory, geo, S, 0, CompositeMode::kOverlay,
                                   options.fast_composite, "composite_overlay");
        !st.ok()) {
      return st;
    }
    if (auto st = AddCompositeMode(factory, geo, S, 0, CompositeMode::kMatte,
                                   options.fast_composite, "composite_matte");
        !st.ok()) {
      return st;
    }
  }
  if (depth_size > 0) {
    if (auto st = AddCompositeMode(
            factory, geo, S, depth_size,
            options.specialized_composites ? CompositeMode::kDepth
                                           : CompositeMode::kAll,
            options.fast_composite, "composite_depth");
        !st.ok()) {
      return st;
    }
    if (options.specialized_composites) {
      if (auto st = AddCompositeMode(factory, geo, S, depth_size,
                                     CompositeMode::kBokeh,
                                     options.fast_composite, "composite_bokeh");
          !st.ok()) {
        return st;
      }
    }
  }
  return absl::OkStatus();
}

int RelFeatureCount() {
  return kRelObjStats * kMaxObjects + 4 * kMaxObjects +
         2 * kMaxObjects * kMaxObjects * kRelPairGroups + 2;
}

int EffectiveRelGrid(int image_size, int rel_grid) {
  const int mg = image_size / 4;
  return (rel_grid > 0 && rel_grid < mg) ? rel_grid : mg;
}

namespace {

// Constant planes [1, mg, mg, 1] of f(cell index along x or y), baked on the
// host: the GPU delegate rejects ops whose inputs are all constants.
enum class Plane { kCenter, kFarEdge, kFlipped, kOnes, kZeros };
TfTensor CoordPlane(int mg, bool along_x, Plane kind) {
  std::vector<float> v(mg * mg);
  for (int y = 0; y < mg; ++y) {
    for (int x = 0; x < mg; ++x) {
      const float i = static_cast<float>(along_x ? x : y);
      float f = 0.f;
      switch (kind) {
        case Plane::kCenter: f = (i + 0.5f) / mg; break;   // cell centre in [0,1]
        case Plane::kFarEdge: f = (i + 1.f) / mg; break;   // max -> (imax+1)/mg
        case Plane::kFlipped: f = 1.f - i / mg; break;     // max -> 1 - imin/mg
        case Plane::kOnes: f = 1.f; break;
        case Plane::kZeros: f = 0.f; break;
      }
      v[y * mg + x] = f;
    }
  }
  return Const(v, {1, mg, mg, 1});
}

// Prefix-sum matrix [mg, mg]: U[a][b] = 1 if a <= b. X @ U sums each row
// from the left, X @ U^T from the right.
TfTensor UpperOnes(int mg) {
  std::vector<float> v(mg * mg, 0.f);
  for (int a = 0; a < mg; ++a) {
    for (int b = a; b < mg; ++b) v[a * mg + b] = 1.f;
  }
  return Const(v, {mg, mg});
}

TfTensor Pool(const TfTensor& x, int k) {
  return MaxPool2D(x, k, k, 1, 1, ::litert::tensor::kPaddingSame);
}

// Dilation by the Euclidean disk of radius r (cells with dx^2 + dy^2 <= r^2):
// the union of the maximal (2a+1) x (2b+1) rectangles inside the disk.
TfTensor EuclidDisk(const TfTensor& x, int r) {
  std::optional<TfTensor> out;
  for (int a = r; a >= 0; --a) {
    int b = 0;
    while ((b + 1) * (b + 1) + a * a <= r * r) ++b;
    // Skip rectangles inside the previous (wider-b) one.
    if (a < r) {
      int b_prev = 0;
      while ((b_prev + 1) * (b_prev + 1) + (a + 1) * (a + 1) <= r * r) ++b_prev;
      if (b == b_prev) continue;
    }
    TfTensor p = MaxPool2D(x, 2 * b + 1, 2 * a + 1, 1, 1, ::litert::tensor::kPaddingSame);
    out = out ? Maximum(*out, p) : p;
  }
  return *out;
}

// Orthogonal convex hull of each object, [1, mg, mg, B] -> [1, mg, mg, B]:
// a cell is inside if its row has mask cells on both sides AND its column
// does. Row / column extents are prefix sums against the triangular matrix.
TfTensor OrthoHull(const TfTensor& m, int mg, int B) {
  const TfTensor u = UpperOnes(mg);
  auto span = [&](const TfTensor& rows) {  // [1, B*mg, mg]
    TfTensor left = BatchMatMul(rows, u);
    TfTensor right = BatchMatMul(rows, u, false, /*adj_y=*/true);
    return Mul(Clamp01(Mul(left, Scalar(1e3f))),
               Clamp01(Mul(right, Scalar(1e3f))));
  };
  // [1, y, x, B] -> [1, B, y, x]: rows along x.
  TfTensor byx = Transpose(m, std::vector<int>{0, 3, 1, 2});
  TfTensor row = Reshape(span(Reshape(byx, {1, B * mg, mg})), {1, B, mg, mg});
  // [1, y, x, B] -> [1, B, x, y]: rows along y, then back to [B, y, x].
  TfTensor bxy = Transpose(m, std::vector<int>{0, 3, 2, 1});
  TfTensor col = Reshape(span(Reshape(bxy, {1, B * mg, mg})), {1, B, mg, mg});
  col = Transpose(col, std::vector<int>{0, 1, 3, 2});
  return Transpose(Mul(row, col), std::vector<int>{0, 2, 3, 1});
}

}  // namespace

TfTensor RelFeatures(const std::vector<TfTensor>& logits, const TfTensor* depth,
                     int mg, int rel_grid) {
  const int rg = (rel_grid > 0 && rel_grid < mg) ? rel_grid : mg;
  const int B = kMaxObjects, P = rg * rg;
  const float cell_scale = static_cast<float>(mg) / static_cast<float>(rg);
  const float area_scale = cell_scale * cell_scale;
  std::vector<TfTensor> cols;
  for (const TfTensor& l : logits) cols.push_back(Reshape(l, {1, mg, mg, 1}));
  TfTensor logits_4d = Concatenation(absl::MakeSpan(cols), 3);
  if (rg != mg) {
    logits_4d = ResizeBilinear(logits_4d, {rg, rg}, /*align_corners=*/false,
                               /*half_pixel_centers=*/true);
  }
  // Binary masks, one object per channel: every pool below dilates all of
  // them at once.
  TfTensor m = Clamp01(Mul(logits_4d, Scalar(1e3f)));
  const TfTensor xs = CoordPlane(rg, true, Plane::kCenter);
  const TfTensor ys = CoordPlane(rg, false, Plane::kCenter);

  // Nearness normalized per frame to its 2nd / 98th percentiles (as the host
  // reference does), from a K-bin cumulative histogram: rescale depth to
  // u in [0,1] by its min / max, broadcast it against K thresholds (an outer
  // product with ones, so every op stays rank-uniform for the GPU), and count
  // the thresholds whose CDF is still below 2% / 98%.
  TfTensor nd = CoordPlane(rg, true, Plane::kZeros);
  TfTensor lo = Scalar(0.f), hi = Scalar(0.f);
  if (depth != nullptr) {
    TfTensor depth_rg =
        (rg != mg) ? ResizeBilinear(*depth, {rg, rg}, false, true) : *depth;
    const int K = (rg <= 48) ? 32 : kRelDepthBins;
    TfTensor dmax = ReduceMax(depth_rg, {1, 2, 3}, true);
    TfTensor dmin = Mul(ReduceMax(Mul(depth_rg, Scalar(-1.f)), {1, 2, 3}, true), Scalar(-1.f));
    TfTensor u = Div(Sub(depth_rg, dmin), Maximum(Sub(dmax, dmin), Scalar(1e-6f)));
    std::vector<float> thr(K);
    for (int k = 0; k < K; ++k) thr[k] = (k + 0.5f) / K;
    TfTensor wide = BatchMatMul(Reshape(u, {1, P, 1}), Const(std::vector<float>(K, 1.f), {1, K}));
    TfTensor below = Clamp01(Mul(Sub(Const(thr, {K}), wide), Scalar(1e4f)));  // u <= t_k
    TfTensor cdf = Mean(below, {1}, true);                                       // [1,1,K]
    auto quantile = [&](float q) {
      return Mean(Clamp01(Mul(Sub(Scalar(q), cdf), Scalar(1e4f))), {2}, true);  // [1,1,1]
    };
    lo = Reshape(quantile(0.02f), {1, 1, 1, 1});
    hi = Reshape(quantile(0.98f), {1, 1, 1, 1});
    nd = Clamp01(Div(Sub(u, lo), Maximum(Sub(hi, lo), Scalar(1e-6f))));
  }

  // Per object: area, sum x, sum y, sum nearness (one matmul over cells).
  TfTensor ones = CoordPlane(rg, true, Plane::kOnes);
  std::vector<TfTensor> gcols = {ones, xs, ys, nd};
  TfTensor g = Concatenation(absl::MakeSpan(gcols), 3);
  TfTensor mt = Transpose(Reshape(m, {1, P, B}), std::vector<int>{0, 2, 1});
  TfTensor stats = BatchMatMul(mt, Reshape(g, {1, P, kRelObjStats}));  // [1,B,4]
  if (rg != mg) {
    stats = Mul(stats, Scalar(area_scale));
  }
  // Bounding boxes: max of (x+1)/rg and of 1 - x/rg over the mask.
  const TfTensor xe = CoordPlane(rg, true, Plane::kFarEdge);
  const TfTensor ye = CoordPlane(rg, false, Plane::kFarEdge);
  auto box = [&](const TfTensor& plane) {
    return Reshape(ReduceMax(Mul(m, plane), {1, 2}, false), {1, B});
  };
  const TfTensor flip_x = CoordPlane(rg, true, Plane::kFlipped);
  const TfTensor flip_y = CoordPlane(rg, false, Plane::kFlipped);
  std::vector<TfTensor> boxes = {box(xe), box(flip_x), box(ye), box(flip_y)};

  // Dilations: d_r covers every cell within r of the object. Radii <= 3 (the
  // contact / band thresholds the rules use) are exact Euclidean disks, each
  // a union of the largest rectangles inside it (one max pool per
  // rectangle); larger radii are Chebyshev squares grown from radius 3.
  std::vector<TfTensor> right = {m};
  TfTensor d3 = m, d = m;
  int r = 0;
  for (int raw_target : kRelDilations) {
    const int target = (rg != mg) ? std::max(1, (raw_target * rg + mg / 2) / mg)
                                  : raw_target;
    if (target <= 3) {
      d = EuclidDisk(m, target);
      r = target;
    } else {
      while (r < target) {
        const int step = std::min(target - r, 4);
        d = Pool(d, 2 * step + 1);
        r += step;
      }
    }
    if (raw_target == 3) d3 = d;
    right.push_back(d);
  }
  // Depth continuity across the facing boundary: cells within 3 of object b
  // whose nearness matches b's nearby nearness within 0.06. "Nearby" is b's
  // mean nearness in the smallest window (3, 5, 7) that holds b cells, the
  // closest the pools get to the host's nearest-cell lookup.
  TfTensor cont = Mul(d3, Scalar(0.f));
  if (depth != nullptr) {
    TfTensor md = Mul(m, nd), nb, has;
    for (int k : {7, 5, 3}) {
      TfTensor den = AveragePool2D(m, k, k, 1, 1, ::litert::tensor::kPaddingSame);
      TfTensor mean = Div(AveragePool2D(md, k, k, 1, 1, ::litert::tensor::kPaddingSame),
                          Maximum(den, Scalar(1e-6f)));
      TfTensor h = Clamp01(Mul(den, Scalar(1e4f)));
      if (k == 7) {
        nb = mean;
        has = h;
      } else {
        nb = Add(nb, Mul(h, Sub(mean, nb)));  // the smaller window wins where it has cells
      }
    }
    TfTensor ok = Clamp01(Mul(Sub(Scalar(0.06f), Abs(Sub(nd, nb))), Scalar(1e4f)));
    cont = Mul(Mul(d3, ok), has);
  }
  right.push_back(cont);
  right.push_back(OrthoHull(m, rg, B));

  // Pairwise sums: rows i = mask i and mask i * y, columns = (group, j).
  std::vector<TfTensor> lcols = {m, Mul(m, ys)};
  TfTensor left = Concatenation(absl::MakeSpan(lcols), 3);
  TfTensor lt = Transpose(Reshape(left, {1, P, 2 * B}), std::vector<int>{0, 2, 1});
  TfTensor rt = Reshape(Concatenation(absl::MakeSpan(right), 3),
                        {1, P, B * kRelPairGroups});
  TfTensor pair = BatchMatMul(lt, rt);  // [1, 2B, B*groups]
  if (rg != mg) {
    pair = Mul(pair, Scalar(area_scale));
  }

  std::vector<TfTensor> rows = {Reshape(stats, {1, B * kRelObjStats})};
  for (const TfTensor& b : boxes) rows.push_back(b);
  rows.push_back(Reshape(pair, {1, 2 * B * B * kRelPairGroups}));
  if (depth != nullptr) {
    rows.push_back(Reshape(lo, {1, 1}));
    rows.push_back(Reshape(hi, {1, 1}));
  } else {
    rows.push_back(Const({0.f, 0.f}, {1, 2}));  // a constant: no op on it (GPU)
  }
  return Concatenation(absl::MakeSpan(rows), 1);
}

// Global camera motion, all on the accelerator: a T x T gray thumbnail of the
// preprocessed frame (4x4 average pool), normalized to zero mean / unit
// variance, is matched against the previous frame's thumbnail at every shift
// (dy, dx) in [-R, R]^2 by Hann-weighted normalized cross-correlation over the
// overlap. The three sums per shift - cross term, previous-frame energy and
// current-frame energy - are factored into small matmuls against constant
// selector / weight matrices, so no (2R+1)T x (2R+1)T grid is materialized:
//   cross[a,b] = sum_{i,j} w_a(i) w_b(j) prev[i - d_a, j - d_b] cur[i, j]
//              = <(prev rows shifted by d_a, weighted)^T cur, diagonal mask_b>
//   e_prev = U prev^2 U^T, e_cur = V cur^2 V^T  (U, V: [2R+1, T] weights)
// and NCC = cross / sqrt(e_prev e_cur). The host takes the peak of these
// (2R+1)^2 scores and a parabola through its neighbours (CamShiftFromScores):
// no frame pixels leave the GPU.
TfTensor CameraShift(const TfTensor& pixels, const TfTensor& prev, int image_size,
                     TfTensor* thumb_out) {
  const int T = CamThumbSize(image_size), R = kCamRange, K = 2 * R + 1;
  // Gray from the normalized RGB (an affine map of luminance: the match is
  // the same after the zero-mean / unit-variance normalization below).
  TfTensor g = Mean(Mul(pixels, Const({0.299f * 3, 0.587f * 3, 0.114f * 3}, {3})), {3}, true);
  TfTensor th = Reshape(AveragePool2D(g, kCamThumbDiv, kCamThumbDiv, kCamThumbDiv, kCamThumbDiv,
                                      ::litert::tensor::kPaddingValid),
                        {1, T, T});
  TfTensor c = Sub(th, Mean(th, {1, 2}, true));
  TfTensor cur = Mul(c, Rsqrt(Add(Mean(Mul(c, c), {1, 2}, true), Scalar(1e-6f))));
  *thumb_out = Mul(cur, Scalar(1.f));   // its own output tensor

  // w_a(i): overlap validity of shift a at row i x Hann window, scaled by 1/T
  // so every sum below stays O(1) in fp16.
  std::vector<float> wy(K * T, 0.f);
  for (int a = 0; a < K; ++a) {
    for (int i = 0; i < T; ++i) {
      const int k = i - (a - R);
      const float hann = 0.5f * (1.f - std::cos(2.f * 3.14159265f * (i + 0.5f) / T));
      if (k >= 0 && k < T) wy[a * T + i] = hann / T;
    }
  }
  // sel[(a,i), k] = w_a(i) iff k == i - d_a; mask[(j,k), b] = w_b(j) iff
  // k == j - d_b; u[a, m] = w_a(m + d_a).
  std::vector<float> sel(K * T * T, 0.f), mask(T * T * K, 0.f), u(K * T, 0.f);
  for (int a = 0; a < K; ++a) {
    const int d = a - R;
    for (int i = 0; i < T; ++i) {
      if (i - d >= 0 && i - d < T) {
        sel[(a * T + i) * T + (i - d)] = wy[a * T + i];
        mask[(i * T + (i - d)) * K + a] = wy[a * T + i];
      }
      if (i + d >= 0 && i + d < T) u[a * T + i] = wy[a * T + i + d];
    }
  }
  const std::vector<int> t3 = {0, 2, 1};
  // A2[i, (a,k)] = w_a(i) prev[i - d_a, k]  (constant on the right of every matmul).
  TfTensor at = BatchMatMul(Transpose(prev, t3), Const(sel, {K * T, T}), false, true);  // [1,T(k),K*T]
  TfTensor a2 = Reshape(Transpose(Reshape(at, {1, T, K, T}), std::vector<int>{0, 3, 2, 1}),
                        {1, T, K * T});
  TfTensor hm = BatchMatMul(Transpose(cur, t3), a2);                                       // [1,T(j),(a,k)]
  TfTensor hk = Reshape(Transpose(Reshape(hm, {1, T, K, T}), std::vector<int>{0, 2, 1, 3}),
                        {1, K, T * T});                                                    // [1,a,(j,k)]
  TfTensor cross = BatchMatMul(hk, Const(mask, {T * T, K}));                               // [1,K,K]
  // W x2 W^T as two right-constant matmuls (the second gives its transpose).
  auto energy = [&](const TfTensor& x, const std::vector<float>& wm) {
    const TfTensor w = Const(wm, {K, T});
    TfTensor xw = BatchMatMul(Mul(x, x), w, false, true);                                  // [1,T,K]
    return Transpose(BatchMatMul(Transpose(xw, t3), w, false, true), t3);                  // [1,K,K]
  };
  TfTensor e = Mul(energy(prev, u), energy(cur, wy));
  TfTensor ncc = Mul(cross, Rsqrt(Maximum(e, Scalar(1e-8f))));
  return Reshape(ncc, {1, K * K});
}

std::array<float, 2> CamShiftFromScores(const float* ncc) {
  const int R = kCamRange, K = 2 * R + 1;
  int best = 0;
  for (int i = 1; i < K * K; ++i) {
    if (ncc[i] > ncc[best]) best = i;
  }
  const int a = best / K, b = best % K;
  auto sub = [](float m, float c, float p) {   // parabola peak offset, in [-0.5, 0.5]
    const float den = m - 2.f * c + p;
    return den < -1e-6f ? std::clamp(0.5f * (m - p) / den, -0.5f, 0.5f) : 0.f;
  };
  const float c = ncc[best];
  const float sx = (b > 0 && b < K - 1) ? sub(ncc[best - 1], c, ncc[best + 1]) : 0.f;
  const float sy = (a > 0 && a < K - 1) ? sub(ncc[best - K], c, ncc[best + K]) : 0.f;
  return {static_cast<float>(b - R) + sx, static_cast<float>(a - R) + sy};
}

absl::Status AddPackSignature(ModelFactory& factory, int image_size,
                              int depth_size, bool maps, bool feats,
                              int rel_grid, bool cam) {
  return AddPackSignature(FactorySink(factory), image_size, depth_size,
                          maps, feats, rel_grid, cam);
}

absl::Status AddPackSignature(const SignatureSink& factory, int image_size,
                              int depth_size, bool maps, bool feats,
                              int rel_grid, bool cam) {
  const int mg = image_size / 4;
  std::vector<TfTensor> ins, rows, logits;
  for (int k = 0; k < kMaxObjects; ++k) {
    ins.push_back(Input(MaskInput(k), {1, mg, mg}));
    logits.push_back(ins.back());
    if (maps) rows.push_back(Reshape(ins.back(), {1, mg * mg}));
  }
  for (int k = 0; k < kMaxObjects; ++k) {
    ins.push_back(Input(absl::StrCat("score_", k), {1, 1}));
    rows.push_back(ins.back());
  }
  for (int k = 0; k < kMaxObjects; ++k) {
    ins.push_back(Input(absl::StrCat("iou_", k), {1, 1}));
    rows.push_back(ins.back());
  }
  std::optional<TfTensor> depth_mg;
  if (depth_size > 0) {
    ins.push_back(Input("depth", {1, depth_size, depth_size, 1}));
    TfTensor d = ResizeBilinear(ins.back(), {mg, mg}, false, true);
    // + 0: a graph op even when depth_size == mg (Resize is then identity).
    depth_mg = Add(d, Scalar(0.f));
    if (maps) rows.push_back(Reshape(*depth_mg, {1, mg * mg}));
  }
  if (feats) {
    rows.push_back(
        RelFeatures(logits, depth_mg ? &*depth_mg : nullptr, mg, rel_grid));
  }
  std::vector<TfTensor> outs;
  if (cam) {
    const int T = CamThumbSize(image_size);
    ins.push_back(Input("pixels", {1, image_size, image_size, 3}));
    const TfTensor pixels = ins.back();
    ins.push_back(Input("cam_prev", {1, T, T}));
    TfTensor thumb;
    rows.push_back(CameraShift(pixels, ins.back(), image_size, &thumb));
    thumb.SetName("cam_thumb");
    outs.push_back(thumb);
  }
  TfTensor out = Concatenation(absl::MakeSpan(rows), /*axis=*/1);
  out.SetName("packed");
  outs.insert(outs.begin(), out);
  return AddSig(factory, ins, outs, "pack");
}

namespace {

// Turbo colormap (Google's polynomial fit) sampled at K knots on the host;
// the graph interpolates the table with hat-basis weights and one
// FullyConnected, which stays exact in fp16 (a 5th-order polynomial
// evaluated in-graph would not: its terms reach ~150).
constexpr int kLutKnots = 17;
std::vector<float> TurboLut() {
  const double c[3][6] = {
      {0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943},
      {0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604},
      {0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973}};
  std::vector<float> lut(3 * kLutKnots);  // FullyConnected weight [3, K]
  for (int k = 0; k < kLutKnots; ++k) {
    const double x = static_cast<double>(k) / (kLutKnots - 1);
    for (int ch = 0; ch < 3; ++ch) {
      double v = 0;
      for (int p = 5; p >= 0; --p) v = v * x + c[ch][p];
      lut[ch * kLutKnots + k] = static_cast<float>(std::clamp(v, 0.0, 1.0));
    }
  }
  return lut;
}

}  // namespace

absl::Status AddCompositeMode(const SignatureSink& factory,
                              const FrameGeometry& geo, int image_size,
                              int depth_size, CompositeMode mode,
                              bool fast_composite,
                              const std::string& sig_name) {
  const int H = geo.height, W = geo.width, S = image_size;
  const int mg = S / 4;
  TfTensor frame = Input("frame", {1, H, geo.stride, 4});
  std::vector<TfTensor> masks, cols;
  for (int k = 0; k < kMaxObjects; ++k) {
    masks.push_back(Input(MaskInput(k), {1, mg, mg}));
    cols.push_back(Reshape(masks.back(), {1, mg, mg, 1}));
  }
  TfTensor fx = Input("fx", {1, 1, 1, kFxCount});
  auto param = [&](int i) { return Slice(fx, {0, 0, 0, i}, {1, 1, 1, 1}); };

  TfTensor rgb = Slice(frame, {0, 0, 0, 0}, {1, H, W, 3});
  TfTensor logits_lo = Concatenation(absl::MakeSpan(cols), 3);  // [1,mg,mg,K]

  // Optional fast SDF path: compute boundary gradients at min(H, 2*mg) x
  // min(W, 2*mg) (scaling central differences to display-pixel units) and
  // upsample the smooth signed-distance coverage/ring to H x W.
  const int sh = fast_composite ? std::min(H, 2 * mg) : H;
  const int sw = fast_composite ? std::min(W, 2 * mg) : W;
  TfTensor logits = ResizeBilinear(logits_lo, {sh, sw}, false, true);
  // Signed distance to the boundary in display px: d = l / |grad l|, with
  // central differences over an edge-replicated border (zero padding would
  // fake a gradient at the frame edge and draw an outline along it).
  std::vector<TfTensor> wcols = {Slice(logits, {0, 0, 0, 0}, {1, sh, 1, kMaxObjects}),
                                 logits,
                                 Slice(logits, {0, 0, sw - 1, 0}, {1, sh, 1, kMaxObjects})};
  TfTensor padw = Concatenation(absl::MakeSpan(wcols), 2);  // [1,sh,sw+2,K]
  std::vector<TfTensor> hrows = {Slice(padw, {0, 0, 0, 0}, {1, 1, sw + 2, kMaxObjects}),
                                 padw,
                                 Slice(padw, {0, sh - 1, 0, 0}, {1, 1, sw + 2, kMaxObjects})};
  TfTensor padded = Concatenation(absl::MakeSpan(hrows), 1);  // [1,sh+2,sw+2,K]
  const float sx = 0.5f * static_cast<float>(sw) / static_cast<float>(W);
  const float sy = 0.5f * static_cast<float>(sh) / static_cast<float>(H);
  std::vector<float> kx(9 * kMaxObjects, 0.f), ky(9 * kMaxObjects, 0.f);
  for (int c = 0; c < kMaxObjects; ++c) {
    kx[(1 * 3 + 0) * kMaxObjects + c] = -sx;  // [1,3,3,K] layout
    kx[(1 * 3 + 2) * kMaxObjects + c] = sx;
    ky[(0 * 3 + 1) * kMaxObjects + c] = -sy;
    ky[(2 * 3 + 1) * kMaxObjects + c] = sy;
  }
  const TfTensor zero_bias =
      Const(std::vector<float>(kMaxObjects, 0.f), {kMaxObjects});
  TfTensor gx = DepthwiseConv2D(padded, Const(kx, {1, 3, 3, kMaxObjects}),
                                zero_bias, 1, 1,
                                ::litert::tensor::kPaddingValid);
  TfTensor gy = DepthwiseConv2D(padded, Const(ky, {1, 3, 3, kMaxObjects}),
                                zero_bias, 1, 1,
                                ::litert::tensor::kPaddingValid);
  TfTensor grad = Sqrt(Add(Mul(gx, gx), Mul(gy, gy)));
  // Clamped to +-1000 px: an absent object (-1024 everywhere, zero gradient)
  // must not overflow fp16.
  TfTensor d = Minimum(
      Maximum(Div(logits, Maximum(grad, Scalar(1e-3f))), Scalar(-1000.f)),
      Scalar(1000.f));
  TfTensor cov = Clamp01(Add(d, Scalar(0.5f)));  // anti-aliased coverage
  if (sh != H || sw != W) {
    cov = ResizeBilinear(cov, {H, W}, false, true);
  }

  const bool need_overlay = mode != CompositeMode::kMatte;
  const bool need_matte =
      mode == CompositeMode::kAll || mode == CompositeMode::kMatte;
  const bool need_turbo =
      depth_size > 0 &&
      (mode == CompositeMode::kAll || mode == CompositeMode::kDepth);
  const bool need_bokeh =
      depth_size > 0 &&
      (mode == CompositeMode::kAll || mode == CompositeMode::kBokeh);

  // Union coverage is only needed for matte or bokeh.
  std::optional<TfTensor> u;
  if (need_matte || need_bokeh) {
    u = ReduceMax(cov, {3}, /*keep_dims=*/true);  // union [1,H,W,1]
  }

  // What the overlay is drawn over: the frame, or (composite_depth / bokeh)
  // the frame mixed with the depth colormap or blurred by depth of field.
  TfTensor base = rgb;
  TfTensor depth;
  if (depth_size > 0) {
    const int D = depth_size;
    depth = Input("depth", {1, D, D, 1});
    if (need_turbo) {
      // Colormap at depth resolution (hat weights over the LUT knots, one FC),
      // then one bilinear upsample of the colours.
      std::vector<float> knots(kLutKnots);
      for (int k = 0; k < kLutKnots; ++k) knots[k] = static_cast<float>(k);
      TfTensor hat = Relu(Sub(Scalar(1.f),
                              Abs(Sub(Mul(depth, Scalar(kLutKnots - 1.f)),
                                      Const(knots, {kLutKnots})))));
      TfTensor turbo = FullyConnected(hat, Const(TurboLut(), {3, kLutKnots}),
                                      Const({0.f, 0.f, 0.f}, {3}));
      turbo = ResizeBilinear(turbo, {H, W}, false, true);
      base = Add(rgb, Mul(param(kFxDepth), Sub(turbo, rgb)));
    }
    if (need_bokeh) {
      // Depth of field. Focus = mean depth under the objects (at mask
      // resolution, cheap), or the nearest plane when there are none.
      TfTensor u_lo = Clamp01(Add(ReduceMax(logits_lo, {3}, true), Scalar(0.5f)));
      TfTensor d_lo = ResizeBilinear(depth, {mg, mg}, false, true);
      TfTensor den = Mean(u_lo, {1, 2}, /*keep_dims=*/true);
      TfTensor num = Mean(Mul(u_lo, d_lo), {1, 2}, /*keep_dims=*/true);
      TfTensor has = Clamp01(Mul(den, Scalar(1e4f)));
      TfTensor focus = Add(Mul(has, Div(num, Maximum(den, Scalar(1e-6f)))),
                           Sub(Scalar(1.f), has));
      // Blur: 1/8 box average + 3x3 smoothing, bilinear back up.
      TfTensor small = AveragePool2D(rgb, 8, 8, 8, 8, ::litert::tensor::kPaddingValid);
      small = AveragePool2D(small, 3, 3, 1, 1, ::litert::tensor::kPaddingSame);
      TfTensor blur = ResizeBilinear(small, {H, W}, false, true);
      TfTensor dep = ResizeBilinear(depth, {H, W}, false, true);
      TfTensor bw = Clamp01(Mul(Sub(Abs(Sub(dep, focus)), Scalar(0.05f)), Scalar(6.f)));
      bw = Mul(Mul(bw, Sub(Scalar(1.f), *u)), param(kFxBokeh));
      base = Add(base, Mul(bw, Sub(blur, base)));
    }
  }

  std::optional<TfTensor> over;
  if (need_overlay) {
    // Overlay: per object a colour fill (fill * cov) under an outline ring of
    // `stroke` px centred on the boundary, composited premultiplied "over" in
    // object order — the WebGL renderer of the original demo, in-graph.
    TfTensor fill = param(kFxFill), ring = param(kFxRing);
    TfTensor half_stroke = Add(Mul(param(kFxStroke), Scalar(0.5f)), Scalar(0.5f));
    TfTensor sa_all = Mul(ring, Clamp01(Sub(half_stroke, Abs(d))));
    if (sh != H || sw != W) {
      sa_all = ResizeBilinear(sa_all, {H, W}, false, true);
    }
    TfTensor fa_all = Mul(fill, cov);
    TfTensor fa_under_all = Mul(fa_all, Sub(Scalar(1.f), sa_all));
    TfTensor one_minus_a_all = Sub(Scalar(1.f), Add(sa_all, fa_under_all));
    TfTensor cur = base;
    for (int k = 0; k < kMaxObjects; ++k) {
      TfTensor sa = Slice(sa_all, {0, 0, 0, k}, {1, H, W, 1});
      TfTensor fa_under = Slice(fa_under_all, {0, 0, 0, k}, {1, H, W, 1});
      TfTensor one_minus_a = Slice(one_minus_a_all, {0, 0, 0, k}, {1, H, W, 1});
      const Rgb& c = kPalette[k];
      TfTensor premul = Add(Mul(fa_under, Const({c[0], c[1], c[2]}, {3})), sa);
      cur = Add(premul, Mul(cur, one_minus_a));
    }
    over = cur;
  }

  std::optional<TfTensor> matte;
  if (need_matte) {
    // Matte: union coverage cuts the objects out over a dimmed grey frame
    // (spotlight: CSS grayscale(0.85) brightness(0.35)) or green (cutout).
    const float a = 1.f - 0.85f, b = 0.35f;
    const std::vector<float> grey = {
        b * (0.2126f + 0.7874f * a), b * (0.7152f - 0.7152f * a), b * (0.0722f - 0.0722f * a),
        b * (0.2126f - 0.2126f * a), b * (0.7152f + 0.2848f * a), b * (0.0722f - 0.0722f * a),
        b * (0.2126f - 0.2126f * a), b * (0.7152f - 0.7152f * a), b * (0.0722f + 0.9278f * a)};
    TfTensor dim = FullyConnected(rgb, Const(grey, {3, 3}));
    TfTensor spot = param(kFxSpot);
    TfTensor green =
        Const({kCutoutGreen[0], kCutoutGreen[1], kCutoutGreen[2]}, {3});
    TfTensor bg = Add(Mul(dim, spot), Mul(green, Sub(Scalar(1.f), spot)));
    matte = Add(Mul(rgb, *u), Mul(bg, Sub(Scalar(1.f), *u)));
  }

  TfTensor out;
  if (need_overlay && need_matte) {
    TfTensor m = param(kFxMatte);
    out = Add(Mul(*matte, m), Mul(*over, Sub(Scalar(1.f), m)));
  } else if (need_matte) {
    out = *matte;
  } else {
    out = *over;
  }
  out.SetName("rgb");
  std::vector<TfTensor> ins = {frame};
  ins.insert(ins.end(), masks.begin(), masks.end());
  ins.push_back(fx);
  if (depth_size > 0) ins.push_back(depth);
  return AddSig(factory, ins, {out}, sig_name);
}

}  // namespace sam2_chain
