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

#include "da2_graph.h"

#include <cmath>
#include <string>
#include <vector>

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensor/arithmetic.h"
#ifdef SAM2_ENABLE_ML_DRIFT
#include "ml_drift_extra_ops.h"
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#endif
#include "tensor/backends/tflite/arithmetic_tflite.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"

namespace sam2_chain::da2 {
namespace {

using ::litert::tensor::kActNone;
using ::litert::tensor::kActRelu;
using ::litert::tensor::kPaddingSame;
using ::litert::tensor::kPaddingValid;
using ::litert::tensor::OwningCpuBuffer;
using ::litert::tensor::TensorHandle;
using ::litert::tensor::Type;

TfTensor Const(const std::vector<float>& v, std::vector<int> shape,
               const std::string& name = "") {
  return TfTensor({.name = name,
                   .type = Type::kFP32,
                   .shape = std::move(shape),
                   .buffer = OwningCpuBuffer::Copy<Type::kFP32>(v)});
}
TfTensor Scalar(float v) { return Const({v}, {1}); }

const TfTensor& W(const WeightMap& w, const std::string& name) {
  auto it = w.find(name);
  ABSL_CHECK(it != w.end()) << "missing weight: " << name;
  return it->second;
}

std::vector<float> Host(const TfTensor& t) {
  auto buffer = t.GetBuffer();
  ABSL_CHECK(buffer.ok()) << "weight has no buffer";
  auto lock = buffer->Lock();
  const float* d = reinterpret_cast<const float*>(lock.data());
  return std::vector<float>(d, d + lock.size() / sizeof(float));
}
std::vector<float> Host(const WeightMap& w, const std::string& name) {
  return Host(W(w, name));
}

TfTensor PadHW1(const TfTensor& x) {
  TfTensor paddings({.type = Type::kI32,
                     .shape = {4, 2},
                     .buffer = OwningCpuBuffer::Copy<Type::kI32>(
                         {0, 0, 1, 1, 1, 1, 0, 0})});
  return Pad(x, paddings);
}

std::vector<uint8_t> EpsilonAttributes(float eps) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Float("epsilon", eps); });
  fbb.Finish();
  return fbb.GetBuffer();
}

std::vector<uint8_t> SdpaAttributes(float scale) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Float("scale", scale); });
  fbb.Finish();
  return fbb.GetBuffer();
}

// Last-axis normalization without the affine (folded elsewhere or applied by
// the caller).
TfTensor Normalize(const TfTensor& x, float eps) {
  const int last = static_cast<int>(x.GetShape().size()) - 1;
  TfTensor centered = Sub(x, Mean(x, {last}, /*keep_dims=*/true));
  TfTensor var = Mean(Mul(centered, centered), {last}, /*keep_dims=*/true);
  return Mul(centered, Rsqrt(Add(var, Scalar(eps))));
}
TfTensor LayerNormRaw(const TfTensor& x, const TfTensor& weight,
                      const TfTensor& bias, float eps) {
  return Add(Mul(Normalize(x, eps), weight), bias);
}
TfTensor LayerNorm(const Da2Config& cfg, const TfTensor& x, const WeightMap& w,
                   const std::string& p, float eps) {
  const TfTensor& weight = W(w, p + ".weight");
  const TfTensor& bias = W(w, p + ".bias");
  if (!cfg.use_layer_norm_composite) {
    return LayerNormRaw(x, weight, bias, eps);
  }
  ::litert::tensor::StableHLOCompositeOptions opts{
      .name = "odml.layer_norm",
      .composite_attributes = EpsilonAttributes(eps)};
  return StableHLOComposite(
      opts,
      [eps](TfTensor dx, TfTensor dw, TfTensor db) {
        return LayerNormRaw(dx, dw, db, eps);
      },
      x, weight, bias);
}

// Row-scales a [rows, cols] matrix and its bias by `s[row]`.
void ScaleRows(std::vector<float>& m, std::vector<float>& b,
               const std::vector<float>& s) {
  const size_t rows = b.size(), cols = m.size() / rows;
  for (size_t r = 0; r < rows; ++r) {
    for (size_t c = 0; c < cols; ++c) m[r * cols + c] *= s[r];
    b[r] *= s[r];
  }
}

// One DINOv2 block on [1, N, C] tokens.
TfTensor Block(const Da2Config& cfg, const TfTensor& x, int i,
               const WeightMap& w) {
  const std::string p = absl::StrCat("backbone.encoder.layer.", i);
  const int C = cfg.dim, H = cfg.heads, hd = C / H, N = cfg.tokens();
  const float qs = 1.f / std::sqrt(static_cast<float>(hd));

  // Q, K, V -> one [3C, C] projection, attention scale folded into Q.
  std::vector<float> qkv_w, qkv_b;
  for (const char* n : {"q", "k", "v"}) {
    std::vector<float> m = Host(w, absl::StrCat(p, ".attention.", n, "_proj.weight"));
    std::vector<float> b = Host(w, absl::StrCat(p, ".attention.", n, "_proj.bias"));
    if (n[0] == 'q') {
      for (float& v : m) v *= qs;
      for (float& v : b) v *= qs;
    }
    qkv_w.insert(qkv_w.end(), m.begin(), m.end());
    qkv_b.insert(qkv_b.end(), b.begin(), b.end());
  }
  // LayerScale folded into the output projections.
  std::vector<float> ow = Host(w, p + ".attention.o_proj.weight");
  std::vector<float> ob = Host(w, p + ".attention.o_proj.bias");
  ScaleRows(ow, ob, Host(w, p + ".layer_scale1.lambda1"));
  std::vector<float> f2w = Host(w, p + ".mlp.fc2.weight");
  std::vector<float> f2b = Host(w, p + ".mlp.fc2.bias");
  ScaleRows(f2w, f2b, Host(w, p + ".layer_scale2.lambda1"));

  const float eps = cfg.effective_ln_eps();
  TfTensor h = LayerNorm(cfg, x, w, p + ".norm1", eps);
  TfTensor qkv = FullyConnected(h, Const(qkv_w, {3 * C, C}), Const(qkv_b, {3 * C}));
  TfTensor o;
  if (cfg.use_sdpa_composite) {
    TfTensor qkv4 = Reshape(qkv, {1, N, 3 * H, hd});
    TfTensor q = Slice(qkv4, {0, 0, 0, 0}, {1, N, H, hd});
    TfTensor k = Slice(qkv4, {0, 0, H, 0}, {1, N, H, hd});
    TfTensor v = Slice(qkv4, {0, 0, 2 * H, 0}, {1, N, H, hd});
    ::litert::tensor::StableHLOCompositeOptions opts{
        .name = "odml.scaled_dot_product_attention",
        .composite_attributes = SdpaAttributes(/*scale=*/1.0f)};
    o = StableHLOComposite(
        opts,
        [](TfTensor dq, TfTensor dk, TfTensor dv) {
          TfTensor qt = Transpose(dq, {0, 2, 1, 3});
          TfTensor kt = Transpose(dk, {0, 2, 1, 3});
          TfTensor vt = Transpose(dv, {0, 2, 1, 3});
          TfTensor out = BatchMatMul(
              Softmax(BatchMatMul(qt, kt, /*adj_x=*/false, /*adj_y=*/true)),
              vt);
          return Transpose(out, {0, 2, 1, 3});
        },
        q, k, v);
    o = Reshape(o, {1, N, C});
  } else {
    qkv = Transpose(Reshape(qkv, {1, N, 3 * H, hd}), {0, 2, 1, 3});  // [1,3H,N,hd]
    TfTensor q = Slice(qkv, {0, 0, 0, 0}, {1, H, N, hd});
    TfTensor k = Slice(qkv, {0, H, 0, 0}, {1, H, N, hd});
    TfTensor v = Slice(qkv, {0, 2 * H, 0, 0}, {1, H, N, hd});
    o = BatchMatMul(Softmax(BatchMatMul(q, k, /*adj_x=*/false, /*adj_y=*/true)), v);
    o = Reshape(Transpose(o, {0, 2, 1, 3}), {1, N, C});
  }
  TfTensor y = Add(x, FullyConnected(o, Const(ow, {C, C}), Const(ob, {C})));

  h = LayerNorm(cfg, y, w, p + ".norm2", eps);
  h = Gelu(FullyConnected(h, W(w, p + ".mlp.fc1.weight"), W(w, p + ".mlp.fc1.bias")),
           /*approximate=*/false);
  return Add(y, FullyConnected(h, Const(f2w, {C, cfg.mlp}), Const(f2b, {C})));
}

// Reassemble level j from the normalized patch grid xn [1,g,g,C]. The
// backbone LayerNorm affine (gamma, beta) and the 1x1 projection fold into
// one [Cj, C] FullyConnected; for upsampling levels the ConvTranspose
// (k = s, so taps never overlap) folds in too, as k*k projections packed for
// DepthToSpace.
TfTensor Reassemble(const Da2Config& cfg, const TfTensor& xn, int j,
                    const WeightMap& w) {
  const int C = cfg.dim, Cj = cfg.neck[j], f = cfg.factor[j];
  const std::string p = absl::StrCat("neck.reassemble_stage.layers.", j);
  const std::vector<float> gamma = Host(w, "backbone.layernorm.weight");
  const std::vector<float> beta = Host(w, "backbone.layernorm.bias");
  std::vector<float> pw = Host(w, p + ".projection.weight");  // [Cj, C]
  std::vector<float> pb = Host(w, p + ".projection.bias");    // [Cj]
  for (int c = 0; c < Cj; ++c) {
    double acc = 0;
    for (int i = 0; i < C; ++i) acc += double(pw[c * C + i]) * beta[i];
    pb[c] += static_cast<float>(acc);
    for (int i = 0; i < C; ++i) pw[c * C + i] *= gamma[i];
  }
  if (f >= 2) {
    // ConvTranspose [Cj(in), Cj(out), f, f]: out[f*y+dy, f*x+dx, o] =
    // bt[o] + sum_c Wt[c,o,dy,dx] * proj(x)[c]. Row (dy*f+dx)*Cj+o of the
    // packed FC is the TFLite DepthToSpace channel order.
    const std::vector<float> wt = Host(w, p + ".resize.weight");
    const std::vector<float> bt = Host(w, p + ".resize.bias");
    const int R = f * f * Cj;
    std::vector<float> fw(static_cast<size_t>(R) * C, 0.f), fb(R, 0.f);
    for (int dy = 0; dy < f; ++dy) {
      for (int dx = 0; dx < f; ++dx) {
        for (int o = 0; o < Cj; ++o) {
          const int r = (dy * f + dx) * Cj + o;
          double bias = bt[o];
          float* row = &fw[static_cast<size_t>(r) * C];
          for (int c = 0; c < Cj; ++c) {
            const float t = wt[((static_cast<size_t>(c) * Cj + o) * f + dy) * f + dx];
            bias += double(t) * pb[c];
            const float* prow = &pw[static_cast<size_t>(c) * C];
            for (int i = 0; i < C; ++i) row[i] += t * prow[i];
          }
          fb[r] = static_cast<float>(bias);
        }
      }
    }
    TfTensor packed = FullyConnected(xn, Const(fw, {R, C}), Const(fb, {R}));
    return DepthToSpace(packed, f);
  }
  TfTensor y = FullyConnected(xn, Const(pw, {Cj, C}), Const(pb, {Cj}));
  if (f == 1) return y;
  // factor 0.5: 3x3 / stride 2 / padding 1 conv on the projected map.
  return Conv2D(PadHW1(y), W(w, p + ".resize.weight"), W(w, p + ".resize.bias"),
                2, 2, kPaddingValid);
}

TfTensor Conv3(const TfTensor& x, const WeightMap& w, const std::string& p,
               ::litert::tensor::FusedActivation act = kActNone) {
  return Conv2D(x, W(w, p + ".weight"), W(w, p + ".bias"), 1, 1, kPaddingSame,
                1, 1, act);
}

// Pre-activation residual unit: x + conv2(relu(conv1(relu(x)))).
TfTensor Rcu(const TfTensor& x, const WeightMap& w, const std::string& p) {
  TfTensor h = Conv3(Relu(x), w, p + ".convolution1", kActRelu);
  return Add(x, Conv3(h, w, p + ".convolution2"));
}

TfTensor ResizeAligned(const TfTensor& x, int h, int wd) {
  return ResizeBilinear(x, {h, wd}, /*align_corners=*/true,
                        /*half_pixel_centers=*/false);
}

}  // namespace

std::vector<WeightSpec> GetDa2WeightSpecs(const Da2Config& c) {
  std::vector<WeightSpec> s;
  auto add = [&](const std::string& n, std::vector<int> shape) {
    s.push_back({n, std::move(shape), 0.02f});
  };
  const int C = c.dim;
  add("backbone.embeddings.cls_token", {1, 1, C});
  add(absl::StrCat("pos_embed_g", c.grid), {1, c.tokens(), C});
  add("backbone.embeddings.patch_embeddings.projection.weight", {C, 14, 14, 3});
  add("backbone.embeddings.patch_embeddings.projection.bias", {C});
  for (int i = 0; i < c.layers; ++i) {
    const std::string p = absl::StrCat("backbone.encoder.layer.", i);
    for (const char* n : {".norm1", ".norm2"}) {
      add(p + n + ".weight", {C});
      add(p + n + ".bias", {C});
    }
    for (const char* n : {"q", "k", "v", "o"}) {
      add(absl::StrCat(p, ".attention.", n, "_proj.weight"), {C, C});
      add(absl::StrCat(p, ".attention.", n, "_proj.bias"), {C});
    }
    add(p + ".layer_scale1.lambda1", {C});
    add(p + ".layer_scale2.lambda1", {C});
    add(p + ".mlp.fc1.weight", {c.mlp, C});
    add(p + ".mlp.fc1.bias", {c.mlp});
    add(p + ".mlp.fc2.weight", {C, c.mlp});
    add(p + ".mlp.fc2.bias", {C});
  }
  add("backbone.layernorm.weight", {C});
  add("backbone.layernorm.bias", {C});
  for (int j = 0; j < 4; ++j) {
    const std::string p = absl::StrCat("neck.reassemble_stage.layers.", j);
    const int Cj = c.neck[j];
    add(p + ".projection.weight", {Cj, C});
    add(p + ".projection.bias", {Cj});
    if (c.factor[j] >= 2) {
      add(p + ".resize.weight", {Cj, Cj, c.factor[j], c.factor[j]});
      add(p + ".resize.bias", {Cj});
    } else if (c.factor[j] == 0) {
      add(p + ".resize.weight", {Cj, 3, 3, Cj});
      add(p + ".resize.bias", {Cj});
    }
    add(absl::StrCat("neck.convs.", j, ".weight"), {c.fusion, 3, 3, Cj});
  }
  for (int j = 0; j < 4; ++j) {
    const std::string p = absl::StrCat("neck.fusion_stage.layers.", j);
    add(p + ".projection.weight", {c.fusion, c.fusion});
    add(p + ".projection.bias", {c.fusion});
    for (int r = (j == 0 ? 2 : 1); r <= 2; ++r) {
      for (int k = 1; k <= 2; ++k) {
        const std::string q = absl::StrCat(p, ".residual_layer", r, ".convolution", k);
        add(q + ".weight", {c.fusion, 3, 3, c.fusion});
        add(q + ".bias", {c.fusion});
      }
    }
  }
  add("head.conv1.weight", {c.fusion / 2, 3, 3, c.fusion});
  add("head.conv1.bias", {c.fusion / 2});
  add("head.conv2.weight", {c.head_hidden, 3, 3, c.fusion / 2});
  add("head.conv2.bias", {c.head_hidden});
  add("head.conv3.weight", {1, c.head_hidden});
  add("head.conv3.bias", {1});
  return s;
}

absl::Status AddDepthSignature(::litert::tensor::ModelFactory& factory,
                               const Da2Config& cfg, const WeightMap& w) {
  return AddDepthSignature(
      [&factory](const std::string& name, const std::vector<TfTensor>& ins,
                 const std::vector<TfTensor>& outs) -> absl::Status {
        std::vector<TensorHandle> in_h(ins.begin(), ins.end());
        std::vector<TensorHandle> out_h(outs.begin(), outs.end());
        return factory.AddSignature(in_h, out_h, name);
      },
      cfg, w);
}

absl::Status AddDepthSignature(const DepthSignatureSink& sink,
                               const Da2Config& cfg, const WeightMap& w) {
  const int S = cfg.input_size, D = cfg.depth_size(), g = cfg.grid, C = cfg.dim;
  TfTensor pixels(
      {.name = "pixels", .type = Type::kFP32, .shape = {1, S, S, 3}});

  // ---- DINOv2 embeddings. The SAM 2 pixels are already ImageNet-normalized
  // (normalization commutes with the bilinear resize).
  TfTensor x = S == D ? pixels
                      : ResizeBilinear(pixels, {D, D}, /*align_corners=*/false,
                                       /*half_pixel_centers=*/true);
  x = Conv2D(x, W(w, "backbone.embeddings.patch_embeddings.projection.weight"),
             W(w, "backbone.embeddings.patch_embeddings.projection.bias"), 14,
             14, kPaddingValid);  // [1,g,g,C]
  const std::vector<float> pos = Host(w, absl::StrCat("pos_embed_g", g));
  std::vector<float> cls = Host(w, "backbone.embeddings.cls_token");
  for (int i = 0; i < C; ++i) cls[i] += pos[i];  // cls token + its position
  const std::vector<float> patch_pos(pos.begin() + C, pos.end());
  x = Add(Reshape(x, {1, g * g, C}), Const(patch_pos, {1, g * g, C}));
  std::vector<TfTensor> parts = {Const(cls, {1, 1, C}), x};
  x = Concatenation(absl::MakeSpan(parts), /*axis=*/1);  // [1,N,C]

  // ---- Backbone; keep the tapped layers' patch tokens.
  std::vector<TfTensor> taps;
  for (int i = 0; i < cfg.layers; ++i) {
    x = Block(cfg, x, i, w);
    for (int t : cfg.taps) {
      if (t == i) {
        TfTensor patches = Slice(x, {0, 1, 0}, {1, g * g, C});
        taps.push_back(
            Reshape(Normalize(patches, cfg.effective_ln_eps()), {1, g, g, C}));
      }
    }
  }

  // ---- Neck: reassemble + 3x3 to the fusion width.
  std::vector<TfTensor> feats;
  for (int j = 0; j < 4; ++j) {
    // bias=False in torch; TFLite CONV_2D needs a bias tensor.
    feats.push_back(Conv2D(Reassemble(cfg, taps[j], j, w),
                           W(w, absl::StrCat("neck.convs.", j, ".weight")),
                           Const(std::vector<float>(cfg.fusion, 0.f), {cfg.fusion}),
                           1, 1, kPaddingSame));
  }
  // Fusion, deepest first. The 1x1 projection runs before the upsample.
  TfTensor h;
  for (int j = 0; j < 4; ++j) {
    const std::string p = absl::StrCat("neck.fusion_stage.layers.", j);
    const TfTensor& f = feats[3 - j];
    h = j == 0 ? f : Add(h, Rcu(f, w, p + ".residual_layer1"));
    h = Rcu(h, w, p + ".residual_layer2");
    h = FullyConnected(h, W(w, p + ".projection.weight"),
                       W(w, p + ".projection.bias"));
    const auto& hs = h.GetShape();
    if (j < 3) {
      const auto& next = feats[2 - j].GetShape();
      h = ResizeAligned(h, next[1], next[2]);
    } else {
      h = ResizeAligned(h, hs[1] * 2, hs[2] * 2);
    }
  }

  // ---- Head.
  h = Conv3(h, w, "head.conv1");
  h = ResizeAligned(h, D, D);
  h = Conv3(h, w, "head.conv2", kActRelu);
  TfTensor disparity = FullyConnected(h, W(w, "head.conv3.weight"),
                                      W(w, "head.conv3.bias"), kActRelu);

  // Per-frame min/max normalization in-graph: 1 = nearest.
  TfTensor mx = ReduceMax(disparity, {1, 2}, /*keep_dims=*/true);
  TfTensor mn = Mul(ReduceMax(Mul(disparity, Scalar(-1.f)), {1, 2}, true),
                    Scalar(-1.f));
  TfTensor depth = Div(
      Sub(disparity, mn),
      Maximum(Sub(mx, mn), Scalar(cfg.effective_disp_eps())));
  depth.SetName("depth");

  std::vector<TfTensor> ins = {pixels};
  std::vector<TfTensor> outs = {depth};
  if (cfg.emit_disparity) {
    disparity.SetName("disparity");
    outs.push_back(disparity);
  }
  return sink("depth", ins, outs);
}

}  // namespace sam2_chain::da2
