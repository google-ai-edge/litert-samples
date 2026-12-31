// SAM2.1 hiera-tiny video path — graph construction. See sam2v_graph.h.

#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_graph.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensor/arithmetic.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"

namespace litert::tensor::examples::sam2_video {

namespace {

constexpr float kTwoPi = 6.283185307179586f;

TfTensor ConstScalar(float value) {
  return TfTensor({.type = Type::kFP32,
                   .shape = {1},
                   .buffer = OwningCpuBuffer::Copy<Type::kFP32>({value})});
}

TfTensor ConstFloats(const std::vector<float>& values,
                     const std::vector<int>& shape,
                     const std::string& name = "") {
  return TfTensor({.name = name,
                   .type = Type::kFP32,
                   .shape = shape,
                   .buffer = OwningCpuBuffer::Copy<Type::kFP32>(values)});
}

const TfTensor& W(const WeightMap& weights, const std::string& name) {
  auto it = weights.find(name);
  ABSL_CHECK(it != weights.end()) << "missing weight: " << name;
  return it->second;
}

std::vector<float> HostFloats(const TfTensor& tensor) {
  auto buffer = tensor.GetBuffer();
  ABSL_CHECK(buffer.ok()) << "weight has no buffer";
  auto lock = buffer->Lock();
  const float* data = reinterpret_cast<const float*>(lock.data());
  return std::vector<float>(data, data + lock.size() / sizeof(float));
}

TfTensor PadHW(const TfTensor& x, int top, int bottom, int left, int right) {
  TfTensor paddings(
      {.type = Type::kI32,
       .shape = {4, 2},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(
           {0, 0, top, bottom, left, right, 0, 0})});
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

// Last-axis LayerNorm with weight+bias (covers channels-first LayerNorm2d in
// NHWC). Raw decomposition, same form the image path verified.
TfTensor LayerNormRaw(const TfTensor& x, const TfTensor& weight,
                      const TfTensor& bias, float eps) {
  int last = static_cast<int>(x.GetShape().size()) - 1;
  TfTensor mean = Mean(x, {last}, /*keep_dims=*/true);
  TfTensor centered = Sub(x, mean);
  TfTensor var = Mean(Mul(centered, centered), {last}, /*keep_dims=*/true);
  TfTensor normed = Mul(centered, Rsqrt(Add(var, ConstScalar(eps))));
  return Add(Mul(normed, weight), bias);
}

TfTensor LayerNorm(const sam2::Sam2Config& img, const TfTensor& x,
                   const TfTensor& weight, const TfTensor& bias, float eps) {
  if (!img.use_layer_norm_composite) {
    return LayerNormRaw(x, weight, bias, eps);
  }
  StableHLOCompositeOptions opts{
      .name = "odml.layer_norm",
      .composite_attributes = EpsilonAttributes(eps)};
  return StableHLOComposite(
      opts,
      [eps](TfTensor dx, TfTensor dw, TfTensor db) {
        return LayerNormRaw(dx, dw, db, eps);
      },
      x, weight, bias);
}

TfTensor ScaleConst(ConstCache& cache, const TfTensor& t, float scale,
                    const std::string& name) {
  return cache.GetOrCreate(name + "@scaled", [&] {
    std::vector<float> vals = HostFloats(t);
    for (float& v : vals) v *= scale;
    return ConstFloats(vals, t.GetShape(), name);
  });
}

// Rank-4 BNSD attention core (batch dim always kept — the rank-3 form is
// silently mis-computed by the ML Drift delegate; image-path lesson).
// `q` is already pre-scaled by 1/sqrt(d_k).
TfTensor AttentionRaw(const TfTensor& q, const TfTensor& k, const TfTensor& v) {
  TfTensor scores = BatchMatMul(q, k, /*adj_x=*/false, /*adj_y=*/true);
  TfTensor attn = Softmax(scores);
  return BatchMatMul(attn, v);
}

// Multi-head attention over [B,N,C] token tensors (`q` is pre-scaled).
TfTensor Mha(const sam2::Sam2Config& img, const TfTensor& q, const TfTensor& k,
             const TfTensor& v, int heads) {
  const auto& qs = q.GetShape();
  const auto& ks = k.GetShape();
  int b = qs[0];
  int nq = qs[1];
  int nk = ks[1];
  int c = qs[2];
  int hd = c / heads;
  if (img.use_sdpa_composite) {
    flexbuffers::Builder fbb;
    fbb.Map([&] {
      fbb.Int("heads", heads);
      fbb.Float("scale", 1.0f);
    });
    fbb.Finish();
    StableHLOCompositeOptions opts{.name = "sam2.mha_3d",
                                   .composite_attributes = fbb.GetBuffer()};
    return StableHLOComposite(
        opts,
        [b, nq, nk, heads, hd, c](TfTensor dq, TfTensor dk, TfTensor dv) {
          TfTensor q4 = Reshape(dq, {b, nq, heads, hd});
          TfTensor k4 = Reshape(dk, {b, nk, heads, hd});
          TfTensor v4 = Reshape(dv, {b, nk, heads, hd});
          TfTensor qt = Transpose(q4, {0, 2, 1, 3});
          TfTensor kt = Transpose(k4, {0, 2, 1, 3});
          TfTensor vt = Transpose(v4, {0, 2, 1, 3});
          return Reshape(Transpose(AttentionRaw(qt, kt, vt), {0, 2, 1, 3}),
                         {b, nq, c});
        },
        q, k, v);
  }
  TfTensor q4 = Reshape(q, {b, nq, heads, hd});
  TfTensor k4 = Reshape(k, {b, nk, heads, hd});
  TfTensor v4 = Reshape(v, {b, nk, heads, hd});
  TfTensor qt = Transpose(q4, {0, 2, 1, 3});
  TfTensor kt = Transpose(k4, {0, 2, 1, 3});
  TfTensor vt = Transpose(v4, {0, 2, 1, 3});
  TfTensor out = Transpose(AttentionRaw(qt, kt, vt), {0, 2, 1, 3});
  return Reshape(out, {b, nq, c});
}

TfTensor SamAttention(const sam2::Sam2Config& img, ConstCache& cache,
                      const TfTensor& q_in, const TfTensor& k_in,
                      const TfTensor& v_in, const std::string& prefix,
                      const WeightMap& weights, int heads) {
  const TfTensor& qw_t = W(weights, prefix + ".q_proj.weight");
  const TfTensor& qb_t = W(weights, prefix + ".q_proj.bias");
  const int c = qw_t.GetShape()[0];
  const int hd = c / heads;
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));

  TfTensor q =
      FullyConnected(q_in, ScaleConst(cache, qw_t, q_scale, prefix + ".q_proj.weight"),
                     ScaleConst(cache, qb_t, q_scale, prefix + ".q_proj.bias"));
  TfTensor k = FullyConnected(k_in, W(weights, prefix + ".k_proj.weight"),
                              W(weights, prefix + ".k_proj.bias"));
  TfTensor v = FullyConnected(v_in, W(weights, prefix + ".v_proj.weight"),
                              W(weights, prefix + ".v_proj.bias"));
  TfTensor out = Mha(img, q, k, v, heads);
  return FullyConnected(out, W(weights, prefix + ".out_proj.weight"),
                        W(weights, prefix + ".out_proj.bias"));
}

// 3-layer FeedForward (ReLU between layers; optional sigmoid).
TfTensor SamMlp3(const TfTensor& x, const std::string& prefix,
                 const WeightMap& weights, bool sigmoid_output) {
  TfTensor h = FullyConnected(x, W(weights, prefix + ".layers.0.weight"),
                              W(weights, prefix + ".layers.0.bias"), kActRelu);
  h = FullyConnected(h, W(weights, prefix + ".layers.1.weight"),
                     W(weights, prefix + ".layers.1.bias"), kActRelu);
  h = FullyConnected(h, W(weights, prefix + ".layers.2.weight"),
                     W(weights, prefix + ".layers.2.bias"));
  return sigmoid_output ? Logistic(h) : h;
}

// 2x transposed conv k=2/s=2 (VALID) — the image path's verified form.
TfTensor Upsample2x(const TfTensor& x, const TfTensor& weight,
                    const TfTensor& bias, int out_h, int out_w, int out_c) {
  return TransposeConv(weight, x, bias, {x.GetShape()[0], out_h, out_w, out_c},
                       kPaddingValid, 2, 2);
}

// Dense positional-encoding grid [1, G*G, 256] baked from the prompt
// encoder's Gaussian matrix (identical math to the image path).
TfTensor BakeDensePeGrid(const std::vector<float>& gaussian, int grid) {
  std::vector<float> out(static_cast<size_t>(grid) * grid * 256);
  for (int y = 0; y < grid; ++y) {
    for (int x = 0; x < grid; ++x) {
      float cx = 2.0f * ((x + 0.5f) / grid) - 1.0f;
      float cy = 2.0f * ((y + 0.5f) / grid) - 1.0f;
      size_t base = (static_cast<size_t>(y) * grid + x) * 256;
      for (int i = 0; i < 128; ++i) {
        float phase = kTwoPi * (cx * gaussian[i] + cy * gaussian[128 + i]);
        out[base + i] = std::sin(phase);
        out[base + 128 + i] = std::cos(phase);
      }
    }
  }
  return ConstFloats(out, {1, grid * grid, 256}, "dense_pe_grid");
}

// Swaps the two halves of the last axis: [x[..., d/2:], x[..., :d/2]].
// The negation of the first half is baked into the signed sin table.
TfTensor SwapHalf(const TfTensor& x) {
  const auto& s = x.GetShape();
  int d = s.back();
  std::vector<int> begin_hi(s.size(), 0);
  begin_hi.back() = d / 2;
  std::vector<int> size_lo(s.begin(), s.end());
  size_lo.back() = d / 2;
  std::vector<int> begin_lo(s.size(), 0);
  TfTensor hi = Slice(x, begin_hi, size_lo);
  TfTensor lo = Slice(x, begin_lo, size_lo);
  return Concatenation({hi, lo},
                       /*axis=*/static_cast<int>(s.size()) - 1);
}

// Rotate-half RoPE against sign-baked tables (`sin` has -sin on [:d/2]).
// Wrapped in a `sam2.rope` StableHLOComposite when composite fusion is active
// so Direct ML Drift lowers it to a single 1-pass kernel (instead of 6 ops:
// 2x Slice + Concat + 2x Mul + Add), while TFLite expands the exact subgraph.
TfTensor RopeRaw(const TfTensor& x, const TfTensor& cos, const TfTensor& sin) {
  return Add(Mul(x, cos), Mul(SwapHalf(x), sin));
}

TfTensor Rope(const sam2::Sam2Config& img, const TfTensor& x,
              const TfTensor& cos, const TfTensor& sin) {
  if (!img.use_sdpa_composite) {
    return RopeRaw(x, cos, sin);
  }
  flexbuffers::Builder fbb;
  fbb.Map([] {});
  fbb.Finish();
  StableHLOCompositeOptions opts{.name = "sam2.rope",
                                 .composite_attributes = fbb.GetBuffer()};
  return StableHLOComposite(
      opts,
      [](TfTensor dx, TfTensor dc, TfTensor ds) {
        return RopeRaw(dx, dc, ds);
      },
      x, cos, sin);
}

// Exact step indicator in {0, 1} for x > 0 using only Relu, Mul, and Sub:
//   StepPos(x, scale) = 1 - Relu(1 - scale * Relu(x))
// Avoids Greater/GreaterEqual/Cast(bool->fp32) so fused step signatures stay
// 100% in a single WebGPU delegate partition without CPU fallback.
TfTensor StepPos(const TfTensor& x, float scale = 1e4f) {
  const TfTensor one = ConstScalar(1.0f);
  return Sub(one, Relu(Sub(one, Mul(Relu(x), ConstScalar(scale)))));
}

// B copies of a runtime tensor along `axis` (one Concatenation; B == 1: x).
// Shared per-frame inputs are tiled explicitly rather than broadcast across
// the batch axis, which GPU delegates handle less uniformly.
TfTensor Tile(const TfTensor& x, int b, int axis) {
  if (b == 1) return x;
  std::vector<TfTensor> copies(b, x);
  return Concatenation(absl::MakeSpan(copies), axis);
}

// A constant repeated B times along axis 0, baked on the host.
TfTensor TileConst(ConstCache& cache, const std::string& key, const TfTensor& t,
                   int b) {
  if (b == 1) return t;
  return cache.GetOrCreate(absl::StrCat(key, "@b", b), [&] {
    std::vector<float> one = HostFloats(t);
    std::vector<float> all;
    all.reserve(one.size() * b);
    for (int i = 0; i < b; ++i) all.insert(all.end(), one.begin(), one.end());
    std::vector<int> shape = t.GetShape();
    shape[0] *= b;
    return ConstFloats(all, shape, absl::StrCat(key, "_b", b));
  });
}

}  // namespace

const TfTensor& ConstCache::GetOrCreate(const std::string& key,
                                        const std::function<TfTensor()>& make) {
  auto it = entries_.find(key);
  if (it == entries_.end()) it = entries_.emplace(key, make()).first;
  return it->second;
}

MemCondInputs MakeMemCondInputs(const Sam2VideoConfig& config, int nmm) {
  const int hw = config.hw();
  const int g = config.image.embed_grid();
  MemCondInputs in;
  in.pix_raw = TfTensor({.name = "pix_raw",
                         .type = Type::kFP32,
                         .shape = {1, g, g, config.hidden}});
  in.mem_bank = TfTensor({.name = "mem_bank",
                          .type = Type::kFP32,
                          .shape = {1, nmm, config.slot_len(), config.mem_ch}});
  in.slot_tpe = TfTensor({.name = "slot_tpe",
                          .type = Type::kFP32,
                          .shape = {1, nmm, 1, config.mem_ch}});
  in.ptr_tok = TfTensor({.name = "ptr_tok",
                         .type = Type::kFP32,
                         .shape = {1, 1, config.n_ptr(), config.mem_ch}});
  in.ptr_pos = TfTensor({.name = "ptr_pos",
                         .type = Type::kFP32,
                         .shape = {1, 1, config.n_ptr(), config.mem_ch}});
  in.key_mask = TfTensor({.name = "key_mask",
                          .type = Type::kFP32,
                          .shape = {1, 1, 1, config.mem_len(nmm)}});
  return in;
}

VideoDecoderInputs MakeVideoDecoderInputs(const Sam2VideoConfig& config) {
  const int g = config.image.embed_grid();
  const int mg = config.image.mask_grid();
  VideoDecoderInputs in;
  in.pix_feat = TfTensor({.name = "pix_feat_in",
                          .type = Type::kFP32,
                          .shape = {1, g, g, config.hidden}});
  in.feat_s1 = TfTensor({.name = "feat_s1",
                         .type = Type::kFP32,
                         .shape = {1, mg / 2, mg / 2, 64}});
  in.feat_s0 = TfTensor(
      {.name = "feat_s0", .type = Type::kFP32, .shape = {1, mg, mg, 32}});
  in.sparse = TfTensor(
      {.name = "sparse", .type = Type::kFP32, .shape = {1, 2, config.hidden}});
  in.nomem = TfTensor(
      {.name = "nomem", .type = Type::kFP32, .shape = {1, 1, 1, 1}});
  return in;
}

MemorizeInputs MakeMemorizeInputs(const Sam2VideoConfig& config) {
  const int g = config.image.embed_grid();
  const int s = config.image.image_size;
  MemorizeInputs in;
  in.pix_raw = TfTensor({.name = "pix_raw",
                         .type = Type::kFP32,
                         .shape = {1, g, g, config.hidden}});
  in.mask_for_mem = TfTensor({.name = "mask_for_mem",
                              .type = Type::kFP32,
                              .shape = {1, s, s, 1}});
  in.occ = TfTensor({.name = "occ", .type = Type::kFP32, .shape = {1, 1, 1}});
  return in;
}

TfTensor BuildMemCond(const Sam2VideoConfig& config, int nmm,
                      const MemCondInputs& inputs, const WeightMap& weights,
                      ConstCache* cache_in, int batch) {
  const int B = batch;
  ConstCache local_cache;
  ConstCache& cache = cache_in ? *cache_in : local_cache;
  const int hw = config.hw();
  const int hd = config.hidden;
  const int mc = config.mem_ch;
  const int num_layers = config.ma_layers;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const float eps = config.ln_eps;
  const std::string ck = absl::StrCat("@", config.image.image_size);

  // Baked tables (per-resolution constants from the export).
  // Bake the rotate-half sign (-sin on [:hd/2]) into sin so runtime SwapHalf
  // needs no Neg op, and bake 1/sqrt(hd) into the query tables so attention
  // scores need no Mul op.
  const std::vector<float> raw_cos = HostFloats(W(weights, "tables.rope_cos"));
  const std::vector<float> raw_sin = HostFloats(W(weights, "tables.rope_sin"));
  std::vector<float> signed_sin = raw_sin;
  std::vector<float> scaled_cos(raw_cos.size());
  std::vector<float> scaled_sin(raw_sin.size());
  for (int t = 0; t < hw; ++t) {
    for (int c = 0; c < hd; ++c) {
      const size_t idx = static_cast<size_t>(t) * hd + c;
      if (c < hd / 2) signed_sin[idx] = -signed_sin[idx];
      scaled_cos[idx] = raw_cos[idx] * scale;
      scaled_sin[idx] = signed_sin[idx] * scale;
    }
  }

  TfTensor cos_q = cache.GetOrCreate("rope_cos_q" + ck, [&] {
    return ConstFloats(scaled_cos, {1, 1, hw, hd}, "rope_cos_q");
  });
  TfTensor sin_q = cache.GetOrCreate("rope_sin_q" + ck, [&] {
    return ConstFloats(scaled_sin, {1, 1, hw, hd}, "rope_sin_q");
  });
  TfTensor cos_k = cache.GetOrCreate("rope_cos_k" + ck, [&] {
    return ConstFloats(raw_cos, {1, 1, hw, hd}, "rope_cos_k");
  });
  TfTensor sin_k = cache.GetOrCreate("rope_sin_k" + ck, [&] {
    return ConstFloats(signed_sin, {1, 1, hw, hd}, "rope_sin_k");
  });
  // Padded RoPE tables for cross-attention keys [nmm * st spatial | np ptr]:
  // identity (cos=1, sin=0) on the trailing pointer tokens so spatial + pointer
  // K projections fuse into a single FullyConnected + single RoPE pass.
  // SAM 2 slots reuse the query grid's table (st == hw); EdgeTAM slots carry
  // their own per-slot table (identity on the 1D latents, the 16x16 key grid
  // on the 2D latents).
  const int st = config.slot_len();
  std::vector<float> slot_cos = raw_cos;
  std::vector<float> slot_sin = signed_sin;
  if (weights.contains("tables.rope_cos_k")) {
    slot_cos = HostFloats(W(weights, "tables.rope_cos_k"));
    slot_sin = HostFloats(W(weights, "tables.rope_sin_k"));
    for (int t = 0; t < st; ++t) {
      for (int c = 0; c < hd / 2; ++c) {
        slot_sin[static_cast<size_t>(t) * hd + c] *= -1.0f;
      }
    }
  }
  ABSL_CHECK_EQ(slot_cos.size(), static_cast<size_t>(st) * hd)
      << "key RoPE table does not match slot_len";
  const int np = config.n_ptr();
  const int mem_len = nmm * st + np;
  const std::string mem_ck =
      absl::StrCat("@", config.image.image_size, "_", nmm, "_", st);
  TfTensor cos_k_mem = cache.GetOrCreate("rope_cos_k_mem" + mem_ck, [&] {
    std::vector<float> v;
    v.reserve(static_cast<size_t>(mem_len) * hd);
    for (int m = 0; m < nmm; ++m) v.insert(v.end(), slot_cos.begin(), slot_cos.end());
    v.resize(static_cast<size_t>(mem_len) * hd, 1.0f);
    return ConstFloats(v, {1, 1, mem_len, hd},
                       "rope_cos_k_mem" + mem_ck);
  });
  TfTensor sin_k_mem = cache.GetOrCreate("rope_sin_k_mem" + mem_ck, [&] {
    std::vector<float> v;
    v.reserve(static_cast<size_t>(mem_len) * hd);
    for (int m = 0; m < nmm; ++m) v.insert(v.end(), slot_sin.begin(), slot_sin.end());
    v.resize(static_cast<size_t>(mem_len) * hd, 0.0f);
    return ConstFloats(v, {1, 1, mem_len, hd},
                       "rope_sin_k_mem" + mem_ck);
  });
  TfTensor vpos = cache.GetOrCreate("vision_pos_scaled" + ck, [&] {
    return ConstFloats(HostFloats(W(weights, "tables.vision_pos_scaled")),
                       {1, 1, hw, hd}, "vision_pos_scaled");
  });
  TfTensor mem_pos = cache.GetOrCreate("mem_pos" + ck, [&] {
    return ConstFloats(HostFloats(W(weights, "tables.mem_pos")),
                       {1, 1, st, mc}, "mem_pos");
  });

  // Queries: raw features to token-major + 0.1 * vision position encoding.
  // Keep B = 1 through layer 0's self-attention (identical across all B
  // objects before any per-object memory is read), then tile to [1,B,hw,hd]
  // right before layer 0's cross-attention: B-times less compute on layer 0
  // self-attention, bit-exact.
  TfTensor x = Add(Reshape(inputs.pix_raw, {1, 1, hw, hd}), vpos);

  // Memory tokens and their position rows: concatenate spatial + pointer key
  // inputs ONCE at 64ch (before the 4-layer loop) so each layer runs 1 fused
  // k_proj FC + 1 RoPE instead of 2 FCs + a 256ch Concatenation.
  TfTensor spatial = Reshape(inputs.mem_bank, {1, B, nmm * st, mc});
  TfTensor memory = Concatenation({spatial, inputs.ptr_tok}, /*axis=*/2);
  TfTensor spatial_pos = Add(mem_pos, inputs.slot_tpe);  // [1,B*nmm,hw,mc]
  TfTensor keys_sp =
      Reshape(Add(inputs.mem_bank, spatial_pos), {1, B, nmm * st, mc});
  TfTensor keys_ptr = Add(inputs.ptr_tok, inputs.ptr_pos);  // [1,B,np,mc]
  TfTensor keys_all = Concatenation({keys_sp, keys_ptr}, /*axis=*/2);  // [1,B,mem_len,mc]

  for (int l = 0; l < num_layers; ++l) {
    const std::string p = absl::StrCat("memory_attention.layers.", l);
    const int bx = (l == 0) ? 1 : B;
    // --- self attention (1/sqrt(hd) baked into cos_q/sin_q; Q/K/V fused) ---
    TfTensor h = LayerNorm(config.image, x, W(weights, p + ".norm1.weight"),
                           W(weights, p + ".norm1.bias"), eps);
    TfTensor qkv_w = cache.GetOrCreate(p + ".self_attn.qkv.weight", [&] {
      std::vector<float> qw = HostFloats(W(weights, p + ".self_attn.q_proj.weight"));
      std::vector<float> kw = HostFloats(W(weights, p + ".self_attn.k_proj.weight"));
      std::vector<float> vw = HostFloats(W(weights, p + ".self_attn.v_proj.weight"));
      qw.insert(qw.end(), kw.begin(), kw.end());
      qw.insert(qw.end(), vw.begin(), vw.end());
      return ConstFloats(qw, {3 * hd, hd}, p + ".self_attn.qkv.weight");
    });
    TfTensor qkv_b = cache.GetOrCreate(p + ".self_attn.qkv.bias", [&] {
      std::vector<float> qb = HostFloats(W(weights, p + ".self_attn.q_proj.bias"));
      std::vector<float> kb = HostFloats(W(weights, p + ".self_attn.k_proj.bias"));
      std::vector<float> vb = HostFloats(W(weights, p + ".self_attn.v_proj.bias"));
      qb.insert(qb.end(), kb.begin(), kb.end());
      qb.insert(qb.end(), vb.begin(), vb.end());
      return ConstFloats(qb, {3 * hd}, p + ".self_attn.qkv.bias");
    });
    TfTensor qkv = FullyConnected(h, qkv_w, qkv_b);
    TfTensor q =
        Rope(config.image, Slice(qkv, {0, 0, 0, 0}, {1, bx, hw, hd}), cos_q, sin_q);
    TfTensor k =
        Rope(config.image, Slice(qkv, {0, 0, 0, hd}, {1, bx, hw, hd}), cos_k, sin_k);
    TfTensor v = Slice(qkv, {0, 0, 0, 2 * hd}, {1, bx, hw, hd});
    TfTensor sa;
    if (config.image.use_sdpa_composite) {
      StableHLOCompositeOptions opts{
          .name = "sam2.flash_sdpa_bnhd",
          .composite_attributes = SdpaAttributes(/*scale=*/1.0f)};
      sa = StableHLOComposite(
          opts,
          [](TfTensor dq, TfTensor dk, TfTensor dv) {
            return AttentionRaw(dq, dk, dv);
          },
          q, k, v);
    } else {
      sa = AttentionRaw(q, k, v);
    }
    sa = FullyConnected(sa, W(weights, p + ".self_attn.out_proj.weight"),
                        W(weights, p + ".self_attn.out_proj.bias"));
    x = Add(x, sa);
    if (l == 0 && B > 1) x = Tile(x, B, 1);

    // --- cross attention to the memory (RoPE on q and spatial k only) ---
    h = LayerNorm(config.image, x, W(weights, p + ".norm2.weight"),
                  W(weights, p + ".norm2.bias"), eps);
    q = Rope(config.image,
             FullyConnected(h, W(weights, p + ".cross_attn_image.q_proj.weight"),
                            W(weights, p + ".cross_attn_image.q_proj.bias")),
             cos_q, sin_q);
    k = Rope(config.image,
             FullyConnected(keys_all,
                            W(weights, p + ".cross_attn_image.k_proj.weight"),
                            W(weights, p + ".cross_attn_image.k_proj.bias")),
             cos_k_mem, sin_k_mem);
    v = FullyConnected(memory, W(weights, p + ".cross_attn_image.v_proj.weight"),
                       W(weights, p + ".cross_attn_image.v_proj.bias"));
    TfTensor ca;
    if (config.image.use_sdpa_composite) {
      StableHLOCompositeOptions opts{
          .name = "sam2.flash_sdpa_bnhd",
          .composite_attributes = SdpaAttributes(/*scale=*/1.0f)};
      ca = StableHLOComposite(
          opts,
          [](TfTensor dq, TfTensor dk, TfTensor dv, TfTensor dm) {
            TfTensor s = BatchMatMul(dq, dk, /*adj_x=*/false, /*adj_y=*/true);
            return BatchMatMul(Softmax(Add(s, dm)), dv);
          },
          q, k, v, inputs.key_mask);
    } else {
      TfTensor scores = BatchMatMul(q, k, /*adj_x=*/false, /*adj_y=*/true);
      scores = Add(scores, inputs.key_mask);
      ca = BatchMatMul(Softmax(scores), v);
    }
    ca = FullyConnected(ca, W(weights, p + ".cross_attn_image.out_proj.weight"),
                        W(weights, p + ".cross_attn_image.out_proj.bias"));
    x = Add(x, ca);

    // --- MLP (ReLU) ---
    h = LayerNorm(config.image, x, W(weights, p + ".norm3.weight"),
                  W(weights, p + ".norm3.bias"), eps);
    h = FullyConnected(h, W(weights, p + ".linear1.weight"),
                       W(weights, p + ".linear1.bias"), kActRelu);
    h = FullyConnected(h, W(weights, p + ".linear2.weight"),
                       W(weights, p + ".linear2.bias"));
    x = Add(x, h);
  }
  x = LayerNorm(config.image, x, W(weights, "memory_attention.norm.weight"),
                W(weights, "memory_attention.norm.bias"), eps);
  const int g = config.image.embed_grid();
  TfTensor out = Reshape(x, {B, g, g, hd});
  out.SetName("pix_feat");
  return out;
}

VideoDecoderOutputs BuildVideoDecoder(const Sam2VideoConfig& config,
                                      const VideoDecoderInputs& inputs,
                                      const WeightMap& weights,
                                      int mask_mode, ConstCache* cache_in,
                                      int batch) {
  const int B = batch;
  ConstCache local_cache;
  ConstCache& cache = cache_in ? *cache_in : local_cache;
  const Sam2Config& img = config.image;
  const int eg = img.embed_grid();
  const int mg = img.mask_grid();
  const int n_img = eg * eg;
  const float eps = img.ln_eps_decoder;
  const std::string dec = "sam_mask_decoder";
  const std::string tr = dec + ".transformer";

  // Tokens: [obj_score | iou | mask x4 | sparse rows (k points + pad)].
  const std::string ck = absl::StrCat("@", img.image_size);
  TfTensor output_tokens = cache.GetOrCreate("output_tokens" + ck, [&] {
    std::vector<float> token_data;
    for (const char* name :
         {"sam_mask_decoder.obj_score_token.weight",
          "sam_mask_decoder.iou_token.weight",
          "sam_mask_decoder.mask_tokens.weight"}) {
      std::vector<float> rows = HostFloats(W(weights, name));
      token_data.insert(token_data.end(), rows.begin(), rows.end());
    }
    return ConstFloats(token_data, {1, 6, img.d_model}, "output_tokens");
  });
  TfTensor tokens =
      Tile(Concatenation({output_tokens, inputs.sparse}, /*axis=*/1), B, 0);

  // Image side: pix_feat + (nomem * no_mem_embed + no_mask_dense); flatten;
  // baked dense PE. Combining the two [1,1,1,256] biases first avoids a second
  // full [1,eg,eg,256] Add pass over pix_feat.
  TfTensor no_mem = cache.GetOrCreate("no_mem_row" + ck, [&] {
    return ConstFloats(HostFloats(W(weights, "no_mem_embed")),
                       {1, 1, 1, img.d_model}, "no_mem_row");
  });
  std::vector<float> gaussian = HostFloats(W(
      weights, "sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"));
  TfTensor no_mask_dense = cache.GetOrCreate("no_mask_dense" + ck, [&] {
    return ConstFloats(
        HostFloats(W(weights, "sam_prompt_encoder.no_mask_embed.weight")),
        {1, 1, 1, img.d_model}, "no_mask_dense");
  });
  TfTensor dense_bias = Add(Mul(no_mem, inputs.nomem), no_mask_dense);
  TfTensor src = Add(inputs.pix_feat, dense_bias);
  TfTensor keys = Reshape(src, {B, n_img, img.d_model});
  TfTensor kpe = TileConst(
      cache, "dense_pe_grid" + ck,
      cache.GetOrCreate("dense_pe_grid" + ck,
                        [&] { return BakeDensePeGrid(gaussian, eg); }),
      B);

  // Two-way transformer (2 blocks + final token->image attention) — the
  // image path's verified construction, on 8 tokens.
  TfTensor queries = tokens;
  const TfTensor& qpe = tokens;
  for (int l = 0; l < 2; ++l) {
    std::string p = absl::StrCat(tr, ".layers.", l);
    if (l == 0) {
      queries = SamAttention(img, cache, queries, queries, queries,
                             p + ".self_attn", weights, 8);
    } else {
      TfTensor q = Add(queries, qpe);
      queries = Add(queries, SamAttention(img, cache, q, q, queries,
                                          p + ".self_attn", weights, 8));
    }
    queries = LayerNorm(img, queries, W(weights, p + ".norm1.weight"),
                        W(weights, p + ".norm1.bias"), eps);

    TfTensor q = Add(queries, qpe);
    TfTensor k = Add(keys, kpe);
    queries = Add(queries, SamAttention(img, cache, q, k, keys,
                                        p + ".cross_attn_token_to_image",
                                        weights, 8));
    queries = LayerNorm(img, queries, W(weights, p + ".norm2.weight"),
                        W(weights, p + ".norm2.bias"), eps);

    TfTensor m = FullyConnected(queries, W(weights, p + ".mlp.layers.0.weight"),
                                W(weights, p + ".mlp.layers.0.bias"), kActRelu);
    m = FullyConnected(m, W(weights, p + ".mlp.layers.1.weight"),
                       W(weights, p + ".mlp.layers.1.bias"));
    queries = LayerNorm(img, Add(queries, m), W(weights, p + ".norm3.weight"),
                        W(weights, p + ".norm3.bias"), eps);

    q = Add(queries, qpe);
    keys = Add(keys, SamAttention(img, cache, k, q, queries,
                                  p + ".cross_attn_image_to_token", weights,
                                  8));
    keys = LayerNorm(img, keys, W(weights, p + ".norm4.weight"),
                     W(weights, p + ".norm4.bias"), eps);
  }
  TfTensor q_final = Add(queries, qpe);
  TfTensor k_final = Add(keys, kpe);
  queries = Add(queries, SamAttention(img, cache, q_final, k_final, keys,
                                      tr + ".final_attn_token_to_image",
                                      weights, 8));
  queries = LayerNorm(img, queries, W(weights, tr + ".norm_final_attn.weight"),
                      W(weights, tr + ".norm_final_attn.bias"), eps);

  // Mask upscaling with the high-res skips.
  TfTensor src_img = Reshape(keys, {B, eg, eg, img.d_model});
  TfTensor up = Upsample2x(src_img, W(weights, dec + ".output_upscaling_0.weight"),
                           W(weights, dec + ".output_upscaling_0.bias"),
                           2 * eg, 2 * eg, 64);
  // Broadcast [1, H, W, C] directly across batch B (avoids 2-4 MB Tile copies
  // and lets ML Drift link the Add onto TransposeConv).
  up = Add(up, inputs.feat_s1);
  up = LayerNorm(img, up, W(weights, dec + ".output_upscaling_1.weight"),
                 W(weights, dec + ".output_upscaling_1.bias"), img.ln_eps_2d);
  up = Gelu(up);
  up = Upsample2x(up, W(weights, dec + ".output_upscaling_3.weight"),
                  W(weights, dec + ".output_upscaling_3.bias"), mg, mg, 32);
  up = Add(up, inputs.feat_s0);
  up = Gelu(up);  // [B, mg, mg, 32]

  // Heads:
  //   mask_mode == 0: all 4 masks [1,4,mg,mg], all 4 obj_ptr [1,4,256]
  //   mask_mode == 1 (multimask=true in BuildStep): masks 1..3 [1,3,mg,mg],
  //                   obj_ptr 1..3 [1,3,256] (token 0 is never selected)
  //   mask_mode == 2 (multimask=false in BuildStep): all 4 masks [1,4,mg,mg],
  //                   obj_ptr 0 only [1,1,256] (token 0's ptr is always used)
  TfTensor obj_tok = Slice(queries, {0, 0, 0}, {B, 1, img.d_model});
  TfTensor iou_tok = Slice(queries, {0, 1, 0}, {B, 1, img.d_model});
  const int first_mask = (mask_mode == 1) ? 1 : 0;
  const int num_masks = 4 - first_mask;
  std::vector<TfTensor> hyper;
  hyper.reserve(num_masks);
  for (int i = first_mask; i < 4; ++i) {
    TfTensor tok = Slice(queries, {0, 2 + i, 0}, {B, 1, img.d_model});
    hyper.push_back(SamMlp3(
        tok, absl::StrCat(dec, ".output_hypernetworks_mlps.", i), weights,
        /*sigmoid_output=*/false));  // [1,1,32]
  }
  TfTensor hyper_cat =
      num_masks == 3
          ? Concatenation({hyper[0], hyper[1], hyper[2]}, /*axis=*/1)
          : Concatenation({hyper[0], hyper[1], hyper[2], hyper[3]}, /*axis=*/1);
  TfTensor hyper_all = Reshape(hyper_cat, {1, B, num_masks, 32});
  TfTensor up_flat = Reshape(up, {1, B, mg * mg, 32});
  TfTensor masks = BatchMatMul(hyper_all, up_flat, /*adj_x=*/false,
                               /*adj_y=*/true);  // [1,B,num_masks,mg*mg]

  VideoDecoderOutputs out;
  out.masks = Reshape(masks, {B, num_masks, mg, mg});
  out.masks.SetName("masks");
  TfTensor iou4 = SamMlp3(iou_tok, dec + ".iou_prediction_head", weights,
                          /*sigmoid_output=*/true);  // [B,1,4]
  out.iou_scores = Reshape(iou4, {B, 4});
  out.iou_scores.SetName("iou_scores");
  TfTensor ptr_toks = (mask_mode == 1)
                          ? Slice(queries, {0, 3, 0}, {B, 3, img.d_model})
                      : (mask_mode == 2)
                          ? Slice(queries, {0, 2, 0}, {B, 1, img.d_model})
                          : Slice(queries, {0, 2, 0}, {B, 4, img.d_model});
  out.obj_ptr = SamMlp3(ptr_toks, "obj_ptr_proj", weights,
                        /*sigmoid_output=*/false);
  out.obj_ptr.SetName("obj_ptr");
  TfTensor obj = SamMlp3(obj_tok, dec + ".pred_obj_score_head", weights,
                         /*sigmoid_output=*/false);
  out.object_score = Reshape(obj, {B, 1});
  out.object_score.SetName("object_score");
  return out;
}

StepOutputs BuildStep(const Sam2VideoConfig& config,
                      const VideoDecoderInputs& dec_in,
                      const TfTensor& pix_raw, const WeightMap& weights,
                      bool multimask, int binarize_mode,
                      ConstCache* cache_in, int batch) {
  const int B = batch;
  ABSL_CHECK(multimask || B == 1) << "batched steps are multimask only";
  ABSL_CHECK(binarize_mode != -1 || B == 1)
      << "batched steps need a fixed binarize_mode";
  ConstCache local_cache;
  ConstCache& cache = cache_in ? *cache_in : local_cache;
  const int mg = config.image.mask_grid();
  const int plane = mg * mg;
  const int s = config.image.image_size;
  const int hd = config.hidden;
  const int mask_mode = multimask ? 1 : 2;
  VideoDecoderOutputs dec =
      BuildVideoDecoder(config, dec_in, weights, mask_mode, &cache, B);
  const TfTensor kOne = ConstScalar(1.0f);
  const TfTensor kTieEps = ConstScalar(1e-5f);

  // One-hot over mask tokens 1..3 where the FIRST max wins, using StepPos
  // (Relu/Mul/Sub) so there are no BOOL tensors or Cast ops.
  TfTensor s1 = Slice(dec.iou_scores, {0, 1}, {B, 1});
  TfTensor s2 = Slice(dec.iou_scores, {0, 2}, {B, 1});
  TfTensor s3 = Slice(dec.iou_scores, {0, 3}, {B, 1});
  TfTensor ge12 = StepPos(Add(Sub(s1, s2), kTieEps), 1e4f);
  TfTensor ge13 = StepPos(Add(Sub(s1, s3), kTieEps), 1e4f);
  TfTensor ge23 = StepPos(Add(Sub(s2, s3), kTieEps), 1e4f);
  TfTensor w1 = Mul(ge12, ge13);
  TfTensor w2 = Mul(Sub(kOne, w1), ge23);
  TfTensor w3 = Sub(Sub(kOne, w1), w2);

  TfTensor best_mask;
  TfTensor best_ptr;
  TfTensor best_iou;
  if (multimask) {
    // Keep batch on axis 1 (`{1, B, M, K}`) rather than axis 0 (`{B, 1, M, K}`)
    // because ML Drift's BatchedMatMul batches along H (`different_weights_for_height`).
    TfTensor w123 =
        Reshape(Concatenation({w1, w2, w3}, /*axis=*/1), {1, B, 1, 3});
    best_mask = Reshape(
        BatchMatMul(w123, Reshape(dec.masks, {1, B, 3, plane}),
                    /*adj_x=*/false, /*adj_y=*/false),
        {B, 1, mg, mg});
    best_ptr = Reshape(
        BatchMatMul(w123, Reshape(dec.obj_ptr, {1, B, 3, hd}),
                    /*adj_x=*/false, /*adj_y=*/false),
        {B, 1, hd});
    TfTensor iou13 = Slice(dec.iou_scores, {0, 1}, {B, 3});
    best_iou = Reshape(
        BatchMatMul(w123, Reshape(iou13, {1, B, 3, 1}),
                    /*adj_x=*/false, /*adj_y=*/false),
        {B, 1});
  } else {
    // 2+ points: single-mask token 0 unless unstable (dynamic multimask via
    // stability). Mean over the last axis of a 4D tensor avoids fp16 overflow
    // and matches LayerNorm's 4D reduction layout on WebGPU.
    TfTensor m0 =
        Reshape(Slice(dec.masks, {0, 0, 0, 0}, {1, 1, mg, mg}),
                {1, 1, 1, plane});
    TfTensor gt_pos = StepPos(Add(m0, ConstScalar(-0.05f)), 1e4f);
    TfTensor gt_neg = StepPos(Add(m0, ConstScalar(0.05f)), 1e4f);
    TfTensor diff = Sub(gt_pos, Mul(gt_neg, ConstScalar(0.98f)));
    TfTensor mean_diff = Reshape(Mean(diff, {3}, /*keep_dims=*/true), {1, 1});
    TfTensor stable = StepPos(
        Add(Mul(mean_diff, ConstScalar(4096.0f)), ConstScalar(5e-4f)), 2e3f);
    TfTensor unstable = Sub(kOne, stable);
    TfTensor zero11 = cache.GetOrCreate("zero_1x1", [&] {
      return ConstFloats({0.0f}, {1, 1}, "zero_1x1");
    });
    TfTensor e0 = cache.GetOrCreate("e0_1x4", [&] {
      return ConstFloats({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, "e0_1x4");
    });
    TfTensor w_best = Concatenation({zero11, w1, w2, w3}, /*axis=*/1);
    TfTensor w_single = Reshape(
        Add(Mul(e0, stable), Mul(w_best, unstable)), {1, 1, 1, 4});
    best_mask = Reshape(
        BatchMatMul(w_single, Reshape(dec.masks, {1, 1, 4, plane}),
                    /*adj_x=*/false, /*adj_y=*/false),
        {1, 1, mg, mg});
    best_iou = Reshape(
        BatchMatMul(w_single, Reshape(dec.iou_scores, {1, 1, 4, 1}),
                    /*adj_x=*/false, /*adj_y=*/false),
        {1, 1});
    best_ptr = dec.obj_ptr;  // [1, 1, hd] (always token 0)
  }

  // No-object handling: a = object_score > 0.
  TfTensor a = StepPos(dec.object_score, 1e4f);  // [B, 1]
  TfTensor not_a = Sub(kOne, a);
  TfTensor a4 = Reshape(a, {B, 1, 1, 1});
  TfTensor not_a4 = Reshape(not_a, {B, 1, 1, 1});
  TfTensor low = Add(Mul(best_mask, a4), Mul(not_a4, ConstScalar(-1024.0f)));
  TfTensor no_obj_ptr = TileConst(
      cache, "no_obj_ptr_row", cache.GetOrCreate("no_obj_ptr_row", [&] {
        return ConstFloats(HostFloats(W(weights, "no_obj_ptr")), {1, 1, hd},
                           "no_obj_ptr_row");
      }),
      B);
  TfTensor ptr = Add(Mul(best_ptr, Reshape(a, {B, 1, 1})),
                     Mul(no_obj_ptr, Reshape(not_a, {B, 1, 1})));

  // Upsample low-res mask [1, 1, mg, mg] -> [1, mg, mg, 1] -> [1, s, s, 1]
  // via native ResizeBilinear (replaces 2x constant-weight FullyConnected +
  // 2x Transpose + 2x Reshape).
  TfTensor high = ResizeBilinear(Reshape(low, {B, mg, mg, 1}), {s, s},
                                 /*align_corners=*/false,
                                 /*half_pixel_centers=*/true);
  TfTensor mfm;
  if (binarize_mode == 1) {
    mfm = Sub(Mul(StepPos(high, 1e4f), ConstScalar(20.0f)), ConstScalar(10.0f));
  } else if (binarize_mode == 0) {
    mfm = Sub(Mul(Logistic(high), ConstScalar(20.0f)), ConstScalar(10.0f));
  } else {
    TfTensor prompted = dec_in.nomem;  // [1,1,1,1]
    TfTensor stepped = Mul(StepPos(high, 1e4f), ConstScalar(20.0f));
    TfTensor sig = Mul(Logistic(high), ConstScalar(20.0f));
    mfm = Sub(Add(Mul(prompted, stepped), Mul(Sub(kOne, prompted), sig)),
              ConstScalar(10.0f));
  }

  MemorizeInputs mi{.pix_raw = pix_raw, .mask_for_mem = mfm,
                    .occ = Reshape(not_a, {B, 1, 1})};
  StepOutputs out;
  out.mem = BuildMemorize(config, mi, weights, &cache, B);
  out.mem.SetName("mem");
  out.ptr = Reshape(ptr, {B, hd});
  out.ptr.SetName("ptr");
  out.low_mask = Reshape(low, {B, mg, mg});
  out.low_mask.SetName("low_mask");
  out.object_score = Reshape(dec.object_score, {B, 1});
  out.object_score.SetName("object_score");
  out.iou = Reshape(best_iou, {B, 1});
  out.iou.SetName("iou");
  return out;
}

TfTensor BuildMemorize(const Sam2VideoConfig& config,
                       const MemorizeInputs& inputs, const WeightMap& weights,
                       ConstCache* cache_in, int batch) {
  const int B = batch;
  ConstCache local_cache;
  ConstCache& cache = cache_in ? *cache_in : local_cache;
  const int g = config.image.embed_grid();
  const int hw = config.hw();
  const float eps = config.ln_eps_2d;
  const std::string me = "memory_encoder";

  // Mask downsampler: 4x [pad1 + conv k3/s2 VALID + LN + GELU] (torch p=1
  // stride-2 sampling grid; TFLite SAME would shift it), then 1x1.
  auto make_pad_attrs = [](int sh, int sw, int ph, int pw) {
    flexbuffers::Builder fbb;
    fbb.Map([&] {
      fbb.Int("stride_h", sh);
      fbb.Int("stride_w", sw);
      fbb.Int("pad_h", ph);
      fbb.Int("pad_w", pw);
    });
    fbb.Finish();
    return fbb.GetBuffer();
  };
  TfTensor m = inputs.mask_for_mem;
  for (int i = 0; i < 4; ++i) {
    const TfTensor& cw =
        W(weights, absl::StrCat(me, ".mask_downsampler.conv", i, ".weight"));
    const TfTensor& cb =
        W(weights, absl::StrCat(me, ".mask_downsampler.conv", i, ".bias"));
    if (config.image.use_sdpa_composite) {
      StableHLOCompositeOptions opts{
          .name = "sam2.pad_conv2d",
          .composite_attributes = make_pad_attrs(2, 2, 1, 1)};
      m = StableHLOComposite(
          opts,
          [](TfTensor dx, TfTensor dw, TfTensor db) {
            return Conv2D(PadHW(dx, 1, 1, 1, 1), dw, db, /*stride_h=*/2,
                          /*stride_w=*/2, kPaddingValid);
          },
          m, cw, cb);
    } else {
      m = Conv2D(PadHW(m, 1, 1, 1, 1), cw, cb, /*stride_h=*/2, /*stride_w=*/2,
                 kPaddingValid);
    }
    m = LayerNorm(config.image, m,
                  W(weights, absl::StrCat(me, ".mask_downsampler.norm", i,
                                          ".weight")),
                  W(weights, absl::StrCat(me, ".mask_downsampler.norm", i,
                                          ".bias")),
                  eps);
    m = Gelu(m);
  }
  m = Conv2D(m, W(weights, me + ".mask_downsampler.conv4.weight"),
             W(weights, me + ".mask_downsampler.conv4.bias"), 1, 1,
             kPaddingValid);

  // Fuse with the projected pixel features (broadcast [1, g, g, 256] -> B).
  TfTensor f = Conv2D(inputs.pix_raw, W(weights, me + ".pix_feat_proj.weight"),
                      W(weights, me + ".pix_feat_proj.bias"), 1, 1,
                      kPaddingValid);
  f = Add(m, f);  // pix_raw is the shared frame's

  // 2 ConvNeXt fuser blocks: depthwise 7x7 (pad3 + VALID), LN, pw1, GELU,
  // pw2, gamma scale, residual. The depthwise filter is exported in the
  // TFLite [1,7,7,C] layout, like every other conv filter.
  for (int i = 0; i < 2; ++i) {
    const std::string p = absl::StrCat(me, ".fuser.", i);
    TfTensor t;
    if (config.image.use_sdpa_composite) {
      StableHLOCompositeOptions opts{
          .name = "sam2.pad_dwconv2d",
          .composite_attributes = make_pad_attrs(1, 1, 3, 3)};
      t = StableHLOComposite(
          opts,
          [](TfTensor dx, TfTensor dw, TfTensor db) {
            return DepthwiseConv2D(PadHW(dx, 3, 3, 3, 3), dw, db, 1, 1,
                                   kPaddingValid);
          },
          f, W(weights, p + ".dwconv.weight"), W(weights, p + ".dwconv.bias"));
    } else {
      t = DepthwiseConv2D(PadHW(f, 3, 3, 3, 3),
                          W(weights, p + ".dwconv.weight"),
                          W(weights, p + ".dwconv.bias"), 1, 1, kPaddingValid);
    }
    t = LayerNorm(config.image, t, W(weights, p + ".norm.weight"),
                  W(weights, p + ".norm.bias"), eps);
    t = FullyConnected(t, W(weights, p + ".pwconv1.weight"),
                       W(weights, p + ".pwconv1.bias"));
    t = Gelu(t);
    // Pre-fold ConvNeXt layer-scale `gamma` into `pwconv2.{weight,bias}` to
    // save a full [B, g, g, 256] Mul pass per block (bit-exact).
    TfTensor pw2_w = cache.GetOrCreate(p + ".pwconv2.weight@gamma", [&] {
      const TfTensor& wt = W(weights, p + ".pwconv2.weight");
      std::vector<float> w = HostFloats(wt);
      std::vector<float> g_vec = HostFloats(W(weights, p + ".gamma"));
      const int out_c = wt.GetShape()[0];
      const int in_c = wt.GetShape()[1];
      for (int o = 0; o < out_c; ++o) {
        const float s = g_vec[o];
        for (int ic = 0; ic < in_c; ++ic) w[o * in_c + ic] *= s;
      }
      return ConstFloats(w, wt.GetShape(), p + ".pwconv2.weight@gamma");
    });
    TfTensor pw2_b = cache.GetOrCreate(p + ".pwconv2.bias@gamma", [&] {
      const TfTensor& bt = W(weights, p + ".pwconv2.bias");
      std::vector<float> b = HostFloats(bt);
      std::vector<float> g_vec = HostFloats(W(weights, p + ".gamma"));
      for (size_t o = 0; o < b.size(); ++o) b[o] *= g_vec[o];
      return ConstFloats(b, bt.GetShape(), p + ".pwconv2.bias@gamma");
    });
    t = FullyConnected(t, pw2_w, pw2_b);
    f = Add(f, t);
  }
  f = Conv2D(f, W(weights, me + ".out_proj.weight"),
             W(weights, me + ".out_proj.bias"), 1, 1, kPaddingValid);
  (void)g;

  // Token-major + occ * occlusion embedding (SAM 2.1; EdgeTAM has none).
  TfTensor mem = Reshape(f, {B, hw, config.mem_ch});
  if (weights.contains("no_obj_embed_spatial")) {
    TfTensor no_obj = TileConst(
        cache, "no_obj_embed_row", cache.GetOrCreate("no_obj_embed_row", [&] {
          return ConstFloats(HostFloats(W(weights, "no_obj_embed_spatial")),
                             {1, 1, config.mem_ch}, "no_obj_embed_row");
        }),
        B);
    mem = Add(mem, Mul(no_obj, inputs.occ));
  }
  if (config.perceiver) {
    mem = BuildPerceiver(config, Reshape(mem, {B, g, g, config.mem_ch}),
                         weights, &cache, B);
  }
  mem.SetName("mem");
  return mem;
}

namespace {

// Host-side LayerNorm(x) @ w^T * scale for constant inputs (the perceiver's
// first-layer queries come from the learned latents alone; baking them avoids
// constant-only graph ops, which GPU delegates reject).
std::vector<float> HostLnProject(const std::vector<float>& x, int rows, int c,
                                 const std::vector<float>& ln_w,
                                 const std::vector<float>& ln_b, float eps,
                                 const std::vector<float>& w, int out,
                                 float scale) {
  std::vector<float> y(static_cast<size_t>(rows) * out);
  std::vector<double> n(c);
  for (int r = 0; r < rows; ++r) {
    const float* xr = x.data() + static_cast<size_t>(r) * c;
    double mean = 0.0;
    for (int i = 0; i < c; ++i) mean += xr[i];
    mean /= c;
    double var = 0.0;
    for (int i = 0; i < c; ++i) var += (xr[i] - mean) * (xr[i] - mean);
    var /= c;
    const double inv = 1.0 / std::sqrt(var + eps);
    for (int i = 0; i < c; ++i) n[i] = (xr[i] - mean) * inv * ln_w[i] + ln_b[i];
    for (int o = 0; o < out; ++o) {
      double acc = 0.0;
      const float* wr = w.data() + static_cast<size_t>(o) * c;
      for (int i = 0; i < c; ++i) acc += n[i] * wr[i];
      y[static_cast<size_t>(r) * out + o] = static_cast<float>(acc * scale);
    }
  }
  return y;
}

std::vector<float> Repeat(const std::vector<float>& v, int times) {
  std::vector<float> out;
  out.reserve(v.size() * times);
  for (int i = 0; i < times; ++i) out.insert(out.end(), v.begin(), v.end());
  return out;
}

// LayerNorm -> Linear (no bias) -> exact GELU -> Linear (no bias).
TfTensor PerceiverMlp(const sam2::Sam2Config& img, const TfTensor& x,
                      const std::string& p, const WeightMap& weights) {
  TfTensor h = LayerNorm(img, x, W(weights, p + ".layer_norm.weight"),
                         W(weights, p + ".layer_norm.bias"), 1e-5f);
  h = Gelu(FullyConnected(h, W(weights, p + ".up_proj.weight")));
  return FullyConnected(h, W(weights, p + ".down_proj.weight"));
}

}  // namespace

TfTensor BuildPerceiver(const Sam2VideoConfig& config, const TfTensor& feat,
                        const WeightMap& weights, ConstCache* cache_in,
                        int batch) {
  const int B = batch;
  ConstCache local_cache;
  ConstCache& cache = cache_in ? *cache_in : local_cache;
  const sam2::Sam2Config& img = config.image;
  const std::string sp = "spatial_perceiver";
  const float eps = 1e-5f;  // torch nn.LayerNorm default
  const int g = img.embed_grid();
  const int n = g * g;
  const int c = config.mem_ch;
  const int n1 = W(weights, sp + ".latents_1d").GetShape()[0];
  const int n2 = W(weights, sp + ".latents_2d").GetShape()[0];
  const int nw = static_cast<int>(std::lround(std::sqrt(n2)));
  ABSL_CHECK_EQ(nw * nw, n2);
  ABSL_CHECK_EQ(g % nw, 0) << "EdgeTAM needs an input size multiple of 256";
  const int ws = g / nw;  // 2 at 512
  const int head = W(weights, sp + ".layers.0.cross_attention.q_proj.weight")
                       .GetShape()[0];
  const float scale = 1.0f / std::sqrt(static_cast<float>(head));
  int depth = 0;
  while (weights.contains(
      absl::StrCat(sp, ".layers.", depth, ".cross_attention.q_proj.weight"))) {
    ++depth;
  }
  auto ln = [&](const TfTensor& x, const std::string& p) {
    return LayerNorm(img, x, W(weights, p + ".weight"), W(weights, p + ".bias"),
                     eps);
  };
  // First-layer queries come from the learned latents alone, so they are baked
  // on the host: q0 = LN_latents(latents) @ Wq^T * scale. GPU delegates reject
  // a constant FIRST BatchMatMul input, so q0 is only ever consumed as FC
  // weights (1D path) or an elementwise operand (2D path).
  auto q0_rows = [&](const std::string& which, int rows) {
    const std::string p0 = sp + ".layers.0";
    return HostLnProject(
        HostFloats(W(weights, sp + ".latents_" + which)), rows, c,
        HostFloats(W(weights, p0 + ".layer_norm_latents.weight")),
        HostFloats(W(weights, p0 + ".layer_norm_latents.bias")), eps,
        HostFloats(W(weights, p0 + ".cross_attention.q_proj.weight")), head,
        scale);
  };
  auto tiled_const = [&](const std::string& key, const std::vector<float>& one,
                         const std::vector<int>& shape) {
    // The name says the batch size too: GPU buffers are shared by name.
    const std::string name = absl::StrCat(key, "@b", B);
    return cache.GetOrCreate(
        name, [&] { return ConstFloats(Repeat(one, B), shape, name); });
  };
  auto scaled_q = [&](const std::string& p) {
    return ScaleConst(cache, W(weights, p + ".q_proj.weight"), scale,
                      p + ".q_proj.weight");
  };

  // ---- 1D latents: cross-attend to all n tokens (+ memory sine pos on k, v).
  TfTensor x = Reshape(feat, {1, B, n, c});
  TfTensor pos = cache.GetOrCreate(absl::StrCat("perceiver_pos@", g), [&] {
    return ConstFloats(HostFloats(W(weights, "tables.perceiver_pos")),
                       {1, 1, n, c}, "perceiver_pos");
  });
  TfTensor q0_1d = cache.GetOrCreate(sp + ".q0_1d", [&] {
    return ConstFloats(q0_rows("1d", n1), {n1, c}, sp + ".q0_1d");
  });
  TfTensor lat = tiled_const(sp + ".lat_1d",
                             HostFloats(W(weights, sp + ".latents_1d")),
                             {1, B, n1, c});
  for (int l = 0; l < depth; ++l) {
    const std::string p = absl::StrCat(sp, ".layers.", l);
    const std::string ca = p + ".cross_attention";
    TfTensor nx = ln(x, p + ".layer_norm_input");
    TfTensor k = Add(FullyConnected(nx, W(weights, ca + ".k_proj.weight")), pos);
    TfTensor v = Add(FullyConnected(nx, W(weights, ca + ".v_proj.weight")), pos);
    TfTensor att;
    if (l == 0) {
      // scores^T = k @ q0^T as one FC with q0 as weights, then transpose.
      TfTensor st = FullyConnected(k, q0_1d);                   // [1,B,n,n1]
      att = BatchMatMul(Softmax(Transpose(st, {0, 1, 3, 2})), v);  // [1,B,n1,c]
    } else {
      att = AttentionRaw(FullyConnected(ln(lat, p + ".layer_norm_latents"),
                                        scaled_q(ca)),
                         k, v);
    }
    lat = Add(lat, FullyConnected(att, W(weights, ca + ".o_proj.weight")));
    lat = Add(lat, PerceiverMlp(img, lat, p + ".mlp", weights));
    const std::string sa = p + ".self_attention";
    TfTensor ns = ln(lat, p + ".layer_norm_self");
    TfTensor sq = FullyConnected(ns, scaled_q(sa));
    TfTensor sk = FullyConnected(ns, W(weights, sa + ".k_proj.weight"));
    TfTensor sv = FullyConnected(ns, W(weights, sa + ".v_proj.weight"));
    lat = Add(lat, FullyConnected(AttentionRaw(sq, sk, sv),
                                  W(weights, sa + ".o_proj.weight")));
    lat = Add(lat, PerceiverMlp(img, lat, p + ".self_mlp", weights));
  }
  TfTensor lat1 = ln(lat, sp + ".layer_norm");  // [1, B, n1, c]

  // ---- 2D latents: one per ws x ws window, kept on the [B, nw, nw, c] window
  // grid (row-major window order == latents_2d order). The ws*ws in-window
  // tokens are pulled out with batch-preserving rank-4 Reshape + Slice only
  // (no Transpose / SpaceToDepth) and laid side by side along W:
  // X4[b, wy, j*nw + wx, :] = feat[b, wy*ws + dy, wx*ws + dx, :], j = dy*ws + dx.
  const int nt = ws * ws;
  std::vector<TfTensor> toks;
  TfTensor rows = Reshape(feat, {B, nw, ws, g * c});
  for (int dy = 0; dy < ws; ++dy) {
    TfTensor r = Reshape(Slice(rows, {0, 0, dy, 0}, {B, nw, 1, g * c}),
                         {B, nw, nw, ws * c});
    for (int dx = 0; dx < ws; ++dx) {
      toks.push_back(Slice(r, {0, 0, 0, dx * c}, {B, nw, nw, c}));
    }
  }
  TfTensor x4 = Concatenation(absl::MakeSpan(toks), /*axis=*/2);  // [B,nw,nt*nw,c]
  auto token = [&](const TfTensor& t4, int j) {
    return Slice(t4, {0, 0, j * nw, 0}, {B, nw, nw, c});
  };
  TfTensor q0_2d = tiled_const(sp + ".q0_2d", q0_rows("2d", n2), {B, nw, nw, c});
  TfTensor lat2 = tiled_const(sp + ".lat_2d",
                              HostFloats(W(weights, sp + ".latents_2d")),
                              {B, nw, nw, c});
  for (int l = 0; l < depth; ++l) {
    const std::string p = absl::StrCat(sp, ".layers.", l);
    const std::string ca = p + ".cross_attention";
    TfTensor nx = ln(x4, p + ".layer_norm_input");
    TfTensor k4 = FullyConnected(nx, W(weights, ca + ".k_proj.weight"));
    TfTensor v4 = FullyConnected(nx, W(weights, ca + ".v_proj.weight"));
    TfTensor q = l == 0 ? q0_2d
                        : FullyConnected(ln(lat2, p + ".layer_norm_latents"),
                                         scaled_q(ca));
    // Softmax over the nt window tokens, elementwise: scores [B,nw,nw,nt].
    std::vector<TfTensor> sc;
    for (int j = 0; j < nt; ++j) {
      sc.push_back(Sum(Mul(q, token(k4, j)), {3}, /*keep_dims=*/true));
    }
    TfTensor pr = Softmax(Concatenation(absl::MakeSpan(sc), /*axis=*/3));
    TfTensor att;
    for (int j = 0; j < nt; ++j) {
      TfTensor term = Mul(Slice(pr, {0, 0, 0, j}, {B, nw, nw, 1}), token(v4, j));
      att = j == 0 ? term : Add(att, term);
    }
    lat2 = Add(lat2, FullyConnected(att, W(weights, ca + ".o_proj.weight")));
    lat2 = Add(lat2, PerceiverMlp(img, lat2, p + ".mlp", weights));
    // Self-attention over a single token: softmax == 1, so it is exactly
    // o_proj(v_proj(LN(latent))).
    const std::string sa = p + ".self_attention";
    TfTensor ns = ln(lat2, p + ".layer_norm_self");
    lat2 = Add(lat2, FullyConnected(
                         FullyConnected(ns, W(weights, sa + ".v_proj.weight")),
                         W(weights, sa + ".o_proj.weight")));
    lat2 = Add(lat2, PerceiverMlp(img, lat2, p + ".self_mlp", weights));
  }
  lat2 = Reshape(ln(lat2, sp + ".layer_norm"), {1, B, n2, c});

  TfTensor out =
      Reshape(Concatenation({lat1, lat2}, /*axis=*/2), {B, n1 + n2, c});
  out.SetName("mem");
  return out;
}

}  // namespace litert::tensor::examples::sam2_video
