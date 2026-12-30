# Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Converted-model baseline for EdgeTAM (EI 2027 comparison): the four EdgeTAM video graphs
exported with litert-torch, using the same GPU-clean approach as the SAM 2 recipe
(export_converted.py, SAM2C_MODE=clean SAM2C_IO=structured), so the converted vs. authored
comparison is like-for-like across both models.

Source model: Hugging Face `EdgeTamVideoModel` (yonigozlan/EdgeTAM-hf, Apache-2.0).

GPU-clean PyTorch rewrites (the converter needs them; the stock modules emit >4-D tensors):
  * RepViT backbone re-parameterized (timm `reparameterize_model`, its deploy form).
  * Memory attention rewritten batch-first and <= 4-D (like the SAM 2 recipe's MemoryAttention4D):
    rotate-half RoPE with the head-dim permutation baked into q/k, a per-slot key RoPE table
    (identity on the perceiver's 1D latents), fixed 2-slot bank + 16 pointers with a key mask.
  * Mask decoder: the recipe's <= 4-D forward (all 4 mask tokens) + zero-stuffed ConvTranspose.
  * Spatial Perceiver: 2D windows via rank-4 reshape/permute (the stock window_partition is 6-D);
    memory / perceiver position encodings baked as constants.

Structured (rank-4) I/O, same contract as the SAM 2 structured graphs, except a memory slot holds
512 perceiver tokens instead of G*G:
  encode(img [1,3,S,S]) -> pix [1,256,G,G], hi0 [1,32,4G,4G], hi1 [1,64,2G,2G]
  memcond(pix, mem [1,n,512,64], tpe [1,n,1,64], ptr [1,1,64,64], ppos [1,1,64,64],
          km [1,1,1,n*512+64]) -> feat [1,256,G,G]
  decode(feat, hi0, hi1, sparse [1,1,2,256], nomem [1,1,1,1])
      -> masks [1,4,M,M], iou [1,4], ptr [1,4,256], obj [1,1]
  memorize(pix, mfm [1,1,S,S]) -> mem [1,1,512,64]   (no occ input: EdgeTAM has no occlusion
      embedding, and an unused graph input makes LiteRT.js WebGPU fall back to a synchronous CPU
      read of that buffer, which fails in the browser)

Usage (sam2conv_venv: torch, timm, transformers>=5.26, litert-torch, ai-edge-litert, jax==0.10.2):
  EDGETAMC_SIZE=512 EDGETAMC_OUT=../../app/public/models/converted/edgetam_open_512 \
      ~/sam2conv_venv/bin/python export_converted_edgetam.py
Optional: EDGETAMC_PARITY=/tmp/edgetam/edgetam_512_parity.safetensors checks the rewritten
torch modules against HF reference tensors (tensor_api/edgetam_video/verify/
export_edgetam_weights.py --parity) before converting.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn

import hiera_gpu_clean as hiera

hiera.stub_scipy_native_leaves()
os.environ.setdefault("SAM2C_MODE", "raw")  # import the shared helpers without the Hiera patches
import export_converted as sam2c  # noqa: E402  (shared: _vdec4d, convert(), ConstPos)

S = int(os.environ.get("EDGETAMC_SIZE", "512"))
NMM = int(os.environ.get("EDGETAMC_NMM", "2"))
CKPT = "yonigozlan/EdgeTAM-hf"
OUT = os.path.abspath(os.environ.get("EDGETAMC_OUT", f"out_edgetam_{S}"))
PARITY = os.environ.get("EDGETAMC_PARITY", "")
assert S % 256 == 0, "EdgeTAM's 2D perceiver needs a multiple of 256 px"
G = S // 16
HW = G * G
M = 4 * G
HD = 256
MC = 64
NPTR = 64
PERM = torch.tensor([2 * i for i in range(HD // 2)] + [2 * i + 1 for i in range(HD // 2)])


def model_at(size):
  from transformers import EdgeTamVideoConfig, EdgeTamVideoModel
  cfg = EdgeTamVideoConfig.from_pretrained(CKPT)
  cfg.image_size = size
  cfg.prompt_encoder_config.image_size = size
  cfg.mask_decoder_config.image_size = size
  cfg.vision_config.backbone_feature_sizes = [[4 * G, 4 * G], [2 * G, 2 * G], [G, G]]
  cfg.memory_attention_rope_feat_sizes = [G, G]
  return EdgeTamVideoModel.from_pretrained(CKPT, config=cfg).eval()


def deinterleave(c):
  half = c[..., 0::2]
  return torch.cat([half, half], -1)


def rotate_half(x):
  d = x.shape[-1] // 2
  return torch.cat([-x[..., d:], x[..., :d]], dim=-1)


class MemoryAttention4D(nn.Module):
  """EdgeTAM memory attention, batch-first and <= 4-D, fixed n-slot bank + 64 pointer tokens."""

  def __init__(self, ma, n, vision_pos, slot_pos, n1d):
    super().__init__()
    self.layers, self.layer_norm, self.n = ma.layers, ma.layer_norm, n
    dummy = torch.zeros(1, 1, HD)
    cq, sq = ma.rotary_emb(dummy, ma.position_ids)
    ck, sk = ma.rotary_emb(dummy, ma.position_ids_k)
    self.register_buffer("cos", deinterleave(cq[0]).reshape(1, 1, HW, HD).contiguous())
    self.register_buffer("sin", deinterleave(sq[0]).reshape(1, 1, HW, HD).contiguous())
    ck = torch.cat([torch.ones(n1d, HD), deinterleave(ck[0])], 0)
    sk = torch.cat([torch.zeros(n1d, HD), deinterleave(sk[0])], 0)
    self.mt = ck.shape[0]
    self.register_buffer("cos_k", ck.reshape(1, 1, self.mt, HD).contiguous())
    self.register_buffer("sin_k", sk.reshape(1, 1, self.mt, HD).contiguous())
    self.register_buffer("vpos", (0.1 * vision_pos).reshape(1, HD, HW).transpose(1, 2).reshape(1, 1, HW, HD).contiguous())
    self.register_buffer("mpos", slot_pos.reshape(1, 1, self.mt, MC).contiguous())
    for layer in self.layers:  # rotate-half RoPE: permute q/k output rows (q.k unchanged)
      for attn in (layer.self_attn, layer.cross_attn_image):
        for proj in (attn.q_proj, attn.k_proj):
          proj.weight.data = proj.weight.data[PERM].contiguous()
          proj.bias.data = proj.bias.data[PERM].contiguous()

  def forward(self, pix, mem, tpe, ptr, ppos, km):
    n, mt = self.n, self.mt
    x = pix.reshape(1, HD, HW).transpose(1, 2).reshape(1, 1, HW, HD) + self.vpos
    spatial = mem.reshape(1, n, mt, MC)
    spos = self.mpos + tpe.reshape(1, n, 1, MC)
    memory = torch.cat([spatial.reshape(1, 1, n * mt, MC), ptr.reshape(1, 1, NPTR, MC)], 2)
    keys_in = memory + torch.cat([spos.reshape(1, 1, n * mt, MC), ppos.reshape(1, 1, NPTR, MC)], 2)
    km = km.reshape(1, 1, 1, n * mt + NPTR)
    for layer in self.layers:
      h = layer.layer_norm1(x)
      sa = layer.self_attn
      q = sa.q_proj(h) * self.cos + rotate_half(sa.q_proj(h)) * self.sin
      k = sa.k_proj(h) * self.cos + rotate_half(sa.k_proj(h)) * self.sin
      a = torch.softmax((q @ k.transpose(-1, -2)) * sa.scaling, dim=-1)
      x = x + sa.o_proj(a @ sa.v_proj(h))
      h = layer.layer_norm2(x)
      ca = layer.cross_attn_image
      qc = ca.q_proj(h)
      q = qc * self.cos + rotate_half(qc) * self.sin
      k = ca.k_proj(keys_in)
      k_sp = k[..., :n * mt, :].reshape(1, n, mt, HD)
      k_sp = (k_sp * self.cos_k + rotate_half(k_sp) * self.sin_k).reshape(1, 1, n * mt, HD)
      k = torch.cat([k_sp, k[..., n * mt:, :]], 2)
      a = torch.softmax((q @ k.transpose(-1, -2)) * ca.scaling + km, dim=-1)
      x = x + ca.o_proj(a @ ca.v_proj(memory))
      x = x + layer.mlp(layer.layer_norm3(x))
    x = self.layer_norm(x)
    return x.reshape(1, HW, HD).transpose(1, 2).reshape(1, HD, G, G)


class Perceiver4D(nn.Module):
  """EdgeTAM Spatial Perceiver with <= 4-D windows; position encodings baked."""

  def __init__(self, sp, pos1d):
    super().__init__()
    self.sp = sp
    self.register_buffer("pos1d", pos1d.reshape(1, MC, HW).transpose(1, 2).contiguous())
    self.nw = int(round(sp.num_latents_2d ** 0.5))
    self.ws = G // self.nw

  def forward(self, f):  # f [1, 64, G, G]
    sp, nw, ws = self.sp, self.nw, self.ws
    x = f.reshape(1, MC, HW).transpose(1, 2)  # [1, HW, 64]
    lat = sp.latents_1d[None]
    for layer in sp.layers:
      lat = layer(lat, x, self.pos1d)
    lat1 = sp.layer_norm(lat)
    # 2D latents on the [1, nw, nw, C] window grid. The stock path (6-D window_partition, then a
    # batch-256 attention with a 1-token softmax) converts to batch>1 BATCH_MATMUL / REDUCE_MAX /
    # EXP / DIV that LiteRT.js WebGPU cannot keep on the GPU; written out per window instead:
    # tokens via rank-4 reshape + slice, softmax over the ws*ws tokens elementwise.
    fh = f.permute(0, 2, 3, 1)                                  # [1, G, G, C]
    rows = fh.reshape(1, nw, ws, G * MC)
    toks = []
    for dy in range(ws):
      r = rows[:, :, dy:dy + 1, :].reshape(1, nw, nw, ws * MC)
      for dx in range(ws):
        toks.append(r[..., dx * MC:(dx + 1) * MC])
    x4 = torch.cat(toks, 2)                                     # [1, nw, ws*ws*nw, C]
    nt = ws * ws
    lat2 = sp.latents_2d.reshape(1, nw, nw, MC)
    for layer in sp.layers:
      ca = layer.cross_attention
      q = ca.q_proj(layer.layer_norm_latents(lat2)) * ca.scaling
      nx = layer.layer_norm_input(x4)
      k4, v4 = ca.k_proj(nx), ca.v_proj(nx)
      tok = lambda t, j: t[:, :, j * nw:(j + 1) * nw, :]
      p = torch.softmax(torch.cat([(q * tok(k4, j)).sum(-1, keepdim=True) for j in range(nt)], -1), -1)
      att = sum(p[..., j:j + 1] * tok(v4, j) for j in range(nt))
      lat2 = lat2 + ca.o_proj(att)
      lat2 = lat2 + layer.mlp(lat2)
      sa = layer.self_attention  # one token per window: softmax == 1
      lat2 = lat2 + sa.o_proj(sa.v_proj(layer.layer_norm_self(lat2)))
      lat2 = lat2 + layer.self_mlp(lat2)
    lat2 = sp.layer_norm(lat2).reshape(1, nw * nw, MC)
    return torch.cat([lat1, lat2], 1)


def build(model):
  from timm.utils.model import reparameterize_model
  import transformers.models.edgetam_video.modeling_edgetam_video as MV
  bb = model.vision_encoder.backbone
  bb.timm_model = reparameterize_model(bb.timm_model)
  md = model.mask_decoder
  MV.EdgeTamVideoMaskDecoder.forward = sam2c._vdec4d
  md.upscale_conv1 = hiera.ZeroStuffConvT(md.upscale_conv1, G)
  md.upscale_conv2 = hiera.ZeroStuffConvT(md.upscale_conv2, 2 * G)
  sp = model.spatial_perceiver
  n1d, n2d = sp.num_latents_1d, sp.num_latents_2d
  nw = int(round(n2d ** 0.5))
  with torch.no_grad():
    ve = model.vision_encoder(torch.zeros(1, 3, S, S), return_dict=True)
    vision_pos = ve.fpn_position_encoding[-1].detach().clone()
    pos1d = model.memory_encoder.position_encoding((1, MC, G, G), torch.device("cpu"), torch.float32).detach().clone()
    pos2d = sp.positional_encoding((1, MC, nw, nw), torch.device("cpu"), torch.float32).detach().clone()
    img_pos = model.get_image_wide_positional_embeddings().detach().clone()
  slot_pos = torch.cat([torch.zeros(n1d, MC), pos2d.reshape(MC, n2d).T], 0)
  model.memory_encoder.position_encoding = sam2c.ConstPos(pos1d)

  class Encode(nn.Module):
    def __init__(self):
      super().__init__()
      self.ve, self.cs0, self.cs1 = model.vision_encoder, md.conv_s0, md.conv_s1

    def forward(self, x):
      fpn = self.ve(x, return_dict=True).fpn_hidden_states
      return fpn[2], self.cs0(fpn[0]), self.cs1(fpn[1])

  ma4 = MemoryAttention4D(model.memory_attention, NMM, vision_pos, slot_pos, n1d)

  class MemCond(nn.Module):
    def __init__(self):
      super().__init__()
      self.attn = ma4

    def forward(self, pix, mem, tpe, ptr, ppos, km):
      return self.attn(pix, mem, tpe, ptr, ppos, km)

  class Decode(nn.Module):
    def __init__(self):
      super().__init__()
      self.d, self.optr = md, model.object_pointer_proj
      self.register_buffer("ipe", img_pos)
      dense = model.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, HD, G, G)
      self.register_buffer("dense", dense.contiguous())
      self.register_buffer("no_mem", model.no_memory_embedding.detach().reshape(1, HD, 1, 1))

    def forward(self, pix, h0, h1, sparse, nomem):
      pix = pix + nomem * self.no_mem
      out = self.d(pix, self.ipe, sparse, self.dense, multimask_output=True, high_resolution_features=[h0, h1])
      masks, iou, tok, obj = out[0], out[1], out[2], out[3]
      return masks.reshape(1, 4, M, M), iou.reshape(1, 4), self.optr(tok).reshape(1, 4, HD), obj.reshape(1, 1)

  perc = Perceiver4D(sp, pos1d)

  class Memorize(nn.Module):
    def __init__(self):
      super().__init__()
      self.e, self.p = model.memory_encoder, perc

    def forward(self, pix, mfm):
      f, _ = self.e(pix, mfm)
      return self.p(f).reshape(1, 1, n1d + n2d, MC)

  return Encode, MemCond, Decode, Memorize, n1d + n2d


def check_parity(enc, memc, memz, mt):
  """Rewritten torch modules vs. HF reference tensors (NHWC / token-major in the parity file)."""
  from safetensors.numpy import load_file
  P = {k: torch.from_numpy(v) for k, v in load_file(PARITY).items()}
  nchw = lambda t: t.permute(0, 3, 1, 2).contiguous()
  corr = lambda a, b: float(np.corrcoef(a.reshape(-1).double().numpy(), b.reshape(-1).double().numpy())[0, 1])
  out = {}
  with torch.no_grad():
    pix, h0, h1 = enc(nchw(P["pixels"]))
    out["encode/pix"] = corr(pix, nchw(P["pix_raw"]))
    out["encode/hi0"] = corr(h0, nchw(P["feat_s0"]))
    out["encode/hi1"] = corr(h1, nchw(P["feat_s1"]))
    m0 = memz(nchw(P["pix_raw"]), nchw(P["mask_for_mem0"]))
    out["memorize/mem0"] = corr(m0, P["mem0"])
    km = torch.zeros(1, 1, 1, NMM * mt + NPTR)
    f = memc(nchw(P["pix_raw"]), P["mem_bank"], P["slot_tpe"], P["ptr_tok"], P["ptr_pos"], km)
    out["memcond/feat"] = corr(f, nchw(P["pix_feat"]))
  print("rewrite parity vs HF:", json.dumps({k: round(v, 6) for k, v in out.items()}))
  assert all(v > 0.9999 for v in out.values()), out


def main():
  os.makedirs(OUT, exist_ok=True)
  sam2c.OUT = OUT  # convert() writes into the shared module's OUT
  model = model_at(S)
  Enc, MemC, Dec, Memz, mt = build(model)
  enc, memc, dec, memz = Enc().eval(), MemC().eval(), Dec().eval(), Memz().eval()
  if PARITY:
    check_parity(enc, memc, memz, mt)
  n = NMM
  ex = {
      "encode": (torch.randn(1, 3, S, S),),
      "memcond": (torch.randn(1, HD, G, G), torch.randn(1, n, mt, MC), torch.randn(1, n, 1, MC),
                  torch.randn(1, 1, NPTR, MC), torch.randn(1, 1, NPTR, MC), torch.zeros(1, 1, 1, n * mt + NPTR)),
      "decode": (torch.randn(1, HD, G, G), torch.randn(1, 32, 4 * G, 4 * G), torch.randn(1, 64, 2 * G, 2 * G),
                 torch.randn(1, 1, 2, HD), torch.zeros(1, 1, 1, 1)),
      "memorize": (torch.randn(1, HD, G, G), torch.randn(1, 1, S, S)),
  }
  names = {"encode": "edgetamc_encode", "memcond": f"edgetamc_memcond{n}", "decode": "edgetamc_decode",
           "memorize": "edgetamc_memorize"}
  report = []
  for k, mod in (("encode", enc), ("memcond", memc), ("decode", dec), ("memorize", memz)):
    sam2c.convert(mod, ex[k], names[k], report)
  meta = {"model": "edgetam", "mode": "open litert-torch conversion, GPU-clean rewrites (export_converted_edgetam.py)",
          "io": "structured", "size": S, "nmm": n, "G": G, "M": M, "slot_tokens": mt, "names": names,
          "IE": 0, "F0": 0, "F1": 0, "DEC_IN": 0, "MEM_IN": 0, "MEMCOND_IN": 0, "graphs": report}
  with open(f"{OUT}/report.json", "w") as fh:
    json.dump(meta, fh, indent=1)
  print(f"wrote {OUT}/report.json")


if __name__ == "__main__":
  main()
