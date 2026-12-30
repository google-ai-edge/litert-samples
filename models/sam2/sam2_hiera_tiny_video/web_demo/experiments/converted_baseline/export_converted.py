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
"""Converted-model baseline for the EI 2027 comparison: SAM 2.1 Hiera-Tiny
video graphs exported with litert-torch at a chosen input size (default 384).

This is the published conversion recipe
(google-ai-edge/litert-samples models/sam2/sam2_hiera_tiny_video/converted/
export_video.py), parametrized by input size so it can be compared one-to-one
with the authored Tensor API pipeline (384 px, 7 objects, Chrome WebGPU).

Two modes:

  SAM2C_MODE=clean (default)  the recipe as published: GPU-clean PyTorch
      rewrites (baked pos-embed, <=4-D windows, rank-4 memory attention,
      zero-stuffed ConvTranspose), then litert-torch -> fp16 .tflite.
  SAM2C_MODE=raw              the stock transformers modules, no rewrites:
      what a developer gets from "just convert it". Each graph is op-checked;
      export failures are recorded instead of aborting.

Outputs in $SAM2C_OUT (default out_<mode>_<size>/):
  sam2c_encode.tflite, sam2c_memcond2.tflite, sam2c_decode.tflite,
  sam2c_memorize.tflite, report.json (op-check, CPU parity, sizes, errors).

Usage (convert env: torch, transformers>=5.13, litert-torch, ai-edge-litert,
ai-edge-quantizer):
  SAM2C_SIZE=384 SAM2C_MODE=clean python export_converted.py
  SAM2C_SIZE=384 SAM2C_MODE=raw   python export_converted.py
"""
import json
import os
import time
import traceback

import numpy as np
import torch
import torch.nn as nn

import hiera_gpu_clean as hiera

hiera.stub_scipy_native_leaves()

MODE = os.environ.get("SAM2C_MODE", "clean")
S = int(os.environ.get("SAM2C_SIZE", "384"))
NMM = int(os.environ.get("SAM2C_NMM", "2"))
# flat: one flat 1-D input/output per graph, as published (mobile CompiledModel).
# structured: natural multi-tensor I/O. Needed on WebGPU: a flat 1-D tensor of
# ~590K floats dispatches > 65535 workgroups in one dimension and is rejected.
IO = os.environ.get("SAM2C_IO", "flat")
CKPT = os.environ.get("SAM2_CKPT", "facebook/sam2.1-hiera-tiny")
OUT = os.path.abspath(os.environ.get("SAM2C_OUT", f"out_{MODE}_{IO}_{S}"))
GRAPHS = os.environ.get("SAM2C_GRAPHS", "encode,memcond,decode,memorize").split(",")

if MODE == "clean":
  hiera.install_hiera_patches()

import transformers.models.sam2_video.modeling_sam2_video as MV  # noqa: E402
from transformers import Sam2VideoConfig, Sam2VideoModel  # noqa: E402

G = S // 16                 # top-level feature grid (24 at 384)
HW = G * G                  # top-level tokens
MEMCH = 64
HD = 256
NPTR = 16 * 4               # 16 pointer frames x 4 tokens
IE = HD * HW
F0 = 32 * (4 * G) ** 2
F1 = 64 * (2 * G) ** 2
M = 4 * G                   # low-res mask side
DEC_IN = IE + F0 + F1 + 512 + 1
MEM_IN = IE + S * S + 1
PERM = torch.tensor([2 * i for i in range(HD // 2)] + [2 * i + 1 for i in range(HD // 2)])


def model_at(size):
  """Sam2VideoModel configured for a size x size input (same as export_weights_size.py)."""
  cfg = Sam2VideoConfig.from_pretrained(CKPT)
  g = size // 16
  cfg.image_size = size
  cfg.prompt_encoder_config.image_size = size
  cfg.mask_decoder_config.image_size = size
  cfg.vision_config.backbone_config.image_size = [size, size]
  cfg.vision_config.backbone_feature_sizes = [[4 * g, 4 * g], [2 * g, 2 * g], [g, g]]
  cfg.memory_attention_rope_feat_sizes = [g, g]
  return Sam2VideoModel.from_pretrained(CKPT, config=cfg).eval()


def rope_tables(ma):
  """Returns the memory-attention rotary cos/sin as (HW, 256), across transformers versions."""
  rot = ma.rotary_emb
  if hasattr(rot, "rope_embeddings_cos"):
    cos, sin = rot.rope_embeddings_cos, rot.rope_embeddings_sin
  else:
    try:
      cos, sin = rot()
    except TypeError:
      cos, sin = rot(torch.zeros(1), ma.position_ids)
  return cos.detach().reshape(HW, HD).clone(), sin.detach().reshape(HW, HD).clone()


def rotate_half(x):
  d = x.shape[-1] // 2
  return torch.cat([-x[..., d:], x[..., :d]], dim=-1)


def deinterleave(c):
  half = c[..., 0::2]
  return torch.cat([half, half], -1)[None, None]


class MemoryAttention4D(nn.Module):
  """Batch-first (<= 4-D) memory attention, from the published recipe, size-parametrized."""

  def __init__(self, ma, nmm, vision_pos, mem_pos):
    super().__init__()
    self.layers = ma.layers
    self.layer_norm = ma.layer_norm
    self.nmm = nmm
    cos, sin = rope_tables(ma)
    self.register_buffer("cos", deinterleave(cos))
    self.register_buffer("sin", deinterleave(sin))
    vpos = (0.1 * vision_pos).reshape(1, HD, HW).transpose(1, 2)
    self.register_buffer("vpos", vpos.reshape(1, 1, HW, HD).contiguous())
    self.register_buffer("mpos", mem_pos.reshape(1, 1, HW, MEMCH).contiguous())

  def rope(self, x):
    return x * self.cos + rotate_half(x) * self.sin

  def forward(self, pix_raw, mem, tpe, ptr_tok, ptr_pos, key_mask):
    n = self.nmm
    x = pix_raw.reshape(1, HD, HW).transpose(1, 2).reshape(1, 1, HW, HD) + self.vpos
    spatial = mem.reshape(1, n, HW, MEMCH)
    spatial_pos = self.mpos + tpe.reshape(1, n, 1, MEMCH)
    memory = torch.cat([spatial.reshape(1, 1, n * HW, MEMCH), ptr_tok.reshape(1, 1, NPTR, MEMCH)], 2)
    mem_pos = torch.cat([spatial_pos.reshape(1, 1, n * HW, MEMCH), ptr_pos.reshape(1, 1, NPTR, MEMCH)], 2)
    keys_in = memory + mem_pos
    km = key_mask.reshape(1, 1, 1, n * HW + NPTR)
    for layer in self.layers:
      h = layer.layer_norm1(x)
      sa = layer.self_attn
      q = self.rope(sa.q_proj(h))
      k = self.rope(sa.k_proj(h))
      v = sa.v_proj(h)
      a = torch.softmax((q @ k.transpose(-1, -2)) * sa.scaling, dim=-1)
      x = x + sa.o_proj(a @ v)
      h = layer.layer_norm2(x)
      ca = layer.cross_attn_image
      q = self.rope(ca.q_proj(h))
      k = ca.k_proj(keys_in)
      k_sp = k[..., :n * HW, :].reshape(1, n, HW, HD)
      k_sp = (k_sp * self.cos + rotate_half(k_sp) * self.sin).reshape(1, 1, n * HW, HD)
      k = torch.cat([k_sp, k[..., n * HW:, :]], 2)
      v = ca.v_proj(memory)
      a = torch.softmax((q @ k.transpose(-1, -2)) * ca.scaling + km, dim=-1)
      x = x + ca.o_proj(a @ v)
      h = layer.layer_norm3(x)
      x = x + layer.linear2(layer.activation(layer.linear1(h)))
    x = self.layer_norm(x)
    return x.reshape(1, HW, HD).transpose(1, 2).reshape(1, IE)


def _vdec4d(self, image_embeddings, image_positional_embeddings, sparse_prompt_embeddings,
            dense_prompt_embeddings, multimask_output, high_resolution_features,
            attention_similarity=None, target_embedding=None, **kwargs):
  """Sam2VideoMaskDecoder.forward kept <= 4-D, all 4 mask tokens (published recipe)."""
  bs, nc, h, w = image_embeddings.shape
  pb = sparse_prompt_embeddings.shape[1]
  output_tokens = torch.cat([self.obj_score_token.weight, self.iou_token.weight,
                             self.mask_tokens.weight], 0).repeat(bs, pb, 1, 1)
  point = torch.cat((output_tokens, sparse_prompt_embeddings), 2).to(self.iou_token.weight.dtype)
  image_emb = (image_embeddings + dense_prompt_embeddings).repeat_interleave(pb, 0)
  image_pos = image_positional_embeddings.repeat_interleave(pb, 0)
  point, image_emb = self.transformer(point_embeddings=point, image_embeddings=image_emb,
                                      image_positional_embeddings=image_pos,
                                      attention_similarity=attention_similarity,
                                      target_embedding=target_embedding, **kwargs)
  iou_token_out = point[:, :, 1, :]
  mask_tokens_out = point[:, :, 2:(2 + self.num_mask_tokens), :]
  image_emb = image_emb.transpose(2, 3).view(bs * pb, nc, h, w)
  feat_s0, feat_s1 = high_resolution_features
  upscaled = self.activation(self.upscale_layer_norm(self.upscale_conv1(image_emb) + feat_s1))
  upscaled = self.activation(self.upscale_conv2(upscaled) + feat_s0)
  hyper = torch.stack([self.output_hypernetworks_mlps[i](mask_tokens_out[:, :, i, :])
                       for i in range(self.num_mask_tokens)], 2)
  _, nc2, h2, w2 = upscaled.shape
  batch = bs * pb
  masks = (hyper.view(batch, self.num_mask_tokens, nc2) @ upscaled.view(batch, nc2, h2 * w2))
  masks = masks.view(batch, self.num_mask_tokens, h2, w2)
  iou = self.iou_prediction_head(iou_token_out)
  obj = self.pred_obj_score_head(point[:, :, 0, :])
  return masks, iou, mask_tokens_out, obj


class ConstPos(nn.Module):
  def __init__(self, const):
    super().__init__()
    self.register_buffer("c", const)

  def forward(self, *args, **kwargs):
    return self.c


def memcond_in_size(n):
  return IE + n * HW * MEMCH + n * MEMCH + 2 * NPTR * MEMCH + n * HW + NPTR


def build(model):
  """Builds the four flat-IO modules (clean = published rewrites; raw = stock modules)."""
  md = model.mask_decoder
  if MODE == "clean":
    MV.Sam2VideoMaskDecoder.forward = _vdec4d
    for layer in model.memory_attention.layers:
      for attn in (layer.self_attn, layer.cross_attn_image):
        for proj in (attn.q_proj, attn.k_proj):
          proj.weight.data = proj.weight.data[PERM].contiguous()
          proj.bias.data = proj.bias.data[PERM].contiguous()
    md.upscale_conv1 = hiera.ZeroStuffConvT(md.upscale_conv1, G)
    md.upscale_conv2 = hiera.ZeroStuffConvT(md.upscale_conv2, 2 * G)
  with torch.no_grad():
    ve = model.vision_encoder(torch.randn(1, 3, S, S), return_dict=True)
    vision_pos = ve.fpn_position_encoding[-1].detach().clone()
    mem_pos = model.memory_encoder.position_encoding(
        (1, MEMCH, G, G), torch.device("cpu"), torch.float32).detach().clone()
    mem_pos_tok = mem_pos.reshape(1, MEMCH, HW).transpose(1, 2).contiguous()
    img_pos = model.get_image_wide_positional_embeddings().detach().clone()
  if MODE == "clean":
    model.memory_encoder.position_encoding = ConstPos(mem_pos)

  class Encode(nn.Module):
    def __init__(self):
      super().__init__()
      self.ve = model.vision_encoder
      self.cs0, self.cs1 = md.conv_s0, md.conv_s1

    def forward(self, x):
      fpn = self.ve(x, return_dict=True).fpn_hidden_states
      return torch.cat([fpn[2].reshape(-1), self.cs0(fpn[0]).reshape(-1),
                        self.cs1(fpn[1]).reshape(-1)])[None]

  class MemCondClean(nn.Module):
    def __init__(self, n):
      super().__init__()
      self.n = n
      self.attn = MemoryAttention4D(model.memory_attention, n, vision_pos, mem_pos_tok)

    def forward(self, flat):
      n, f, o = self.n, flat[0], 0
      pix = f[o:o + IE].reshape(1, HD, G, G); o += IE
      mem = f[o:o + n * HW * MEMCH]; o += n * HW * MEMCH
      tpe = f[o:o + n * MEMCH]; o += n * MEMCH
      ptr = f[o:o + NPTR * MEMCH]; o += NPTR * MEMCH
      ppos = f[o:o + NPTR * MEMCH]; o += NPTR * MEMCH
      km = f[o:o + n * HW + NPTR]
      return self.attn(pix, mem, tpe, ptr, ppos, km)

  class MemCondRaw(nn.Module):
    """Stock transformers memory attention (rank-3 heads, interleaved RoPE)."""

    def __init__(self, n):
      super().__init__()
      self.n = n
      self.ma = model.memory_attention
      self.register_buffer("vpos", vision_pos.reshape(1, HD, HW).permute(2, 0, 1).contiguous())
      self.register_buffer("mpos", mem_pos_tok.reshape(HW, 1, MEMCH))

    def forward(self, flat):
      n, f, o = self.n, flat[0], 0
      pix = f[o:o + IE].reshape(1, HD, HW).permute(2, 0, 1); o += IE
      mem = f[o:o + n * HW * MEMCH].reshape(n * HW, 1, MEMCH); o += n * HW * MEMCH
      tpe = f[o:o + n * MEMCH].reshape(n, 1, 1, MEMCH); o += n * MEMCH
      ptr = f[o:o + NPTR * MEMCH].reshape(NPTR, 1, MEMCH); o += NPTR * MEMCH
      ppos = f[o:o + NPTR * MEMCH].reshape(NPTR, 1, MEMCH)
      spos = (self.mpos[None] + tpe).reshape(n * HW, 1, MEMCH)
      out = self.ma(current_vision_features=pix, memory=torch.cat([mem, ptr], 0),
                    current_vision_position_embeddings=self.vpos,
                    memory_posision_embeddings=torch.cat([spos, ppos], 0),
                    num_object_pointer_tokens=NPTR)
      return out.reshape(1, -1)

  class Decode(nn.Module):
    def __init__(self):
      super().__init__()
      self.d = md
      self.optr = model.object_pointer_proj
      self.register_buffer("ipe", img_pos)
      dense = model.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, HD, G, G)
      self.register_buffer("dense", dense.contiguous())
      self.register_buffer("no_mem", model.no_memory_embedding.detach().reshape(1, HD, 1, 1))

    def forward(self, flat):
      f = flat[0]
      pix = f[:IE].reshape(1, HD, G, G)
      h0 = f[IE:IE + F0].reshape(1, 32, 4 * G, 4 * G)
      h1 = f[IE + F0:IE + F0 + F1].reshape(1, 64, 2 * G, 2 * G)
      sparse = f[IE + F0 + F1:IE + F0 + F1 + 512].reshape(1, 1, 2, HD)
      nomem = f[IE + F0 + F1 + 512:].reshape(1, 1, 1, 1)
      pix = pix + nomem * self.no_mem
      out = self.d(pix, self.ipe, sparse, self.dense, multimask_output=True,
                   high_resolution_features=[h0, h1])
      masks, iou, tok, obj = out[0], out[1], out[2], out[3]
      ptr = self.optr(tok)
      return torch.cat([masks[0].reshape(-1), iou[0].reshape(-1), ptr[0].reshape(-1),
                        obj[0].reshape(-1)])[None]

  class Memorize(nn.Module):
    def __init__(self):
      super().__init__()
      self.e = model.memory_encoder
      self.register_buffer("occ", model.occlusion_spatial_embedding_parameter.detach().reshape(1, MEMCH))

    def forward(self, flat):
      f = flat[0]
      pix = f[:IE].reshape(1, HD, G, G)
      mfm = f[IE:IE + S * S].reshape(1, 1, S, S)
      occ = f[IE + S * S:].reshape(1, 1)
      mem, _ = self.e(pix, mfm)
      mem = mem.reshape(1, MEMCH, HW).transpose(1, 2) + occ * self.occ
      return mem.reshape(1, HW * MEMCH)

  if IO == "flat":
    return Encode, (MemCondClean if MODE == "clean" else MemCondRaw), Decode, Memorize

  # ---- structured I/O: same math, natural tensor shapes in and out.
  class EncodeS(nn.Module):
    def __init__(self):
      super().__init__()
      self.ve = model.vision_encoder
      self.cs0, self.cs1 = md.conv_s0, md.conv_s1

    def forward(self, x):
      fpn = self.ve(x, return_dict=True).fpn_hidden_states
      return fpn[2], self.cs0(fpn[0]), self.cs1(fpn[1])

  class MemCondS(nn.Module):
    def __init__(self, n):
      super().__init__()
      self.attn = MemoryAttention4D(model.memory_attention, n, vision_pos, mem_pos_tok)

    def forward(self, pix, mem, tpe, ptr, ppos, km):
      return self.attn(pix, mem, tpe, ptr, ppos, km).reshape(1, HD, G, G)

  dec_flat = Decode()

  class DecodeS(nn.Module):
    def __init__(self):
      super().__init__()
      self.d = dec_flat.d
      self.optr = dec_flat.optr
      self.register_buffer("ipe", dec_flat.ipe)
      self.register_buffer("dense", dec_flat.dense)
      self.register_buffer("no_mem", dec_flat.no_mem)

    def forward(self, pix, h0, h1, sparse, nomem):
      pix = pix + nomem * self.no_mem
      out = self.d(pix, self.ipe, sparse, self.dense, multimask_output=True,
                   high_resolution_features=[h0, h1])
      masks, iou, tok, obj = out[0], out[1], out[2], out[3]
      return masks.reshape(1, 4, M, M), iou.reshape(1, 4), self.optr(tok).reshape(1, 4, HD), obj.reshape(1, 1)

  mem_flat = Memorize()

  class MemorizeS(nn.Module):
    def __init__(self):
      super().__init__()
      self.e = mem_flat.e
      self.register_buffer("occ", mem_flat.occ)

    def forward(self, pix, mfm, occ):
      mem, _ = self.e(pix, mfm)
      return (mem.reshape(1, MEMCH, HW).transpose(1, 2) + occ * self.occ).reshape(1, 1, HW, MEMCH)

  return EncodeS, MemCondS, DecodeS, MemorizeS


def structured_examples():
  """Example inputs for the structured graphs (shapes are the graph I/O spec)."""
  n = NMM
  return {
      "encode": (torch.randn(1, 3, S, S),),
      "memcond": (torch.randn(1, HD, G, G), torch.randn(1, n, HW, MEMCH), torch.randn(1, n, 1, MEMCH),
                  torch.randn(1, 1, NPTR, MEMCH), torch.randn(1, 1, NPTR, MEMCH),
                  torch.zeros(1, 1, 1, n * HW + NPTR)),
      "decode": (torch.randn(1, HD, G, G), torch.randn(1, 32, 4 * G, 4 * G), torch.randn(1, 64, 2 * G, 2 * G),
                 torch.randn(1, 1, 2, HD), torch.zeros(1, 1, 1, 1)),
      "memorize": (torch.randn(1, HD, G, G), torch.randn(1, 1, S, S), torch.zeros(1, 1)),
  }


def cpu_parity(path, module, example):
  """Runs the .tflite on the CPU interpreter and compares with the torch module."""
  from ai_edge_litert.interpreter import Interpreter
  interp = Interpreter(model_path=path)
  runner = interp.get_signature_runner()
  outs = runner(**{f"args_{i}": t.numpy().astype(np.float32) for i, t in enumerate(example)})
  keys = sorted(outs, key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else 0)
  got = np.concatenate([np.asarray(outs[k]).reshape(-1) for k in keys])
  with torch.no_grad():
    ref = module(*example)
  ref = ref if isinstance(ref, (tuple, list)) else (ref,)
  ref = np.concatenate([r.numpy().reshape(-1) for r in ref])
  corr = float(np.corrcoef(got.astype(np.float64), ref.astype(np.float64))[0, 1])
  return {"corr": round(corr, 6), "max_abs": float(np.max(np.abs(got - ref)))}


def convert(module, example, name, report):
  import litert_torch
  entry = {"graph": name}
  fp32 = f"{OUT}/{name}_fp32.tflite"
  t0 = time.time()
  try:
    with torch.no_grad():
      module(*example)
    args = tuple(t.detach().clone() for t in example)
    litert_torch.convert(module, args).export(fp32)
    entry["convert_s"] = round(time.time() - t0, 1)
    entry["gpu_bad_ops"] = hiera.opcheck(fp32, name)
    entry["over4d"] = count_over4d(fp32)
    entry["ops"] = count_ops(fp32)
    try:
      entry["cpu_parity_fp32"] = cpu_parity(fp32, module, example)
    except Exception as e:  # noqa: BLE001
      entry["cpu_parity_fp32"] = f"failed: {e}"
    entry["fp16_mb"] = round(hiera.fp16(fp32, f"{OUT}/{name}.tflite"), 1)
    os.remove(fp32)
  except Exception as e:  # noqa: BLE001
    entry["error"] = f"{type(e).__name__}: {str(e)[:400]}"
    entry["trace_tail"] = traceback.format_exc().splitlines()[-6:]
  print(json.dumps(entry))
  report.append(entry)


def _model(path):
  from ai_edge_litert import schema_py_generated as schema
  buf = bytearray(open(path, "rb").read())
  return schema, schema.Model.GetRootAsModel(buf, 0)


def count_over4d(path):
  _, m = _model(path)
  return sum(1 for s in range(m.SubgraphsLength()) for t in range(m.Subgraphs(s).TensorsLength())
             if m.Subgraphs(s).Tensors(t).ShapeLength() > 4)


def count_ops(path):
  _, m = _model(path)
  return sum(m.Subgraphs(s).OperatorsLength() for s in range(m.SubgraphsLength()))


def main():
  os.makedirs(OUT, exist_ok=True)
  model = model_at(S)
  if MODE == "clean":
    print("baked pos_embed:", hiera.bake_pos_embed(model, S))
  enc, memc, dec, memz = build(model)
  report = []
  ex = structured_examples() if IO == "structured" else {
      "encode": (torch.randn(1, 3, S, S),), "memcond": (torch.randn(1, memcond_in_size(NMM)),),
      "decode": (torch.randn(1, DEC_IN),), "memorize": (torch.randn(1, MEM_IN),)}
  if "encode" in GRAPHS:
    convert(enc().eval(), ex["encode"], "sam2c_encode", report)
  if "memcond" in GRAPHS:
    convert(memc(NMM).eval(), ex["memcond"], f"sam2c_memcond{NMM}", report)
  if "decode" in GRAPHS:
    convert(dec().eval(), ex["decode"], "sam2c_decode", report)
  if "memorize" in GRAPHS:
    convert(memz().eval(), ex["memorize"], "sam2c_memorize", report)
  meta = {"mode": MODE, "io": IO, "size": S, "nmm": NMM, "HW": HW, "NPTR": NPTR, "G": G, "IE": IE, "F0": F0, "F1": F1, "M": M,
          "DEC_IN": DEC_IN, "MEM_IN": MEM_IN, "MEMCOND_IN": memcond_in_size(NMM), "graphs": report}
  with open(f"{OUT}/report.json", "w") as fh:
    json.dump(meta, fh, indent=1)
  print(f"wrote {OUT}/report.json")


if __name__ == "__main__":
  main()
