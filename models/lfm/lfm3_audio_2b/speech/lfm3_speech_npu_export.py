# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NPU-clean speech output subgraph exporter for LFM3-Audio-2B and LFM3-Omni-2B.

Exports static-shape, fp16-safe `.tflite` speech subgraphs using pure builtin
LiteRT ops (no `odml.rms_norm` composites, `BOOL`/`SELECT_V2`, `TRANSPOSE_CONV`,
or `-1e9` masks):

  - `<prefix>_frame_embed_fp32.tflite`: `codes [1, 12] -> embeds [1, 1, 2048]`
  - `<prefix>_depth_proj_{fp32,quantized,int8}.tflite`:
    `hidden [1, 2048] -> depth_in [1, 12, 1024]`
  - `<prefix>_depth_pass_{fp32,quantized,int8}.tflite`:
    `depth_in [1, 12, 1024], codes [1, 12], masked [1, 12] -> logits [1, 12, 2017]`
  - `<prefix>_codec_decoder_f12_{fp32,quantized,int8}.tflite`:
    12-frame (0.96 s at 24 kHz) streaming codec chunk decoder
  - `codec_window_f32.npy`: `[1280]` float32 Hann synthesis window (hop=320)

Also provides `compile_speech_graphs` for AOT compilation to Google Tensor G6
(`bfloat16`) or Qualcomm SM8850 (`O3`, `vtcm_size=0`, auto-max VTCM / 8 MB on SM8850).
"""

from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

try:
  from litert_torch.generative.custom_ops import bmm_4d as bmm_lib
except ImportError:  # pragma: no cover - optional for pure-PyTorch/helper unit tests
  bmm_lib = None

MASK_NEG = -10000.0
NORM_FLOOR = 2.0 ** -14

def _sha256(path: Path) -> str:
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 24), b''):
      h.update(chunk)
  return h.hexdigest()

def _read_safetensors(
    path: Path,
    names: set[str] | None = None,
    prefixes: tuple[str, ...] | None = None,
    strip_prefix: bool = False,
) -> dict[str, torch.Tensor]:
  out: dict[str, torch.Tensor] = {}
  with safe_open(str(path), framework='pt') as f:
    for k in f.keys():
      keep = (
          (names is None and prefixes is None)
          or (names is not None and k in names)
          or (prefixes is not None and any(k == p or k.startswith(p) for p in prefixes))
      )
      if keep:
        nk = k
        if strip_prefix and prefixes:
          for p in prefixes:
            if k.startswith(p):
              nk = k[len(p) :]
              break
        out[nk] = f.get_tensor(k).to(torch.float32)
  return out

def rms_norm_scaled(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
  """fp16-safe RMSNorm without `odml.rms_norm` composite."""
  dtype = x.dtype
  xf = x.to(torch.float32)
  m = torch.clamp(torch.amax(torch.abs(xf), dim=-1, keepdim=True), min=NORM_FLOOR)
  xs = xf / m
  r = math.sqrt(eps) / m
  return (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + r * r)).to(dtype) * w

def rotate_half_matrix(head_dim: int) -> torch.Tensor:
  half = np.arange(head_dim // 2)
  r = np.zeros((head_dim, head_dim), dtype=np.float32)
  r[half + head_dim // 2, half] = -1.0
  r[half, half + head_dim // 2] = 1.0
  return torch.from_numpy(r)

def spread_heads_matrix(num_heads: int, head_dim: int) -> torch.Tensor:
  """Block-ones `[num_heads, num_heads * head_dim]` spreading per-head gates."""
  s = np.zeros((num_heads, num_heads * head_dim), dtype=np.float32)
  for h in range(num_heads):
    s[h, h * head_dim : (h + 1) * head_dim] = 1.0
  return torch.from_numpy(s)

def interleaved_rot_matrix(head_dim: int) -> torch.Tensor:
  """`[D, D]` matrix mapping `[x0, x1, ...]` -> `[-x1, x0, ...]` for interleaved RoPE."""
  r = np.zeros((head_dim, head_dim), dtype=np.float32)
  for i in range(0, head_dim, 2):
    r[i + 1, i] = -1.0
    r[i, i + 1] = 1.0
  return torch.from_numpy(r)

def clamp_int32(x: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
  lo_t = torch.tensor(lo, dtype=torch.int32, device=x.device)
  hi_t = torch.tensor(hi, dtype=torch.int32, device=x.device)
  return torch.maximum(torch.minimum(x.to(torch.int32), hi_t), lo_t)

# ==============================================================================
# LFM3 Speech Subgraph Modules (shared by LFM3-Audio-2B and LFM3-Omni-2B)
# ==============================================================================

LFM3_NUM_CB = 12
LFM3_CB_SIZE = 2017
LFM3_LM_HIDDEN = 2048
LFM3_DEPTH_HIDDEN = 1024
LFM3_DEPTH_CFG = {
    'layers': 3,
    'heads': 32,
    'kv_heads': 8,
    'head_dim': 32,
    'eps': 1e-5,
    'theta': 1_000_000.0,
}
LFM3_CODEC_CFG = {
    'layers': 8,
    'attn_layers': (2, 4, 6),
    'heads': 8,
    'kv_heads': 2,
    'head_dim': 64,
    'eps': 1e-5,
    'theta': 1_000_000.0,
    'window': 30,
    'conv_kernel': 7,
    'dim': 512,
    'frame_stack': 6,
    'n_fft': 1280,
    'hop': 320,
    'fsq_levels': (8, 7, 6, 6),
}
LFM3_CODEC_KV_LEN = LFM3_CODEC_CFG['window'] - 1  # 29
LFM3_CODEC_CONV_LEN = LFM3_CODEC_CFG['conv_kernel'] - 1  # 6
LFM3_CODEC_STATE_NAMES = [
    'k0', 'v0', 'k1', 'v1', 'k2', 'v2', 'c0', 'c1', 'c2', 'c3', 'c4'
]

class Lfm3FrameEmbedNpu(nn.Module):
  """`codes [1, 12] int32 -> embeds [1, 1, 2048] float32`."""

  def __init__(self, sd: Mapping[str, torch.Tensor]):
    super().__init__()
    key = (
        'codebook_embedding.weight'
        if 'codebook_embedding.weight' in sd
        else 'model.codebook_embedding.weight'
    )
    self.register_buffer('table', sd[key].contiguous())
    self.register_buffer(
        'offsets', (torch.arange(LFM3_NUM_CB, dtype=torch.int32) * LFM3_CB_SIZE)[None]
    )

  def forward(self, codes: torch.Tensor) -> dict[str, torch.Tensor]:
    idx = clamp_int32(codes, 0, LFM3_CB_SIZE - 1) + self.offsets
    return {'embeds': F.embedding(idx, self.table).sum(dim=1, keepdim=True)}

class _Lfm3GatedAttentionNpu(nn.Module):
  """NPU-clean gated GQA (`rms_norm_scaled`, `rotate_half_matrix`, `bmm_4d`, `spread_gate`)."""

  def __init__(
      self,
      w: Mapping[str, torch.Tensor],
      heads: int,
      kv_heads: int,
      head_dim: int,
      eps: float,
  ):
    super().__init__()
    self.h, self.kv, self.hd, self.eps = heads, kv_heads, head_dim, eps
    self.scale = head_dim ** -0.5
    self.q_proj = nn.Linear(w['self_attn.q_proj.weight'].shape[1], heads * head_dim, bias=False)
    self.k_proj = nn.Linear(w['self_attn.k_proj.weight'].shape[1], kv_heads * head_dim, bias=False)
    self.v_proj = nn.Linear(w['self_attn.v_proj.weight'].shape[1], kv_heads * head_dim, bias=False)
    self.o_proj = nn.Linear(heads * head_dim, w['self_attn.o_proj.weight'].shape[0], bias=False)
    self.gate_proj = nn.Linear(w['self_attn.gate_proj.weight'].shape[1], heads, bias=False)
    with torch.no_grad():
      self.q_proj.weight.copy_(w['self_attn.q_proj.weight'])
      self.k_proj.weight.copy_(w['self_attn.k_proj.weight'])
      self.v_proj.weight.copy_(w['self_attn.v_proj.weight'])
      self.o_proj.weight.copy_(w['self_attn.o_proj.weight'])
      self.gate_proj.weight.copy_(w['self_attn.gate_proj.weight'])
    self.register_buffer('q_norm', w['self_attn.q_norm.weight'].contiguous())
    self.register_buffer('k_norm', w['self_attn.k_norm.weight'].contiguous())
    self.register_buffer('rot_mat', rotate_half_matrix(head_dim), persistent=False)
    self.register_buffer('spread_mat', spread_heads_matrix(heads, head_dim), persistent=False)

  def _rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + (x @ self.rot_mat) * sin

  def forward_bidirectional(
      self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
  ) -> torch.Tensor:
    b, t, _ = h.shape
    q = rms_norm_scaled(self.q_proj(h).reshape(b, t, self.h, self.hd), self.q_norm, self.eps).transpose(1, 2)
    k = rms_norm_scaled(self.k_proj(h).reshape(b, t, self.kv, self.hd), self.k_norm, self.eps).transpose(1, 2)
    v = self.v_proj(h).reshape(b, t, self.kv, self.hd).permute(0, 2, 3, 1)  # [b, kv, hd, t]
    q = self._rope(q, cos, sin) * self.scale
    k = self._rope(k, cos, sin)
    rep = self.h // self.kv
    qg = q.reshape(b, self.kv, rep * t, self.hd)
    att = torch.softmax(bmm_lib.bmm_4d(qg, k), dim=-1)
    o = bmm_lib.bmm_4d(att, v).reshape(b, self.h, t, self.hd).transpose(1, 2).reshape(b, t, self.h * self.hd)
    gate = torch.sigmoid(self.gate_proj(h)) @ self.spread_mat
    return self.o_proj(o * gate)

  def forward_streaming_unrotated_cache(
      self,
      h: torch.Tensor,
      cos_q: torch.Tensor,
      sin_q: torch.Tensor,
      cos_k: torch.Tensor,
      sin_k: torch.Tensor,
      bias: torch.Tensor,
      k_past: torch.Tensor,
      v_past: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, _ = h.shape
    q = rms_norm_scaled(self.q_proj(h).reshape(b, t, self.h, self.hd), self.q_norm, self.eps).transpose(1, 2)
    k = rms_norm_scaled(self.k_proj(h).reshape(b, t, self.kv, self.hd), self.k_norm, self.eps).transpose(1, 2)
    v = self.v_proj(h).reshape(b, t, self.kv, self.hd).transpose(1, 2)
    k_raw = torch.cat((k_past, k), dim=2)  # [1, kv, 29 + t, hd]
    v_all = torch.cat((v_past, v), dim=2)  # [1, kv, 29 + t, hd]
    q_rot = self._rope(q, cos_q, sin_q) * self.scale
    k_rot = self._rope(k_raw, cos_k, sin_k)
    rep = self.h // self.kv
    qg = q_rot.reshape(b, self.kv, rep * t, self.hd)
    att = torch.softmax(bmm_lib.bmm_4d(qg, k_rot) + bias, dim=-1)
    o = (
        bmm_lib.bmm_4d(att, v_all.transpose(2, 3))
        .reshape(b, self.h, t, self.hd)
        .transpose(1, 2)
        .reshape(b, t, self.h * self.hd)
    )
    gate = torch.sigmoid(self.gate_proj(h)) @ self.spread_mat
    return self.o_proj(o * gate), k_raw, v_all

class _Lfm3SwiGLUNpu(nn.Module):

  def __init__(
      self,
      w: Mapping[str, torch.Tensor],
      ffn_scale: float = 1.0,
      w2_scale: float = 1.0,
  ):
    super().__init__()
    w1, w2, w3 = w['feed_forward.w1.weight'], w['feed_forward.w2.weight'], w['feed_forward.w3.weight']
    self.w1 = nn.Linear(w1.shape[1], w1.shape[0], bias=False)
    self.w2 = nn.Linear(w2.shape[1], w2.shape[0], bias=False)
    self.w3 = nn.Linear(w3.shape[1], w3.shape[0], bias=False)
    with torch.no_grad():
      self.w1.weight.copy_(w1 * ffn_scale)
      self.w2.weight.copy_(w2 * w2_scale)
      self.w3.weight.copy_(w3 * (ffn_scale / w2_scale))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.w2(F.silu(self.w1(x)) * self.w3(x))

class _Lfm3ShortConvNpu(nn.Module):
  """Width-7 causal short conv for LFM3 CodecChunk with exact `c/out_proj` rescale."""

  def __init__(
      self,
      w: Mapping[str, torch.Tensor],
      dim: int,
      kernel: int,
      conv_out_scale: float = 32.0,
  ):
    super().__init__()
    self.d, self.kernel = dim, kernel
    self.in_proj = nn.Linear(dim, 3 * dim, bias=False)
    self.out_proj = nn.Linear(dim, dim, bias=False)
    with torch.no_grad():
      in_w = w['conv.in_proj.weight'].clone()
      in_w[dim : 2 * dim] /= conv_out_scale
      self.in_proj.weight.copy_(in_w)
      self.out_proj.weight.copy_(w['conv.out_proj.weight'] * conv_out_scale)
    self.register_buffer(
        'taps', w['conv.conv.weight'].reshape(dim, kernel).t().contiguous()
    )

  def forward(self, h: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = h.shape[1]
    bg, c, x = self.in_proj(h).chunk(3, dim=-1)
    full = torch.cat((state, bg * x), dim=1)
    y = full[:, 0:t] * self.taps[0]
    for j in range(1, self.kernel):
      y = y + full[:, j : j + t] * self.taps[j]
    return self.out_proj(c * y), full[:, t:]

class Lfm3DepthProjNpu(nn.Module):
  """`hidden [1, 2048] -> depth_in [1, 12, 1024]`."""

  def __init__(self, sd: Mapping[str, torch.Tensor]):
    super().__init__()
    prefix = '' if 'depth_linear.weight' in sd else 'model.depth_decoder.'
    w = sd[prefix + 'depth_linear.weight']
    b = sd[prefix + 'depth_linear.bias']
    self.depth_linear = nn.Linear(w.shape[1], w.shape[0], bias=True)
    with torch.no_grad():
      self.depth_linear.weight.copy_(w)
      self.depth_linear.bias.copy_(b)

  def forward(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
    return {'depth_in': self.depth_linear(hidden).reshape(1, LFM3_NUM_CB, LFM3_DEPTH_HIDDEN)}

class Lfm3DepthPassNpu(nn.Module):
  """`depth_in [1,12,1024], codes [1,12], masked [1,12] -> logits [1,12,2017]`."""

  def __init__(self, sd: Mapping[str, torch.Tensor], ffn_scale: float = 4.0):
    super().__init__()
    d_pre = '' if 'mask_embedding' in sd else 'model.depth_decoder.'
    t_pre = 'depthformer.model.' if 'depthformer.model.embedding_norm.weight' in sd else 'model.depth_decoder.model.'
    c = LFM3_DEPTH_CFG
    self.eps = c['eps']
    self.register_buffer('mask_emb', sd[d_pre + 'mask_embedding'].contiguous())
    tables = [sd[f'{d_pre}depth_embeddings.{k}.embedding.weight'] for k in range(LFM3_NUM_CB)]
    self.register_buffer('code_table', torch.cat(tables, dim=0).contiguous())
    self.heads = nn.ModuleList()
    for k in range(LFM3_NUM_CB):
      lin = nn.Linear(LFM3_DEPTH_HIDDEN, LFM3_CB_SIZE, bias=False)
      with torch.no_grad():
        lin.weight.copy_(tables[k])
      self.heads.append(lin)
      self.register_buffer(
          f'head_norm{k}',
          sd[f'{d_pre}depth_embeddings.{k}.embedding_norm.weight'].contiguous(),
      )
    self.register_buffer(
        'offsets', (torch.arange(LFM3_NUM_CB, dtype=torch.int32) * LFM3_CB_SIZE)[None]
    )
    inv = 1.0 / (c['theta'] ** (torch.arange(0, c['head_dim'], 2, dtype=torch.float64) / c['head_dim']))
    fr = torch.arange(LFM3_NUM_CB, dtype=torch.float64)[:, None] * inv[None, :]
    emb = torch.cat((fr, fr), dim=-1)
    self.register_buffer('cos', emb.cos().float().contiguous(), persistent=False)
    self.register_buffer('sin', emb.sin().float().contiguous(), persistent=False)
    self.register_buffer('final_norm', sd[t_pre + 'embedding_norm.weight'].contiguous())

    self.attns = nn.ModuleList()
    self.ffns = nn.ModuleList()
    for i in range(c['layers']):
      lp = f'{t_pre}layers.{i}.'
      lw = {k[len(lp) :]: v for k, v in sd.items() if k.startswith(lp)}
      self.register_buffer(f'op_norm{i}', lw['operator_norm.weight'].contiguous())
      self.register_buffer(f'ffn_norm{i}', (lw['ffn_norm.weight'] / ffn_scale).contiguous())
      self.attns.append(
          _Lfm3GatedAttentionNpu(lw, c['heads'], c['kv_heads'], c['head_dim'], c['eps'])
      )
      self.ffns.append(_Lfm3SwiGLUNpu(lw, ffn_scale=ffn_scale))

  def forward(
      self, depth_in: torch.Tensor, codes: torch.Tensor, masked: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    idx = clamp_int32(codes, 0, LFM3_CB_SIZE - 1) + self.offsets
    emb = F.embedding(idx, self.code_table)
    m = masked.unsqueeze(-1)
    x = depth_in + (m * self.mask_emb + (1.0 - m) * emb)
    for i in range(len(self.attns)):
      h = rms_norm_scaled(x, getattr(self, f'op_norm{i}'), self.eps)
      x = x + self.attns[i].forward_bidirectional(h, self.cos, self.sin)
      f = rms_norm_scaled(x, getattr(self, f'ffn_norm{i}'), self.eps)
      x = x + self.ffns[i](f)
    x = rms_norm_scaled(x, self.final_norm, self.eps)
    logits = [
        self.heads[k](rms_norm_scaled(x[:, k], getattr(self, f'head_norm{k}'), self.eps))
        for k in range(LFM3_NUM_CB)
    ]
    return {'logits': torch.stack(logits, dim=1)}

def _fsq_latent_table(levels=(8, 7, 6, 6)) -> torch.Tensor:
  lv = torch.tensor(levels, dtype=torch.int32)
  basis = torch.tensor([math.prod(levels[:i]) for i in range(len(levels))], dtype=torch.int32)
  idx = torch.arange(LFM3_CB_SIZE, dtype=torch.long)[:, None]
  half = lv // 2
  return (((idx // basis) % lv - half) / half).to(torch.float32)

def _irfft_window_basis(window: np.ndarray, n_fft: int = 1280) -> torch.Tensor:
  nb = n_fft // 2 + 1
  k = np.arange(nb)[:, None]
  n = np.arange(n_fft)[None, :]
  ang = 2.0 * np.pi * ((k * n) % n_fft) / n_fft
  a = np.full((nb, 1), 2.0)
  a[0] = a[-1] = 1.0
  w = np.asarray(window, np.float64)[None, :]
  c = a * np.cos(ang) / n_fft * w
  s = -a * np.sin(ang) / n_fft * w
  s[0] = s[-1] = 0.0
  return torch.from_numpy(np.concatenate([c, s], axis=0).astype(np.float32))

class Lfm3CodecChunkNpu(nn.Module):
  """NPU-clean streaming CodecChunk (`codes [1,12,12], start, states -> frames [1,72,1280]`)."""

  def __init__(
      self,
      sd: Mapping[str, torch.Tensor],
      frames: int = 12,
      ffn_scale: float = 4.0,
      w2_scale: float = 8.0,
      conv_out_scale: float = 32.0,
      basis_scale: float = 16.0,
  ):
    super().__init__()
    c = LFM3_CODEC_CFG
    self.f = frames
    self.t = frames * c['frame_stack']
    self.eps = c['eps']
    self.nbins = c['n_fft'] // 2 + 1

    self.register_buffer('lat_table', _fsq_latent_table(c['fsq_levels']))
    self.project_out = nn.Linear(
        sd['quantizer.project_out.weight'].shape[1],
        sd['quantizer.project_out.weight'].shape[0],
        bias=True,
    )
    self.from_quantizer = nn.Linear(
        sd['from_quantizer.weight'].shape[1],
        sd['from_quantizer.weight'].shape[0],
        bias=True,
    )
    self.lin = nn.Linear(
        sd['decoder.lin.weight'].shape[1],
        sd['decoder.lin.weight'].shape[0],
        bias=True,
    )
    win = sd['decoder.istft.window'].double().numpy()
    basis_t = _irfft_window_basis(win, c['n_fft']).t().contiguous()
    self.basis_proj = nn.Linear(basis_t.shape[1], basis_t.shape[0], bias=False)
    with torch.no_grad():
      self.project_out.weight.copy_(sd['quantizer.project_out.weight'])
      self.project_out.bias.copy_(sd['quantizer.project_out.bias'])
      self.from_quantizer.weight.copy_(sd['from_quantizer.weight'])
      self.from_quantizer.bias.copy_(sd['from_quantizer.bias'])
      self.lin.weight.copy_(sd['decoder.lin.weight'])
      lin_b = sd['decoder.lin.bias'].clone()
      lin_b[: self.nbins] -= math.log(basis_scale)
      self.lin.bias.copy_(lin_b)
      self.basis_proj.weight.copy_(basis_t * basis_scale)

    self.register_buffer('final_norm', sd['decoder.lfm.embedding_norm.weight'].contiguous())

    inv = 1.0 / (c['theta'] ** (torch.arange(0, c['head_dim'], 2, dtype=torch.float64) / c['head_dim']))
    for name, pos in (
        ('q', torch.arange(self.t, dtype=torch.float64)),
        ('k', torch.arange(-LFM3_CODEC_KV_LEN, self.t, dtype=torch.float64)),
    ):
      fr = pos[:, None] * inv[None, :]
      emb = torch.cat((fr, fr), dim=-1)
      self.register_buffer(f'cos_{name}', emb.cos().float().contiguous(), persistent=False)
      self.register_buffer(f'sin_{name}', emb.sin().float().contiguous(), persistent=False)

    total_k = LFM3_CODEC_KV_LEN + self.t
    steps = torch.arange(self.t, dtype=torch.float32)
    krel = torch.arange(-LFM3_CODEC_KV_LEN, self.t, dtype=torch.float32)
    dist = steps[:, None] - krel[None, :]
    static = torch.where((dist >= 0) & (dist < c['window']), 0.0, MASK_NEG).float()
    rep = c['heads'] // c['kv_heads']
    self.register_buffer(
        'static_bias',
        static.repeat(rep, 1).reshape(1, 1, rep * self.t, total_k).contiguous(),
        persistent=False,
    )
    self.register_buffer('krel4', krel.reshape(1, 1, 1, total_k).contiguous(), persistent=False)

    self.ops = nn.ModuleList()
    self.ffns = nn.ModuleList()
    for i in range(c['layers']):
      lp = f'decoder.lfm.layers.{i}.'
      lw = {k[len(lp) :]: v for k, v in sd.items() if k.startswith(lp)}
      self.register_buffer(f'op_norm{i}', lw['operator_norm.weight'].contiguous())
      self.register_buffer(f'post_op_norm{i}', lw['post_operator_norm.weight'].contiguous())
      self.register_buffer(f'ffn_norm{i}', (lw['ffn_norm.weight'] / ffn_scale).contiguous())
      self.register_buffer(f'post_ffn_norm{i}', lw['post_ffn_norm.weight'].contiguous())
      if i in c['attn_layers']:
        self.ops.append(
            _Lfm3GatedAttentionNpu(lw, c['heads'], c['kv_heads'], c['head_dim'], c['eps'])
        )
      else:
        self.ops.append(
            _Lfm3ShortConvNpu(lw, c['dim'], c['conv_kernel'], conv_out_scale=conv_out_scale)
        )
      self.ffns.append(_Lfm3SwiGLUNpu(lw, ffn_scale=ffn_scale, w2_scale=w2_scale))

  def forward(self, codes, start, k0, v0, k1, v1, k2, v2, c0, c1, c2, c3, c4):
    c = LFM3_CODEC_CFG
    lat = F.embedding(clamp_int32(codes, 0, LFM3_CB_SIZE - 1), self.lat_table)
    lat = lat.permute(0, 2, 1, 3).reshape(1, self.f, LFM3_NUM_CB * len(c['fsq_levels']))
    emb = self.from_quantizer(self.project_out(lat))
    x = torch.cat([emb] * c['frame_stack'], dim=-1).reshape(1, self.t, c['dim'])
    s = start.to(torch.float32).reshape(1, 1, 1, 1)
    xe = -(self.krel4 + s)
    empty = F.relu(xe) - F.relu(xe - 1.0)
    bias = self.static_bias + empty * MASK_NEG

    kv = [(k0, v0), (k1, v1), (k2, v2)]
    convs = [c0, c1, c2, c3, c4]
    kv_out, conv_out = [], []
    ia = ic = 0
    for i in range(c['layers']):
      h = rms_norm_scaled(x, getattr(self, f'op_norm{i}'), self.eps)
      if i in c['attn_layers']:
        o, k_raw, v_all = self.ops[i].forward_streaming_unrotated_cache(
            h, self.cos_q, self.sin_q, self.cos_k, self.sin_k, bias, kv[ia][0], kv[ia][1]
        )
        kv_out.extend([k_raw[:, :, -LFM3_CODEC_KV_LEN:], v_all[:, :, -LFM3_CODEC_KV_LEN:]])
        ia += 1
      else:
        o, cs = self.ops[i](h, convs[ic])
        conv_out.append(cs)
        ic += 1
      x = x + rms_norm_scaled(o, getattr(self, f'post_op_norm{i}'), self.eps)
      f = self.ffns[i](rms_norm_scaled(x, getattr(self, f'ffn_norm{i}'), self.eps))
      x = x + rms_norm_scaled(f, getattr(self, f'post_ffn_norm{i}'), self.eps)

    x = rms_norm_scaled(x, self.final_norm, self.eps)
    y = self.lin(x)
    mag = torch.exp(y[..., : self.nbins])
    ang = y[..., self.nbins :]
    z = torch.cat((mag * torch.cos(ang), mag * torch.sin(ang)), dim=-1)
    frames = self.basis_proj(z)
    return dict(zip(['frames'] + [n + '_out' for n in LFM3_CODEC_STATE_NAMES], (frames, *kv_out, *conv_out)))

def lfm3_codec_zero_state() -> dict[str, torch.Tensor]:
  kv = torch.zeros(1, LFM3_CODEC_CFG['kv_heads'], LFM3_CODEC_KV_LEN, LFM3_CODEC_CFG['head_dim'])
  cv = torch.zeros(1, LFM3_CODEC_CONV_LEN, LFM3_CODEC_CFG['dim'])
  return {n: (kv.clone() if n[0] in 'kv' else cv.clone()) for n in LFM3_CODEC_STATE_NAMES}

# ==============================================================================
# Part 2: LFM2.5-Audio-1.5B (& -JP) NPU-clean Speech/TTS Subgraphs
# ==============================================================================

def _convert_and_quantize(
    sig_name: str,
    module: nn.Module,
    sample_kwargs: dict[str, torch.Tensor],
    out_dir: Path,
    stem: str,
    quantize_wi8: bool = True,
    quantize_int8_dyn: bool = True,
) -> list[dict[str, Any]]:
  import litert_torch  # pylint: disable=g-import-not-at-top
  from litert_quantizer import quantizer, recipe  # pylint: disable=g-import-not-at-top

  out_dir.mkdir(parents=True, exist_ok=True)
  fp32_path = out_dir / f'{stem}_fp32.tflite'
  litert_torch.signature(sig_name, module.eval(), sample_kwargs=sample_kwargs).convert().export(
      str(fp32_path)
  )
  records = [{
      'file': fp32_path.name,
      'bytes': fp32_path.stat().st_size,
      'sha256': _sha256(fp32_path),
      'quantization': 'fp32',
  }]
  if quantize_wi8:
    wi8_path = out_dir / f'{stem}_quantized.tflite'
    quantizer.Quantizer(str(fp32_path), recipe.weight_only_wi8_afp32()).quantize().export_model(
        str(wi8_path), overwrite=True
    )
    records.append({
        'file': wi8_path.name,
        'bytes': wi8_path.stat().st_size,
        'sha256': _sha256(wi8_path),
        'quantization': 'weight_only_wi8_afp32',
    })
  if quantize_int8_dyn:
    dyn_path = out_dir / f'{stem}_int8.tflite'
    quantizer.Quantizer(str(fp32_path), recipe.dynamic_wi8_afp32()).quantize().export_model(
        str(dyn_path), overwrite=True
    )
    records.append({
        'file': dyn_path.name,
        'bytes': dyn_path.stat().st_size,
        'sha256': _sha256(dyn_path),
        'quantization': 'dynamic_wi8_afp32',
    })
  return records

def export_lfm3_speech_graphs(
    ckpt_dir: Path,
    out_dir: Path,
    prefix: str = 'lfm3_audio',
    model_name: str = 'LFM3-Audio-2B',
) -> dict[str, Any]:
  """Exports NPU-clean speech subgraphs for LFM3-Audio-2B or LFM3-Omni-2B."""
  out_dir.mkdir(parents=True, exist_ok=True)
  main_st = ckpt_dir / 'model.safetensors'
  codec_st = ckpt_dir / 'audio_tokenizer' / 'model.safetensors'

  main_sd = _read_safetensors(
      main_st,
      prefixes=(
          'codebook_embedding.',
          'depth_linear.',
          'mask_embedding',
          'depth_embeddings.',
          'depthformer.',
          'model.codebook_embedding.',
          'model.depth_decoder.',
      ),
  )
  codec_sd = _read_safetensors(codec_st)

  files: list[dict[str, Any]] = []
  # 1. frame_embed (fp32 direct GATHER + SUM)
  files.extend(
      _convert_and_quantize(
          'frame_embed',
          Lfm3FrameEmbedNpu(main_sd),
          {'codes': torch.zeros(1, LFM3_NUM_CB, dtype=torch.int32)},
          out_dir,
          f'{prefix}_frame_embed',
          quantize_wi8=False,
          quantize_int8_dyn=False,
      )
  )
  # 2. depth_proj
  files.extend(
      _convert_and_quantize(
          'depth_proj',
          Lfm3DepthProjNpu(main_sd),
          {'hidden': torch.zeros(1, LFM3_LM_HIDDEN, dtype=torch.float32)},
          out_dir,
          f'{prefix}_depth_proj',
          quantize_wi8=True,
          quantize_int8_dyn=True,
      )
  )
  # 3. depth_pass
  files.extend(
      _convert_and_quantize(
          'depth_pass',
          Lfm3DepthPassNpu(main_sd),
          {
              'depth_in': torch.zeros(1, LFM3_NUM_CB, LFM3_DEPTH_HIDDEN, dtype=torch.float32),
              'codes': torch.zeros(1, LFM3_NUM_CB, dtype=torch.int32),
              'masked': torch.ones(1, LFM3_NUM_CB, dtype=torch.float32),
          },
          out_dir,
          f'{prefix}_depth_pass',
          quantize_wi8=True,
          quantize_int8_dyn=True,
      )
  )
  # 4. codec_decoder (12 frames = 0.96 s at 24 kHz)
  codec_sample = {
      'codes': torch.zeros(1, LFM3_NUM_CB, 12, dtype=torch.int32),
      'start': torch.zeros(1, dtype=torch.int32),
      **lfm3_codec_zero_state(),
  }
  files.extend(
      _convert_and_quantize(
          'decode',
          Lfm3CodecChunkNpu(codec_sd, frames=12),
          codec_sample,
          out_dir,
          f'{prefix}_codec_decoder_f12',
          quantize_wi8=True,
          quantize_int8_dyn=True,
      )
  )
  # 5. synthesis window
  win_path = out_dir / 'codec_window_f32.npy'
  np.save(win_path, codec_sd['decoder.istft.window'].numpy().astype(np.float32))
  files.append({
      'file': win_path.name,
      'bytes': win_path.stat().st_size,
      'sha256': _sha256(win_path),
      'quantization': 'fp32_npy',
  })

  manifest = {'model': model_name, 'source': str(ckpt_dir), 'files': files}
  (out_dir / 'speech_graphs.json').write_text(json.dumps(manifest, indent=2) + '\n')
  return manifest

def speech_compile_sources(speech_dir: Path, prefix: str = 'lfm3_audio') -> list[Path]:
  """Returns the three `weight_only_wi8_afp32` speech graphs to AOT-compile."""
  return [
      speech_dir / f'{prefix}_depth_proj_quantized.tflite',
      speech_dir / f'{prefix}_depth_pass_quantized.tflite',
      speech_dir / f'{prefix}_codec_decoder_f12_quantized.tflite',
  ]


def compile_speech_graphs(
    speech_dir: Path,
    out_dir: Path,
    target: str,
    prefix: str = 'lfm3_audio',
) -> list[Path]:
  """AOT-compiles exported speech subgraphs for `tensor_g6` or `qualcomm_sm8850`."""
  out_dir.mkdir(parents=True, exist_ok=True)
  sources = speech_compile_sources(speech_dir, prefix=prefix)
  outputs: list[Path] = []

  if target == 'tensor_g6':
    from ai_edge_litert.aot import aot_compile as aot_lib  # pylint: disable=g-import-not-at-top
    from ai_edge_litert.aot.vendors.google_tensor import target as gt_target  # pylint: disable=g-import-not-at-top

    for src in sources:
      stem = src.stem.removesuffix('_quantized')
      sub = out_dir / stem
      sub.mkdir(parents=True, exist_ok=True)
      res = aot_lib.aot_compile(
          str(src),
          output_dir=sub,
          target=[gt_target.Target(gt_target.SocModel.TENSOR_G6)],
          keep_going=False,
          google_tensor_truncation_type='bfloat16',
      )
      (compiled,) = res.models
      dst = out_dir / f'{stem}_Google_Tensor_G6.tflite'
      Path(compiled.path).replace(dst)
      outputs.append(dst)
    return outputs

  if target == 'qualcomm_sm8850':
    import tempfile  # pylint: disable=g-import-not-at-top
    import ai_edge_litert_sdk_qualcomm as sdk  # pylint: disable=g-import-not-at-top
    from ai_edge_litert.aot.core import aot_types  # pylint: disable=g-import-not-at-top
    from ai_edge_litert.aot.core import common  # pylint: disable=g-import-not-at-top
    from ai_edge_litert.aot.core.apply_plugin import ApplyPlugin  # pylint: disable=g-import-not-at-top
    import build_lfm2_5 as lfm2_5  # pylint: disable=g-import-not-at-top

    plugin = common.get_resource(
        Path('vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so')
    )
    for src in sources:
      stem = src.stem.removesuffix('_quantized')
      dst = out_dir / f'{stem}_Qualcomm_SM8850.tflite'
      with tempfile.TemporaryDirectory() as td:
        fused = Path(td) / f'{src.stem}_fc_int8.tflite'
        lfm2_5._fuse_fc_dequantize(src, fused)  # pylint: disable=protected-access
        out_model = aot_types.Model.create_from_path(dst)
        ApplyPlugin(experimental_capture_stderr=True)(
            input_model=aot_types.Model.create_from_path(fused),
            output_model=out_model,
            soc_manufacturer='Qualcomm',
            soc_model='SM8850',
            libs=str(plugin.parent),
            sdk_libs_path=str(sdk.path_to_sdk_libs()),
            qualcomm_optimization_level='O3',
            qualcomm_log_level='off',
            qualcomm_enable_weight_sharing='true',
            qualcomm_vtcm_size=0,
        )
      lfm2_5._offloaded_or_exit(out_model.partition_stats, 'SM8850')  # pylint: disable=protected-access
      outputs.append(dst)
    return outputs

  raise ValueError(f'Unsupported compile target: {target}')


def main() -> None:
  import argparse  # pylint: disable=g-import-not-at-top

  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument('stage', choices=['export', 'compile'])
  ap.add_argument('--model', type=Path, help='Local checkpoint dir (for export)')
  ap.add_argument('--work', type=Path, required=True, help='Speech output directory')
  ap.add_argument('--prefix', default='lfm3_audio', choices=['lfm3_audio', 'lfm3_omni'])
  ap.add_argument('--model-name', default='LFM3-Audio-2B')
  ap.add_argument('--target', choices=['tensor_g6', 'qualcomm_sm8850'])
  args = ap.parse_args()

  if args.stage == 'export':
    if not args.model:
      raise SystemExit('--model is required for export')
    export_lfm3_speech_graphs(
        args.model.resolve(),
        args.work.resolve(),
        prefix=args.prefix,
        model_name=args.model_name,
    )
  else:
    if not args.target:
      raise SystemExit('--target is required for compile')
    compile_speech_graphs(
        args.work.resolve(),
        args.work.resolve() / f'compiled_{args.target}',
        target=args.target,
        prefix=args.prefix,
    )


if __name__ == '__main__':
  main()
