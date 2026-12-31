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
"""Batched tracking step shared by export_converted_{edgetam,sam2}_batched.py.

  track(pix [1,256,G,G], hi0 [1,32,4G,4G], hi1 [1,64,2G,2G],      one frame, shared by all objects
        mem0 [1,B,T,64], mem1 [1,B,T,64],                         prompt frame, previous frame
        ptr [1,B,64,64], tpe [1,B,2,64], ppos [1,B,64,64], km [1,B,1,2T+64])
    -> mem1' [1,B,T,64], ptr' [1,B,64,64],                        next frame's inputs
       low_mask [1,B,M,M], score [1,1,1,B], iou [1,1,1,B]

Inside the graph: memory attention, mask decoder, the choice of the best mask, the no-object case,
the upsampling to the memory encoder, the memory encoder, and the pointer bank. The batch sits on
axis 1 of every matmul, because the WebGPU delegate runs [1,B*heads,N,D] on the GPU but not batch > 1
on axis 0. Self-attention in the first memory-attention layer sees the same input for every object,
so it runs once.

Call configure() before building anything.
"""
import json
import shutil
import subprocess

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HD, MC, NPTR = 256, 64, 64


def configure(batch, size):
  global B, S, G, HW, M
  B, S, G = batch, size, size // 16
  HW, M = G * G, 4 * G


def step(x):
  """1 where x > 0, else 0, without BOOL tensors."""
  return 1 - F.relu(1 - F.relu(x) * 1e4)


def tile(x, axis=1):
  return torch.cat([x] * B, axis)


def heads_in(x, h):  # [1,B,N,h*d] -> [1,B*h,N,d]
  n, d = x.shape[2], x.shape[3] // h
  return x.reshape(B, n, h, d).permute(0, 2, 1, 3).reshape(1, B * h, n, d)


def attention(attn, q, k, v, k_pos=None):
  """Multi-head attention with the batch folded into the head axis."""
  h, d = attn.num_attention_heads, attn.head_dim
  n = q.shape[2]
  kk, vv = attn.k_proj(k), attn.v_proj(v)
  if k_pos is not None:  # perceiver: positions are added to projected keys and values
    kk, vv = kk + k_pos, vv + k_pos
  qq, kk, vv = heads_in(attn.q_proj(q), h), heads_in(kk, h), heads_in(vv, h)
  # The delegate stores the keys in a texture of B*h*(tokens/4) rows; many GPUs stop at 8192.
  parts = -(-B * h * ((kk.shape[2] + 3) // 4) // 8192)
  size = B * h // parts
  assert size * parts == B * h
  out = []
  for i in range(0, B * h, size):
    a = qq[:, i:i + size] @ kk[:, i:i + size].transpose(-1, -2)
    out.append(torch.softmax(a * attn.scaling, -1) @ vv[:, i:i + size])
  out = torch.cat(out, 1) if parts > 1 else out[0]
  return attn.o_proj(out.reshape(B, h, n, d).permute(0, 2, 1, 3).reshape(1, B, n, h * d))


def rotate_half(x):
  d = x.shape[-1] // 2
  return torch.cat([-x[..., d:], x[..., :d]], -1)


def feed_forward(layer, x):  # EdgeTAM and SAM 2 name the memory-attention MLP differently
  return layer.mlp(x) if hasattr(layer, "mlp") else layer.linear2(layer.activation(layer.linear1(x)))


class MemoryAttention(nn.Module):
  def __init__(self, ma4):  # ma4: the one-object MemoryAttention4D (weights already permuted)
    super().__init__()
    self.m = ma4
    self.register_buffer("cos_k", torch.cat([ma4.cos_k] * 2, 2))
    self.register_buffer("sin_k", torch.cat([ma4.sin_k] * 2, 2))

  def forward(self, pix, mem, ptr, tpe, ppos, km):
    m, t = self.m, mem.shape[2]
    x = pix.reshape(1, HD, HW).transpose(1, 2).reshape(1, 1, HW, HD) + m.vpos
    memory = torch.cat([mem, ptr], 2)
    keys_in = memory + torch.cat([m.mpos + tpe[:, :, i:i + 1] for i in range(2)] + [ppos], 2)
    for i, layer in enumerate(m.layers):
      h = layer.layer_norm1(x)
      sa = layer.self_attn
      q, k = sa.q_proj(h), sa.k_proj(h)
      q = q * m.cos + rotate_half(q) * m.sin
      k = k * m.cos + rotate_half(k) * m.sin
      x = x + sa.o_proj(torch.softmax((q @ k.transpose(-1, -2)) * sa.scaling, -1) @ sa.v_proj(h))
      ca = layer.cross_attn_image
      q = ca.q_proj(layer.layer_norm2(x))
      q = q * m.cos + rotate_half(q) * m.sin
      if i == 0:  # the objects differ from here on
        q, x = tile(q), tile(x)
      k = ca.k_proj(keys_in)
      sp = k[:, :, :t]
      k = torch.cat([sp * self.cos_k + rotate_half(sp) * self.sin_k, k[:, :, t:]], 2)
      x = x + ca.o_proj(torch.softmax((q @ k.transpose(-1, -2)) * ca.scaling + km, -1) @ ca.v_proj(memory))
      x = x + feed_forward(layer, layer.layer_norm3(x))
    return m.layer_norm(x)  # [1,B,HW,256]


class Decoder(nn.Module):
  def __init__(self, dec, sparse):
    super().__init__()
    d = self.d = dec.d
    self.optr = dec.optr
    tokens = torch.cat([d.obj_score_token.weight, d.iou_token.weight, d.mask_tokens.weight, sparse], 0)
    self.register_buffer("tokens", tokens.detach().reshape(1, 1, -1, HD).repeat(1, B, 1, 1))
    flat = lambda t: t.detach().reshape(1, HD, HW).transpose(1, 2).reshape(1, 1, HW, HD).contiguous()
    self.register_buffer("ipe", flat(dec.ipe))
    self.register_buffer("dense", flat(dec.dense))

  def forward(self, feat, h0, h1):
    d, tr = self.d, self.d.transformer
    q, x = self.tokens, feat + self.dense
    for i, layer in enumerate(tr.layers):
      if i == 0:
        q = attention(layer.self_attn, q, q, q)
        q = layer.layer_norm1(q)
      else:
        p = q + self.tokens
        q = layer.layer_norm1(q + attention(layer.self_attn, p, p, q))
      q = layer.layer_norm2(q + attention(layer.cross_attn_token_to_image, q + self.tokens, x + self.ipe, x))
      q = layer.layer_norm3(q + layer.mlp(q))
      x = layer.layer_norm4(x + attention(layer.cross_attn_image_to_token, x + self.ipe, q + self.tokens, q))
    q = tr.layer_norm_final_attn(q + attention(tr.final_attn_token_to_image, q + self.tokens, x + self.ipe, x))
    u = x.reshape(B, G, G, HD).permute(0, 3, 1, 2)
    u = d.activation(d.upscale_layer_norm(d.upscale_conv1(u) + h1))
    u = d.activation(d.upscale_conv2(u) + h0)  # [B,32,M,M]
    # Mask token 0 is only for several clicks; tracking always takes the best of tokens 1-3.
    # One token per object goes in as [1,1,B,C]: litert-torch cannot lower nn.Linear on [1,B,1,C].
    one = lambda i: q[:, :, i:i + 1].transpose(1, 2)
    hyper = torch.cat([d.output_hypernetworks_mlps[i](one(2 + i)) for i in (1, 2, 3)], 1).transpose(1, 2)
    iou = d.iou_prediction_head(one(1))[..., 1:].transpose(1, 2)  # [1,B,1,3]
    score = d.pred_obj_score_head(one(0)).transpose(1, 2)  # [1,B,1,1]
    return hyper, u, iou, self.optr(q[:, :, 3:6]), score


class Track(nn.Module):
  def __init__(self, model, attn, dec, memory_encoder, to_slot, sparse):
    super().__init__()
    self.ma, self.dec, self.to_slot = MemoryAttention(attn), Decoder(dec, sparse), to_slot
    self.me = memory_encoder
    self.register_buffer("no_ptr", model.no_object_pointer.detach().reshape(1, 1, 1, HD).contiguous())

  def forward(self, pix, h0, h1, mem0, mem1, ptr, tpe, ppos, km):
    feat = self.ma(pix, torch.cat([mem0, mem1], 2), ptr, tpe, ppos, km)
    hyper, u, iou, ptrs, score = self.dec(feat, h0, h1)
    # One-hot choice of the best of three masks (the first one wins a tie).
    s1, s2, s3 = iou[..., 0:1], iou[..., 1:2], iou[..., 2:3]
    w1 = step(s1 - s2 + 1e-5) * step(s1 - s3 + 1e-5)
    w2 = (1 - w1) * step(s2 - s3 + 1e-5)
    w = torch.cat([w1, w2, 1 - w1 - w2], -1)  # [1,B,1,3]
    seen = step(score)
    # Choose the mask's weights first, then build only that mask: [B,32,M,M] * [B,32,1,1], summed.
    seen4 = seen.reshape(B, 1, 1, 1)
    low = (u * (w @ hyper).reshape(B, 32, 1, 1)).sum(1, keepdim=True) * seen4 + (1 - seen4) * -1024.0
    new = (w @ ptrs) * seen + self.no_ptr * (1 - seen)
    # Memory of this frame.
    high = F.interpolate(low, size=(S, S), mode="bilinear", align_corners=False)
    f = self.me.feature_projection(pix) + self.me.mask_downsampler(torch.sigmoid(high) * 20 - 10)
    mem = self.to_slot(self.me.projection(self.me.memory_fuser(f)), seen)
    # Pointer bank: the prompt frame stays first, the newest goes second, the oldest drops out.
    bank = torch.cat([ptr[:, :, :4], new.reshape(1, B, 4, MC), ptr[:, :, 4:60]], 2)
    return mem, bank, low.reshape(1, B, M, M), score.reshape(1, 1, 1, B), (w * iou).sum(-1).reshape(1, 1, 1, B)


# Frame 13 of football_ai_studio.mp4, where all six objects are visible: x0, y0, x1, y1 in [0, 1].
BOXES = [[.075, .330, .148, .640], [.285, .005, .490, .855], [.492, .340, .550, .630],
         [.648, .445, .682, .575], [.798, .240, .908, .675], [.465, .715, .550, .865]]
FIRST = 13


def check_clip(clip, model, enc, memc, dec, memz, track, time_encodings, frames=40):
  """Tracks six real objects twice (one at a time, and batched) and compares every mask.

  memz(pix, mask, seen) is the one-object memory encoder.
  """
  raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", clip, "-vf",
                                 f"select=gte(n\\,{FIRST}),scale={S}:{S}", "-frames:v", str(frames),
                                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
  v = torch.from_numpy(np.frombuffer(raw, np.uint8).copy()).reshape(-1, S, S, 3).permute(0, 3, 1, 2) / 255.0
  v = (v - torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1)) / torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1)
  up = lambda low: torch.sigmoid(F.interpolate(low, size=(S, S), mode="bilinear", align_corners=False)) * 20 - 10
  assert len(BOXES) == B, "the clip check has six objects"
  ious, seen, lost = [], [], []
  with torch.no_grad():
    pix, h0, h1 = enc(v[0:1])
    m0, p0 = [], []
    for o in range(B):
      box = torch.tensor([[BOXES[o]]]) * S
      sparse, _ = model.prompt_encoder(input_points=None, input_labels=None, input_boxes=box, input_masks=None)
      masks, iou, ptrs, _ = dec(pix, h0, h1, sparse, torch.ones(1, 1, 1, 1))
      k = 1 + int(iou[0, 1:].argmax())
      hard = (F.interpolate(masks[:, k:k + 1], size=(S, S), mode="bilinear", align_corners=False) > 0).float()
      m0.append(memz(pix, hard * 20 - 10, True))
      p0.append(ptrs[0, k].reshape(1, 1, 4, MC))
    m0 = torch.cat(m0, 1)
    bank0 = torch.cat([torch.cat(p0, 1), torch.zeros(1, B, 60, MC)], 2)
    m1a, m1b, ba, bb = m0.clone(), m0.clone(), bank0.clone(), bank0.clone()
    for t in range(1, len(v)):
      pix, h0, h1 = enc(v[t:t + 1])
      tpe, ppos, km = time_encodings(model, t)
      rep = lambda x, *s: x.reshape(1, 1, *s).repeat(1, B, 1, 1)
      mem, bb, low, score, _ = track(pix, h0, h1, m0, m1b, bb, rep(tpe, 2, MC), rep(ppos, NPTR, MC), rep(km, 1, -1))
      na, pa = [], []
      for o in range(B):
        feat = memc(pix, torch.cat([m0[:, o], m1a[:, o]], 0)[None], tpe[None, :, None, :],
                    ba[:, o:o + 1], ppos[None, None], km[None, None, None])
        masks, iou, ptrs, obj = dec(feat, h0, h1, track.sparse_ref, torch.zeros(1, 1, 1, 1))
        k = 1 + int(iou[0, 1:].argmax())
        vis = bool(obj > 0)
        lw = masks[:, k:k + 1] if vis else torch.full((1, 1, M, M), -1024.0)
        na.append(memz(pix, up(lw), vis))
        pa.append((ptrs[0, k] if vis else model.no_object_pointer[0]).reshape(1, 1, 4, MC))
        a, b = lw[0, 0] > 0, low[0, o] > 0
        union = int((a | b).sum())
        ious.append(int((a & b).sum()) / union if union else 1.0)
        seen.append(int(a.sum()) > 0)
        if not vis:
          lost.append((o + 1, t + FIRST))
      m1a, m1b = torch.cat(na, 1), mem
      ba = torch.cat([ba[:, :, :4], torch.cat(pa, 1), ba[:, :, 4:60]], 2)
  r = {"objects": B, "frames": len(v) - 1, "mean_iou": round(float(np.mean(ious)), 5), "min_iou": round(min(ious), 4),
       "masks_present": round(float(np.mean(seen)), 3), "first_absent (object, frame)": lost[:4]}
  print("batched vs. one object at a time:", json.dumps(r))
  assert r["mean_iou"] > 0.99 and r["masks_present"] > 0.7, r
  return r


def save(out, encoder, name, track, enc_name, tpe, ppos, km, convert, meta):
  """Converts `track` and writes everything converted_bench.ts needs."""
  t = km.shape[0] // 2 - NPTR // 2
  ex = (torch.randn(1, HD, G, G), torch.randn(1, 32, 4 * G, 4 * G), torch.randn(1, 64, 2 * G, 2 * G),
        torch.randn(1, B, t, MC), torch.randn(1, B, t, MC), torch.randn(1, B, NPTR, MC),
        torch.randn(1, B, 2, MC), torch.randn(1, B, NPTR, MC), torch.zeros(1, B, 1, 2 * t + NPTR))
  report = []
  convert(track, ex, name, report)
  shutil.copy(encoder, f"{out}/{enc_name}.tflite")
  for n, a in (("tpe", tpe), ("ppos", ppos), ("km", km)):
    a.repeat(B, *([1] * (a.dim() - 1))).numpy().astype(np.float32).tofile(f"{out}/{n}.f32")
  meta = {**meta, "batch": B, "size": S, "nmm": 2, "G": G, "M": M, "slot_tokens": t,
          "names": {"encode": enc_name, "track": name},
          "IE": 0, "F0": 0, "F1": 0, "DEC_IN": 0, "MEM_IN": 0, "MEMCOND_IN": 0, "graphs": report}
  with open(f"{out}/report.json", "w") as fh:
    json.dump(meta, fh, indent=1)
  print(f"wrote {out}/report.json")
  assert not report[0].get("error") and not report[0]["gpu_bad_ops"] and not report[0]["over4d"], report
