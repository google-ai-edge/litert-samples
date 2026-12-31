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
"""Batched converted EdgeTAM: how far does PyTorch + litert-torch get without the Tensor API?

Same source model and GPU-clean rewrites as export_converted_edgetam.py, but one `track` graph steps
B objects at once and nothing is left to the host. See batched_common.py for its inputs and outputs.

Usage (after export_converted_edgetam.py, whose image encoder is reused):
  EDGETAMC_SIZE=512 EDGETAMC_BATCH=6 EDGETAMC_CLIP=../../app/public/assets/football_ai_studio.mp4 \\
  EDGETAMC_ENCODER=../../app/public/models/converted/edgetam_open_512/edgetamc_encode.tflite \\
  EDGETAMC_OUT=../../app/public/models/converted/edgetam_batched_512 \\
      ~/sam2conv_venv/bin/python export_converted_edgetam_batched.py
EDGETAMC_CLIP is optional: it tracks six real objects with the batched graph and with the one-object
modules, and requires matching masks.
"""
import os

import torch
import torch.nn as nn

import batched_common as c
import export_converted_edgetam as e

B = int(os.environ.get("EDGETAMC_BATCH", "6"))
OUT = os.path.abspath(os.environ.get("EDGETAMC_OUT", f"out_edgetam_{e.S}_b{B}"))
ENCODER = os.environ["EDGETAMC_ENCODER"]
CLIP = os.environ.get("EDGETAMC_CLIP", "")
HW, MC, NPTR = e.HW, e.MC, e.NPTR
G = e.G
assert e.NMM == 2, "the graph has one prompt-frame slot and one previous-frame slot"
c.configure(B, e.S)


class Perceiver(nn.Module):
  def __init__(self, p4):  # p4: the one-object Perceiver4D
    super().__init__()
    self.p = p4
    self.register_buffer("pos", p4.pos1d.reshape(1, 1, HW, MC).contiguous())
    self.register_buffer("l1", p4.sp.latents_1d.detach().reshape(1, 1, -1, MC).repeat(1, B, 1, 1))
    self.register_buffer("l2", p4.sp.latents_2d.detach().reshape(1, p4.nw, p4.nw, MC).repeat(B, 1, 1, 1))

  def forward(self, f, seen):  # [B,64,G,G]; EdgeTAM has no occlusion embedding
    sp, nw, ws = self.p.sp, self.p.nw, self.p.ws
    fh = f.permute(0, 2, 3, 1)  # [B,G,G,64]
    x, lat = fh.reshape(1, B, HW, MC), self.l1
    for layer in sp.layers:
      nx = layer.layer_norm_input(x)
      lat = lat + c.attention(layer.cross_attention, layer.layer_norm_latents(lat), nx, nx, self.pos)
      lat = lat + layer.mlp(lat)
      s = layer.layer_norm_self(lat)
      lat = lat + c.attention(layer.self_attention, s, s, s)
      lat = lat + layer.self_mlp(lat)
    # 2D latents: one per ws x ws window, as in Perceiver4D, with the batch on axis 0.
    rows = fh.reshape(B, nw, ws, G * MC)
    toks = []
    for dy in range(ws):
      r = rows[:, :, dy:dy + 1].reshape(B, nw, nw, ws * MC)
      toks += [r[..., dx * MC:(dx + 1) * MC] for dx in range(ws)]
    x4, l2 = torch.cat(toks, 2), self.l2
    tok = lambda t, j: t[:, :, j * nw:(j + 1) * nw]
    for layer in sp.layers:
      ca = layer.cross_attention
      q = ca.q_proj(layer.layer_norm_latents(l2)) * ca.scaling
      nx = layer.layer_norm_input(x4)
      k4, v4 = ca.k_proj(nx), ca.v_proj(nx)
      p = torch.softmax(torch.cat([(q * tok(k4, j)).sum(-1, keepdim=True) for j in range(ws * ws)], -1), -1)
      l2 = l2 + ca.o_proj(sum(p[..., j:j + 1] * tok(v4, j) for j in range(ws * ws)))
      l2 = l2 + layer.mlp(l2)
      l2 = l2 + layer.self_attention.o_proj(layer.self_attention.v_proj(layer.layer_norm_self(l2)))
      l2 = l2 + layer.self_mlp(l2)
    return torch.cat([sp.layer_norm(lat), sp.layer_norm(l2).reshape(1, B, nw * nw, MC)], 2)


def time_encodings(model, frame):
  """tpe [2,64], ppos [64,64] and km [1088] for `frame` frames after the prompt."""
  # EdgeTAM turns the pointers' own time encoding off, so theirs is zero.
  assert not model.config.enable_temporal_pos_encoding_for_object_pointers
  tpe = model.memory_temporal_positional_encoding.detach().reshape(-1, MC)[[-1, 0]]
  km = torch.zeros(2 * 512 + NPTR)
  used = min(frame, 16)  # pointers: the prompt frame plus the frames after it
  km[2 * 512 + 4 * used:] = -30000.0
  if frame == 1:
    km[512:1024] = -30000.0  # there is no previous frame besides the prompt frame
  return tpe, torch.zeros(NPTR, MC), km


def main():
  os.makedirs(OUT, exist_ok=True)
  e.sam2c.OUT = OUT
  model = e.model_at(e.S)
  with torch.no_grad():
    sparse, _ = model.prompt_encoder(input_points=torch.zeros(1, 1, 1, 2), input_labels=-torch.ones(1, 1, 1, dtype=torch.int32),
                                     input_boxes=None, input_masks=None)
  Enc, MemC, Dec, Memz, _ = e.build(model)
  enc, memc, dec, memz = Enc().eval(), MemC().eval(), Dec().eval(), Memz().eval()
  track = c.Track(model, memc.attn, dec, memz.e, Perceiver(memz.p), sparse[0, 0]).eval()
  track.sparse_ref = sparse
  one = lambda pix, mask, seen: memz(pix, mask)
  quality = c.check_clip(CLIP, model, enc, memc, dec, one, track, time_encodings) if CLIP else None
  c.save(OUT, ENCODER, f"edgetamc_trackb{B}", track, "edgetamc_encode", *time_encodings(model, 30), e.sam2c.convert,
         {"model": "edgetam", "io": "edgetam_batched", "clip_check": quality,
          "mode": f"open litert-torch conversion, {B} objects per call, mask step inside (export_converted_edgetam_batched.py)"})


if __name__ == "__main__":
  main()
