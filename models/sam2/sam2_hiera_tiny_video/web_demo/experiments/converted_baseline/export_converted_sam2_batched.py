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
"""Batched converted SAM 2.1 Hiera-Tiny: the SAM 2 version of export_converted_edgetam_batched.py.

Same source model and GPU-clean rewrites as export_converted.py (SAM2C_MODE=clean), but one `track`
graph steps B objects at once and nothing is left to the host. See batched_common.py for its inputs
and outputs.

Usage (after export_converted.py with SAM2C_IO=structured, whose image encoder is reused):
  SAM2C_SIZE=384 SAM2C_BATCH=6 SAM2C_CLIP=../../app/public/assets/football_ai_studio.mp4 \\
  SAM2C_ENCODER=../../app/public/models/converted/clean_structured_384/sam2c_encode.tflite \\
  SAM2C_OUT=../../app/public/models/converted/sam2_batched_384 \\
      ~/sam2conv_venv/bin/python export_converted_sam2_batched.py
"""
import os

os.environ["SAM2C_MODE"], os.environ["SAM2C_IO"] = "clean", "structured"

import torch
import torch.nn as nn

import batched_common as c
import export_converted as e

B = int(os.environ.get("SAM2C_BATCH", "6"))
OUT = e.OUT
ENCODER = os.environ["SAM2C_ENCODER"]
CLIP = os.environ.get("SAM2C_CLIP", "")
HD, HW, MC, NPTR = e.HD, e.HW, e.MEMCH, e.NPTR
assert e.NMM == 2, "the graph has one prompt-frame slot and one previous-frame slot"
c.configure(B, e.S)


class ToSlot(nn.Module):
  """[B,64,G,G] memory features -> [1,B,HW,64] tokens, marked when the object is not visible."""

  def __init__(self, occ):
    super().__init__()
    self.register_buffer("occ", occ.reshape(1, 1, 1, MC).contiguous())

  def forward(self, f, seen):
    return f.permute(0, 2, 3, 1).reshape(1, B, HW, MC) + (1 - seen) * self.occ


def time_encodings(model, frame):
  """tpe [2,64], ppos [64,64] and km [2*HW+64] for `frame` frames after the prompt."""
  tpe = model.memory_temporal_positional_encoding.detach().reshape(-1, MC)[[-1, 0]]
  assert model.config.enable_temporal_pos_encoding_for_object_pointers
  diff = torch.tensor([frame] + list(range(1, 16)), dtype=torch.float32)
  pos = model.temporal_positional_encoding_projection_layer(e.MV.get_1d_sine_pe(diff / 15.0, dim=HD))
  km = torch.zeros(2 * HW + NPTR)
  km[2 * HW + 4 * min(frame, 16):] = -30000.0  # pointers: the prompt frame plus the frames after it
  if frame == 1:
    km[HW:2 * HW] = -30000.0  # there is no previous frame besides the prompt frame
  return tpe, pos.detach().repeat_interleave(4, 0), km


def main():
  os.makedirs(OUT, exist_ok=True)
  model = e.model_at(e.S)
  e.hiera.bake_pos_embed(model, e.S)
  with torch.no_grad():
    sparse, _ = model.prompt_encoder(input_points=torch.zeros(1, 1, 1, 2), input_labels=-torch.ones(1, 1, 1, dtype=torch.int32),
                                     input_boxes=None, input_masks=None)
  Enc, MemC, Dec, Memz = e.build(model)
  enc, memc, dec, memz = Enc().eval(), MemC(2).eval(), Dec().eval(), Memz().eval()
  attn = memc.attn
  attn.cos_k, attn.sin_k = attn.cos, attn.sin  # every memory slot is a full G x G grid
  track = c.Track(model, attn, dec, memz.e, ToSlot(memz.occ), sparse[0, 0]).eval()
  track.sparse_ref = sparse
  one = lambda pix, mask, seen: memz(pix, mask, torch.full((1, 1), 0.0 if seen else 1.0))
  quality = c.check_clip(CLIP, model, enc, memc, dec, one, track, time_encodings) if CLIP else None
  c.save(OUT, ENCODER, f"sam2c_trackb{B}", track, "sam2c_encode", *time_encodings(model, 30), e.convert,
         {"model": "sam2", "io": "sam2_batched", "clip_check": quality,
          "mode": f"clean recipe, {B} objects per call, mask step inside (export_converted_sam2_batched.py)"})


if __name__ == "__main__":
  main()
