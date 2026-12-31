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
"""Exports Depth Anything V2 Small (Apache-2.0) for the Tensor API builder.

Weights keep their Hugging Face names; only layouts change, to what the
TFLite kernels the C++ graph emits take:
  Conv2d            OIHW -> OHWI
  1x1 Conv2d        [O,I,1,1] -> [O,I]          (FullyConnected)
  ConvTranspose2d   [I,O,kh,kw] kept as is       (folded in C++)
Every algebraic fold (LayerScale, attention scale, final LayerNorm, the
reassemble projections) happens in C++ at graph-build time (da2_graph.cc).

DINOv2's position embeddings are bicubic-interpolated from the 37x37 training
grid to each requested grid exactly as HF does at run time, and stored as
`pos_embed_g{g}` [1, 1 + g*g, 384].

  export_da2.py --grids 27 19 --out artifacts/da2_small.safetensors
"""

import argparse

import torch
from safetensors.torch import save_file
from transformers import AutoModelForDepthEstimation

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--grids", type=int, nargs="+", default=[27])
  ap.add_argument("--out", required=True)
  args = ap.parse_args()

  model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).eval()
  out = {}
  for name, t in model.state_dict().items():
    t = t.detach().float()
    if name.endswith("mask_token") or "position_embeddings" in name:
      continue
    if name == "neck.fusion_stage.layers.0.residual_layer1" or (
        name.startswith("neck.fusion_stage.layers.0.residual_layer1.")):
      continue  # the first fusion layer has no residual input
    if t.ndim == 4:
      if "reassemble_stage" in name and name.endswith("resize.weight") and (
          ".layers.0." in name or ".layers.1." in name):
        pass  # ConvTranspose2d [I, O, kh, kw], folded in C++
      elif t.shape[2] == 1 and t.shape[3] == 1:
        t = t[:, :, 0, 0]  # 1x1 conv -> FullyConnected [O, I]
      else:
        t = t.permute(0, 2, 3, 1)  # OIHW -> OHWI
    out[name] = t.contiguous()

  emb = model.backbone.embeddings
  ps = model.config.patch_size
  with torch.no_grad():
    for g in args.grids:
      dummy = torch.zeros(1, 1 + g * g, model.config.reassemble_hidden_size)
      pos = emb.interpolate_pos_encoding(dummy, g * ps, g * ps)
      out[f"pos_embed_g{g}"] = pos.float().contiguous()
  save_file(out, args.out)
  print(f"saved {args.out}: {len(out)} tensors, grids {args.grids}")


if __name__ == "__main__":
  main()
