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
"""Checks the Tensor API Depth Anything V2 model against Hugging Face.

Feeds both the same ImageNet-normalized S x S pixels (what SAM 2's
preprocess writes), resized to D x D exactly as the graph does (bilinear,
half-pixel), and compares the raw disparity and the normalized depth.

  verify_da2.py --tflite artifacts/da2_s384_d378_verify.tflite \
      --video app/public/assets/football_ai_studio.mp4 --size 384
"""

import argparse
import subprocess
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from ai_edge_litert.interpreter import Interpreter
from PIL import Image
from transformers import AutoModelForDepthEstimation

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def frame_pixels(video, at, size):
  with tempfile.NamedTemporaryFile(suffix=".png") as f:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(at), "-i",
                    video, "-frames:v", "1", f.name], check=True)
    img = Image.open(f.name).convert("RGB").resize((size, size), Image.BILINEAR)
  x = np.asarray(img, np.float32) / 255.0
  return ((x - MEAN) / STD)[None].astype(np.float32)  # [1,S,S,3]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--tflite", required=True)
  ap.add_argument("--video", required=True)
  ap.add_argument("--size", type=int, default=384)
  ap.add_argument("--at", type=float, nargs="+", default=[0.5, 3.0])
  args = ap.parse_args()

  model = AutoModelForDepthEstimation.from_pretrained(
      "depth-anything/Depth-Anything-V2-Small-hf").eval()
  interp = Interpreter(model_path=args.tflite)
  run = interp.get_signature_runner("depth")
  ok = True
  for at in args.at:
    px = frame_pixels(args.video, at, args.size)
    out = run(pixels=px)
    disp = out["disparity"][0, :, :, 0]
    depth = out["depth"][0, :, :, 0]
    D = disp.shape[0]
    with torch.no_grad():
      x = torch.from_numpy(px).permute(0, 3, 1, 2)
      if D != args.size:
        x = F.interpolate(x, size=(D, D), mode="bilinear", align_corners=False)
      ref = model(pixel_values=x).predicted_depth[0].numpy()
    ref_n = (ref - ref.min()) / max(ref.max() - ref.min(), 1e-6)
    abs_err = np.abs(disp - ref)
    rel = abs_err.max() / max(np.abs(ref).max(), 1e-6)
    corr = np.corrcoef(depth.ravel(), ref_n.ravel())[0, 1]
    print(f"t={at}s D={D}: disparity range [{ref.min():.3f}, {ref.max():.3f}]  "
          f"max|err| {abs_err.max():.2e} (rel {rel:.2e})  mean|err| {abs_err.mean():.2e}  "
          f"normalized max|err| {np.abs(depth - ref_n).max():.2e}  corr {corr:.6f}")
    ok &= rel < 1e-3 and corr > 0.99999
  print("PASS" if ok else "FAIL")


if __name__ == "__main__":
  main()
