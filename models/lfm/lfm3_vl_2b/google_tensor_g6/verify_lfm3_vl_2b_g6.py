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

"""CPU references for the LFM3-VL-2B G6 export, and the check of phone replies.

../../lfm3_1_7b/google_tensor_g6/verify_lfm3_1_7b_g6.py with images (run it
with that folder on PYTHONPATH):

  reference: draws three 512 x 512 test images into WORK/test_images/ (four
    colored quadrants, a 4 x 4 grid with colored corner squares, three colored
    bars) and asks one question about each, then the LFM3-1.7B recipe's two
    prompts. Each runs through WORK/export on the CPU as that recipe's
    reference does; an image goes through the uncompiled vision encoder and
    the 16-bit adapter, and its 256 rows take the place of the 256 image
    positions between <|vision_start|> and <|vision_end|>. Writes
    WORK/reference.json and, for the phone, WORK/prompts/<name>.txt with
    `[image:test_images/<file>]` in front of the question.

  parity: the first 32 tokens of reference.json for the three images and the
    arithmetic prompt against greedy decoding of the float32 checkpoint in
    PyTorch, fed by the checkpoint's own image processor. Writes
    WORK/pytorch_vs_tflite_parity.json.

  compare: that recipe's compare.

Usage:
  python verify_lfm3_vl_2b_g6.py reference --work out_vl_g6
  python verify_lfm3_vl_2b_g6.py parity --work out_vl_g6
  python verify_lfm3_vl_2b_g6.py compare --work out_vl_g6 --replies replies
"""

import argparse
import json
from pathlib import Path
import sys

import jinja2
import numpy as np
from PIL import Image
from PIL import ImageDraw

import verify_lfm3_1_7b_g6 as text

IMAGE_TOKENS = 256
# LiteRT-LM's ExecutorVisionData::kSpecialToken, an image position's id.
IMAGE_ID = -1
PARITY_STEPS = 32
QUESTIONS = {
    "vl_quadrants_2x2": (
        "quadrants_2x2.png",
        "What are the four colors in the top-left, top-right, bottom-left,"
        " and bottom-right quadrants of this image? Answer briefly.",
    ),
    "vl_grid_4x4": (
        "grid_4x4.png",
        "This image shows a 4x4 grid of squares. What color is the square in"
        " the top-left corner, the top-right corner, the bottom-left corner,"
        " and the bottom-right corner? Answer briefly.",
    ),
    "vl_bars_rgb": (
        "bars_rgb.png",
        "Which color bar is the tallest in this image (red, blue, or green)?"
        " Answer briefly.",
    ),
}


def draw_test_images(folder: Path) -> dict[str, np.ndarray]:
  """The three images, as uint8 [512, 512, 3], also saved as PNG."""
  folder.mkdir(parents=True, exist_ok=True)
  quadrants = np.zeros((512, 512, 3), np.uint8)
  quadrants[:256, :256] = (230, 30, 30)
  quadrants[:256, 256:] = (30, 190, 40)
  quadrants[256:, :256] = (30, 70, 230)
  quadrants[256:, 256:] = (245, 220, 30)
  quadrants[254:258, :] = 0
  quadrants[:, 254:258] = 0

  white = (255, 255, 255)
  cells = [
      [(220, 30, 30), white, white, (30, 180, 50)],
      [white, (240, 140, 20), (140, 40, 200), white],
      [white, (30, 180, 190), (220, 50, 150), white],
      [(30, 60, 220), white, white, (245, 215, 25)],
  ]
  grid = Image.new("RGB", (512, 512), white)
  draw = ImageDraw.Draw(grid)
  for r, row in enumerate(cells):
    for c, color in enumerate(row):
      x0, y0 = c * 128, r * 128
      draw.rectangle([x0 + 8, y0 + 8, x0 + 119, y0 + 119], fill=color,
                     outline=(0, 0, 0), width=3)

  bars = np.full((512, 512, 3), 255, np.uint8)
  bars[96:416, 40:150] = (230, 30, 30)
  bars[220:416, 200:310] = (30, 70, 230)
  bars[300:416, 360:470] = (30, 185, 45)

  images = {"quadrants_2x2.png": quadrants, "grid_4x4.png": np.array(grid),
            "bars_rgb.png": bars}
  for name, pixels in images.items():
    Image.fromarray(pixels).save(folder / name)
  return images


class _Runner:
  """A signature runner fed token ids >= 0, with image rows in the embedder."""

  def __init__(self, runner, export):
    self.runner, self.export = runner, export

  def get_input_details(self):
    return self.runner.get_input_details()

  def __call__(self, **feeds):
    key = next((k for k in ("token_ids", "input_tokens") if k in feeds), None)
    if key is None:
      return self.runner(**feeds)
    ids = feeds[key]
    out = self.runner(**{**feeds, key: np.maximum(ids, 0)})
    ex = self.export
    if key == "token_ids" and ex.rows is not None:
      emb = out["embeddings"].copy()
      for i in np.flatnonzero(ids[0] == IMAGE_ID):
        emb[0, i] = ex.rows[ex.next_row]
        ex.next_row += 1
      out = {**out, "embeddings": emb}
    return out


class Export(text.Export):
  """The LFM3-1.7B recipe's runner with an image in the prompt."""

  def __init__(self, export_dir: Path, threads: int):
    super().__init__(export_dir, threads)
    self.rows, self.next_row = None, 0

  def runner(self, name, signature):
    return _Runner(super().runner(name, signature), self)

  def image_rows(self, pixels: np.ndarray) -> np.ndarray:
    """[256, 2048]: the vision encoder and adapter on LiteRT-LM's u8 / 255."""
    images = pixels.astype(np.float32)[None] * np.float32(1 / 255)
    encoder = self.interpreter("vision_encoder_quantized.tflite")
    (sig,) = encoder.get_signature_list()
    (features,) = text.run(encoder.get_signature_runner(sig),
                           images=images).values()
    adapter = self.interpreter("vision_adapter_fp16.tflite")
    (sig,) = adapter.get_signature_list()
    (rows,) = text.run(adapter.get_signature_runner(sig),
                       soft_tokens=features).values()
    return rows[0]

  def render_image(self, question: str) -> list[int]:
    """The ids LiteRT-LM gives one image, then the question."""
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(
        ValueError(m))
    content = [{"type": "image"}, {"type": "text", "text": question}]
    rendered = env.from_string(self.template).render(
        messages=[{"role": "user", "content": content}],
        add_generation_prompt=True, bos_token="")
    before, after = rendered.split("<image_soft_token>")
    encode = lambda s: self.tok.encode(s, add_special_tokens=False).ids
    return ([self.bos] + encode(before) + [IMAGE_ID] * IMAGE_TOKENS
            + encode(after))

  def generate_with_image(self, ids, pixels):
    self.rows, self.next_row = self.image_rows(pixels), 0
    try:
      result = self.generate(ids)
    finally:
      self.rows = None
    if self.next_row != IMAGE_TOKENS:
      raise RuntimeError(f"{self.next_row} image rows used, not {IMAGE_TOKENS}")
    return result


def _cases(ex: Export, images):
  """(name, ids, pixels or None, phone prompt) for each reference prompt."""
  for name, (file, question) in QUESTIONS.items():
    yield (name, ex.render_image(question), images[file],
           f"[image:test_images/{file}]{question}")
  for path in (text.PROMPTS / "arithmetic.txt", text.PROMPTS / "passage.txt"):
    prompt = path.read_text()
    yield path.stem, ex.render(prompt), None, prompt


def reference(args):
  ex = Export(args.work / "export", args.threads)
  images = draw_test_images(args.work / "test_images")
  (args.work / "prompts").mkdir(exist_ok=True)
  refs = {}
  for name, ids, pixels, phone_prompt in _cases(ex, images):
    (args.work / "prompts" / f"{name}.txt").write_text(phone_prompt)
    out, gaps = (ex.generate(ids) if pixels is None
                 else ex.generate_with_image(ids, pixels))
    reply = [i for i in out if i not in ex.stop_ids]
    refs[name] = {
        "context_ids": len(ids),
        "ids": out,
        "text": ex.tok.decode(reply, skip_special_tokens=False),
        "gaps": gaps,
        "ends": [len(text.bare(ex.tok.decode(reply[:i + 1],
                                             skip_special_tokens=False)))
                 for i in range(len(reply))],
    }
    print(f"{name}: {len(ids)} prompt ids, {len(out)} tokens,"
          f" {'ends with a stop id' if out[-1] in ex.stop_ids else 'no stop id'},"
          f" {sum(g < 0.3 for g in gaps)} steps with the top two under 0.3"
          f" apart (smallest {min(gaps)})", flush=True)
  out_path = args.work / "reference.json"
  out_path.write_text(json.dumps(refs, ensure_ascii=False))
  print(f"wrote {out_path}")


def parity(args):
  import torch  # pylint: disable=g-import-not-at-top
  import transformers  # pylint: disable=g-import-not-at-top

  torch.set_num_threads(args.threads)
  refs = json.loads((args.work / "reference.json").read_text())
  model_dir = str(args.model or args.work / "LFM3-VL-2B")
  ex = Export(args.work / "export", args.threads)
  images = draw_test_images(args.work / "test_images")
  model = transformers.AutoModelForImageTextToText.from_pretrained(
      model_dir, dtype=torch.float32, trust_remote_code=True).eval()
  processor = transformers.AutoImageProcessor.from_pretrained(
      model_dir, trust_remote_code=True)
  report = {}
  with torch.no_grad():
    for name, ids, pixels, _ in list(_cases(ex, images))[:4]:
      inputs = {"input_ids": torch.tensor([[
          model.config.image_token_id if i == IMAGE_ID else i for i in ids]])}
      if pixels is not None:
        processed = processor(images=[Image.fromarray(pixels)],
                              do_resize=False, return_tensors="pt")
        inputs.update(pixel_values=processed["pixel_values"],
                      image_grid_thw=processed["image_grid_thw"])
      out = model(**inputs, use_cache=True)
      pt_ids = [int(out.logits[0, -1].argmax())]
      while len(pt_ids) < PARITY_STEPS and pt_ids[-1] not in ex.stop_ids:
        out = model(input_ids=torch.tensor([[pt_ids[-1]]]),
                    past_key_values=out.past_key_values, use_cache=True)
        pt_ids.append(int(out.logits[0, -1].argmax()))
      ref = refs[name]
      first_diff = next((i for i, (a, b) in enumerate(zip(pt_ids, ref["ids"]))
                         if a != b), None)
      report[name] = {
          "compared_tokens": len(pt_ids),
          "exact_match": first_diff is None,
          "first_diff_step": first_diff,
          "cpu_gap_at_diff": (None if first_diff is None
                              else ref["gaps"][first_diff]),
      }
      print(f"{name}: {report[name]}", flush=True)
  out_path = args.work / "pytorch_vs_tflite_parity.json"
  out_path.write_text(json.dumps(report, indent=2))
  print(f"wrote {out_path}")


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("mode", choices=["reference", "parity", "compare"])
  ap.add_argument("--work", type=Path, required=True,
                  help="the build's working directory")
  ap.add_argument("--model", type=Path,
                  help="parity: a local copy of the checkpoint (default:"
                       " WORK/LFM3-VL-2B)")
  ap.add_argument("--replies", type=Path,
                  help="compare: folder of <prompt>.txt")
  ap.add_argument("--threads", type=int, default=4,
                  help="CPU threads of the interpreter and of PyTorch")
  args = ap.parse_args()
  args.work = args.work.resolve()
  if args.mode == "compare":
    if not args.replies:
      ap.error("compare needs --replies")
    return text.compare(args)
  {"reference": reference, "parity": parity}[args.mode](args)
  return 0


if __name__ == "__main__":
  sys.exit(main())
