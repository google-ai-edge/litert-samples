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

"""CPU references for an LFM2.5-VL NPU export, and the check of phone replies.

../lfm2_5/verify_lfm2_5.py with images (run it with ../lfm2_5 on PYTHONPATH):

  reference: draws three 512 x 512 test images into WORK/test_images/ (a 4 x 4
    grid of the numbers 11 to 44, four colored quadrants, three colored bars)
    and asks one question about each, then the text recipe's two prompts. Each
    runs through WORK/export on the CPU as the text recipe's reference does;
    an image goes through the uncompiled vision encoder and the 16-bit
    adapter, and its 256 rows take the place of the image tokens, between
    <|image_start|> and <|image_end|>. Writes WORK/reference.json and, for the
    phone, WORK/prompts/<name>.txt with `[image:test_images/<file>]` markers.

  parity: the export's first-step logits and 32 greedy tokens against the
    float32 checkpoint in PyTorch, for the three images and the arithmetic
    prompt. Writes WORK/pytorch_vs_tflite_parity.json.

  compare: the text recipe's compare.

Usage:
  python verify_lfm2_5_vl.py reference --slug lfm2_5_vl_450m --work out_vl_450m
  python verify_lfm2_5_vl.py parity --slug lfm2_5_vl_450m --work out_vl_450m
  python verify_lfm2_5_vl.py compare --slug lfm2_5_vl_450m --work out_vl_450m --replies replies
"""

import argparse
import json
from pathlib import Path
import sys

import jinja2
import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

import build_lfm2_5_vl
import verify_lfm2_5 as text

IMAGE_TOKENS = 256
QUESTIONS = {
    "vl_numbers_4x4": (
        "numbers_4x4.png",
        "Read all 16 numbers in this 4x4 grid row by row from top to bottom.",
    ),
    "vl_quadrants_2x2": (
        "quadrants_2x2.png",
        "What are the four colors in the top-left, top-right, bottom-left,"
        " and bottom-right quadrants of this image? Answer briefly.",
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
  numbers = Image.new("RGB", (512, 512), (255, 255, 255))
  draw = ImageDraw.Draw(numbers)
  font = ImageFont.load_default(size=52)
  for r in range(4):
    for c in range(4):
      x0, y0 = c * 128, r * 128
      draw.rectangle([x0 + 4, y0 + 4, x0 + 123, y0 + 123],
                     fill=(248, 250, 255), outline=(20, 20, 20), width=3)
      label = f"{r + 1}{c + 1}"
      left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
      draw.text((x0 + (128 - right + left) // 2 - left,
                 y0 + (128 - bottom + top) // 2 - top),
                label, fill=(0, 0, 0), font=font)

  quadrants = np.zeros((512, 512, 3), np.uint8)
  quadrants[:256, :256] = (230, 30, 30)
  quadrants[:256, 256:] = (30, 190, 40)
  quadrants[256:, :256] = (30, 70, 230)
  quadrants[256:, 256:] = (245, 220, 30)
  quadrants[254:258, :] = 0
  quadrants[:, 254:258] = 0

  bars = np.full((512, 512, 3), 255, np.uint8)
  bars[96:416, 40:150] = (230, 30, 30)
  bars[220:416, 200:310] = (30, 70, 230)
  bars[300:416, 360:470] = (30, 185, 45)

  images = {"numbers_4x4.png": np.array(numbers),
            "quadrants_2x2.png": quadrants, "bars_rgb.png": bars}
  for name, pixels in images.items():
    Image.fromarray(pixels).save(folder / name)
  return images


def patches(pixels: np.ndarray) -> np.ndarray:
  """uint8 [512, 512, 3] -> [1, 1024, 768] in [-1, 1], patches row by row."""
  x = (pixels.astype(np.float32) * np.float32(1 / 255) - 0.5) / 0.5
  x = x.reshape(32, 16, 32, 16, 3).transpose(0, 2, 1, 3, 4)
  return x.reshape(1, 1024, 768)


class _Embedder:
  """The embedder's runner, with the image rows put in place of image tokens."""

  def __init__(self, runner, export):
    self.runner, self.export = runner, export

  def get_input_details(self):
    return self.runner.get_input_details()

  def __call__(self, token_ids):
    out = self.runner(token_ids=token_ids)
    emb = out["embeddings"].copy()
    ex = self.export
    for i in np.flatnonzero(token_ids[0] == ex.image_id):
      emb[0, i] = ex.rows[ex.next_row]
      ex.next_row += 1
    return {**out, "embeddings": emb}


class Export(text.Export):
  """The text recipe's runner with an image in the prompt."""

  def __init__(self, export_dir: Path, threads: int):
    super().__init__(export_dir, threads)
    self.image_id = self.tok.token_to_id("<image>")
    self.rows = None

  def runner(self, name: str, signature: str):
    runner = super().runner(name, signature)
    if name == "embedder_direct.tflite" and self.rows is not None:
      return _Embedder(runner, self)
    return runner

  def image_rows(self, pixels: np.ndarray) -> np.ndarray:
    encoder = self.interpreter("vision_encoder_quantized.tflite")
    (sig,) = encoder.get_signature_list()
    (features,) = text.run(encoder.get_signature_runner(sig),
                           images=patches(pixels)).values()
    adapter = self.interpreter("vision_adapter_fp16.tflite")
    (sig,) = adapter.get_signature_list()
    (rows,) = text.run(adapter.get_signature_runner(sig),
                       soft_tokens=features).values()
    return rows[0]

  def render_image(self, question: str) -> list[int]:
    """The ids LiteRT-LM's lfm2 processor gives one image, then the question."""
    content = [{"type": "image"}, {"type": "text", "text": question}]
    rendered = self.template_env().render(
        messages=[{"role": "user", "content": content}],
        add_generation_prompt=True, bos_token="")
    before, after = rendered.split("<image>")
    encode = lambda s: self.tok.encode(s, add_special_tokens=False).ids
    return ([self.bos] + encode(before + "<|image_start|>")
            + [self.image_id] * IMAGE_TOKENS + encode("<|image_end|>" + after))

  def template_env(self):
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(
        ValueError(m))
    return env.from_string(self.template)

  def generate_with_image(self, ids, pixels, max_steps=text.STEPS):
    self.rows, self.next_row = self.image_rows(pixels), 0
    try:
      result = self.generate(ids, max_steps=max_steps)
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


def _generate(ex, ids, pixels, max_steps=text.STEPS):
  if pixels is None:
    return ex.generate(ids, max_steps=max_steps)
  return ex.generate_with_image(ids, pixels, max_steps=max_steps)


def reference(args) -> int:
  ex = Export(args.work / "export", args.threads)
  images = draw_test_images(args.work / "test_images")
  (args.work / "prompts").mkdir(exist_ok=True)
  refs = {}
  for name, ids, pixels, phone_prompt in _cases(ex, images):
    (args.work / "prompts" / f"{name}.txt").write_text(phone_prompt)
    out, gaps, _ = _generate(ex, ids, pixels)
    reply = [i for i in out if i not in ex.stop_ids]
    refs[name] = {
        "context_ids": len(ids),
        "ids": out,
        "text": ex.tok.decode(reply, skip_special_tokens=False),
        "gaps": gaps,
        "ends": [
            len(text.bare(ex.tok.decode(reply[: i + 1],
                                        skip_special_tokens=False)))
            for i in range(len(reply))
        ],
    }
    print(
        f"{name}: {len(ids)} prompt ids, {len(out)} tokens,"
        f" {'ends with stop id' if out[-1] in ex.stop_ids else 'no stop id'},"
        f" {sum(g < 0.3 for g in gaps)} steps < 0.3 (min {min(gaps)})",
        flush=True,
    )
  out_path = args.work / "reference.json"
  out_path.write_text(json.dumps(refs, ensure_ascii=False, indent=2))
  print(f"wrote {out_path}", flush=True)
  return 0


def parity(args) -> int:
  import torch  # pylint: disable=g-import-not-at-top
  import transformers  # pylint: disable=g-import-not-at-top

  torch.set_num_threads(args.threads)
  spec = build_lfm2_5_vl.MODELS[args.slug]
  model_dir = args.model or (args.work / spec.repo_name)
  ex = Export(args.work / "export", args.threads)
  images = draw_test_images(args.work / "test_images")
  pt_model = transformers.AutoModelForImageTextToText.from_pretrained(
      str(model_dir), dtype=torch.float32).eval()

  report = {}
  with torch.no_grad():
    for name, ids, pixels, _ in list(_cases(ex, images))[:4]:
      tfl_ids, gaps, tfl_logits = _generate(ex, ids, pixels, max_steps=32)
      inputs = {"input_ids": torch.tensor([ids])}
      if pixels is not None:
        inputs.update(
            pixel_values=torch.from_numpy(patches(pixels)),
            spatial_shapes=torch.tensor([[32, 32]]),
            pixel_attention_mask=torch.ones((1, 1024), dtype=torch.int32))
      pt_out = pt_model(**inputs, use_cache=True)
      pt_logits = pt_out.logits[0, -1].numpy()
      r = float(np.corrcoef(pt_logits, tfl_logits)[0, 1])
      past = pt_out.past_key_values
      pt_ids = [int(np.argmax(pt_logits))]
      while len(pt_ids) < 32 and pt_ids[-1] not in ex.stop_ids:
        o = pt_model(input_ids=torch.tensor([[pt_ids[-1]]]),
                     past_key_values=past, use_cache=True)
        past = o.past_key_values
        pt_ids.append(int(np.argmax(o.logits[0, -1].numpy())))
      first_diff = next(
          (i for i, (a, b) in enumerate(zip(pt_ids, tfl_ids)) if a != b), None)
      report[name] = {
          "step0_pearson_r": round(r, 6),
          "exact_match": first_diff is None,
          "first_diff_step": first_diff,
          "tflite_gap_at_diff": (gaps[first_diff] if first_diff is not None
                                 else None),
      }
      print(f"[parity {name}] r={r:.6f}, exact={first_diff is None}",
            flush=True)

  out_path = args.work / "pytorch_vs_tflite_parity.json"
  out_path.write_text(json.dumps(report, indent=2))
  print(f"wrote {out_path}", flush=True)
  return 0


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("mode", choices=["reference", "parity", "compare"])
  ap.add_argument("--slug", required=True,
                  choices=list(build_lfm2_5_vl.MODELS), help="the checkpoint")
  ap.add_argument("--work", type=Path, required=True,
                  help="the build's working directory")
  ap.add_argument("--model", type=Path,
                  help="parity: a local copy of the checkpoint (default:"
                       " WORK/<repo name>)")
  ap.add_argument("--replies", type=Path,
                  help="compare: folder of <prompt>.txt")
  ap.add_argument("--threads", type=int, default=4,
                  help="CPU threads of the interpreter")
  args = ap.parse_args()
  args.work = args.work.resolve()
  if args.mode == "compare":
    if not args.replies:
      ap.error("compare needs --replies")
    return text.compare(args)
  return {"reference": reference, "parity": parity}[args.mode](args)


if __name__ == "__main__":
  sys.exit(main())
