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

"""CPU references for the LFM3-Omni-2B G6 export, and the check of phone replies.

The LFM3-VL-2B and LFM3-Audio-2B G6 recipes' verify scripts in one (run it
with the README's five folders on PYTHONPATH):

  reference: the LFM3-VL-2B recipe's three test images with its questions
    (WORK/test_images/), the LFM3-Audio-2B recipe's LibriSpeech clip with its
    transcription and question (WORK/test_audio/), one prompt with the bars
    image and the clip, then the LFM3-1.7B recipe's two prompts. Each runs
    through WORK/export on the CPU as those recipes' references do: an image
    through the uncompiled vision encoder and the 16-bit adapter (256 rows),
    the clip through the float32 audio encoder and the 16-bit adapter (one
    row per 1,280 samples), their rows in the placeholder positions in prompt
    order. Writes WORK/reference.json and, for the phone,
    WORK/prompts/<name>.txt with `[image:test_images/<file>]` and
    `[audio:test_audio/<file>]` in front of the request.

  parity: the first 32 tokens of reference.json for the image, audio and
    combined prompts and the arithmetic prompt against greedy decoding of the
    float32 checkpoint in PyTorch, fed by the checkpoint's own image processor
    and feature extractor. Writes WORK/pytorch_vs_tflite_parity.json.

  compare: the LFM3-1.7B recipe's compare.

Usage:
  python verify_lfm3_omni_2b_g6.py reference --work out_omni_g6
  python verify_lfm3_omni_2b_g6.py parity --work out_omni_g6
  python verify_lfm3_omni_2b_g6.py compare --work out_omni_g6 --replies replies
"""

import argparse
import json
from pathlib import Path
import re
import sys

import jinja2
import numpy as np

import lfm3_audio_extension as audio_ext
import lfm3_omni_g6_extension as omni
import verify_lfm3_1_7b_g6 as text
import verify_lfm3_audio_2b_g6 as audio
import verify_lfm3_vl_2b_g6 as vl

PARITY_STEPS = 32
BOTH = ("omni_bars_and_clip", "bars_rgb.png",
        "Answer with two words: the color of the tallest bar in the image,"
        " then the country mentioned in the audio.")


class Export(vl.Export):
  """The LFM3-VL-2B recipe's runner, which puts `rows` into the positions of
  id -1 in order, with the LFM3-Audio-2B recipe's audio rows."""

  audio_rows = audio.Export.audio_rows

  def render_media(self, question, pixels=None, pcm=None):
    """The ids LiteRT-LM gives an image, a clip and the question, in that
    order, and the rows of their placeholders."""
    content, rows = [], []
    if pixels is not None:
      content.append({"type": "image"})
      rows.append(self.image_rows(pixels))
    if pcm is not None:
      content.append({"type": "audio"})
      rows.append(self.audio_rows(pcm))
    content.append({"type": "text", "text": question})
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(
        ValueError(m))
    rendered = env.from_string(self.template).render(
        messages=[{"role": "user", "content": content}],
        add_generation_prompt=True, bos_token="")
    # Text and placeholders alternate, as LiteRT-LM splits the prompt.
    parts = re.split(omni.DELIMITER_REGEX, rendered)
    if len(parts) != 2 * len(rows) + 1:
      raise ValueError(f"{len(parts) // 2} placeholders for {len(rows)} inputs")
    ids = [self.bos]
    for i, part in enumerate(parts):
      ids += ([vl.IMAGE_ID] * len(rows[i // 2]) if i % 2
              else self.tok.encode(part, add_special_tokens=False).ids)
    return ids, np.concatenate(rows)

  def generate_with_rows(self, ids, rows):
    self.rows, self.next_row = rows, 0
    try:
      result = self.generate(ids)
    finally:
      used, self.rows = self.next_row, None
    if used != len(rows):
      raise RuntimeError(f"{used} rows used, not {len(rows)}")
    return result


def _cases(images, pcm):
  """(name, question, pixels or None, pcm or None, phone prompt)."""
  clip = f"[audio:test_audio/{audio.CLIP}]"
  for name, (file, question) in vl.QUESTIONS.items():
    yield (name, question, images[file], None,
           f"[image:test_images/{file}]{question}")
  for name, question in audio.QUESTIONS.items():
    yield name, question, None, pcm, f"{clip}{question}"
  name, file, question = BOTH
  yield (name, question, images[file], pcm,
         f"[image:test_images/{file}]{clip}{question}")
  for path in (text.PROMPTS / "arithmetic.txt", text.PROMPTS / "passage.txt"):
    prompt = path.read_text()
    yield path.stem, prompt, None, None, prompt


def _inputs(args):
  return (vl.draw_test_images(args.work / "test_images"),
          audio.write_test_clip(args.work / "test_audio"))


def reference(args):
  ex = Export(args.work / "export", args.threads)
  (args.work / "prompts").mkdir(exist_ok=True)
  refs = {}
  for name, question, pixels, pcm, phone_prompt in _cases(*_inputs(args)):
    (args.work / "prompts" / f"{name}.txt").write_text(phone_prompt)
    if pixels is None and pcm is None:
      ids = ex.render(question)
      out, gaps = ex.generate(ids)
    else:
      ids, rows = ex.render_media(question, pixels, pcm)
      out, gaps = ex.generate_with_rows(ids, rows)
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
          f" {'a stop id' if out[-1] in ex.stop_ids else 'no stop id'} last,"
          f" {sum(g < 0.3 for g in gaps)} steps with the top two under 0.3"
          f" apart (smallest {min(gaps)}): {refs[name]['text'][:100]!r}",
          flush=True)
  out_path = args.work / "reference.json"
  out_path.write_text(json.dumps(refs, ensure_ascii=False))
  print(f"wrote {out_path}")


def parity(args):
  import torch  # pylint: disable=g-import-not-at-top
  import transformers  # pylint: disable=g-import-not-at-top
  from PIL import Image  # pylint: disable=g-import-not-at-top

  torch.set_num_threads(args.threads)
  refs = json.loads((args.work / "reference.json").read_text())
  model_dir = str(args.model or args.work / "LFM3-Omni-2B")
  ex = Export(args.work / "export", args.threads)
  model = transformers.AutoModelForMultimodalLM.from_pretrained(
      model_dir, dtype=torch.float32, trust_remote_code=True).eval()
  image_processor = transformers.AutoImageProcessor.from_pretrained(
      model_dir, trust_remote_code=True)
  feature_extractor = transformers.AutoFeatureExtractor.from_pretrained(
      model_dir, trust_remote_code=True)
  report = {}
  with torch.no_grad():
    for name, question, pixels, pcm, _ in _cases(*_inputs(args)):
      if name == "passage":
        continue
      if pixels is None and pcm is None:
        ids = ex.render(question)
      else:
        ids, _ = ex.render_media(question, pixels, pcm)
      # The image's 256 placeholders come first, then the clip's.
      image_slots = vl.IMAGE_TOKENS if pixels is not None else 0
      model_ids, seen = [], 0
      for i in ids:
        if i == vl.IMAGE_ID:
          i = (model.config.image_token_id if seen < image_slots
               else model.config.audio_token_id)
          seen += 1
        model_ids.append(i)
      inputs = {"input_ids": torch.tensor([model_ids])}
      if pixels is not None:
        processed = image_processor(images=[Image.fromarray(pixels)],
                                    do_resize=False, return_tensors="pt")
        inputs.update(pixel_values=processed["pixel_values"],
                      image_grid_thw=processed["image_grid_thw"])
      if pcm is not None:
        # The model stops unless the clip gives one row per placeholder.
        features = feature_extractor(pcm, sampling_rate=audio_ext.SAMPLE_RATE,
                                     return_tensors="pt")
        inputs.update(input_features=features["input_features"],
                      feature_attention_mask=features["feature_attention_mask"])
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
                       " WORK/LFM3-Omni-2B)")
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
