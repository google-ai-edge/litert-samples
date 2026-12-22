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

"""CPU references for an LFM2.5-Audio NPU export, and the check of phone replies.

../../lfm2_5/verify_lfm2_5.py with audio (run it with ../../lfm2_5 on PYTHONPATH):

  reference: writes a LibriSpeech dev-clean utterance (5.6 s, from
    hf-internal-testing/librispeech_asr_dummy at a pinned revision; LibriSpeech
    is CC BY 4.0) into WORK/test_audio/ as 16 kHz mono 16-bit WAV, asks for
    its transcription and one question about it, then the text recipe's
    prompts. Each runs through WORK/export on the CPU as the text recipe's
    reference does;
    a clip goes through the float audio encoder (the graph the compile stage
    reads) and the 16-bit adapter, and its rows take the place of
    `<|audio|>`, one per 8 rows of 160 samples, as LiteRT-LM puts them.
    Writes WORK/reference.json and, for the phone, WORK/prompts/<name>.txt
    with `[audio:test_audio/<file>]` markers.

  parity: the export's first-step logits and 32 greedy tokens against the
    float32 model of lfm2_5_audio_extension.py in PyTorch (the checkpoint's
    decoder in transformers, and this folder's encoder and adapter), for the
    two audio prompts and the arithmetic prompt. Writes
    WORK/pytorch_vs_tflite_parity.json.

  compare: the text recipe's compare.

Usage:
  python verify_lfm2_5_audio.py reference --slug lfm2_5_audio_1_5b --work out_audio
  python verify_lfm2_5_audio.py parity --slug lfm2_5_audio_1_5b --work out_audio
  python verify_lfm2_5_audio.py compare --slug lfm2_5_audio_1_5b --work out_audio --replies replies
"""

import argparse
import io
import json
from pathlib import Path
import sys
import wave

from huggingface_hub import hf_hub_download
import jinja2
import numpy as np
import pyarrow.parquet as pq
import soundfile

import build_lfm2_5_audio
import lfm2_5_audio_extension as audio_ext
import verify_lfm2_5 as text

ROWS_PER_TOKEN = 8
SAMPLES_PER_TOKEN = audio_ext.HOP * ROWS_PER_TOKEN  # 1,280
# Placeholder id of an audio position; its embedding is replaced.
AUDIO_ID = -1
SPEECH_REPO = "hf-internal-testing/librispeech_asr_dummy"
SPEECH_REVISION = "5be91486e11a2d616f4ec5db8d3fd248585ac07a"
SPEECH_FILE = "clean/validation-00000-of-00001.parquet"
# "NEAR THE FIRE AND THE ORNAMENTS FRED BROUGHT HOME FROM INDIA ON THE MANTEL
# BOARD": 89,600 samples, 70 audio tokens.
SPEECH_ID = "1272-128104-0010"
CLIP = f"librispeech_{SPEECH_ID}.wav"
QUESTIONS = {
    "audio_transcribe": "Transcribe this audio.",
    "audio_question": "Which country is mentioned in this audio? Answer with one word.",
}


def write_test_clip(folder: Path) -> np.ndarray:
  """The utterance as float32 PCM in [-1, 1], also saved as WAV."""
  path = hf_hub_download(SPEECH_REPO, SPEECH_FILE, repo_type="dataset",
                         revision=SPEECH_REVISION)
  (row,) = [r for r in pq.read_table(path).to_pylist()
            if r["id"] == SPEECH_ID]
  pcm, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16")
  # A clip of whole audio tokens: LiteRT-LM and this script then count the
  # same tokens. The encoder takes rows after the last non-zero sample for
  # padding, so the last row must have one.
  if (rate != audio_ext.SAMPLE_RATE or len(pcm) % SAMPLES_PER_TOKEN
      or not pcm[-audio_ext.HOP:].any()):
    raise ValueError(f"{SPEECH_ID}: {rate} Hz, {len(pcm)} samples")
  folder.mkdir(parents=True, exist_ok=True)
  with wave.open(str(folder / CLIP), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(audio_ext.SAMPLE_RATE)
    w.writeframes(pcm.tobytes())
  return pcm.astype(np.float32) / 32768.0


class _TokenRunner:
  """A runner fed placeholder ids as 0; the embedder's rows put in place."""

  def __init__(self, runner, export, embedder: bool):
    self.runner, self.export, self.embedder = runner, export, embedder

  def get_input_details(self):
    return self.runner.get_input_details()

  def __call__(self, **feeds):
    key = "token_ids" if self.embedder else "input_tokens"
    tokens = feeds[key]
    out = self.runner(**{**feeds, key: np.maximum(tokens, 0)})
    if not self.embedder:
      return out
    emb = out["embeddings"].copy()
    ex = self.export
    for i in np.flatnonzero(tokens[0] == AUDIO_ID):
      emb[0, i] = ex.rows[ex.next_row]
      ex.next_row += 1
    return {**out, "embeddings": emb}


class Export(text.Export):
  """The text recipe's runner with a clip in the prompt."""

  def __init__(self, export_dir: Path, threads: int):
    super().__init__(export_dir, threads)
    self.rows = None

  def runner(self, name: str, signature: str):
    runner = super().runner(name, signature)
    if self.rows is None:
      return runner
    if name == "embedder_direct.tflite":
      return _TokenRunner(runner, self, embedder=True)
    if name == "auxiliary.tflite" and "_mask" in signature:
      return _TokenRunner(runner, self, embedder=False)
    return runner

  def audio_rows(self, pcm: np.ndarray) -> np.ndarray:
    if len(pcm) % SAMPLES_PER_TOKEN:
      raise ValueError(f"a clip of {len(pcm)} samples, not a multiple of"
                       f" {SAMPLES_PER_TOKEN}")
    encoder = self.interpreter("audio_encoder.tflite")
    (sig,) = encoder.get_signature_list()
    window = np.zeros((1, audio_ext.WINDOW_ROWS, audio_ext.HOP), np.float32)
    window[0, :len(pcm) // audio_ext.HOP] = pcm.reshape(-1, audio_ext.HOP)
    (features,) = text.run(encoder.get_signature_runner(sig),
                           audio=window).values()
    adapter = self.interpreter("audio_adapter_fp16.tflite")
    (sig,) = adapter.get_signature_list()
    (rows,) = text.run(adapter.get_signature_runner(sig),
                       features=features).values()
    return rows[0, :len(pcm) // SAMPLES_PER_TOKEN]

  def render_audio(self, question: str, tokens: int) -> list[int]:
    """The ids LiteRT-LM gives one clip, then the question."""
    content = [{"type": "audio"}, {"type": "text", "text": question}]
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(
        ValueError(m))
    rendered = env.from_string(self.template).render(
        messages=[{"role": "user", "content": content}],
        add_generation_prompt=True, bos_token="")
    before, after = rendered.split(audio_ext.AUDIO_TOKEN)
    encode = lambda s: self.tok.encode(s, add_special_tokens=False).ids
    return [self.bos] + encode(before) + [AUDIO_ID] * tokens + encode(after)

  def generate_with_audio(self, ids, pcm, max_steps=text.STEPS):
    self.rows, self.next_row = self.audio_rows(pcm), 0
    try:
      result = self.generate(ids, max_steps=max_steps)
    finally:
      used, self.rows = self.next_row, None
    if used != ids.count(AUDIO_ID):
      raise RuntimeError(f"{used} audio rows used, not {ids.count(AUDIO_ID)}")
    return result


def _cases(ex: Export, pcm, spec):
  """(name, ids, pcm or None, phone prompt) for each reference prompt."""
  tokens = len(pcm) // SAMPLES_PER_TOKEN
  for name, question in QUESTIONS.items():
    yield (name, ex.render_audio(question, tokens), pcm,
           f"[audio:test_audio/{CLIP}]{question}")
  paths = [text.PROMPTS / "arithmetic.txt", text.PROMPTS / "passage.txt"]
  if spec.is_jp:
    paths.append(text.PROMPTS / "jp_qa.txt")
  for path in paths:
    prompt = path.read_text()
    yield path.stem, ex.render(prompt), None, prompt


def _generate(ex, ids, pcm, max_steps=text.STEPS):
  if pcm is None:
    return ex.generate(ids, max_steps=max_steps)
  return ex.generate_with_audio(ids, pcm, max_steps=max_steps)


def reference(args) -> int:
  spec = build_lfm2_5_audio.MODELS[args.slug]
  ex = Export(args.work / "export", args.threads)
  pcm = write_test_clip(args.work / "test_audio")
  (args.work / "prompts").mkdir(exist_ok=True)
  refs = {}
  for name, ids, clip, phone_prompt in _cases(ex, pcm, spec):
    (args.work / "prompts" / f"{name}.txt").write_text(phone_prompt)
    out, gaps, _ = _generate(ex, ids, clip)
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
        f" {sum(g < 0.3 for g in gaps)} steps < 0.3 (min {min(gaps)}):"
        f" {refs[name]['text'][:80]!r}",
        flush=True,
    )
  out_path = args.work / "reference.json"
  out_path.write_text(json.dumps(refs, ensure_ascii=False, indent=2))
  print(f"wrote {out_path}", flush=True)
  return 0


def parity(args) -> int:
  import torch  # pylint: disable=g-import-not-at-top

  torch.set_num_threads(args.threads)
  spec = build_lfm2_5_audio.MODELS[args.slug]
  model_dir = args.model or (args.work / spec.repo_name)
  ex = Export(args.work / "export", args.threads)
  pcm = write_test_clip(args.work / "test_audio")
  pt = audio_ext.Lfm2AudioModel.from_pretrained(str(model_dir))
  embed = pt.get_input_embeddings()

  report = {}
  cases = list(_cases(ex, pcm, spec))
  with torch.no_grad():
    for name, ids, clip, _ in cases[:len(QUESTIONS) + 1]:
      tfl_ids, gaps, tfl_logits = _generate(ex, ids, clip, max_steps=32)
      ids_t = torch.tensor([ids])
      emb = embed(ids_t.clamp(min=0))
      if clip is not None:
        window = torch.zeros(1, audio_ext.WINDOW_ROWS, audio_ext.HOP)
        window[0, :len(clip) // audio_ext.HOP] = torch.from_numpy(
            clip.reshape(-1, audio_ext.HOP))
        rows = pt.model.audio_adapter(pt.model.audio_encoder(window))[0]
        emb[0, ids_t[0] == AUDIO_ID] = rows[:ids.count(AUDIO_ID)]
      pt_out = pt(inputs_embeds=emb, use_cache=True)
      pt_logits = pt_out.logits[0, -1].numpy()
      r = float(np.corrcoef(pt_logits, tfl_logits)[0, 1])
      past = pt_out.past_key_values
      pt_ids = [int(np.argmax(pt_logits))]
      while len(pt_ids) < 32 and pt_ids[-1] not in ex.stop_ids:
        o = pt(input_ids=torch.tensor([[pt_ids[-1]]]), past_key_values=past,
               use_cache=True)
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
                  choices=list(build_lfm2_5_audio.MODELS),
                  help="the checkpoint")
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
