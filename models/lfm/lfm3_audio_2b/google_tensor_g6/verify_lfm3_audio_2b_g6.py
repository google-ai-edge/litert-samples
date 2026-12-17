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

"""CPU references for the LFM3-Audio-2B G6 export, and the check of phone replies.

../../lfm3_1_7b/google_tensor_g6/verify_lfm3_1_7b_g6.py with audio (run it
with that folder and ../converted on PYTHONPATH):

  reference: writes a LibriSpeech dev-clean utterance (5.6 s, from
    hf-internal-testing/librispeech_asr_dummy at a pinned revision; LibriSpeech
    is CC BY 4.0) into WORK/test_audio/ as 16 kHz mono 16-bit WAV, asks for
    its transcription and one question about it, then the LFM3-1.7B recipe's
    two prompts. Each runs through WORK/export on the CPU as that recipe's
    reference does; the clip goes through the float32 audio encoder (the
    graph the compile stage reads) and the 16-bit adapter, and its rows take
    the place of `<|audio|>`, one per 8 rows of 160 samples, as LiteRT-LM puts
    them. Writes WORK/reference.json and, for the phone,
    WORK/prompts/<name>.txt with `[audio:test_audio/<file>]` in front of the
    request.

  parity: the first 32 tokens of reference.json for the two audio prompts and
    the arithmetic prompt against greedy decoding of the float32 checkpoint in
    PyTorch, fed by the checkpoint's own feature extractor. Writes
    WORK/pytorch_vs_tflite_parity.json.

  compare: that recipe's compare.

Usage:
  python verify_lfm3_audio_2b_g6.py reference --work out_audio_g6
  python verify_lfm3_audio_2b_g6.py parity --work out_audio_g6
  python verify_lfm3_audio_2b_g6.py compare --work out_audio_g6 --replies replies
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

import lfm3_audio_extension as audio_ext
import verify_lfm3_1_7b_g6 as text

SAMPLES_PER_TOKEN = audio_ext.HOP * 8  # 1,280
# Placeholder id of an audio position; its embedding is replaced.
AUDIO_ID = -1
PARITY_STEPS = 32
SPEECH_REPO = "hf-internal-testing/librispeech_asr_dummy"
SPEECH_REVISION = "5be91486e11a2d616f4ec5db8d3fd248585ac07a"
SPEECH_FILE = "clean/validation-00000-of-00001.parquet"
# "NEAR THE FIRE AND THE ORNAMENTS FRED BROUGHT HOME FROM INDIA ON THE MANTEL
# BOARD": 89,600 samples, 70 audio tokens.
SPEECH_ID = "1272-128104-0010"
CLIP = f"librispeech_{SPEECH_ID}.wav"
QUESTIONS = {
    "audio_transcribe": "Transcribe this audio. Reply with the transcript"
                        " only.",
    "audio_question": "Which country is mentioned in this audio? Answer with"
                      " one word.",
}


def write_test_clip(folder: Path) -> np.ndarray:
  """The utterance as float32 PCM in [-1, 1], also saved as WAV."""
  path = hf_hub_download(SPEECH_REPO, SPEECH_FILE, repo_type="dataset",
                         revision=SPEECH_REVISION)
  (row,) = [r for r in pq.read_table(path).to_pylist()
            if r["id"] == SPEECH_ID]
  pcm, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16")
  # A clip of whole audio tokens whose last row has a sample: LiteRT-LM, the
  # encoder's frame count and the feature extractor then agree on the tokens.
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


class _Runner:
  """A signature runner fed token ids >= 0, with audio rows in the embedder."""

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
      for i in np.flatnonzero(ids[0] == AUDIO_ID):
        emb[0, i] = ex.rows[ex.next_row]
        ex.next_row += 1
      out = {**out, "embeddings": emb}
    return out


class Export(text.Export):
  """The LFM3-1.7B recipe's runner with a clip in the prompt."""

  def __init__(self, export_dir: Path, threads: int):
    super().__init__(export_dir, threads)
    self.rows, self.next_row = None, 0

  def runner(self, name, signature):
    return _Runner(super().runner(name, signature), self)

  def audio_rows(self, pcm: np.ndarray) -> np.ndarray:
    """[tokens, 2048]: the encoder and adapter on one window of PCM rows."""
    window = np.zeros((1, audio_ext.WINDOW_ROWS, audio_ext.HOP), np.float32)
    window[0, :len(pcm) // audio_ext.HOP] = pcm.reshape(-1, audio_ext.HOP)
    encoder = self.interpreter("audio_encoder.tflite")
    (sig,) = encoder.get_signature_list()
    (features,) = text.run(encoder.get_signature_runner(sig),
                           audio=window).values()
    adapter = self.interpreter("audio_adapter_fp16.tflite")
    (sig,) = adapter.get_signature_list()
    (rows,) = text.run(adapter.get_signature_runner(sig),
                       features=features).values()
    return rows[0, :len(pcm) // SAMPLES_PER_TOKEN]

  def render_audio(self, question: str, tokens: int) -> list[int]:
    """The ids LiteRT-LM gives one clip, then the question."""
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(
        ValueError(m))
    content = [{"type": "audio"}, {"type": "text", "text": question}]
    rendered = env.from_string(self.template).render(
        messages=[{"role": "user", "content": content}],
        add_generation_prompt=True, bos_token="")
    before, after = rendered.split("<|audio|>")
    encode = lambda s: self.tok.encode(s, add_special_tokens=False).ids
    return [self.bos] + encode(before) + [AUDIO_ID] * tokens + encode(after)

  def generate_with_audio(self, ids, pcm):
    self.rows, self.next_row = self.audio_rows(pcm), 0
    try:
      result = self.generate(ids)
    finally:
      used, self.rows = self.next_row, None
    if used != ids.count(AUDIO_ID):
      raise RuntimeError(f"{used} audio rows used, not {ids.count(AUDIO_ID)}")
    return result


def _cases(ex: Export, pcm):
  """(name, ids, pcm or None, phone prompt) for each reference prompt."""
  for name, question in QUESTIONS.items():
    yield (name, ex.render_audio(question, len(pcm) // SAMPLES_PER_TOKEN), pcm,
           f"[audio:test_audio/{CLIP}]{question}")
  for path in (text.PROMPTS / "arithmetic.txt", text.PROMPTS / "passage.txt"):
    prompt = path.read_text()
    yield path.stem, ex.render(prompt), None, prompt


def reference(args):
  ex = Export(args.work / "export", args.threads)
  pcm = write_test_clip(args.work / "test_audio")
  (args.work / "prompts").mkdir(exist_ok=True)
  refs = {}
  for name, ids, clip, phone_prompt in _cases(ex, pcm):
    (args.work / "prompts" / f"{name}.txt").write_text(phone_prompt)
    out, gaps = (ex.generate(ids) if clip is None
                 else ex.generate_with_audio(ids, clip))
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

  torch.set_num_threads(args.threads)
  refs = json.loads((args.work / "reference.json").read_text())
  model_dir = str(args.model or args.work / "LFM3-Audio-2B")
  ex = Export(args.work / "export", args.threads)
  pcm = write_test_clip(args.work / "test_audio")
  model = transformers.AutoModelForMultimodalLM.from_pretrained(
      model_dir, dtype=torch.float32, trust_remote_code=True).eval()
  feature_extractor = transformers.AutoFeatureExtractor.from_pretrained(
      model_dir, trust_remote_code=True)
  report = {}
  with torch.no_grad():
    for name, ids, clip, _ in list(_cases(ex, pcm))[:3]:
      inputs = {"input_ids": torch.tensor([[
          model.config.audio_token_id if i == AUDIO_ID else i for i in ids]])}
      if clip is not None:
        # The model stops unless the clip gives one row per placeholder.
        features = feature_extractor(clip, sampling_rate=audio_ext.SAMPLE_RATE,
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
                       " WORK/LFM3-Audio-2B)")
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
