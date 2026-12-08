#!/usr/bin/env python3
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

"""CPU references for an LFM2.5 NPU export, and the check of phone replies.

A bundle is checked by its replies: the phone's reply to each prompt must be
the text the uncompiled export gives on the CPU.

  reference: each prompt through WORK/export on the CPU (XNNPACK through
    ai_edge_litert's interpreter), greedy, at most 256 tokens, fed as
    LiteRT-LM's NPU executor feeds the bundle: the bundle's chat template and
    start token, prefill calls of 128 slots, the last prompt token held back
    for the first decode step, and the auxiliary model's RoPE, masks and cache
    updates. prompts/jp_qa.txt only for the JP models; base models also get two
    plain continuations. Writes WORK/reference.json.

  parity: the export's first-step logits and 32 greedy tokens against the
    float32 checkpoint in PyTorch. Writes WORK/pytorch_vs_tflite_parity.json.

  compare: each <name>.txt in --replies (what the LiteRT-LM CLI printed) against
    WORK/reference.json, with the CLI's [thought] markers and the <think> tags
    taken out. On a difference it prints both texts there and how far apart
    the CPU's two best tokens were at that step: under about 0.3, 16-bit floats
    can pick the other token.

Usage:
  python verify_lfm2_5.py reference --slug lfm2_5_230m --work out_230m
  python verify_lfm2_5.py parity --slug lfm2_5_230m --work out_230m
  python verify_lfm2_5.py compare --slug lfm2_5_230m --work out_230m --replies replies
"""

import argparse
import functools
import json
from pathlib import Path
import sys

from ai_edge_litert import interpreter as interpreter_lib
import jinja2
from litert_lm_builder.runtime.proto import llm_metadata_pb2
import numpy as np
import tokenizers

import build_lfm2_5

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts"
STEPS = 256  # the phone run's --max_output_tokens
CACHE_LEN = 2048  # build_lfm2_5.py's --cache_length
BASE_CONT_STEPS = 64

BASE_CONTINUATION_PROMPTS = {
    "base_capital": "The capital of France is Paris. The capital of Japan is",
    "base_math": "2 + 2 = 4\n3 + 5 = 8\n17 + 25 =",
}


@functools.cache
def interpreter(path: Path, threads: int):
  return interpreter_lib.Interpreter(model_path=str(path), num_threads=threads)


def run(runner, **feeds):
  want = runner.get_input_details()
  return runner(**{
      k: np.asarray(v, dtype=want[k]["dtype"]).reshape(want[k]["shape"])
      for k, v in feeds.items()
      if k in want
  })


class Export:
  """Uncompiled split-cache export runner matching LiteRT-LM's NPU executor."""

  def __init__(self, export_dir: Path, threads: int):
    self.dir, self.threads = export_dir, threads
    self.tok = tokenizers.Tokenizer.from_file(str(export_dir / "tokenizer.json"))
    meta = llm_metadata_pb2.LlmMetadata()
    meta.ParseFromString((export_dir / "llm_metadata.pb").read_bytes())
    self.template = meta.jinja_prompt_template
    if meta.start_token.HasField("token_str"):
      self.bos = self.tok.token_to_id(meta.start_token.token_str)
    else:
      self.bos = int(meta.start_token.token_ids.ids[0])
    self.stop_ids = {i for s in meta.stop_tokens for i in s.token_ids.ids}
    sigs = self.interpreter("model_quantized.tflite").get_signature_list()
    self.t = int(next(s for s in sigs if s.startswith("prefill_"))[8:])

  def interpreter(self, name: str):
    return interpreter(self.dir / name, self.threads)

  def runner(self, name: str, signature: str):
    return self.interpreter(name).get_signature_runner(signature)

  def render(self, prompt: str) -> list[int]:
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(
        ValueError(m)
    )
    tpl = env.from_string(self.template)
    text_str = tpl.render(
        messages=[{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        bos_token="",
    )
    text_litert = tpl.render(
        messages=[
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ],
        add_generation_prompt=True,
        bos_token="",
    )
    if text_str != text_litert:
      raise RuntimeError("the chat template renders a list of content parts,"
                         " as LiteRT-LM passes it, unlike the same string")
    return [self.bos] + self.tok.encode(text_str, add_special_tokens=False).ids

  def encode_raw(self, text: str) -> list[int]:
    return [self.bos] + self.tok.encode(text, add_special_tokens=False).ids

  def generate(self, ids: list[int], max_steps: int = STEPS):
    t = self.t
    prefill = self.runner("model_quantized.tflite", f"prefill_{t}")
    decode = self.runner("model_quantized.tflite", "decode")
    cache = {
        k: np.zeros(v["shape"], v["dtype"])
        for k, v in prefill.get_input_details().items()
        if k.startswith("kv_cache")
    }

    def call(main, tokens, positions, valid, time_step):
      n = len(tokens)
      pre, sfx = ("prefill", f"_{n}") if n > 1 else ("decode", "")
      feeds = dict(cache)
      feeds.update(
          run(
              self.runner("embedder_direct.tflite", f"{pre}_embedder{sfx}"),
              token_ids=tokens[None],
          )
      )
      feeds.update(
          run(
              self.runner("auxiliary.tflite", f"{pre}_rope{sfx}"),
              input_pos=positions,
          )
      )
      feeds.update(
          run(
              self.runner("auxiliary.tflite", f"{pre}_mask{sfx}"),
              input_tokens=tokens[None],
              time_step=np.int32(time_step),
              valid_mask=valid[None],
          )
      )
      outs = run(main, **feeds)
      slices = {k: v for k, v in outs.items() if k.startswith("kv_slice")}
      cache.update(
          run(
              self.runner("auxiliary.tflite", f"{pre}_cache_update{sfx}"),
              **cache,
              **slices,
              input_pos=positions,
              valid_mask=valid[None],
          )
      )
      return outs.get("logits")

    body = ids[:-1]
    bounds = sorted({0, len(body)} | set(range(t - 1, len(body), t)))
    for s, e in zip(bounds, bounds[1:]):
      tokens, positions = np.zeros(t, np.int32), np.zeros(t, np.int32)
      tokens[: e - s], positions[: e - s] = body[s:e], np.arange(s, e)
      call(prefill, tokens, positions, np.arange(t) < e - s, s)

    out, gaps, nxt = [], [], ids[-1]
    step0_logits = None
    upper = min(len(body) + max_steps, CACHE_LEN)
    for pos in range(len(body), upper):
      logits = call(
          decode,
          np.array([nxt], np.int32),
          np.array([pos], np.int32),
          np.array([True]),
          pos,
      )[0, 0]
      if step0_logits is None:
        step0_logits = logits.copy()
      first, second = np.argsort(-logits, kind="stable")[:2]
      nxt = int(first)
      out.append(nxt)
      gaps.append(round(float(logits[first] - logits[second]), 3))
      if nxt in self.stop_ids:
        break
    return out, gaps, step0_logits


def bare(text: str) -> str:
  # The Pixel's libedgetpu_litert.so prints this to stdout, ahead of the reply.
  text = text.removeprefix("SouthBound symbols resolved by 'libedgetpu_litert.so'")
  for mark in (
      "[thought] ",
      "[thought]",
      "[/thought]\n",
      "[/thought]",
      "<think>",
      "</think>",
  ):
    text = text.replace(mark, "", 1)
  return text.strip()


def reference(args) -> int:
  spec = build_lfm2_5.MODELS[args.slug]
  ex = Export(args.work / "export", args.threads)
  refs = {}
  prompt_files = [PROMPTS / "arithmetic.txt", PROMPTS / "passage.txt"]
  if spec.is_jp and (PROMPTS / "jp_qa.txt").exists():
    prompt_files.append(PROMPTS / "jp_qa.txt")

  for path in prompt_files:
    ids = ex.render(path.read_text())
    out, gaps, _ = ex.generate(ids, max_steps=STEPS)
    reply = [i for i in out if i not in ex.stop_ids]
    text = ex.tok.decode(reply, skip_special_tokens=False)
    ends = [
        len(bare(ex.tok.decode(reply[: i + 1], skip_special_tokens=False)))
        for i in range(len(reply))
    ]
    refs[path.stem] = {
        "context_ids": len(ids),
        "ids": out,
        "text": text,
        "gaps": gaps,
        "ends": ends,
    }
    print(
        f"{path.stem}: {len(ids)} prompt ids, {len(out)} tokens,"
        f" {'ends with stop id' if out[-1] in ex.stop_ids else 'no stop id'},"
        f" {sum(g < 0.3 for g in gaps)} steps < 0.3 (min {min(gaps)})",
        flush=True,
    )

  if spec.is_base:
    for name, prompt in BASE_CONTINUATION_PROMPTS.items():
      ids = ex.encode_raw(prompt)
      out, gaps, _ = ex.generate(ids, max_steps=BASE_CONT_STEPS)
      reply = [i for i in out if i not in ex.stop_ids]
      text = ex.tok.decode(reply, skip_special_tokens=False)
      ends = [
          len(bare(ex.tok.decode(reply[: i + 1], skip_special_tokens=False)))
          for i in range(len(reply))
      ]
      refs[name] = {
          "context_ids": len(ids),
          "ids": out,
          "text": text,
          "gaps": gaps,
          "ends": ends,
      }

  out_path = args.work / "reference.json"
  out_path.write_text(json.dumps(refs, ensure_ascii=False, indent=2))
  print(f"wrote {out_path}", flush=True)
  return 0


def parity(args) -> int:
  import torch  # pylint: disable=g-import-not-at-top
  import transformers  # pylint: disable=g-import-not-at-top

  torch.set_num_threads(args.threads)
  spec = build_lfm2_5.MODELS[args.slug]
  model_dir = args.model or (args.work / spec.repo_name)
  ex = Export(args.work / "export", args.threads)
  pt_model = transformers.AutoModelForCausalLM.from_pretrained(
      str(model_dir), dtype=torch.float32
  ).eval()

  report = {}
  with torch.no_grad():
    for path in (PROMPTS / "arithmetic.txt", PROMPTS / "passage.txt"):
      ids = ex.render(path.read_text())
      tfl_ids, gaps, tfl_logits = ex.generate(ids, max_steps=32)
      pt_out = pt_model(torch.tensor([ids], dtype=torch.long), use_cache=True)
      pt_logits = pt_out.logits[0, -1].numpy()
      r = float(np.corrcoef(pt_logits, tfl_logits)[0, 1])
      past = pt_out.past_key_values
      pt_ids = [int(np.argmax(pt_logits))]
      for _ in range(31):
        if pt_ids[-1] in ex.stop_ids:
          break
        o = pt_model(
            torch.tensor([[pt_ids[-1]]], dtype=torch.long),
            past_key_values=past,
            use_cache=True,
        )
        past = o.past_key_values
        pt_ids.append(int(np.argmax(o.logits[0, -1].numpy())))
      first_diff = next(
          (i for i, (a, b) in enumerate(zip(pt_ids, tfl_ids)) if a != b), None
      )
      report[path.stem] = {
          "step0_pearson_r": round(r, 6),
          "exact_match": first_diff is None,
          "first_diff_step": first_diff,
          "tflite_gap_at_diff": gaps[first_diff] if first_diff is not None else None,
      }
      print(f"[parity {path.stem}] r={r:.6f}, exact={first_diff is None}", flush=True)

  out_path = args.work / "pytorch_vs_tflite_parity.json"
  out_path.write_text(json.dumps(report, indent=2))
  print(f"wrote {out_path}", flush=True)
  return 0


def compare(args) -> int:
  refs = json.loads((args.work / "reference.json").read_text())
  equal = 0
  seen = 0
  for name, ref in refs.items():
    path = args.replies / f"{name}.txt"
    if not path.exists():
      print(f"{name}: no {path}")
      continue
    seen += 1
    want, got = bare(ref["text"]), bare(path.read_text(errors="replace"))
    if want == got:
      equal += 1
      print(f"{name}: EQUAL ({len(want)} characters)")
      continue
    n = next(
        (i for i, (a, b) in enumerate(zip(want, got)) if a != b),
        min(len(want), len(got)),
    )
    step = next(
        (i for i, end in enumerate(ref["ends"]) if end > n),
        len(ref["ends"]) - 1,
    )
    print(
        f"{name}: DIFFERENT from character {n} (CPU {len(want)}, phone"
        f" {len(got)}), at step {step}, where CPU top-2 gap ="
        f" {ref['gaps'][step]}"
    )
    print(f"  CPU:   {want[max(0, n - 60):n + 60]!r}")
    print(f"  phone: {got[max(0, n - 60):n + 60]!r}")
  print(f"equal {equal} of {seen} present")
  return 0 if seen > 0 and equal == seen else 1


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("mode", choices=["reference", "parity", "compare"])
  ap.add_argument("--slug", required=True, choices=list(build_lfm2_5.MODELS),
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
    return compare(args)
  return {"reference": reference, "parity": parity}[args.mode](args)


if __name__ == "__main__":
  sys.exit(main())
