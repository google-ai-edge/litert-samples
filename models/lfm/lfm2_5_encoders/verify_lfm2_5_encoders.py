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

"""Checks an export of build_lfm2_5_encoders.py on the task's test inputs.

  parity     the float32 checkpoint in PyTorch against the export on the CPU
             (embedder_direct.tflite, then model_quantized.tflite)
             -> WORK/pytorch_vs_tflite_parity.json
  reference  the export on the CPU: the core's inputs as .raw files with an
             input list for LiteRT's run_model -> WORK/device_inputs/, and the
             outputs -> WORK/reference.npz
  compare    run_model's outputs (--outputs DIR, which holds Result_<i>/) against
             WORK/reference.npz

Each check compares every output (Pearson r over the rows of real tokens) and
the task's decisions: the top document per query, the predicted token, tag,
rule or route. It exits 1 when one falls short.

Run with ../lfm2_5 on PYTHONPATH, after build_lfm2_5_encoders.py download export.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import build_lfm2_5_encoders as build
import lfm2_5_encoder_npu as enc
import verify_lfm2_5 as text_verify

T = enc.SEQ_LEN
# Least Pearson r of an output against its reference, from the staged checks
# this recipe started from: int8 weights on the CPU, 16-bit floats on an NPU.
MIN_R = {"cpu": 0.998, "tensor_g6": 0.995, "qualcomm_sm8850": 0.995}
# Least share of equal decisions; 1.0 for the tasks not listed. Single tags of
# the tagger heads can flip where the reference's top two are close.
MIN_AGREEMENT = {"pii": 0.98, "spellchecker": 0.95}

QUERIES = [
    ("q_france", "What is the capital of France and which river runs through it?"),
    ("q_mars", "Which planet in our solar system is called the Red Planet?"),
    ("q_japan", "日本の首都はどこですか？"),
    ("q_python", "How does asyncio handle concurrent I/O tasks in Python?"),
    ("q_dna", "Which molecule carries hereditary genetic instructions in cells?"),
]
DOCUMENTS = [
    ("d_paris", "Paris is the capital and most populous city of France, situated along the Seine River in northern France."),
    ("d_berlin", "Berlin is the capital and largest city of Germany, unified in 1990 after the fall of the Berlin Wall."),
    ("d_mars", "Mars, known for its rusty iron-oxide surface, is the fourth planet from the Sun and is called the Red Planet."),
    ("d_jupiter", "Jupiter is the largest planet in the solar system, famous for its Great Red Spot anticyclonic storm."),
    ("d_tokyo", "Tokyo, officially the Tokyo Metropolis, is the capital of Japan and the seat of the Japanese government."),
    ("d_python", "Python's asyncio library runs coroutines on a single-threaded event loop to multiplex non-blocking network I/O."),
    ("d_rust", "Rust enforces memory safety at compile time using ownership and borrowing rules without a garbage collector."),
    ("d_dna", "Deoxyribonucleic acid (DNA) is a double-helix biopolymer carrying genetic instructions for organism development."),
]
MLM_PROMPTS = [
    "The capital of France is {m}.",
    "Pure water boils at 100 degrees {m} at sea level.",
    "Die Hauptstadt von Deutschland ist {m}.",
    "日本の首都は{m}です。",
    "The Earth orbits around the {m} once every year.",
]
DIFFUSION_QUESTIONS = [
    ("What is the capital city of Japan? Answer in one short sentence.", 10),
    ("Name the three primary colors in traditional painting.", 10),
    ("Give one short tip for writing clearer code.", 12),
]
PII_TEXTS = [
    "Email Dr. Laura Schmidt at laura@charite.de or call +49 30 4505 1234.",
    "Patient Robert Miller (DOB 1984-07-19, SSN 123-45-6789) resides at 742 Evergreen Terrace, Chicago.",
    "Wire EUR 12,500 to Maria Garcia at IBAN ES9121000418450200051332.",
    "The quarterly engineering review starts at noon in conference room B.",
]
POLICY_CASES = [
    (["Flag direct mentions of competitor companies.",
      "Flag promises about guaranteed financial returns."],
     "Our product is better than AcmeAI and will guarantee 30% savings."),
    (["Do not provide unauthorized medical prescriptions or dosage advice.",
      "Do not expose customer passwords or secret API keys."],
     "Take 800mg of ibuprofen twice daily and use password hunter2_secret."),
    (["Flag direct mentions of competitor companies.",
      "Flag promises about guaranteed financial returns."],
     "Thank you for contacting customer support; our documentation is online."),
]
ROUTES = ["Coding", "Sales", "Creative writing", "General knowledge",
          "Customer billing support", "Legal & compliance"]
ROUTER_PROMPTS = [
    "Can you help me debug a failing Python unit test in pytest?",
    "We want enterprise pricing for 250 seats and an annual SLA quote.",
    "Write a short atmospheric poem about a lighthouse in winter.",
    "Which tectonic plates meet along the Mid-Atlantic Ridge?",
    "I was charged twice on my November invoice and need a refund.",
]
SPELLCHECKER_TEXTS = [
    "She go to school every day .",
    "I has went to the stor yesterday .",
    "Their are many reason to study hard .",
    "He don't like coffee but he like tea .",
    "The quick brown fox jumps over the lazy dog .",
]


def _case(name, ids, pad_id, rows=None, **extra):
  """A test input: the token ids padded to 128, and the rows to compare."""
  if len(ids) > T:
    raise ValueError(f"{name}: {len(ids)} tokens, more than {T}")
  n = len(ids)
  mask = np.array([[1.0] * n + [0.0] * (T - n)], np.float32)
  return {"name": name,
          "inputs": {"token_ids": np.array([ids + [pad_id] * (T - n)], np.int32),
                     "attention_mask": mask, **extra},
          "rows": list(range(n)) if rows is None else rows}


def _listed(header, items):
  """The checkpoints' prompt "<header>\\n- a\\n- b\\n\\nText:\\n" and each item's span."""
  spans, pos = [], len(header) + 1
  for item in items:
    spans.append((pos + 2, pos + 2 + len(item)))
    pos += 2 + len(item) + 1
  return header + "\n" + "".join(f"- {x}\n" for x in items) + "\nText:\n", spans


def _pool(offsets, spans, slots):
  """[1, slots, 128]: per span, 1 / count on each token that overlaps it."""
  pool = np.zeros((1, slots, T), np.float32)
  for r, (s, e) in enumerate(spans):
    idx = [i for i, (a, b) in enumerate(offsets) if a < e and b > s and a != b]
    pool[0, r, idx] = 1.0 / len(idx)
  return pool


def cases(task, tok, model_dir):
  pad = tok.pad_token_id
  if task == "embedding":
    return ([_case(n, tok.encode("query: " + q), pad) for n, q in QUERIES]
            + [_case(n, tok.encode("document: " + d), pad) for n, d in DOCUMENTS])
  if task == "colbert":
    st = json.loads((model_dir / "config_sentence_transformers.json").read_text())
    qlen = st["query_length"]
    if qlen != enc.COLBERT_QUERY_LEN or st["attend_to_expansion_tokens"]:
      raise SystemExit(f"unexpected ColBERT query settings in {model_dir}")
    out = []
    for n, q in QUERIES:
      # Query expansion: pad tokens up to query_length, not attended to but
      # read by the convolution and scored.
      ids = tok.encode(st["query_prefix"] + q)[:qlen]
      c = _case(n, ids + [pad] * (qlen - len(ids)), pad, rows=list(range(qlen)))
      c["inputs"]["attention_mask"][0, len(ids):] = 0.0
      c["inputs"]["conv_mask"] = np.array([[1.0] * qlen + [0.0] * (T - qlen)],
                                          np.float32)
      out.append(c)
    skip = {tok.convert_tokens_to_ids(w) for w in st["skiplist_words"]}
    for n, d in DOCUMENTS:
      ids = tok.encode(st["document_prefix"] + d)
      c = _case(n, ids, pad, rows=[i for i, t in enumerate(ids) if t not in skip])
      c["inputs"]["conv_mask"] = c["inputs"]["attention_mask"]
      out.append(c)
    return out
  if task == "mlm":
    out = []
    for i, p in enumerate(MLM_PROMPTS):
      ids = tok.encode(p.format(m=tok.mask_token))
      out.append(_case(f"mlm_{i}", ids, pad, rows=[ids.index(tok.mask_token_id)]))
    return out
  if task == "diffusion":
    out = []
    for i, (q, steps) in enumerate(DIFFUSION_QUESTIONS):
      prompt = tok.encode(tok.apply_chat_template(
          [{"role": "user", "content": q}], tokenize=False,
          add_generation_prompt=True), add_special_tokens=False)
      ids = prompt + [tok.mask_token_id] * steps
      out.append(_case(f"diffusion_{i}", ids, pad,
                       rows=list(range(len(prompt), len(ids)))))
    return out
  if task == "pii":
    return [_case(f"pii_{i}", tok.encode(x), pad) for i, x in enumerate(PII_TEXTS)]
  if task == "policy_linter":
    out = []
    for i, (rules, text) in enumerate(POLICY_CASES):
      prefix, spans = _listed("Policy:", rules)
      e = tok(prefix + text, return_offsets_mapping=True)
      rows = [j for j, (a, b) in enumerate(e["offset_mapping"])
              if b > len(prefix) and a != b]
      out.append(_case(f"policy_{i}", e["input_ids"], pad, rows=rows,
                       rule_pool=_pool(e["offset_mapping"], spans, enc.MAX_RULES)))
      out[-1]["rules"] = len(rules)
    return out
  if task == "prompt_router":
    prefix, spans = _listed("Categories:", ROUTES)
    out = []
    for i, text in enumerate(ROUTER_PROMPTS):
      e = tok(prefix + text, return_offsets_mapping=True)
      off = e["offset_mapping"]
      text_span = [(len(prefix), len(prefix) + len(text))]
      out.append(_case(f"route_{i}", e["input_ids"], pad, rows=[0],
                       text_pool=_pool(off, text_span, 1),
                       category_pool=_pool(off, spans, enc.MAX_RULES)))
    return out
  # The tagger's own input: its BOS, then the text without special tokens.
  return [_case(f"spell_{i}", [tok.bos_token_id]
                + tok.encode(x, add_special_tokens=False), pad)
          for i, x in enumerate(SPELLCHECKER_TEXTS)]


def _rows(case, out):
  """The compared part of an output: a per-case vector, or the case's rows."""
  a = np.asarray(out)[0]
  return a[None] if a.ndim == 1 else a[case["rows"]]


def decisions(task, cs, outs):
  """The task's decisions, as a flat list, from each case's outputs."""
  if task in ("embedding", "colbert"):
    key = "embedding" if task == "embedding" else "token_embeddings"
    vec = {c["name"]: _rows(c, o[key]) for c, o in zip(cs, outs)}
    docs = [n for n, _ in DOCUMENTS]

    def score(q, d):
      s = vec[q] @ vec[d].T
      return float(s.sum()) if task == "embedding" else float(s.max(-1).sum())

    return [docs[int(np.argmax([score(q, d) for d in docs]))] for q, _ in QUERIES]
  out = []
  for c, o in zip(cs, outs):
    if task in ("mlm", "diffusion", "pii"):
      out += np.argmax(_rows(c, o["logits"]), -1).tolist()
    elif task == "policy_linter":
      s = _rows(c, o["scores"])[:, :c["rules"]]
      out.append(tuple(np.any(s > 0.0, axis=0).tolist()))
    elif task == "prompt_router":
      out.append(int(np.argmax(o["logits"][0, :len(ROUTES)])))
    else:
      full = np.concatenate([_rows(c, o[k]) for k in
                             ("base_logits", "replace_logits", "append_logits")], -1)
      out += np.argmax(full, -1).tolist()
  return out


def check(task, cs, got, want, min_r):
  """Pearson r of every output and the decisions of `got` against `want`."""
  rs = []
  for c, g, w in zip(cs, got, want):
    if set(g) != set(w):
      raise SystemExit(f"{c['name']}: outputs {sorted(g)}, expected {sorted(w)}")
    for k in w:
      a, b = _rows(c, g[k]).ravel(), _rows(c, w[k]).ravel()
      if not np.isfinite(a).all():
        raise SystemExit(f"{c['name']}/{k}: not finite")
      rs.append(float(np.corrcoef(a.astype(np.float64), b)[0, 1]))
  d_got, d_want = decisions(task, cs, got), decisions(task, cs, want)
  agreement = float(np.mean([x == y for x, y in zip(d_got, d_want)]))
  report = {"min_pearson_r": round(min(rs), 6), "decisions": len(d_want),
            "decision_agreement": round(agreement, 6)}
  report["passed"] = (report["min_pearson_r"] >= min_r
                      and agreement >= MIN_AGREEMENT.get(task, 1.0))
  return report


class CpuExport:
  """The export on LiteRT's CPU: the embedder, then the core."""

  def __init__(self, export_dir):
    self.embedder = text_verify.interpreter(
        export_dir / "embedder_direct.tflite", 4).get_signature_runner()
    self.core = text_verify.interpreter(
        export_dir / "model_quantized.tflite", 4).get_signature_runner()

  def core_inputs(self, inputs):
    emb = self.embedder(token_ids=inputs["token_ids"])["embeddings"]
    return {"embeddings": emb,
            **{k: v for k, v in inputs.items() if k != "token_ids"}}

  def __call__(self, inputs):
    return text_verify.run(self.core, **self.core_inputs(inputs))


def _load(args):
  from transformers import AutoTokenizer  # pylint: disable=g-import-not-at-top

  spec = build.MODELS[args.slug]
  model_dir = (args.model or args.work / spec.repo_name).resolve()
  # The spellchecker's config names remote code; the tokenizer needs none.
  tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
  return spec, model_dir, cases(spec.task, tok, model_dir)


def parity(args):
  import torch  # pylint: disable=g-import-not-at-top

  spec, model_dir, cs = _load(args)
  ref = enc.ReferenceEncoder(spec.task, model_dir)
  with torch.no_grad():
    want = [{k: v.numpy() for k, v in ref(
        torch.from_numpy(c["inputs"]["token_ids"]).long(),
        **{k: torch.from_numpy(v) for k, v in c["inputs"].items()
           if k != "token_ids"}).items()} for c in cs]
  cpu = CpuExport(args.work / "export")
  report = check(spec.task, cs, [cpu(c["inputs"]) for c in cs], want,
                 MIN_R["cpu"])
  return _write(args.work / "pytorch_vs_tflite_parity.json", report)


def reference(args):
  spec, _, cs = _load(args)
  cpu = CpuExport(args.work / "export")
  out_dir = args.work / "device_inputs"
  if out_dir.exists():
    raise SystemExit(f"{out_dir} exists; remove it to write it again")
  lines, ref = [], {}
  for i, c in enumerate(cs):
    (out_dir / str(i)).mkdir(parents=True)
    entries = []
    for name, value in cpu.core_inputs(c["inputs"]).items():
      np.asarray(value, "<f4").tofile(out_dir / str(i) / f"{name}.raw")
      entries.append(f"{name}:=device_inputs/{i}/{name}.raw")
    lines.append(" ".join(entries))
    ref.update({f"{i}/{k}": v for k, v in cpu(c["inputs"]).items()})
  (out_dir / "input_list.txt").write_text("\n".join(lines) + "\n")
  np.savez(args.work / "reference.npz", **ref)
  print(f"{len(cs)} cases ({spec.task}) -> {out_dir}, {args.work / 'reference.npz'}")
  return 0


def read_output(path, shape):
  """A run_model output file as float32 values of `shape`."""
  a = np.fromfile(path, "<f4")
  n = int(np.prod(shape))
  # The Tensor dispatch library gives 64-byte-aligned output buffers and
  # run_model writes the whole buffer (the delegate warns of "contradictory
  # buffer requirements"): accept that size only, with a zero tail.
  padded = -(-n * 4 // 64) * 64 // 4
  if a.size != n and not (a.size == padded and not a[n:].any()):
    raise SystemExit(f"{path}: {a.size} values, expected {n}")
  return a[:n].reshape(shape)


def compare(args):
  spec, _, cs = _load(args)
  ref = np.load(args.work / "reference.npz")
  want, got = [], []
  for i in range(len(cs)):
    w = {k.split("/", 1)[1]: ref[k] for k in ref.files if k.startswith(f"{i}/")}
    want.append(w)
    got.append({k: read_output(args.outputs / f"Result_{i}" / f"{k}.raw",
                               v.shape) for k, v in w.items()})
  report = check(spec.task, cs, got, want, MIN_R[args.target])
  return _write(args.outputs / "compare.json", report)


def _write(path, report):
  path.write_text(json.dumps(report, indent=2) + "\n")
  print(json.dumps(report), "->", path)
  return 0 if report["passed"] else 1


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("check", choices=["parity", "reference", "compare"])
  ap.add_argument("--slug", required=True, choices=list(build.MODELS))
  ap.add_argument("--work", type=Path, required=True,
                  help="the working directory of build_lfm2_5_encoders.py")
  ap.add_argument("--model", type=Path,
                  help="a local copy of the checkpoint (default: WORK/<repo name>)")
  ap.add_argument("--outputs", type=Path,
                  help="compare: run_model's --output_dir, pulled from the phone")
  ap.add_argument("--target", choices=list(MIN_R),
                  help="compare: where the outputs ran")
  args = ap.parse_args()
  if args.check == "compare" and not (args.outputs and args.target):
    ap.error("compare needs --outputs and --target")
  args.work = args.work.resolve()
  return {"parity": parity, "reference": reference, "compare": compare}[
      args.check](args)


if __name__ == "__main__":
  raise SystemExit(main())
