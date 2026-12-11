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

"""LiquidAI/LFM2.5 encoders -> .tflite graphs for the CPU, Tensor G6 and SM8850.

Uses the helpers of ../lfm2_5/build_lfm2_5.py (run it with ../lfm2_5 on
PYTHONPATH):

  download  the checkpoint of --slug at its pinned revision into
            WORK/<repo name> (for the spellchecker also its encoder's config.json
            into WORK/<repo name>/encoder/), and for --target=tensor_g6 the
            text recipe's option file
  export    the token embedder and the core (lfm2_5_encoder_npu.py) at 128
            tokens, int8 weights (weight_only_wi8_afp32); the embedder's
            EMBEDDING_LOOKUP pointed at its int8 table by the text recipe's
            embedder stage -> WORK/export/{embedder_direct,model_quantized}.tflite.
            The CPU runs these two files; there is nothing more to build for it
  compile   the text recipe's compile stage on model_quantized.tflite for
            --target -> WORK/compiled_<target>/; run it with the Python of the
            environment where the vendor's SDK is installed. Stops unless every
            operator goes to the NPU

Usage:
  python build_lfm2_5_encoders.py download export --slug lfm2_5_encoder_230m --target cpu --work out_230m
  <SDK environment>/bin/python build_lfm2_5_encoders.py compile --slug lfm2_5_encoder_230m --target tensor_g6 --work out_230m
"""

import argparse
import dataclasses
import json
from pathlib import Path
import tempfile

import build_lfm2_5 as text
from build_lfm2_5 import show


@dataclasses.dataclass(frozen=True)
class EncoderSpec(text.ModelSpec):
  task: str = ""
  # The power of two moved from the final norm into the head.
  head_scale: float = 8.0


MODELS = {s.slug: s for s in (
    EncoderSpec("lfm2_5_embedding_350m", "LiquidAI/LFM2.5-Embedding-350M",
                "f35ae2c91d687658dbf1f2b449382f0b019b9808",
                task="embedding", head_scale=4.0),
    EncoderSpec("lfm2_5_colbert_350m", "LiquidAI/LFM2.5-ColBERT-350M",
                "9772bdf797255d8693b83e84aa98e9b2d36dd0be",
                task="colbert", head_scale=4.0),
    EncoderSpec("lfm2_5_encoder_230m", "LiquidAI/LFM2.5-Encoder-230M",
                "0b649ad0c684378b03d4d8304f7577a662ab89bc", task="mlm"),
    EncoderSpec("lfm2_5_encoder_350m", "LiquidAI/LFM2.5-Encoder-350M",
                "b886781f7c6f10ca9b7096e21b83e30a073c2f39", task="mlm"),
    EncoderSpec("lfm2_5_encoder_350m_diffusion",
                "LiquidAI/LFM2.5-Encoder-350M-Diffusion",
                "5bb1c16fd5980ac2b4f7afcde762856aebd8ca0a", task="diffusion"),
    EncoderSpec("lfm2_5_encoder_350m_pii_detector",
                "LiquidAI/LFM2.5-Encoder-350M-PII-Detector",
                "b8c9cf3d2d6ae52501b35a27ba46f271449c9ce2",
                task="pii", head_scale=4.0),
    EncoderSpec("lfm2_5_encoder_350m_policy_linter",
                "LiquidAI/LFM2.5-Encoder-350M-Policy-Linter",
                "2a56cb94a7083a90263ea5270523ccc10e7ce8af",
                task="policy_linter", head_scale=4.0),
    EncoderSpec("lfm2_5_encoder_350m_prompt_router",
                "LiquidAI/LFM2.5-Encoder-350M-Prompt-Router",
                "35ca4a0469f180f1cf05a630df8842fa17ac18e3",
                task="prompt_router", head_scale=4.0),
    EncoderSpec("lfm2_5_encoder_350m_spellchecker",
                "LiquidAI/LFM2.5-Encoder-350M-Spellchecker",
                "4e2f724c10985e9ec90f34189c22be5d5f2e41e0", task="spellchecker"),
)}
# The spellchecker's config.json names this encoder as its backbone.
SPELLCHECKER_ENCODER = MODELS["lfm2_5_encoder_350m"]

SOURCE_FILES = [
    "config.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
    "config_sentence_transformers.json", "1_Dense/*", "label_schema.json",
]


def download(args):
  from huggingface_hub import hf_hub_download, snapshot_download  # pylint: disable=g-import-not-at-top

  if not args.model:
    snapshot_download(args.spec.repo_id, revision=args.spec.revision,
                      local_dir=args.model_dir, allow_patterns=SOURCE_FILES)
  if args.spec.task == "spellchecker":
    cfg = json.loads((args.model_dir / "config.json").read_text())
    if cfg["encoder_name"] != SPELLCHECKER_ENCODER.repo_id:
      raise SystemExit(f"encoder_name is {cfg['encoder_name']}, expected"
                       f" {SPELLCHECKER_ENCODER.repo_id}")
    hf_hub_download(SPELLCHECKER_ENCODER.repo_id, "config.json",
                    revision=SPELLCHECKER_ENCODER.revision,
                    local_dir=args.model_dir / "encoder")
  files = sorted(p for p in args.model_dir.rglob("*")
                 if p.is_file() and ".cache" not in p.parts)
  if args.target == "tensor_g6":
    if not args.options:
      hf_hub_download(text.OPTIONS_REPO, text.OPTIONS_FILE,
                      revision=text.OPTIONS_REVISION, local_dir=args.work)
    files.append(args.options_file)
  show(*files)


def export(args):
  import litert_torch  # pylint: disable=g-import-not-at-top
  from litert_quantizer import quantizer  # pylint: disable=g-import-not-at-top
  from litert_quantizer import recipe  # pylint: disable=g-import-not-at-top
  import torch  # pylint: disable=g-import-not-at-top

  import lfm2_5_encoder_npu as enc  # pylint: disable=g-import-not-at-top

  if args.export_dir.exists():
    raise SystemExit(f"{args.export_dir} exists; remove it to export again")
  ref = enc.ReferenceEncoder(args.spec.task, args.model_dir)
  embedder, core = enc.build_npu_exportables(ref, args.spec.head_scale)
  hidden = ref.backbone.config.hidden_size
  graphs = [
      (embedder, {"token_ids": torch.zeros(1, enc.SEQ_LEN, dtype=torch.int32)},
       "embedder"),
      (core, enc.sample_inputs(args.spec.task, hidden), "model"),
  ]
  args.export_dir.mkdir(parents=True)
  with tempfile.TemporaryDirectory() as td:
    for module, sample, name in graphs:
      f32 = Path(td) / f"{name}.tflite"
      litert_torch.convert(module, sample_kwargs=sample).export(str(f32))
      quantizer.Quantizer(str(f32), recipe.weight_only_wi8_afp32()).quantize(
      ).export_model(str(args.export_dir / f"{name}_quantized.tflite"))
  text.embedder(args)
  show(args.export_dir / "model_quantized.tflite")


STAGES = {"download": download, "export": export,
          "compile": text.compile_model}


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("stages", nargs="+", choices=list(STAGES),
                  help="stages to run, in the order given")
  ap.add_argument("--slug", required=True, choices=list(MODELS),
                  help="the checkpoint")
  ap.add_argument("--target", required=True,
                  choices=["cpu", *text.BUNDLE_SUFFIX],
                  help="what to build for")
  ap.add_argument("--work", type=Path, required=True,
                  help="working directory")
  ap.add_argument("--model", type=Path,
                  help="a local copy of the checkpoint at its pinned revision"
                       " (default: WORK/<repo name>, downloaded)")
  ap.add_argument("--options", type=Path,
                  help=f"a local copy of {text.OPTIONS_FILE} (default: WORK/,"
                       " downloaded)")
  args = ap.parse_args()
  args.spec = MODELS[args.slug]
  args.work = args.work.resolve()
  args.model_dir = (args.model or args.work / args.spec.repo_name).resolve()
  args.options_file = (args.options or args.work / text.OPTIONS_FILE).resolve()
  args.export_dir = args.work / "export"
  args.compiled_dir = args.work / f"compiled_{args.target}"
  args.work.mkdir(parents=True, exist_ok=True)
  for stage in args.stages:
    print(f"== {args.slug} {args.target} {stage}", flush=True)
    STAGES[stage](args)


if __name__ == "__main__":
  main()
