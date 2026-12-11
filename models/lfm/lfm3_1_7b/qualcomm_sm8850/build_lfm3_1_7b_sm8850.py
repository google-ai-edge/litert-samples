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

"""LiquidAI/LFM3-1.7B -> one .litertlm bundle for the Qualcomm SM8850 NPU.

The export of ../google_tensor_g6/build_lfm3_1_7b_g6.py, compiled for SM8850
by the compile stage of ../../lfm2_5/build_lfm2_5.py. Run it with
../google_tensor_g6 and ../../lfm2_5 on PYTHONPATH:

  download  the checkpoint at the G6 recipe's REVISION into WORK/LFM3-1.7B
  export    the G6 recipe's export stage -> WORK/export/
  embedder  the G6 recipe's embedder stage
            -> WORK/export/embedder_direct.tflite
  compile   the LFM2.5 recipe's SM8850 compile: each FULLY_CONNECTED reading
            its int8 weight, then the Qualcomm compiler plugin -> WORK/compiled/;
            run this stage with the Python of the environment where
            ai-edge-litert-sdk-qualcomm is installed
  bundle    the six sections -> WORK/BUNDLE, read back and compared with
            their sources

Usage:
  python build_lfm3_1_7b_sm8850.py download export embedder --work out_sm8850
  <Qualcomm SDK environment>/bin/python build_lfm3_1_7b_sm8850.py compile --work out_sm8850
  python build_lfm3_1_7b_sm8850.py bundle --work out_sm8850
"""

import argparse
from pathlib import Path

import build_lfm2_5 as lfm2_5
import build_lfm3_1_7b_g6 as g6

BUNDLE = "LFM3-1.7B_Qualcomm_SM8850.litertlm"


def download(args):
  from huggingface_hub import snapshot_download  # pylint: disable=g-import-not-at-top

  if not args.model:
    snapshot_download(g6.MODEL_ID, revision=g6.REVISION,
                      local_dir=args.model_dir, allow_patterns=g6.SOURCE_FILES)
  g6.show(*(args.model_dir / f for f in g6.SOURCE_FILES))


def compile_model(args):
  lfm2_5.compile_model(argparse.Namespace(
      target="qualcomm_sm8850", export_dir=args.export_dir,
      compiled_dir=args.work / "compiled"))


def bundle(args):
  from litert_lm_builder.runtime.proto import llm_metadata_pb2  # pylint: disable=g-import-not-at-top

  ex = args.export_dir
  kind = llm_metadata_pb2.LlmMetadata
  g6.write_bundle(args.work / BUNDLE, ex, [
      (args.work / "compiled" / "model_compiled_SM8850.tflite",
       kind.TF_LITE_PREFILL_DECODE),
      (ex / "embedder_direct.tflite", kind.TF_LITE_EMBEDDER),
      (ex / "auxiliary.tflite", kind.TF_LITE_AUX),
  ])


STAGES = {"download": download, "export": g6.export, "embedder": g6.embedder,
          "compile": compile_model, "bundle": bundle}


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("stages", nargs="+", choices=list(STAGES),
                  help="stages to run, in the order given")
  ap.add_argument("--work", type=Path, default=Path("out_sm8850"),
                  help="working directory")
  ap.add_argument("--model", type=Path,
                  help="a local copy of the checkpoint at REVISION in a folder"
                       " named LFM3-1.7B, which every tensor name carries"
                       " (default: WORK/LFM3-1.7B, downloaded)")
  args = ap.parse_args()
  args.work = args.work.resolve()
  args.model_dir = (args.model or args.work / "LFM3-1.7B").resolve()
  args.export_dir = args.work / "export"
  args.work.mkdir(parents=True, exist_ok=True)
  for stage in args.stages:
    print(f"== {stage}", flush=True)
    STAGES[stage](args)


if __name__ == "__main__":
  main()
