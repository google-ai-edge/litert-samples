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

"""LiquidAI/LFM3-VL-2B -> one .litertlm bundle for the Google Tensor G6 NPU.

The stages of ../../lfm3_1_7b/google_tensor_g6/build_lfm3_1_7b_g6.py, whose
helpers this script uses, with the vision encoder and the adapter added. Run
it with ../converted and ../../lfm3_1_7b/google_tensor_g6 on PYTHONPATH:

  download  the checkpoint at REVISION into WORK/LFM3-VL-2B, and the LFM3-1.7B
            G6 recipe's option file into WORK/
  export    the stock HF exporter with that recipe's lfm3_g6_extension.py and
            lfm3_vl_g6_extension.py, task image_text_to_text, int8 weights in
            the decoder and the vision encoder -> WORK/export/
  embedder  that recipe's embedder stage, and the float adapter with its
            fully connected weights in 16-bit floats (../converted's
            recipe_vision.json) -> WORK/export/vision_adapter_fp16.tflite
  compile   the decoder as that recipe compiles it -> WORK/compiled/, and the
            vision encoder with bfloat16 truncation
            -> WORK/compiled_vision_encoder/; run this stage with the Python of
            the environment where the Tensor SDK is installed
  bundle    the eight sections -> WORK/BUNDLE, read back and compared with
            their sources

Usage:
  python build_lfm3_vl_2b_g6.py download export embedder --work out_vl_g6
  <SDK environment>/bin/python build_lfm3_vl_2b_g6.py compile --work out_vl_g6
  python build_lfm3_vl_2b_g6.py bundle --work out_vl_g6
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import build_lfm3_1_7b_g6 as text

MODEL_ID = "LiquidAI/LFM3-VL-2B"
REVISION = "2c4698d322e04fd09df81e41d9a21dbe88b438ea"
SOURCE_FILES = [
    "config.json", "generation_config.json", "configuration_lfm3_vl.py",
    "configuration_lfm3.py", "modeling_lfm3_vl.py", "modeling_lfm3.py",
    "lfm3_conv.py", "image_processing_lfm3_vl.py", "processing_lfm3_vl.py",
    "video_processing_lfm3_vl.py", "processor_config.json",
    "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    "chat_template.jinja",
]
HERE = Path(__file__).resolve().parent
CPU_GPU_RECIPE = HERE.parent / "converted"
EXTENSIONS = "lfm3_g6_extension,lfm3_vl_g6_extension"
BUNDLE = "LFM3-VL-2B_Google_Tensor_G6.litertlm"
EXPORT_FLAGS = [
    *text.EXPORT_FLAGS, "--task=image_text_to_text",
    "--vision_encoder_quantization_recipe=weight_only_wi8_afp32",
]
EXPORT_FILES = [*text.EXPORT_FILES, "vision_encoder_quantized.tflite",
                "vision_adapter.tflite"]


def download(args):
  from huggingface_hub import hf_hub_download, snapshot_download  # pylint: disable=g-import-not-at-top

  if not args.model:
    snapshot_download(MODEL_ID, revision=REVISION, local_dir=args.model_dir,
                      allow_patterns=SOURCE_FILES)
  if not args.options:
    hf_hub_download(text.OPTIONS_REPO, text.OPTIONS_FILE,
                    revision=text.OPTIONS_REVISION, local_dir=args.work)
  text.show(*(args.model_dir / f for f in SOURCE_FILES), args.options_file)


def export(args):
  text.check_toolchain()
  if args.export_dir.exists():
    raise SystemExit(f"{args.export_dir} exists; remove it to export again")
  # Extensions go in by module name, as tensor names carry it.
  env = dict(os.environ, PYTHONHASHSEED="0", HF_HUB_OFFLINE="1",
             PYTHONPATH=os.pathsep.join(filter(None, [
                 str(HERE), str(Path(text.__file__).parent),
                 str(CPU_GPU_RECIPE), os.environ.get("PYTHONPATH")])))
  # The exporter loads the checkpoint's image processor, which is remote code,
  # without trust_remote_code, so transformers asks once on stdin.
  subprocess.run(
      [sys.executable, "-m", "litert_torch.generative.export_hf",
       f"--model={args.model_dir}", f"--output_dir={args.export_dir}",
       f"--tokenizer_path_override={args.model_dir / 'tokenizer.json'}",
       f"--extension_modules={EXTENSIONS}", *EXPORT_FLAGS],
      env=env, input="y\n", text=True, check=True)
  text.show(*(args.export_dir / f for f in EXPORT_FILES))


def embedder(args):
  from litert_quantizer import quantizer  # pylint: disable=g-import-not-at-top

  text.embedder(args)
  ex = args.export_dir
  quantizer.Quantizer(str(ex / "vision_adapter.tflite"),
                      str(CPU_GPU_RECIPE / "recipe_vision.json")).quantize(
                      ).save(str(ex), "vision_adapter_fp16")
  text.show(ex / "vision_adapter_fp16.tflite")


def compile_model(args):
  from ai_edge_litert.aot import aot_compile as aot_lib  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.vendors.google_tensor import target as gt_target  # pylint: disable=g-import-not-at-top

  out = args.work / "compiled_vision_encoder"
  if out.exists():
    raise SystemExit(f"{out} exists; remove it to compile again")
  text.compile_model(args)
  result = aot_lib.aot_compile(
      str(args.export_dir / "vision_encoder_quantized.tflite"),
      output_dir=out,
      target=[gt_target.Target(gt_target.SocModel.TENSOR_G6)],
      keep_going=False,
      # bfloat16 keeps float32's exponent range for the encoder's activations.
      google_tensor_truncation_type="bfloat16",
      google_tensor_extra_options_path=str(args.options_file),
  )
  print(result.compilation_report(), flush=True)
  (compiled,) = result.models
  partial = [s for s in compiled.partition_stats.subgraph_stats
             if s.num_ops_offloaded != s.num_total_ops]
  if partial:
    raise SystemExit(f"not every op of the vision encoder runs on the TPU:"
                     f" {partial}")
  text.show(compiled.path)


def bundle(args):
  from litert_lm_builder.runtime.proto import llm_metadata_pb2  # pylint: disable=g-import-not-at-top

  ex = args.export_dir
  (decoder,) = sorted((args.work / "compiled").glob("*.tflite"))
  (encoder,) = sorted((args.work / "compiled_vision_encoder").glob("*.tflite"))
  kind = llm_metadata_pb2.LlmMetadata
  text.write_bundle(args.work / BUNDLE, ex, [
      (decoder, kind.TF_LITE_PREFILL_DECODE),
      (ex / "embedder_direct.tflite", kind.TF_LITE_EMBEDDER),
      (encoder, kind.TF_LITE_VISION_ENCODER),
      (ex / "vision_adapter_fp16.tflite", kind.TF_LITE_VISION_ADAPTER),
      (ex / "auxiliary.tflite", kind.TF_LITE_AUX),
  ])


STAGES = {"download": download, "export": export, "embedder": embedder,
          "compile": compile_model, "bundle": bundle}


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("stages", nargs="+", choices=list(STAGES),
                  help="stages to run, in the order given")
  ap.add_argument("--work", type=Path, required=True, help="working directory")
  ap.add_argument("--model", type=Path,
                  help="a local copy of the checkpoint at REVISION in a folder"
                       " named LFM3-VL-2B, which tensor names carry (default:"
                       " WORK/LFM3-VL-2B, downloaded)")
  ap.add_argument("--options", type=Path,
                  help=f"a local copy of {text.OPTIONS_FILE} (default: WORK/,"
                       " downloaded)")
  args = ap.parse_args()
  args.work = args.work.resolve()
  args.model_dir = (args.model or args.work / "LFM3-VL-2B").resolve()
  args.options_file = (args.options or args.work / text.OPTIONS_FILE).resolve()
  args.export_dir = args.work / "export"
  args.work.mkdir(parents=True, exist_ok=True)
  for stage in args.stages:
    print(f"== {stage}", flush=True)
    STAGES[stage](args)


if __name__ == "__main__":
  main()
