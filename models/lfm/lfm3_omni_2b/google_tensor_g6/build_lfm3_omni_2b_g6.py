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

"""LiquidAI/LFM3-Omni-2B -> one .litertlm bundle for the Google Tensor G6 NPU.

The stages of ../../lfm3_1_7b/google_tensor_g6/build_lfm3_1_7b_g6.py, whose
helpers this script uses, with the vision encoder and adapter of the LFM3-VL-2B
G6 recipe and the audio encoder and adapter of the LFM3-Audio-2B G6 recipe
added. Run it with the README's five folders on PYTHONPATH:

  download  the checkpoint at REVISION into WORK/LFM3-Omni-2B, and the
            LFM3-1.7B G6 recipe's option file into WORK/
  export    the stock HF exporter with that recipe's lfm3_g6_extension.py and
            lfm3_omni_g6_extension.py, task multimodal_lm, int8 weights in the
            decoder and the vision encoder -> WORK/export/
  embedder  that recipe's embedder stage, and the float vision and audio
            adapters with their fully connected weights in 16-bit floats (the
            CPU/GPU recipes' recipe_vision.json and recipe_audio.json)
  compile   the decoder as that recipe compiles it -> WORK/compiled/, the
            vision encoder as the LFM3-VL-2B G6 recipe compiles it
            -> WORK/compiled_vision_encoder/, and the float32 audio encoder as
            the LFM3-Audio-2B G6 recipe compiles it
            -> WORK/compiled_audio_encoder/; run this stage with the Python of
            the environment where the Tensor SDK is installed
  bundle    the ten sections -> WORK/BUNDLE, read back and compared with their
            sources

Usage:
  python build_lfm3_omni_2b_g6.py download export embedder --work out_omni_g6
  <SDK environment>/bin/python build_lfm3_omni_2b_g6.py compile --work out_omni_g6
  python build_lfm3_omni_2b_g6.py bundle --work out_omni_g6
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import build_lfm3_1_7b_g6 as text

MODEL_ID = "LiquidAI/LFM3-Omni-2B"
REVISION = "8a1db8d1217a2d50931d2b2e65038c9b362e2a83"
SOURCE_FILES = [
    "config.json", "generation_config.json", "configuration_lfm3_omni.py",
    "configuration_lfm3.py", "configuration_lfm3_vl.py",
    "configuration_liquid_codec.py", "modeling_lfm3_omni.py",
    "modeling_lfm3.py", "modeling_lfm3_vl.py", "modeling_liquid_codec.py",
    "lfm3_conv.py", "feature_extraction_lfm3_omni.py",
    "image_processing_lfm3_vl.py", "processing_lfm3_omni.py",
    "processing_lfm3_vl.py", "video_processing_lfm3_vl.py",
    "processor_config.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "chat_template.jinja",
]
HERE = Path(__file__).resolve().parent
LFM = HERE.parent.parent
VISION_RECIPE = LFM / "lfm3_vl_2b" / "converted" / "recipe_vision.json"
AUDIO_RECIPE = LFM / "lfm3_audio_2b" / "converted" / "recipe_audio.json"
EXTENSIONS = "lfm3_g6_extension,lfm3_omni_g6_extension"
BUNDLE = "LFM3-Omni-2B_Google_Tensor_G6.litertlm"
EXPORT_FLAGS = [
    *text.EXPORT_FLAGS, "--task=multimodal_lm",
    "--vision_encoder_quantization_recipe=weight_only_wi8_afp32",
]
# The exporter also writes an int8 copy of the audio encoder; the compile
# stage reads its float graph, which --keep_temporary_files keeps, as it does
# the float adapters the embedder stage reads.
EXPORT_FILES = [*text.EXPORT_FILES, "vision_encoder_quantized.tflite",
                "vision_adapter.tflite", "audio_encoder.tflite",
                "audio_adapter.tflite"]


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
                 str(HERE), os.environ.get("PYTHONPATH")])))
  # The exporter loads the checkpoint's image processor and feature
  # extractor, which are remote code, without trust_remote_code, so
  # transformers asks once for each on stdin.
  subprocess.run(
      [sys.executable, "-m", "litert_torch.generative.export_hf",
       f"--model={args.model_dir}", f"--output_dir={args.export_dir}",
       f"--tokenizer_path_override={args.model_dir / 'tokenizer.json'}",
       f"--extension_modules={EXTENSIONS}", *EXPORT_FLAGS],
      env=env, input="y\ny\n", text=True, check=True)
  text.show(*(args.export_dir / f for f in EXPORT_FILES))


def embedder(args):
  from litert_quantizer import quantizer  # pylint: disable=g-import-not-at-top

  text.embedder(args)
  ex = args.export_dir
  for name, recipe in (("vision_adapter", VISION_RECIPE),
                       ("audio_adapter", AUDIO_RECIPE)):
    quantizer.Quantizer(str(ex / f"{name}.tflite"), str(recipe)).quantize(
        ).save(str(ex), f"{name}_fp16")
    text.show(ex / f"{name}_fp16.tflite")


def compile_encoder(args, source, out, **options):
  """aot_compile for TENSOR_G6 of one encoder; stops unless every op is on
  the TPU."""
  from ai_edge_litert.aot import aot_compile as aot_lib  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.vendors.google_tensor import target as gt_target  # pylint: disable=g-import-not-at-top

  result = aot_lib.aot_compile(
      str(args.export_dir / source), output_dir=args.work / out,
      target=[gt_target.Target(gt_target.SocModel.TENSOR_G6)],
      keep_going=False, **options)
  print(result.compilation_report(), flush=True)
  (compiled,) = result.models
  partial = [s for s in compiled.partition_stats.subgraph_stats
             if s.num_ops_offloaded != s.num_total_ops]
  if partial:
    raise SystemExit(f"not every op of {source} runs on the TPU: {partial}")
  text.show(compiled.path)


def compile_model(args):
  for out in ("compiled_vision_encoder", "compiled_audio_encoder"):
    if (args.work / out).exists():
      raise SystemExit(f"{args.work / out} exists; remove it to compile again")
  text.compile_model(args)
  # bfloat16 keeps float32's exponent range for the encoders' activations; the
  # option file goes with the vision encoder, as in the LFM3-VL-2B G6 recipe,
  # not with the audio encoder, as in the LFM3-Audio-2B G6 recipe.
  compile_encoder(args, "vision_encoder_quantized.tflite",
                  "compiled_vision_encoder",
                  google_tensor_truncation_type="bfloat16",
                  google_tensor_extra_options_path=str(args.options_file))
  compile_encoder(args, "audio_encoder.tflite", "compiled_audio_encoder",
                  google_tensor_truncation_type="bfloat16")


def bundle(args):
  from litert_lm_builder.runtime.proto import llm_metadata_pb2  # pylint: disable=g-import-not-at-top

  ex = args.export_dir
  (decoder,) = sorted((args.work / "compiled").glob("*.tflite"))
  (vision,) = sorted((args.work / "compiled_vision_encoder").glob("*.tflite"))
  (audio,) = sorted((args.work / "compiled_audio_encoder").glob("*.tflite"))
  kind = llm_metadata_pb2.LlmMetadata
  text.write_bundle(args.work / BUNDLE, ex, [
      (decoder, kind.TF_LITE_PREFILL_DECODE),
      (ex / "embedder_direct.tflite", kind.TF_LITE_EMBEDDER),
      (vision, kind.TF_LITE_VISION_ENCODER),
      (ex / "vision_adapter_fp16.tflite", kind.TF_LITE_VISION_ADAPTER),
      (audio, kind.TF_LITE_AUDIO_ENCODER_HW),
      (ex / "audio_adapter_fp16.tflite", kind.TF_LITE_AUDIO_ADAPTER),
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
                       " named LFM3-Omni-2B, which tensor names carry (default:"
                       " WORK/LFM3-Omni-2B, downloaded)")
  ap.add_argument("--options", type=Path,
                  help=f"a local copy of {text.OPTIONS_FILE} (default: WORK/,"
                       " downloaded)")
  args = ap.parse_args()
  args.work = args.work.resolve()
  args.model_dir = (args.model or args.work / "LFM3-Omni-2B").resolve()
  args.options_file = (args.options or args.work / text.OPTIONS_FILE).resolve()
  args.export_dir = args.work / "export"
  args.work.mkdir(parents=True, exist_ok=True)
  for stage in args.stages:
    print(f"== {stage}", flush=True)
    STAGES[stage](args)


if __name__ == "__main__":
  main()
