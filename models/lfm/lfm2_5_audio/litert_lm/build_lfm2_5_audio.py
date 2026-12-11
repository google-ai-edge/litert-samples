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

"""LiquidAI/LFM2.5-Audio -> .litertlm bundles for the CPU, Tensor G6 and SM8850.

The stages of ../../lfm2_5/build_lfm2_5.py, whose helpers this script uses (run
it with ../../lfm2_5 on PYTHONPATH), with the audio encoder and adapter added:

  download  the checkpoint of --slug at its pinned revision into
            WORK/<repo name>, and for --target=tensor_g6 the option file of
            the text recipe
  export    the stock exporter with lfm2_5_audio_extension.py and the text
            recipe's extension for the target, task multimodal_lm.
            --target=cpu: int8, six prefill lengths, cache 2,048, the audio
            encoder's fully connected weights in 16-bit floats
            -> WORK/<repo name>_int8_ekv2048.litertlm (no later stage);
            --target=tensor_g6 or qualcomm_sm8850: int8 weights, split cache,
            prefill 128, cache 2,048 -> WORK/export/ (the same for both NPUs)
  embedder  the text recipe's embedder stage, and the adapter with its
            weights in 16-bit floats -> WORK/export/audio_adapter_fp16.tflite
  compile   ahead-of-time compile of the decoder and the float32 audio
            encoder for --target -> WORK/compiled_<target>/{decoder,
            audio_encoder}/; run this stage with the Python of the environment
            where the vendor's SDK is installed. Stops unless every operator
            goes to the NPU
  bundle    the eight sections with litert-lm-builder
            -> WORK/<repo name>_<SoC>.litertlm, read back and compared with
            their sources

Usage:
  python build_lfm2_5_audio.py download export --slug lfm2_5_audio_1_5b --target cpu --work out_audio_cpu
  python build_lfm2_5_audio.py download export embedder --slug lfm2_5_audio_1_5b --target tensor_g6 --work out_audio
  <SDK environment>/bin/python build_lfm2_5_audio.py compile --slug lfm2_5_audio_1_5b --target tensor_g6 --work out_audio
  python build_lfm2_5_audio.py bundle --slug lfm2_5_audio_1_5b --target tensor_g6 --work out_audio
"""

import argparse
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zlib

import build_lfm2_5 as text
from build_lfm2_5 import ModelSpec
from build_lfm2_5 import show

HERE = Path(__file__).resolve().parent
TEXT_RECIPE = HERE.parents[1] / "lfm2_5"
# Fully connected weights in 16-bit floats (litert-quantizer's float_casting):
# the audio encoder of the CPU bundle, and the adapter, which runs on the CPU
# next to the NPU's encoder.
FP16_RECIPE = HERE / "recipe_fp16.json"

MODELS = {s.slug: s for s in (
    ModelSpec("lfm2_5_audio_1_5b", "LiquidAI/LFM2.5-Audio-1.5B",
              "95d7e5a0ca706151aa7b7989275a902007a04cbe"),
    ModelSpec("lfm2_5_audio_1_5b_jp", "LiquidAI/LFM2.5-Audio-1.5B-JP",
              "6c34b4d590f80563f8cb2939c2ebd7686d952394", is_jp=True),
)}

# The text recipe's extension for the decoder, this folder's for the rest.
NPU_EXTENSIONS = "lfm2_5_npu_extension,lfm2_5_audio_extension"
CPU_EXTENSIONS = "lfm2_5_cpu_extension,lfm2_5_audio_extension"
AUDIO_FLAGS = ["--task=multimodal_lm", "--export_vision_encoder=False"]
NPU_EXPORT_FLAGS = [*text.NPU_EXPORT_FLAGS, *AUDIO_FLAGS]
CPU_EXPORT_FLAGS = [
    *AUDIO_FLAGS, "--prefill_lengths=1024,256,64,16,4,1",
    "--cache_length=2048", "--quantization_recipe=dynamic_wi8_afp32",
    f"--audio_encoder_quantization_recipe={FP16_RECIPE}",
    "--apply_gpu_composites=False", "--sampler_top_k=1",
    "--use_jinja_template=True", "--externalize_weights=True",
    "--bundle_litert_lm=True",
]
EXPORT_FILES = [*text.EXPORT_FILES, "audio_encoder.tflite",
                "audio_adapter.tflite"]
# The stock exporter's command line. For an audio export it loads the
# checkpoint's feature extractor, which LFM2.5-Audio does not ship
# (no preprocessor_config.json); nothing reads it, as the audio encoder
# computes its log-mel in the graph, so a placeholder stands in.
_EXPORT = (
    "import transformers\n"
    "from litert_torch.generative.export_hf import export_main\n"
    "transformers.AutoFeatureExtractor.from_pretrained = (\n"
    "    lambda *args, **kwargs: object())\n"
    "export_main.main()\n"
)


def export(args):
  # Extensions go in by module name, as tensor names carry it; offline, as
  # the checkpoint is local.
  env = dict(os.environ, PYTHONHASHSEED="0", HF_HUB_OFFLINE="1",
             PYTHONPATH=os.pathsep.join(filter(None, [
                 str(HERE), str(TEXT_RECIPE), os.environ.get("PYTHONPATH")])))
  base = [sys.executable, "-c", _EXPORT, f"--model={args.model_dir}",
          f"--tokenizer_path_override={args.model_dir / 'tokenizer.json'}"]
  if args.target == "cpu":
    tmp = args.work / "cpu_export.work"
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run([*base, f"--output_dir={tmp}",
                    f"--extension_modules={CPU_EXTENSIONS}",
                    *CPU_EXPORT_FLAGS], env=env, check=True)
    out = args.work / f"{args.spec.repo_name}_int8_ekv2048.litertlm"
    (tmp / "model.litertlm").replace(out)
    shutil.rmtree(tmp)
    show(out)
    return

  text.check_toolchain()
  if args.export_dir.exists():
    raise SystemExit(f"{args.export_dir} exists; remove it to export again")
  subprocess.run([*base, f"--output_dir={args.export_dir}",
                  f"--extension_modules={NPU_EXTENSIONS}",
                  *NPU_EXPORT_FLAGS], env=env, check=True)
  # The float decoder and embedder, the int8 audio graphs and the uncompiled
  # bundle. The float audio graphs stay: the later stages read them.
  for stale in ("model.tflite", "embedder.tflite",
                "audio_encoder_quantized.tflite",
                "audio_adapter_quantized.tflite", "model.litertlm"):
    (args.export_dir / stale).unlink(missing_ok=True)
  show(*(args.export_dir / f for f in EXPORT_FILES))


def embedder(args):
  from litert_quantizer import quantizer  # pylint: disable=g-import-not-at-top

  text.embedder(args)
  ex = args.export_dir
  quantizer.Quantizer(str(ex / "audio_adapter.tflite"), str(FP16_RECIPE)
                      ).quantize().save(str(ex), "audio_adapter_fp16")
  show(ex / "audio_adapter_fp16.tflite")


def compile_model(args):
  if args.target == "cpu":
    raise SystemExit("--target=cpu has no compile stage")
  if args.compiled_dir.exists():
    raise SystemExit(f"{args.compiled_dir} exists; remove it to compile again")
  decoder = args.export_dir / "model_quantized.tflite"
  # The float32 encoder, which each NPU runs in 16-bit floats: the DFT and
  # mel matrices keep their full width instead of int8.
  encoder = args.export_dir / "audio_encoder.tflite"

  if args.target == "tensor_g6":
    if text.sha256(args.options_file) != text.OPTIONS_SHA256:
      raise SystemExit(f"{args.options_file} is not {text.OPTIONS_FILE} of"
                       f" {text.OPTIONS_REPO} at {text.OPTIONS_REVISION}")

  args.compiled_dir.parent.mkdir(parents=True, exist_ok=True)
  tmp_dir = Path(tempfile.mkdtemp(
      prefix=f".{args.compiled_dir.name}.", dir=args.compiled_dir.parent))
  try:
    dec_dir = tmp_dir / "decoder"
    enc_dir = tmp_dir / "audio_encoder"
    dec_dir.mkdir()
    enc_dir.mkdir()

    if args.target == "tensor_g6":
      from ai_edge_litert.aot import aot_compile as aot_lib  # pylint: disable=g-import-not-at-top
      from ai_edge_litert.aot.vendors.google_tensor import target as gt_target  # pylint: disable=g-import-not-at-top

      # The decoder as the text recipe compiles it; the encoder with 16-bit
      # floats too, without the decoder's option file.
      for src, out_dir, extra in (
          (decoder, dec_dir, {"google_tensor_truncation_type": "half",
                              "google_tensor_extra_options_path":
                                  str(args.options_file)}),
          (encoder, enc_dir, {"google_tensor_truncation_type": "half"}),
      ):
        result = aot_lib.aot_compile(
            str(src), output_dir=out_dir,
            target=[gt_target.Target(gt_target.SocModel.TENSOR_G6)],
            keep_going=False, **extra)
        print(result.compilation_report(), flush=True)
        (compiled,) = result.models
        text._offloaded_or_exit(compiled.partition_stats, "Tensor G6")  # pylint: disable=protected-access
        text.check_compiled_model(Path(compiled.path))
    else:
      import ai_edge_litert_sdk_qualcomm as sdk  # pylint: disable=g-import-not-at-top
      from ai_edge_litert.aot.core import aot_types  # pylint: disable=g-import-not-at-top
      from ai_edge_litert.aot.core import common  # pylint: disable=g-import-not-at-top
      from ai_edge_litert.aot.core.apply_plugin import ApplyPlugin  # pylint: disable=g-import-not-at-top

      plugin = common.get_resource(
          Path("vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so"))
      with tempfile.TemporaryDirectory() as td:
        # The decoder as the text recipe: each FULLY_CONNECTED on its int8 weight.
        fused = Path(td) / "model_fc_int8.tflite"
        text._fuse_fc_dequantize(decoder, fused)  # pylint: disable=protected-access
        for src, out in (
            (fused, dec_dir / "model_compiled_SM8850.tflite"),
            (encoder, enc_dir / "audio_encoder_compiled_SM8850.tflite"),
        ):
          out_model = aot_types.Model.create_from_path(out)
          ApplyPlugin(experimental_capture_stderr=True)(
              input_model=aot_types.Model.create_from_path(src),
              output_model=out_model, soc_manufacturer="Qualcomm",
              soc_model="SM8850", libs=str(plugin.parent),
              sdk_libs_path=str(sdk.path_to_sdk_libs()),
              qualcomm_optimization_level="O3", qualcomm_log_level="off",
              qualcomm_enable_weight_sharing="true", qualcomm_vtcm_size=4)
          text._offloaded_or_exit(out_model.partition_stats, "SM8850")  # pylint: disable=protected-access
          text.check_compiled_model(out)

    tmp_dir.rename(args.compiled_dir)
  except BaseException:
    shutil.rmtree(tmp_dir, ignore_errors=True)
    raise
  show(
      *sorted((args.compiled_dir / "decoder").glob("*.tflite")),
      *sorted((args.compiled_dir / "audio_encoder").glob("*.tflite")),
  )


def bundle(args):
  if args.target == "cpu":
    raise SystemExit("--target=cpu writes its bundle in the export stage")
  dec_files = sorted((args.compiled_dir / "decoder").glob("*.tflite"))
  enc_files = sorted((args.compiled_dir / "audio_encoder").glob("*.tflite"))
  if len(dec_files) != 1:
    raise SystemExit(
        f"{args.compiled_dir / 'decoder'}: expected 1 compiled .tflite, found"
        f" {len(dec_files)}"
    )
  if len(enc_files) != 1:
    raise SystemExit(
        f"{args.compiled_dir / 'audio_encoder'}: expected 1 compiled .tflite,"
        f" found {len(enc_files)}"
    )
  (decoder,) = dec_files
  (encoder,) = enc_files
  text.check_compiled_model(decoder)
  text.check_compiled_model(encoder)

  from litert_lm_builder import litertlm_builder  # pylint: disable=g-import-not-at-top
  from litert_lm_builder import litertlm_peek  # pylint: disable=g-import-not-at-top
  from litert_lm_builder.runtime.proto import llm_metadata_pb2  # pylint: disable=g-import-not-at-top

  ex = args.export_dir
  kind = llm_metadata_pb2.LlmMetadata
  models = [
      (decoder, kind.TF_LITE_PREFILL_DECODE),
      (ex / "embedder_direct.tflite", kind.TF_LITE_EMBEDDER),
      (encoder, kind.TF_LITE_AUDIO_ENCODER_HW),
      (ex / "audio_adapter_fp16.tflite", kind.TF_LITE_AUDIO_ADAPTER),
      (ex / "auxiliary.tflite", kind.TF_LITE_AUX),
  ]
  sources = [ex / "llm_metadata.pb", ex / "executor_metadata.pb",
             ex / "tokenizer.json", *(path for path, _ in models)]
  builder = litertlm_builder.LitertLmFileBuilder()
  builder.add_system_metadata(litertlm_builder.Metadata(
      key="Authors", value="ODML", dtype=litertlm_builder.DType.STRING))
  builder.add_llm_metadata(str(sources[0]))
  builder.add_executor_metadata(str(sources[1]))
  builder.add_hf_tokenizer(str(sources[2]))
  for path, model_kind in models:
    builder.add_tflite_model(str(path), model_kind)
  suffix = text.BUNDLE_SUFFIX[args.target]
  out = args.work / f"{args.spec.repo_name}_{suffix}.litertlm"
  with open(out, "wb") as f:
    builder.build(f, weights_in_model_graph=True)

  header = litertlm_peek.read_litertlm_header(str(out), io.StringIO())
  sections = header.SectionMetadata()
  if sections.ObjectsLength() != len(sources):
    raise SystemExit(f"{out}: {sections.ObjectsLength()} sections, expected"
                     f" {len(sources)}")
  with open(out, "rb") as f:
    for i, source in enumerate(sources):
      section = sections.Objects(i)
      f.seek(section.BeginOffset())
      data = f.read(section.EndOffset() - section.BeginOffset())
      # The tokenizer section is its size (8 bytes, little endian) and zlib.
      got = zlib.decompress(data[8:]) if source.suffix == ".json" else data
      if got != source.read_bytes():
        raise SystemExit(f"{out}: section {i} differs from {source}")
      print(f"[{i}] {len(data):>15,} B  {hashlib.sha256(data).hexdigest()}"
            f"  = {source.name}")
  show(out)


STAGES = {"download": text.download, "export": export, "embedder": embedder,
          "compile": compile_model, "bundle": bundle}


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
