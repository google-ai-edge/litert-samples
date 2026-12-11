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

"""LiquidAI/LFM2.5-VL -> .litertlm bundles for the CPU, Tensor G6 and SM8850.

The stages of ../lfm2_5/build_lfm2_5.py, whose helpers this script uses (run
it with ../lfm2_5 on PYTHONPATH), with the vision encoder and adapter added:

  download  the checkpoint of --slug at its pinned revision into
            WORK/<repo name>, and for --target=tensor_g6 the option file of
            the text recipe
  export    the stock exporter with lfm2_5_vl_extension.py and the text
            recipe's extension for the target, task image_text_to_text.
            --target=cpu: int8, six prefill lengths, cache 2,048
            -> WORK/<repo name>_int8_ekv2048.litertlm (no later stage);
            --target=tensor_g6 or qualcomm_sm8850: int8 weights, split cache,
            prefill 128, cache 2,048 -> WORK/export/ (the same for both NPUs)
  embedder  the text recipe's embedder stage, and the adapter with its
            weights in 16-bit floats -> WORK/export/vision_adapter_fp16.tflite
  compile   ahead-of-time compile of the decoder and the vision encoder for
            --target -> WORK/compiled_<target>/{decoder,vision_encoder}/; run
            this stage with the Python of the environment where the vendor's
            SDK is installed. Stops unless every operator goes to the NPU
  bundle    the eight sections with litert-lm-builder
            -> WORK/<repo name>_<SoC>.litertlm, read back and compared with
            their sources

Usage:
  python build_lfm2_5_vl.py download export --slug lfm2_5_vl_450m --target cpu --work out_vl_450m_cpu
  python build_lfm2_5_vl.py download export embedder --slug lfm2_5_vl_450m --target tensor_g6 --work out_vl_450m
  <SDK environment>/bin/python build_lfm2_5_vl.py compile --slug lfm2_5_vl_450m --target tensor_g6 --work out_vl_450m
  python build_lfm2_5_vl.py bundle --slug lfm2_5_vl_450m --target tensor_g6 --work out_vl_450m
"""

import argparse
import hashlib
import io
import json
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
TEXT_RECIPE = HERE.parent / "lfm2_5"

MODELS = {s.slug: s for s in (
    ModelSpec("lfm2_5_vl_450m", "LiquidAI/LFM2.5-VL-450M",
              "fc6221ca597f3315e4f82fc2df606783267b34ba"),
    ModelSpec("lfm2_5_vl_450m_extract", "LiquidAI/LFM2.5-VL-450M-Extract",
              "7d5a831d8daf814b68020df161b4b026a836564d"),
    ModelSpec("lfm2_5_vl_1_6b", "LiquidAI/LFM2.5-VL-1.6B",
              "919fde3d022e3f90a4716006f993938ee8c2eb97"),
    ModelSpec("lfm2_5_vl_1_6b_extract", "LiquidAI/LFM2.5-VL-1.6B-Extract",
              "21073aa65b326c125ceb07d80fa08900bc2eb0d9"),
    ModelSpec("lfm2_5_vl_3b", "LiquidAI/LFM2.5-VL-3B",
              "35a118d938ce6d123ac2d371649f24a8efb69058", split_compile=True),
)}

# The text recipe's extension for the decoder, this folder's for the vision
# tower.
NPU_EXTENSIONS = "lfm2_5_npu_extension,lfm2_5_vl_extension"
CPU_EXTENSIONS = "lfm2_5_cpu_extension,lfm2_5_vl_extension"
# The exporter loads the image processor (processor_config.json) for
# image_text_to_text.
SOURCE_FILES = [*text.SOURCE_FILES, "processor_config.json"]
NPU_EXPORT_FLAGS = [
    *text.NPU_EXPORT_FLAGS, "--task=image_text_to_text",
    "--vision_encoder_quantization_recipe=weight_only_wi8_afp32",
]
CPU_EXPORT_FLAGS = [
    "--task=image_text_to_text", "--prefill_lengths=1024,256,64,16,4,1",
    "--cache_length=2048", "--quantization_recipe=dynamic_wi8_afp32",
    "--vision_encoder_quantization_recipe=dynamic_wi8_afp32",
    "--apply_gpu_composites=False", "--sampler_top_k=1",
    "--use_jinja_template=True", "--externalize_weights=True",
    "--bundle_litert_lm=True",
]
EXPORT_FILES = [*text.EXPORT_FILES, "vision_encoder_quantized.tflite",
                "vision_adapter.tflite"]
# The adapter runs on the CPU next to the NPU's encoder; float_casting stores
# its fully connected weights in 16-bit floats.
ADAPTER_FP16_RECIPE = [{
    "regex": ".*",
    "operation": "FULLY_CONNECTED",
    "algorithm_key": "float_casting",
    "op_config": {
        "weight_tensor_config": {
            "num_bits": 16, "symmetric": True, "granularity": "TENSORWISE",
            "dtype": "FLOAT",
        },
        "compute_precision": "FLOAT",
        "explicit_dequantize": False,
        "skip_checks": False,
        "min_weight_elements": 0,
    },
}]


def download(args):
  from huggingface_hub import hf_hub_download, snapshot_download  # pylint: disable=g-import-not-at-top

  if not args.model:
    snapshot_download(args.spec.repo_id, revision=args.spec.revision,
                      local_dir=args.model_dir, allow_patterns=SOURCE_FILES)
  files = sorted(p for p in args.model_dir.iterdir() if p.is_file())
  if args.target == "tensor_g6":
    if not args.options:
      hf_hub_download(text.OPTIONS_REPO, text.OPTIONS_FILE,
                      revision=text.OPTIONS_REVISION, local_dir=args.work)
    files.append(args.options_file)
  show(*files)


def export(args):
  # Extensions go in by module name, as tensor names carry it; offline, as
  # the checkpoint is local.
  env = dict(os.environ, PYTHONHASHSEED="0", HF_HUB_OFFLINE="1",
             PYTHONPATH=os.pathsep.join(filter(None, [
                 str(HERE), str(TEXT_RECIPE), os.environ.get("PYTHONPATH")])))
  base = [sys.executable, "-m", "litert_torch.generative.export_hf",
          f"--model={args.model_dir}",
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
  # The float graphs other than the adapter's, and the uncompiled bundle.
  for stale in ("model.tflite", "embedder.tflite", "vision_encoder.tflite",
                "model.litertlm"):
    (args.export_dir / stale).unlink(missing_ok=True)
  show(*(args.export_dir / f for f in EXPORT_FILES))


def embedder(args):
  from litert_quantizer import quantizer  # pylint: disable=g-import-not-at-top

  text.embedder(args)
  ex = args.export_dir
  recipe = ex / "vision_adapter_fp16_recipe.json"
  recipe.write_text(json.dumps(ADAPTER_FP16_RECIPE, indent=2))
  quantizer.Quantizer(str(ex / "vision_adapter.tflite"), str(recipe)).quantize(
  ).save(str(ex), "vision_adapter_fp16")
  show(ex / "vision_adapter_fp16.tflite")


def _compile_g6(src, out_dir, truncation, options_file):
  from ai_edge_litert.aot import aot_compile as aot_lib  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.vendors.google_tensor import target as gt_target  # pylint: disable=g-import-not-at-top

  result = aot_lib.aot_compile(
      str(src), output_dir=out_dir,
      target=[gt_target.Target(gt_target.SocModel.TENSOR_G6)],
      keep_going=False, google_tensor_truncation_type=truncation,
      google_tensor_extra_options_path=str(options_file))
  print(result.compilation_report(), flush=True)
  (compiled,) = result.models
  text._offloaded_or_exit(compiled.partition_stats, "Tensor G6")  # pylint: disable=protected-access
  text.check_compiled_model(Path(compiled.path))
  return Path(compiled.path)


def _compile_sm8850(src, out):
  import ai_edge_litert_sdk_qualcomm as sdk  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core import aot_types  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core import common  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core.apply_plugin import ApplyPlugin  # pylint: disable=g-import-not-at-top

  plugin = common.get_resource(
      Path("vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so"))
  with tempfile.TemporaryDirectory() as td:
    fused = Path(td) / "fc_int8.tflite"
    text._fuse_fc_dequantize(src, fused)  # pylint: disable=protected-access
    out_model = aot_types.Model.create_from_path(out)
    ApplyPlugin(experimental_capture_stderr=True)(
        input_model=aot_types.Model.create_from_path(fused),
        output_model=out_model, soc_manufacturer="Qualcomm",
        soc_model="SM8850", libs=str(plugin.parent),
        sdk_libs_path=str(sdk.path_to_sdk_libs()),
        qualcomm_optimization_level="O3", qualcomm_log_level="off",
        qualcomm_enable_weight_sharing="true", qualcomm_vtcm_size=4)
  text._offloaded_or_exit(out_model.partition_stats, "SM8850")  # pylint: disable=protected-access
  text.check_compiled_model(out)
  return out


def compile_model(args):
  if args.target == "cpu":
    raise SystemExit("--target=cpu has no compile stage")
  if args.compiled_dir.exists():
    raise SystemExit(f"{args.compiled_dir} exists; remove it to compile again")
  decoder = args.export_dir / "model_quantized.tflite"
  encoder = args.export_dir / "vision_encoder_quantized.tflite"

  if args.target == "tensor_g6":
    if text.sha256(args.options_file) != text.OPTIONS_SHA256:
      raise SystemExit(f"{args.options_file} is not {text.OPTIONS_FILE} of"
                       f" {text.OPTIONS_REPO} at {text.OPTIONS_REVISION}")

  args.compiled_dir.parent.mkdir(parents=True, exist_ok=True)
  tmp_dir = Path(tempfile.mkdtemp(
      prefix=f".{args.compiled_dir.name}.", dir=args.compiled_dir.parent))
  try:
    dec_dir = tmp_dir / "decoder"
    enc_dir = tmp_dir / "vision_encoder"
    dec_dir.mkdir()
    enc_dir.mkdir()

    if args.target == "tensor_g6":
      # The decoder in 16-bit floats, as the text recipe; the vision encoder
      # with bfloat16 truncation.
      if args.spec.split_compile:
        dec_out = dec_dir / "model_compiled_Tensor_G6.tflite"
        text._compile_g6_per_signature(  # pylint: disable=protected-access
            decoder, dec_out, args.options_file)
        text.check_compiled_model(dec_out)
      else:
        _compile_g6(decoder, dec_dir, "half", args.options_file)
      _compile_g6(encoder, enc_dir, "bfloat16", args.options_file)
    else:
      _compile_sm8850(decoder, dec_dir / "model_compiled_SM8850.tflite")
      _compile_sm8850(encoder, enc_dir / "vision_encoder_compiled_SM8850.tflite")

    tmp_dir.rename(args.compiled_dir)
  except BaseException:
    shutil.rmtree(tmp_dir, ignore_errors=True)
    raise
  show(
      *sorted((args.compiled_dir / "decoder").glob("*.tflite")),
      *sorted((args.compiled_dir / "vision_encoder").glob("*.tflite")),
  )


def bundle(args):
  if args.target == "cpu":
    raise SystemExit("--target=cpu writes its bundle in the export stage")
  dec_files = sorted((args.compiled_dir / "decoder").glob("*.tflite"))
  enc_files = sorted((args.compiled_dir / "vision_encoder").glob("*.tflite"))
  if len(dec_files) != 1:
    raise SystemExit(
        f"{args.compiled_dir / 'decoder'}: expected 1 compiled .tflite, found"
        f" {len(dec_files)}"
    )
  if len(enc_files) != 1:
    raise SystemExit(
        f"{args.compiled_dir / 'vision_encoder'}: expected 1 compiled .tflite,"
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
      (encoder, kind.TF_LITE_VISION_ENCODER),
      (ex / "vision_adapter_fp16.tflite", kind.TF_LITE_VISION_ADAPTER),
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


STAGES = {"download": download, "export": export, "embedder": embedder,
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
