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

"""LiquidAI/LFM3-VL-2B -> one .litertlm bundle for the Qualcomm SM8850 NPU.

The export of ../google_tensor_g6/build_lfm3_vl_2b_g6.py, compiled for SM8850
with the Qualcomm compiler plugin and the int8 FULLY_CONNECTED weight wiring of
../../lfm2_5/build_lfm2_5.py. Run with ../google_tensor_g6, ../converted,
../../lfm3_1_7b/google_tensor_g6 and ../../lfm2_5 on PYTHONPATH:

  download  the checkpoint at the G6 recipe's REVISION into WORK/LFM3-VL-2B
            (no Tensor option file needed)
  export    the G6 recipe's export stage -> WORK/export/
  embedder  the G6 recipe's embedder stage -> WORK/export/embedder_direct.tflite
            and WORK/export/vision_adapter_fp16.tflite
  compile   points each FULLY_CONNECTED at its int8 weight (dropping the
            DEQUANTIZE in front of it) and runs the Qualcomm SM8850 compiler
            plugin on both model_quantized.tflite and
            vision_encoder_quantized.tflite -> WORK/compiled/ and
            WORK/compiled_vision_encoder/; run with the Python where
            ai-edge-litert-sdk-qualcomm is installed
  bundle    the eight sections -> WORK/BUNDLE, read back and compared with
            their sources

Usage:
  python build_lfm3_vl_2b_sm8850.py download export embedder --work out_vl_sm8850
  "$QUALCOMM_SDK_PYTHON" build_lfm3_vl_2b_sm8850.py compile --work out_vl_sm8850
  python build_lfm3_vl_2b_sm8850.py bundle --work out_vl_sm8850
"""

import argparse
from pathlib import Path
import shutil
import tempfile

import build_lfm2_5 as lfm2_5
import build_lfm3_1_7b_g6 as text
import build_lfm3_vl_2b_g6 as g6

BUNDLE = "LFM3-VL-2B_Qualcomm_SM8850.litertlm"

COMPILE_JOBS = (
    ("model_quantized.tflite", "compiled", "model_compiled_SM8850.tflite"),
    (
        "vision_encoder_quantized.tflite",
        "compiled_vision_encoder",
        "vision_encoder_compiled_SM8850.tflite",
    ),
)


def download(args):
  from huggingface_hub import snapshot_download  # pylint: disable=g-import-not-at-top

  if not args.model:
    snapshot_download(
        g6.MODEL_ID,
        revision=g6.REVISION,
        local_dir=args.model_dir,
        allow_patterns=g6.SOURCE_FILES,
    )
  text.show(*(args.model_dir / f for f in g6.SOURCE_FILES))


def _compile_sm8850(src: Path, out: Path) -> None:
  import ai_edge_litert_sdk_qualcomm as sdk  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core import aot_types  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core import common  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core.apply_plugin import ApplyPlugin  # pylint: disable=g-import-not-at-top

  plugin = common.get_resource(
      Path("vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so")
  )
  with tempfile.TemporaryDirectory() as td:
    fused = Path(td) / f"{src.stem}_fc_int8.tflite"
    lfm2_5._fuse_fc_dequantize(src, fused)  # pylint: disable=protected-access
    out_model = aot_types.Model.create_from_path(out)
    ApplyPlugin(experimental_capture_stderr=True)(
        input_model=aot_types.Model.create_from_path(fused),
        output_model=out_model,
        soc_manufacturer="Qualcomm",
        soc_model="SM8850",
        libs=str(plugin.parent),
        sdk_libs_path=str(sdk.path_to_sdk_libs()),
        qualcomm_optimization_level="O3",
        qualcomm_log_level="off",
        qualcomm_enable_weight_sharing="true",
        qualcomm_vtcm_size=0,
    )
  lfm2_5._offloaded_or_exit(out_model.partition_stats, "SM8850")  # pylint: disable=protected-access
  lfm2_5.check_compiled_model(out)


def compile_model(args):
  for src_name, out_subdir, out_name in COMPILE_JOBS:
    out_dir = args.work / out_subdir
    if out_dir.exists():
      raise SystemExit(f"{out_dir} exists; remove it to compile again")
    src = args.export_dir / src_name
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(
        tempfile.mkdtemp(prefix=f".{out_dir.name}.", dir=out_dir.parent)
    )
    try:
      out = tmp_dir / out_name
      _compile_sm8850(src, out)
      tmp_dir.rename(out_dir)
    except BaseException:
      shutil.rmtree(tmp_dir, ignore_errors=True)
      raise
    text.show(out_dir / out_name)


def bundle(args):
  from litert_lm_builder.runtime.proto import llm_metadata_pb2  # pylint: disable=g-import-not-at-top

  ex = args.export_dir
  kind = llm_metadata_pb2.LlmMetadata
  text.write_bundle(
      args.work / BUNDLE,
      ex,
      [
          (
              args.work / "compiled" / "model_compiled_SM8850.tflite",
              kind.TF_LITE_PREFILL_DECODE,
          ),
          (ex / "embedder_direct.tflite", kind.TF_LITE_EMBEDDER),
          (
              args.work
              / "compiled_vision_encoder"
              / "vision_encoder_compiled_SM8850.tflite",
              kind.TF_LITE_VISION_ENCODER,
          ),
          (ex / "vision_adapter_fp16.tflite", kind.TF_LITE_VISION_ADAPTER),
          (ex / "auxiliary.tflite", kind.TF_LITE_AUX),
      ],
  )


STAGES = {
    "download": download,
    "export": g6.export,
    "embedder": g6.embedder,
    "compile": compile_model,
    "bundle": bundle,
}


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument(
      "stages",
      nargs="+",
      choices=list(STAGES),
      help="stages to run, in the order given",
  )
  ap.add_argument(
      "--work",
      type=Path,
      default=Path("out_vl_sm8850"),
      help="working directory",
  )
  ap.add_argument(
      "--model",
      type=Path,
      help=(
          "a local copy of the checkpoint at REVISION in a folder named"
          " LFM3-VL-2B, which tensor names carry (default: WORK/LFM3-VL-2B,"
          " downloaded)"
      ),
  )
  args = ap.parse_args()
  args.work = args.work.resolve()
  args.model_dir = (args.model or args.work / "LFM3-VL-2B").resolve()
  args.export_dir = args.work / "export"
  args.work.mkdir(parents=True, exist_ok=True)
  for stage in args.stages:
    print(f"== {stage}", flush=True)
    STAGES[stage](args)


if __name__ == "__main__":
  main()
