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

"""LiquidAI/LFM3-Omni-2B -> one .litertlm bundle for the Qualcomm SM8850 NPU.

The export of ../google_tensor_g6/build_lfm3_omni_2b_g6.py, compiled for
SM8850 with the Qualcomm compiler plugin and the int8 FULLY_CONNECTED weight
wiring of ../../lfm2_5/build_lfm2_5.py (and optional speech output subgraphs
via ../../lfm3_audio_2b/speech/lfm3_speech_npu_export.py).

  download  the checkpoint at the G6 recipe's REVISION into WORK/LFM3-Omni-2B
            (no Tensor option file needed)
  export    the G6 recipe's export stage -> WORK/export/
  embedder  the G6 recipe's embedder stage -> WORK/export/embedder_direct.tflite,
            vision_adapter_fp16.tflite, and audio_adapter_fp16.tflite
  speech    exports the standalone NPU-clean speech output subgraphs
            -> WORK/speech/ (optional)
  compile   compiles model_quantized.tflite and vision_encoder_quantized.tflite
            (with int8 FULLY_CONNECTED wiring) and float32 audio_encoder.tflite
            (native HTP fp16) for SM8850, plus any exported
            WORK/speech/*_quantized.tflite subgraphs -> WORK/compiled/,
            WORK/compiled_vision_encoder/, WORK/compiled_audio_encoder/, and
            WORK/compiled_speech/
  bundle    the ten sections -> WORK/BUNDLE, read back and compared with their
            sources

Usage:
  python build_lfm3_omni_2b_sm8850.py download export embedder --work out_omni_sm8850
  "$QUALCOMM_SDK_PYTHON" build_lfm3_omni_2b_sm8850.py compile --work out_omni_sm8850
  python build_lfm3_omni_2b_sm8850.py bundle --work out_omni_sm8850
"""

import argparse
from pathlib import Path
import shutil
import tempfile

import build_lfm2_5 as lfm2_5
import build_lfm3_1_7b_g6 as text
import build_lfm3_omni_2b_g6 as g6

BUNDLE = "LFM3-Omni-2B_Qualcomm_SM8850.litertlm"
SPEECH_FILES = ("audio_tokenizer/model.safetensors",)

# (source_name, output_subdir, compiled_name, fuse_fc_int8)
# Decoder and vision encoder use weight_only_wi8_afp32 with direct int8 FC
# wiring; audio encoder compiles directly from float32 to native HTP fp16.
COMPILE_JOBS = (
    (
        "model_quantized.tflite",
        "compiled",
        "model_compiled_SM8850.tflite",
        True,
    ),
    (
        "vision_encoder_quantized.tflite",
        "compiled_vision_encoder",
        "vision_encoder_compiled_SM8850.tflite",
        True,
    ),
    (
        "audio_encoder.tflite",
        "compiled_audio_encoder",
        "audio_encoder_compiled_SM8850.tflite",
        False,
    ),
)


def download(args):
  from huggingface_hub import snapshot_download  # pylint: disable=g-import-not-at-top

  patterns = list(g6.SOURCE_FILES)
  if args.with_speech:
    patterns.extend(SPEECH_FILES)
  if not args.model:
    snapshot_download(
        g6.MODEL_ID,
        revision=g6.REVISION,
        local_dir=args.model_dir,
        allow_patterns=patterns,
    )
  text.show(*(args.model_dir / f for f in patterns))


def speech(args):
  import lfm3_speech_npu_export as sp  # pylint: disable=g-import-not-at-top

  sp.export_lfm3_speech_graphs(
      args.model_dir,
      args.work / "speech",
      prefix="lfm3_omni",
      model_name="LFM3-Omni-2B",
  )


def _compile_sm8850(src: Path, out: Path, fuse_fc: bool) -> None:
  import ai_edge_litert_sdk_qualcomm as sdk  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core import aot_types  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core import common  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core.apply_plugin import ApplyPlugin  # pylint: disable=g-import-not-at-top

  plugin = common.get_resource(
      Path("vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so")
  )
  with tempfile.TemporaryDirectory() as td:
    in_path = src
    if fuse_fc:
      in_path = Path(td) / f"{src.stem}_fc_int8.tflite"
      lfm2_5._fuse_fc_dequantize(src, in_path)  # pylint: disable=protected-access
    out_model = aot_types.Model.create_from_path(out)
    ApplyPlugin(experimental_capture_stderr=True)(
        input_model=aot_types.Model.create_from_path(in_path),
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
  for src_name, out_subdir, out_name, fuse_fc in COMPILE_JOBS:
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
      _compile_sm8850(src, out, fuse_fc=fuse_fc)
      tmp_dir.rename(out_dir)
    except BaseException:
      shutil.rmtree(tmp_dir, ignore_errors=True)
      raise
    text.show(out_dir / out_name)

  sp_dir = args.work / "speech"
  if sp_dir.is_dir() and any(sp_dir.glob("*_quantized.tflite")):
    import lfm3_speech_npu_export as sp  # pylint: disable=g-import-not-at-top

    compiled = sp.compile_speech_graphs(
        sp_dir,
        args.work / "compiled_speech",
        target="qualcomm_sm8850",
        prefix="lfm3_omni",
    )
    text.show(*compiled)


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
          (
              args.work
              / "compiled_audio_encoder"
              / "audio_encoder_compiled_SM8850.tflite",
              kind.TF_LITE_AUDIO_ENCODER_HW,
          ),
          (ex / "audio_adapter_fp16.tflite", kind.TF_LITE_AUDIO_ADAPTER),
          (ex / "auxiliary.tflite", kind.TF_LITE_AUX),
      ],
  )


STAGES = {
    "download": download,
    "export": g6.export,
    "embedder": g6.embedder,
    "speech": speech,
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
      default=Path("out_omni_sm8850"),
      help="working directory",
  )
  ap.add_argument(
      "--model",
      type=Path,
      help=(
          "a local copy of the checkpoint at REVISION in a folder named"
          " LFM3-Omni-2B (default: WORK/LFM3-Omni-2B, downloaded)"
      ),
  )
  ap.add_argument(
      "--with-speech",
      action="store_true",
      help="also download audio_tokenizer/model.safetensors for the speech stage",
  )
  args = ap.parse_args()
  args.work = args.work.resolve()
  args.model_dir = (args.model or args.work / "LFM3-Omni-2B").resolve()
  args.export_dir = args.work / "export"
  args.work.mkdir(parents=True, exist_ok=True)
  for stage in args.stages:
    print(f"== {stage}", flush=True)
    STAGES[stage](args)


if __name__ == "__main__":
  main()
