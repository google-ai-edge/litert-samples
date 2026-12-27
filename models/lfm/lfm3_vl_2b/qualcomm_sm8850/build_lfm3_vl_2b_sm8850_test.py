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

"""Offline unit tests for build_lfm3_vl_2b_sm8850.py."""

import argparse
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
LFM = HERE.parent.parent
for path in (
    HERE,
    HERE.parent / "google_tensor_g6",
    HERE.parent / "converted",
    LFM / "lfm3_1_7b" / "google_tensor_g6",
    LFM / "lfm2_5",
):
  if str(path) not in sys.path:
    sys.path.insert(0, str(path))

import build_lfm3_vl_2b_sm8850 as mod  # pylint: disable=g-import-not-at-top


class BuildLfm3Vl2bSm8850Test(unittest.TestCase):

  def test_stages_and_compile_jobs(self):
    self.assertEqual(
        list(mod.STAGES),
        ["download", "export", "embedder", "compile", "bundle"],
    )
    self.assertEqual(
        [j[0] for j in mod.COMPILE_JOBS],
        ["model_quantized.tflite", "vision_encoder_quantized.tflite"],
    )
    self.assertEqual(mod.BUNDLE, "LFM3-VL-2B_Qualcomm_SM8850.litertlm")

  def test_compile_model_invokes_both_subgraphs_atomically(self):
    with tempfile.TemporaryDirectory() as td:
      work = Path(td)
      ex = work / "export"
      ex.mkdir()
      (ex / "model_quantized.tflite").write_bytes(b"dec")
      (ex / "vision_encoder_quantized.tflite").write_bytes(b"vis")
      seen = []

      def fake_compile(src, out):
        seen.append((src.name, out.name))
        out.write_bytes(b"compiled")

      args = argparse.Namespace(work=work, export_dir=ex)
      with (
          mock.patch.object(mod, "_compile_sm8850", side_effect=fake_compile),
          mock.patch.object(mod.text, "show"),
      ):
        mod.compile_model(args)

      self.assertEqual(
          seen,
          [
              ("model_quantized.tflite", "model_compiled_SM8850.tflite"),
              (
                  "vision_encoder_quantized.tflite",
                  "vision_encoder_compiled_SM8850.tflite",
              ),
          ],
      )
      self.assertTrue(
          (work / "compiled" / "model_compiled_SM8850.tflite").exists()
      )
      self.assertTrue(
          (
              work
              / "compiled_vision_encoder"
              / "vision_encoder_compiled_SM8850.tflite"
          ).exists()
      )

  def test_bundle_passes_all_five_subgraphs(self):
    with tempfile.TemporaryDirectory() as td:
      work = Path(td)
      ex = work / "export"
      args = argparse.Namespace(work=work, export_dir=ex)

      fake_proto = types.SimpleNamespace(
          LlmMetadata=types.SimpleNamespace(
              TF_LITE_PREFILL_DECODE="DEC",
              TF_LITE_EMBEDDER="EMB",
              TF_LITE_VISION_ENCODER="VENC",
              TF_LITE_VISION_ADAPTER="VADP",
              TF_LITE_AUX="AUX",
          )
      )
      fake_pkg = types.ModuleType("litert_lm_builder")
      fake_rt = types.ModuleType("litert_lm_builder.runtime")
      fake_proto_pkg = types.ModuleType("litert_lm_builder.runtime.proto")
      fake_proto_pkg.llm_metadata_pb2 = fake_proto

      with (
          mock.patch.dict(
              sys.modules,
              {
                  "litert_lm_builder": fake_pkg,
                  "litert_lm_builder.runtime": fake_rt,
                  "litert_lm_builder.runtime.proto": fake_proto_pkg,
              },
          ),
          mock.patch.object(mod.text, "write_bundle") as wb,
      ):
        mod.bundle(args)

      wb.assert_called_once()
      out_path, export_dir, sections = wb.call_args[0]
      self.assertEqual(out_path, work / mod.BUNDLE)
      self.assertEqual(export_dir, ex)
      self.assertEqual(
          [(p.name, k) for p, k in sections],
          [
              ("model_compiled_SM8850.tflite", "DEC"),
              ("embedder_direct.tflite", "EMB"),
              ("vision_encoder_compiled_SM8850.tflite", "VENC"),
              ("vision_adapter_fp16.tflite", "VADP"),
              ("auxiliary.tflite", "AUX"),
          ],
      )

  def test_compile_sm8850_uses_auto_max_vtcm(self):
    seen = []

    class FakeModel:

      def __init__(self, path):
        self.path = Path(path)
        self.partition_stats = types.SimpleNamespace(subgraph_stats=[])

      @classmethod
      def create_from_path(cls, path):
        return cls(path)

    class FakeApplyPlugin:

      def __init__(self, **_kwargs):
        pass

      def __call__(self, **kwargs):
        seen.append(kwargs)

    sdk_mod = types.ModuleType("ai_edge_litert_sdk_qualcomm")
    sdk_mod.path_to_sdk_libs = lambda: "/fake/qairt"
    aot_types_mod = types.ModuleType("ai_edge_litert.aot.core.aot_types")
    aot_types_mod.Model = FakeModel
    common_mod = types.ModuleType("ai_edge_litert.aot.core.common")
    common_mod.get_resource = lambda rel: Path("/fake") / rel
    apply_mod = types.ModuleType("ai_edge_litert.aot.core.apply_plugin")
    apply_mod.ApplyPlugin = FakeApplyPlugin

    fake_modules = {
        "ai_edge_litert": types.ModuleType("ai_edge_litert"),
        "ai_edge_litert_sdk_qualcomm": sdk_mod,
        "ai_edge_litert.aot": types.ModuleType("ai_edge_litert.aot"),
        "ai_edge_litert.aot.core": types.ModuleType("ai_edge_litert.aot.core"),
        "ai_edge_litert.aot.core.aot_types": aot_types_mod,
        "ai_edge_litert.aot.core.common": common_mod,
        "ai_edge_litert.aot.core.apply_plugin": apply_mod,
    }
    with tempfile.TemporaryDirectory() as td:
      src = Path(td) / "in.tflite"
      out = Path(td) / "out.tflite"
      src.write_bytes(b"src")
      with (
          mock.patch.dict(sys.modules, fake_modules),
          mock.patch.object(mod.lfm2_5, "_fuse_fc_dequantize"),
          mock.patch.object(mod.lfm2_5, "_offloaded_or_exit"),
          mock.patch.object(mod.lfm2_5, "check_compiled_model"),
      ):
        mod._compile_sm8850(src, out)  # pylint: disable=protected-access

    self.assertEqual(len(seen), 1)
    self.assertEqual(seen[0]["qualcomm_vtcm_size"], 0)


if __name__ == "__main__":
  unittest.main()
