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

"""Unit tests for build_lfm2_5_audio.py compile staging and bundle validation."""

import pathlib
import sys
import tempfile
import types
from unittest import mock

from absl.testing import absltest
from ai_edge_litert import schema_py_generated as schema

import build_lfm2_5
import build_lfm2_5_audio
import build_lfm2_5_test


class AudioCompileAndBundleTest(absltest.TestCase):

  def _make_sm8850_mocks(self, apply_fn, seen_kwargs=None):
    sdk_mod = types.ModuleType("ai_edge_litert_sdk_qualcomm")
    sdk_mod.path_to_sdk_libs = lambda: "/fake/qairt"

    class FakeModel:
      def __init__(self, path):
        self.path = pathlib.Path(path)
        self.partition_stats = types.SimpleNamespace(
            subgraph_stats=[
                types.SimpleNamespace(num_ops_offloaded=10, num_total_ops=10)
            ]
        )

      @classmethod
      def create_from_path(cls, path):
        return cls(path)

    aot_types_mod = types.ModuleType("ai_edge_litert.aot.core.aot_types")
    aot_types_mod.Model = FakeModel
    common_mod = types.ModuleType("ai_edge_litert.aot.core.common")
    common_mod.get_resource = lambda rel: pathlib.Path("/fake") / rel

    class FakeApplyPlugin:
      def __init__(self, **_kwargs):
        pass

      def __call__(self, input_model, output_model, **kwargs):
        if seen_kwargs is not None:
          seen_kwargs.append(kwargs)
        apply_fn(input_model, output_model)

    apply_mod = types.ModuleType("ai_edge_litert.aot.core.apply_plugin")
    apply_mod.ApplyPlugin = FakeApplyPlugin

    return {
        "ai_edge_litert_sdk_qualcomm": sdk_mod,
        "ai_edge_litert.aot": types.ModuleType("ai_edge_litert.aot"),
        "ai_edge_litert.aot.core": types.ModuleType("ai_edge_litert.aot.core"),
        "ai_edge_litert.aot.core.aot_types": aot_types_mod,
        "ai_edge_litert.aot.core.common": common_mod,
        "ai_edge_litert.aot.core.apply_plugin": apply_mod,
    }

  def test_partial_audio_encoder_cleans_up_decoder_and_temp_dir(self):
    with tempfile.TemporaryDirectory() as td:
      work = pathlib.Path(td)
      export_dir = work / "export"
      export_dir.mkdir()
      (export_dir / "model_quantized.tflite").write_bytes(b"dec")
      (export_dir / "audio_encoder.tflite").write_bytes(b"enc")
      compiled_dir = work / "compiled_qualcomm_sm8850"
      args = types.SimpleNamespace(
          target="qualcomm_sm8850",
          work=work,
          export_dir=export_dir,
          compiled_dir=compiled_dir,
          spec=build_lfm2_5_audio.MODELS["lfm2_5_audio_1_5b"],
      )

      def apply_partial_encoder(_inp, out_model):
        if "audio_encoder" in out_model.path.name:
          build_lfm2_5_test._write_tflite(  # pylint: disable=protected-access
              out_model.path,
              [("serving_default", [
                  ("CUSTOM", "DISPATCH_OP"),
                  ("BUILTIN", schema.BuiltinOperator.ADD),
              ])],
          )
          out_model.partition_stats = types.SimpleNamespace(
              subgraph_stats=[
                  types.SimpleNamespace(num_ops_offloaded=5, num_total_ops=10)
              ]
          )
        else:
          build_lfm2_5_test._valid_dispatch_model(out_model.path)  # pylint: disable=protected-access

      mocks = self._make_sm8850_mocks(apply_partial_encoder)
      with mock.patch.dict(sys.modules, mocks), mock.patch.object(
          build_lfm2_5, "_fuse_fc_dequantize",
          side_effect=lambda src, dst: dst.write_bytes(b"fused"),
      ):
        with self.assertRaisesRegex(SystemExit, "not every op runs"):
          build_lfm2_5_audio.compile_model(args)

      self.assertFalse(compiled_dir.exists())
      self.assertEqual(list(work.glob(".compiled_qualcomm_sm8850.*")), [])

      def apply_both_valid(_inp, out_model):
        build_lfm2_5_test._valid_dispatch_model(out_model.path)  # pylint: disable=protected-access

      seen_kwargs = []
      mocks_ok = self._make_sm8850_mocks(apply_both_valid, seen_kwargs)
      with mock.patch.dict(sys.modules, mocks_ok), mock.patch.object(
          build_lfm2_5, "_fuse_fc_dequantize",
          side_effect=lambda src, dst: dst.write_bytes(b"fused"),
      ):
        build_lfm2_5_audio.compile_model(args)

      self.assertLen(seen_kwargs, 2)
      self.assertTrue(all(kw["qualcomm_vtcm_size"] == 0 for kw in seen_kwargs))

      self.assertTrue(
          (compiled_dir / "decoder/model_compiled_SM8850.tflite").is_file()
      )
      self.assertTrue(
          (
              compiled_dir / "audio_encoder/audio_encoder_compiled_SM8850.tflite"
          ).is_file()
      )
      self.assertEqual(list(work.glob(".compiled_qualcomm_sm8850.*")), [])

  def test_bundle_refuses_invalid_decoder_or_audio_encoder(self):
    with tempfile.TemporaryDirectory() as td:
      work = pathlib.Path(td)
      dec_dir = work / "compiled_qualcomm_sm8850/decoder"
      enc_dir = work / "compiled_qualcomm_sm8850/audio_encoder"
      dec_dir.mkdir(parents=True)
      enc_dir.mkdir(parents=True)
      dec = dec_dir / "model_compiled_SM8850.tflite"
      enc = enc_dir / "audio_encoder_compiled_SM8850.tflite"
      args = types.SimpleNamespace(
          target="qualcomm_sm8850",
          work=work,
          export_dir=work / "export",
          compiled_dir=work / "compiled_qualcomm_sm8850",
          spec=build_lfm2_5_audio.MODELS["lfm2_5_audio_1_5b"],
      )

      # Valid decoder, 0-byte audio encoder
      build_lfm2_5_test._valid_dispatch_model(dec)  # pylint: disable=protected-access
      enc.write_bytes(b"")
      with self.assertRaisesRegex(SystemExit, "0 bytes"):
        build_lfm2_5_audio.bundle(args)
      self.assertEqual(list(work.glob("*.litertlm")), [])

      # Valid decoder, partially offloaded audio encoder
      build_lfm2_5_test._write_tflite(  # pylint: disable=protected-access
          enc,
          [("serving_default", [
              ("CUSTOM", "DISPATCH_OP"),
              ("BUILTIN", schema.BuiltinOperator.ADD),
          ])],
      )
      with self.assertRaisesRegex(SystemExit, "2 operators"):
        build_lfm2_5_audio.bundle(args)
      self.assertEqual(list(work.glob("*.litertlm")), [])


if __name__ == "__main__":
  absltest.main()
