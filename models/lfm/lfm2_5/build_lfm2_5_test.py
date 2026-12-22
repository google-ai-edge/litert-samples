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

"""Unit tests for build_lfm2_5.py and verify_lfm2_5.py."""

import json
import pathlib
import sys
import tempfile
import types
from unittest import mock

from absl.testing import absltest
from ai_edge_litert import schema_py_generated as schema
import flatbuffers

import build_lfm2_5
import verify_lfm2_5


def _write_tflite(path: pathlib.Path, subgraphs_ops):
  """Writes a minimal TFL3 flatbuffer with given per-signature op specs.

  Args:
    path: Destination .tflite path.
    subgraphs_ops: Sequence of (signature_key, list_of_op_specs), where each
      op_spec is either ("CUSTOM", custom_code) or ("BUILTIN", builtin_code).
  """
  mt = schema.ModelT()
  mt.version = 3
  mt.buffers = [schema.BufferT()]
  mt.operatorCodes = []
  mt.subgraphs = []
  mt.signatureDefs = []
  opcode_map = {}

  def get_opcode(spec):
    if spec not in opcode_map:
      oc = schema.OperatorCodeT()
      kind, val = spec
      if kind == "CUSTOM":
        oc.builtinCode = schema.BuiltinOperator.CUSTOM
        oc.deprecatedBuiltinCode = schema.BuiltinOperator.CUSTOM
        oc.customCode = val
      else:
        oc.builtinCode = val
        oc.deprecatedBuiltinCode = val if val < 127 else 127
      opcode_map[spec] = len(mt.operatorCodes)
      mt.operatorCodes.append(oc)
    return opcode_map[spec]

  for sgi, (sig_key, op_specs) in enumerate(subgraphs_ops):
    sg = schema.SubGraphT()
    t0 = schema.TensorT()
    t0.shape = [1]
    t0.type = schema.TensorType.FLOAT32
    t0.buffer = 0
    t0.name = f"in_{sgi}"
    t1 = schema.TensorT()
    t1.shape = [1]
    t1.type = schema.TensorType.FLOAT32
    t1.buffer = 0
    t1.name = f"out_{sgi}"
    sg.tensors = [t0, t1]
    sg.inputs = [0]
    sg.outputs = [1]
    sg.operators = []
    for spec in op_specs:
      op = schema.OperatorT()
      op.opcodeIndex = get_opcode(spec)
      op.inputs = [0]
      op.outputs = [1]
      sg.operators.append(op)
    mt.subgraphs.append(sg)

    if sig_key is not None:
      sd = schema.SignatureDefT()
      sd.signatureKey = sig_key
      sd.subgraphIndex = sgi
      tm_in = schema.TensorMapT()
      tm_in.name = "x"
      tm_in.tensorIndex = 0
      tm_out = schema.TensorMapT()
      tm_out.name = "y"
      tm_out.tensorIndex = 1
      sd.inputs = [tm_in]
      sd.outputs = [tm_out]
      mt.signatureDefs.append(sd)

  b = flatbuffers.Builder(1024)
  b.Finish(mt.Pack(b), file_identifier=b"TFL3")
  path.write_bytes(bytes(b.Output()))


def _valid_dispatch_model(path: pathlib.Path):
  _write_tflite(
      path,
      [
          ("prefill_128", [("CUSTOM", "DISPATCH_OP")]),
          ("decode", [("CUSTOM", "DISPATCH_OP")]),
      ],
  )


class CompareTest(absltest.TestCase):

  def test_missing_reply_fails_nonzero(self):
    with tempfile.TemporaryDirectory() as td:
      work = pathlib.Path(td) / "work"
      replies = pathlib.Path(td) / "replies"
      work.mkdir()
      replies.mkdir()
      (work / "reference.json").write_text(json.dumps({
          "arithmetic": {"text": "4", "ends": [1], "gaps": [1.0]},
          "passage": {"text": "Vellmora", "ends": [8], "gaps": [1.0]},
      }))
      (replies / "arithmetic.txt").write_text("4\n")
      args = types.SimpleNamespace(work=work, replies=replies)
      self.assertEqual(verify_lfm2_5.compare(args), 1)

  def test_all_replies_matching_passes(self):
    with tempfile.TemporaryDirectory() as td:
      work = pathlib.Path(td) / "work"
      replies = pathlib.Path(td) / "replies"
      work.mkdir()
      replies.mkdir()
      (work / "reference.json").write_text(json.dumps({
          "arithmetic": {"text": "4", "ends": [1], "gaps": [1.0]},
          "passage": {"text": "Vellmora", "ends": [8], "gaps": [1.0]},
      }))
      (replies / "arithmetic.txt").write_text("4\n")
      (replies / "passage.txt").write_text("Vellmora\n")
      args = types.SimpleNamespace(work=work, replies=replies)
      self.assertEqual(verify_lfm2_5.compare(args), 0)


class CompiledModelValidationTest(absltest.TestCase):

  def test_valid_single_dispatch_op_accepted(self):
    with tempfile.TemporaryDirectory() as td:
      p = pathlib.Path(td) / "ok.tflite"
      _valid_dispatch_model(p)
      build_lfm2_5.check_compiled_model(p)

  def test_zero_byte_model_rejected(self):
    with tempfile.TemporaryDirectory() as td:
      p = pathlib.Path(td) / "empty.tflite"
      p.write_bytes(b"")
      with self.assertRaisesRegex(SystemExit, "0 bytes"):
        build_lfm2_5.check_compiled_model(p)

  def test_partial_offload_rejected(self):
    with tempfile.TemporaryDirectory() as td:
      p = pathlib.Path(td) / "partial.tflite"
      _write_tflite(
          p,
          [
              ("prefill_128", [("CUSTOM", "DISPATCH_OP")]),
              (
                  "decode",
                  [
                      ("CUSTOM", "DISPATCH_OP"),
                      ("BUILTIN", schema.BuiltinOperator.ADD),
                  ],
              ),
          ],
      )
      with self.assertRaisesRegex(SystemExit, "2 operators"):
        build_lfm2_5.check_compiled_model(p)

  def test_non_dispatch_single_op_rejected(self):
    with tempfile.TemporaryDirectory() as td:
      p = pathlib.Path(td) / "builtin_only.tflite"
      _write_tflite(
          p,
          [("decode", [("BUILTIN", schema.BuiltinOperator.ADD)])],
      )
      with self.assertRaisesRegex(SystemExit, "DISPATCH_OP"):
        build_lfm2_5.check_compiled_model(p)


class CompileAndBundleTest(absltest.TestCase):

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

  def test_failed_compile_leaves_no_zero_byte_or_blocking_dir(self):
    with tempfile.TemporaryDirectory() as td:
      work = pathlib.Path(td)
      export_dir = work / "export"
      export_dir.mkdir()
      (export_dir / "model_quantized.tflite").write_bytes(b"placeholder")
      compiled_dir = work / "compiled_qualcomm_sm8850"
      args = types.SimpleNamespace(
          target="qualcomm_sm8850",
          work=work,
          export_dir=export_dir,
          compiled_dir=compiled_dir,
          spec=build_lfm2_5.MODELS["lfm2_5_230m"],
      )

      def failing_apply(_inp, out_model):
        out_model.path.write_bytes(b"")
        raise RuntimeError("libc++.so.1: cannot open shared object file")

      mocks = self._make_sm8850_mocks(failing_apply)
      with mock.patch.dict(sys.modules, mocks), mock.patch.object(
          build_lfm2_5, "_fuse_fc_dequantize",
          side_effect=lambda src, dst: dst.write_bytes(b"fused"),
      ):
        with self.assertRaisesRegex(RuntimeError, "libc\\+\\+"):
          build_lfm2_5.compile_model(args)

      self.assertFalse(compiled_dir.exists())
      self.assertEqual(list(work.glob(".compiled_qualcomm_sm8850.*")), [])

      def succeeding_apply(_inp, out_model):
        _valid_dispatch_model(out_model.path)

      seen_kwargs = []
      mocks_ok = self._make_sm8850_mocks(succeeding_apply, seen_kwargs)
      with mock.patch.dict(sys.modules, mocks_ok), mock.patch.object(
          build_lfm2_5, "_fuse_fc_dequantize",
          side_effect=lambda src, dst: dst.write_bytes(b"fused"),
      ):
        build_lfm2_5.compile_model(args)

      self.assertLen(seen_kwargs, 1)
      self.assertEqual(seen_kwargs[0]["qualcomm_vtcm_size"], 0)
      self.assertTrue((compiled_dir / "model_compiled_SM8850.tflite").is_file())
      self.assertEqual(list(work.glob(".compiled_qualcomm_sm8850.*")), [])

  def test_partial_offload_compile_cleans_up_temp_dir(self):
    with tempfile.TemporaryDirectory() as td:
      work = pathlib.Path(td)
      export_dir = work / "export"
      export_dir.mkdir()
      (export_dir / "model_quantized.tflite").write_bytes(b"placeholder")
      compiled_dir = work / "compiled_qualcomm_sm8850"
      args = types.SimpleNamespace(
          target="qualcomm_sm8850",
          work=work,
          export_dir=export_dir,
          compiled_dir=compiled_dir,
          spec=build_lfm2_5.MODELS["lfm2_5_230m"],
      )

      def partial_apply(_inp, out_model):
        _write_tflite(
            out_model.path,
            [("decode", [("CUSTOM", "DISPATCH_OP"),
                         ("BUILTIN", schema.BuiltinOperator.ADD)])],
        )

      mocks = self._make_sm8850_mocks(partial_apply)
      with mock.patch.dict(sys.modules, mocks), mock.patch.object(
          build_lfm2_5, "_fuse_fc_dequantize",
          side_effect=lambda src, dst: dst.write_bytes(b"fused"),
      ):
        with self.assertRaisesRegex(SystemExit, "2 operators"):
          build_lfm2_5.compile_model(args)

      self.assertFalse(compiled_dir.exists())
      self.assertEqual(list(work.glob(".compiled_qualcomm_sm8850.*")), [])

  def test_bundle_refuses_zero_byte_and_partial_models(self):
    with tempfile.TemporaryDirectory() as td:
      work = pathlib.Path(td)
      compiled_dir = work / "compiled_qualcomm_sm8850"
      compiled_dir.mkdir()
      model_path = compiled_dir / "model_compiled_SM8850.tflite"
      args = types.SimpleNamespace(
          target="qualcomm_sm8850",
          work=work,
          export_dir=work / "export",
          compiled_dir=compiled_dir,
          spec=build_lfm2_5.MODELS["lfm2_5_230m"],
      )

      model_path.write_bytes(b"")
      with self.assertRaisesRegex(SystemExit, "0 bytes"):
        build_lfm2_5.bundle(args)
      self.assertEqual(list(work.glob("*.litertlm")), [])

      _write_tflite(
          model_path,
          [("decode", [("BUILTIN", schema.BuiltinOperator.ADD)])],
      )
      with self.assertRaisesRegex(SystemExit, "DISPATCH_OP"):
        build_lfm2_5.bundle(args)
      self.assertEqual(list(work.glob("*.litertlm")), [])


if __name__ == "__main__":
  absltest.main()
