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

"""Tests for lfm3_vl_g6_extension.py (CPU, no weights).

  python lfm3_vl_g6_extension_test.py [--model=<dir or repo id>]

with ../converted and ../../lfm3_1_7b/google_tensor_g6 on PYTHONPATH. The
model is the tiny random LFM3-VL of ../converted/lfm3_vl_extension_test.py,
built from the checkpoint's own remote code (its code, configs, tokenizer and
template are the only download).
"""

import os
from pathlib import Path
import sys
import tempfile
import types
from unittest import mock

from absl.testing import absltest
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
import numpy as np
import torch

import litert_torch
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.export_hf.model_ext import testing as ext_testing
import build_lfm3_1_7b_g6 as build_text
import build_lfm3_vl_2b_g6 as build_vl
import lfm3_g6_extension
import lfm3_g6_extension_test as g6_test
import lfm3_vl_extension
import lfm3_vl_extension_test as vl_test
import lfm3_vl_g6_extension

_SIZE = lfm3_vl_extension.IMAGE_SIZE


def _exportables(model):
  config = exportable_module_config.ExportableModuleConfig(model='dummy')
  return (lfm3_vl_g6_extension.Lfm3VlG6VisionEncoderExportable(model, config),
          lfm3_vl_extension.Lfm3VlVisionAdapterExportable(model, config, None))


class Lfm3VlG6ExtensionTest(ext_testing.ModelExtensionTestMixin,
                            absltest.TestCase):
  extension_cls = lfm3_vl_g6_extension.Lfm3VlG6Extension

  def test_tower_matches_transformers(self):
    """The G6 encoder and the adapter against transformers' tower."""
    model = vl_test._tiny_model()  # pylint: disable=protected-access
    encoder, adapter = _exportables(model)
    for seed in (0, 1):
      u8 = vl_test._picture(seed)  # pylint: disable=protected-access
      images = torch.from_numpy(u8.astype(np.float32) * np.float32(1 / 255))
      with torch.no_grad():
        ours = adapter(encoder(images[None])['features'])['mm_embedding']
      _, want = vl_test._theirs(model, u8)  # pylint: disable=protected-access
      delta = float((ours[0] - want).abs().max())
      scale = float(want.abs().max())
      print(f'tower seed {seed}: max |d| {delta:.2e} of max |x| {scale:.2e}')
      self.assertLessEqual(delta, 1e-5 * max(scale, 1.0))

  def test_encoder_converts_to_builtin_ops_without_floor(self):
    model = vl_test._tiny_model()  # pylint: disable=protected-access
    encoder, _ = _exportables(model)
    ((name, (inputs, _)),) = encoder.get_sample_inputs(None).items()
    self.assertEqual(name, 'vision_encoder')
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, 'encoder.tflite')
      litert_torch.convert(encoder, (), inputs).export(path)
      tflite = flatbuffer_utils.read_model(path)
    ops = schema.BuiltinOperator
    codes = {max(c.builtinCode, c.deprecatedBuiltinCode)
             for c in tflite.operatorCodes}
    for code in (ops.CUSTOM, ops.STABLEHLO_COMPOSITE, ops.FLOOR):
      self.assertNotIn(code, codes)
    self.assertIn(ops.BATCH_MATMUL, codes)

  def test_decoder_extension_patches_the_vl_model(self):
    """The resolver adds the G6 decoder extension, which patches the VL model's
    language model and restores it on exit."""
    config = vl_test._tiny_config()  # pylint: disable=protected-access
    # As build_lfm3_vl_2b_g6.py passes them; this registers them last, after
    # ../converted's test imported the CPU/GPU decoder extension.
    extension.load_extension_modules(
        ['lfm3_g6_extension', 'lfm3_vl_g6_extension'])
    resolved = extension.resolve_model_extension(config, None)
    self.assertEqual(
        [type(e) for e in resolved.extensions],
        [lfm3_vl_g6_extension.Lfm3VlG6Extension,
         lfm3_g6_extension.Lfm3G6Extension])
    model = vl_test._tiny_model(seed=1)  # pylint: disable=protected-access
    language_model = model.model.language_model
    norm = language_model.embedding_norm
    export_config = exportable_module_config.ExportableModuleConfig(
        model='dummy', split_cache=True)
    with resolved.patch_model(model, export_config):
      self.assertIsInstance(language_model.embedding_norm,
                            lfm3_g6_extension.PlainRMSNorm)
      self.assertIsInstance(language_model.layers[0].conv,
                            lfm3_g6_extension.Lfm3LiteRTShortConv)
    self.assertIs(language_model.embedding_norm, norm)

  def test_model_type_uses_generic_model_for_tool_calling(self):
    model_type = lfm3_vl_g6_extension.Lfm3VlG6Extension().get_llm_model_type_proto(
        None, None)
    self.assertEqual(model_type.WhichOneof('model_type'), 'generic_model')
    gm = model_type.generic_model
    self.assertTrue(gm.image_enabled)
    self.assertEqual(gm.delimiter_regex, '(<image_soft_token>)')
    self.assertEqual(gm.image_token_regex, '<image_soft_token>')
    self.assertEqual(gm.image_tensor_height, _SIZE)
    self.assertEqual(gm.image_tensor_width, _SIZE)
    self.assertFalse(gm.add_image_end)


class BuildLfm3VlG6Test(absltest.TestCase):

  def _make_work(self):
    work = Path(self.create_tempdir().full_path)
    export_dir = work / 'export'
    export_dir.mkdir()
    (export_dir / 'model_quantized.tflite').write_bytes(b'dec')
    (export_dir / 'vision_encoder_quantized.tflite').write_bytes(b'vis')
    options_file = work / build_text.OPTIONS_FILE
    options_file.write_bytes(b'opts')
    return types.SimpleNamespace(
        work=work, export_dir=export_dir, options_file=options_file)

  def test_partial_vision_compile_leaves_no_output_dirs(self):
    args = self._make_work()

    def fake_compile(src, output_dir, **kwargs):
      del kwargs
      out_path = Path(output_dir) / (Path(src).stem + '_compiled.tflite')
      if 'vision_encoder' in src:
        g6_test._write_tflite_ops(out_path, [  # pylint: disable=protected-access
            ('vision_encoder', [
                (schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP'),
                (schema.BuiltinOperator.ADD, None),
            ]),
        ])
        return g6_test._fake_compile_result(out_path, 9, 10)  # pylint: disable=protected-access
      g6_test._write_tflite_ops(out_path, [  # pylint: disable=protected-access
          ('prefill_128', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')]),
          ('decode', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')]),
      ])
      return g6_test._fake_compile_result(out_path, 10, 10)  # pylint: disable=protected-access

    with (
        mock.patch.object(
            build_text, 'sha256', return_value=build_text.OPTIONS_SHA256),
        mock.patch.dict(
            sys.modules, g6_test._fake_aot_modules(fake_compile)),  # pylint: disable=protected-access
    ):
      with self.assertRaisesRegex(SystemExit, 'vision encoder'):
        build_vl.compile_model(args)

    self.assertFalse((args.work / 'compiled').exists())
    self.assertFalse((args.work / 'compiled_vision_encoder').exists())
    leftovers = [p for p in args.work.iterdir() if p.name.startswith('.compiled')]
    self.assertEqual(leftovers, [])

  def test_compile_model_renames_both_on_success(self):
    args = self._make_work()

    def fake_compile(src, output_dir, **kwargs):
      del kwargs
      out_path = Path(output_dir) / (Path(src).stem + '_compiled.tflite')
      sigs = (
          [('vision_encoder', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')])]
          if 'vision_encoder' in src
          else [('prefill_128', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')]),
                ('decode', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')])]
      )
      g6_test._write_tflite_ops(out_path, sigs)  # pylint: disable=protected-access
      return g6_test._fake_compile_result(out_path, 10, 10)  # pylint: disable=protected-access

    with (
        mock.patch.object(
            build_text, 'sha256', return_value=build_text.OPTIONS_SHA256),
        mock.patch.dict(
            sys.modules, g6_test._fake_aot_modules(fake_compile)),  # pylint: disable=protected-access
    ):
      build_vl.compile_model(args)

    self.assertTrue(
        (args.work / 'compiled' / 'model_quantized_compiled.tflite').is_file())
    self.assertTrue(
        (args.work / 'compiled_vision_encoder'
         / 'vision_encoder_quantized_compiled.tflite').is_file())

  def test_bundle_refuses_partial_vision_encoder(self):
    args = self._make_work()
    (args.work / 'compiled').mkdir()
    (args.work / 'compiled_vision_encoder').mkdir()
    g6_test._write_tflite_ops(  # pylint: disable=protected-access
        args.work / 'compiled' / 'dec.tflite',
        [('prefill_128', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')]),
         ('decode', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')])],
    )
    g6_test._write_tflite_ops(  # pylint: disable=protected-access
        args.work / 'compiled_vision_encoder' / 'vis.tflite',
        [('vision_encoder', [
            (schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP'),
            (schema.BuiltinOperator.ADD, None),
        ])],
    )
    for name in ('embedder_direct.tflite', 'vision_adapter_fp16.tflite',
                 'auxiliary.tflite'):
      (args.export_dir / name).write_bytes(b'ok')

    kind = types.SimpleNamespace(
        TF_LITE_PREFILL_DECODE=1,
        TF_LITE_VISION_ENCODER=2,
        TF_LITE_AUDIO_ENCODER_HW=3,
        TF_LITE_EMBEDDER=4,
        TF_LITE_VISION_ADAPTER=5,
        TF_LITE_AUX=6,
    )
    fake_builder_cls = mock.MagicMock()
    fake_mods = {
        'litert_lm_builder': types.SimpleNamespace(
            litertlm_builder=types.SimpleNamespace(
                LitertLmFileBuilder=fake_builder_cls),
            litertlm_peek=types.SimpleNamespace(),
            runtime=types.SimpleNamespace(
                proto=types.SimpleNamespace(
                    llm_metadata_pb2=types.SimpleNamespace(LlmMetadata=kind))),
        ),
        'litert_lm_builder.runtime': types.SimpleNamespace(),
        'litert_lm_builder.runtime.proto': types.SimpleNamespace(
            llm_metadata_pb2=types.SimpleNamespace(LlmMetadata=kind)),
        'litert_lm_builder.runtime.proto.llm_metadata_pb2': types.SimpleNamespace(
            LlmMetadata=kind),
    }
    with mock.patch.dict(sys.modules, fake_mods):
      with self.assertRaisesRegex(SystemExit, 'DISPATCH_OP'):
        build_vl.bundle(args)
    fake_builder_cls.assert_not_called()
    self.assertFalse((args.work / build_vl.BUNDLE).exists())


if __name__ == '__main__':
  absltest.main()
