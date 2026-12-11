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

"""Tests for lfm3_audio_g6_extension.py (CPU, no weights).

  python lfm3_audio_g6_extension_test.py [--model=<dir or repo id>]

with ../converted and ../../lfm3_1_7b/google_tensor_g6 on PYTHONPATH. The
model is the tiny random LFM3-Audio of ../converted/lfm3_audio_extension_test.py,
built from the checkpoint's own remote code (its code, configs, feature
extractor, tokenizer and template are the only download).
"""

import json
import os
from pathlib import Path
import sys
import tempfile
import types
from unittest import mock

from absl.testing import absltest
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
import torch

import litert_torch
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.export_hf.model_ext import testing as ext_testing
import build_lfm3_1_7b_g6 as build_text
import build_lfm3_audio_2b_g6 as build_audio
import lfm3_audio_extension as audio_ext
import lfm3_audio_extension_test as audio_test
import lfm3_audio_g6_extension
import lfm3_g6_extension
import lfm3_g6_extension_test as g6_test


def _exportables(model):
  config = exportable_module_config.ExportableModuleConfig(model='dummy')
  return (lfm3_audio_g6_extension.Lfm3AudioG6EncoderExportable(model, config),
          lfm3_audio_g6_extension.Lfm3AudioG6AdapterExportable(
              model, config, None))


class Lfm3AudioG6ExtensionTest(ext_testing.ModelExtensionTestMixin,
                               absltest.TestCase):
  extension_cls = lfm3_audio_g6_extension.Lfm3AudioG6Extension

  def test_audio_section_matches_transformers(self):
    """The G6 encoder and the adapter on a 30 s window against the feature
    extractor and transformers' encoder and projector."""
    model = audio_test._tiny_model()  # pylint: disable=protected-access
    encoder, adapter = _exportables(model)
    first = encoder.section.logmel.first
    for seconds, seed in ((1.0, 0), (2.37, 1), (3.9, 2)):
      pcm = audio_test._clip(seconds, seed)  # pylint: disable=protected-access
      window = audio_test._window(pcm, audio_ext.WINDOW_ROWS)  # pylint: disable=protected-access
      features = audio_test._feature_extractor()(  # pylint: disable=protected-access
          pcm, sampling_rate=audio_ext.SAMPLE_RATE, return_tensors='pt')
      with torch.no_grad():
        want = model.model.get_audio_features(
            features['input_features'], features['feature_attention_mask'])
        ours = adapter(encoder(window)['features'])['projected_features'][0]
      self.assertTrue(torch.equal(
          lfm3_audio_g6_extension.frame_validity(
              window, audio_ext.WINDOW_ROWS, first),
          audio_ext.frame_validity(window, audio_ext.WINDOW_ROWS, first)))
      n = want.shape[0]
      delta = float((ours[:n] - want).abs().max())
      scale = float(want.abs().max())
      print(f'audio {seconds} s: {n} tokens, max |d| {delta:.2e} of max |x|'
            f' {scale:.2e}')
      self.assertLessEqual(delta, 1e-5 * max(scale, 1.0))

  def test_encoder_converts_to_builtin_ops(self):
    model = audio_test._tiny_model()  # pylint: disable=protected-access
    encoder, _ = _exportables(model)
    samples = encoder.get_sample_inputs(
        None, feature_extractor=audio_test._feature_extractor())  # pylint: disable=protected-access
    ((name, (inputs, _)),) = samples.items()
    self.assertEqual(name, 'encode')
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, 'encoder.tflite')
      litert_torch.convert(encoder, (), inputs).export(path)
      tflite = flatbuffer_utils.read_model(path)
    ops = schema.BuiltinOperator
    codes = {max(c.builtinCode, c.deprecatedBuiltinCode)
             for c in tflite.operatorCodes}
    for code in (ops.CUSTOM, ops.STABLEHLO_COMPOSITE, ops.NOT_EQUAL, ops.CAST):
      self.assertNotIn(code, codes)
    self.assertIn(ops.BATCH_MATMUL, codes)

  def test_export_defaults_are_the_g6_decoders(self):
    """config.json has no `text_config`, so these are the only defaults the
    exporter finds."""
    with open(os.path.join(audio_test._source_dir(), 'config.json')) as f:  # pylint: disable=protected-access
      config_dict = json.load(f)
    self.assertNotIn('text_config', config_dict)
    defaults = self.get_extension().get_export_defaults(config_dict)
    self.assertEqual(
        defaults,
        lfm3_g6_extension.Lfm3G6Extension().get_export_defaults(config_dict))
    self.assertTrue(defaults.export_kwargs['use_jinja_template'])
    self.assertTrue(defaults.export_kwargs['use_hw_masking_for_npu'])

  def test_decoder_extension_patches_only_the_language_model(self):
    """The resolver adds the G6 decoder extension, which patches the audio
    model's language model, leaves the audio encoder as it is and restores
    the model on exit."""
    config = audio_test._tiny_config()  # pylint: disable=protected-access
    # As build_lfm3_audio_2b_g6.py passes them; this registers them last,
    # after ../converted's test imported the CPU/GPU decoder extension.
    extension.load_extension_modules(
        ['lfm3_g6_extension', 'lfm3_audio_g6_extension'])
    resolved = extension.resolve_model_extension(config, None)
    self.assertEqual(
        [type(e) for e in resolved.extensions],
        [lfm3_audio_g6_extension.Lfm3AudioG6Extension,
         lfm3_g6_extension.Lfm3G6Extension])
    export_config = exportable_module_config.ExportableModuleConfig(
        model='dummy', split_cache=True, externalize_embedder=True)
    self.assertIsNone(
        resolved.get_prefill_decode_exportables(config, export_config))
    model = audio_test._tiny_model(seed=1)  # pylint: disable=protected-access
    language_model = model.model.language_model
    norm = language_model.embedding_norm
    window = audio_test._window(audio_test._clip(2.37, 1),  # pylint: disable=protected-access
                                audio_ext.WINDOW_ROWS)
    with torch.no_grad():
      want = _exportables(model)[0](window)['features']
      with resolved.patch_model(model, export_config):
        self.assertIsInstance(language_model.embedding_norm,
                              lfm3_g6_extension.PlainRMSNorm)
        got = _exportables(model)[0](window)['features']
    self.assertTrue(torch.equal(got, want))
    self.assertIs(language_model.embedding_norm, norm)


class BuildLfm3AudioG6Test(absltest.TestCase):

  def _make_work(self):
    work = Path(self.create_tempdir().full_path)
    export_dir = work / 'export'
    export_dir.mkdir()
    (export_dir / 'model_quantized.tflite').write_bytes(b'dec')
    (export_dir / 'audio_encoder.tflite').write_bytes(b'aud')
    options_file = work / build_text.OPTIONS_FILE
    options_file.write_bytes(b'opts')
    return types.SimpleNamespace(
        work=work, export_dir=export_dir, options_file=options_file)

  def test_partial_audio_compile_leaves_no_output_dirs(self):
    args = self._make_work()

    def fake_compile(src, output_dir, **kwargs):
      del kwargs
      out_path = Path(output_dir) / (Path(src).stem + '_compiled.tflite')
      if 'audio_encoder' in src:
        g6_test._write_tflite_ops(out_path, [  # pylint: disable=protected-access
            ('encode', [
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
      with self.assertRaisesRegex(SystemExit, 'audio encoder'):
        build_audio.compile_model(args)

    self.assertFalse((args.work / 'compiled').exists())
    self.assertFalse((args.work / 'compiled_audio_encoder').exists())
    leftovers = [p for p in args.work.iterdir() if p.name.startswith('.compiled')]
    self.assertEqual(leftovers, [])

  def test_compile_model_renames_both_on_success(self):
    args = self._make_work()

    def fake_compile(src, output_dir, **kwargs):
      del kwargs
      out_path = Path(output_dir) / (Path(src).stem + '_compiled.tflite')
      sigs = (
          [('encode', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')])]
          if 'audio_encoder' in src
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
      build_audio.compile_model(args)

    self.assertTrue(
        (args.work / 'compiled' / 'model_quantized_compiled.tflite').is_file())
    self.assertTrue(
        (args.work / 'compiled_audio_encoder'
         / 'audio_encoder_compiled.tflite').is_file())

  def test_bundle_refuses_partial_audio_encoder(self):
    args = self._make_work()
    (args.work / 'compiled').mkdir()
    (args.work / 'compiled_audio_encoder').mkdir()
    g6_test._write_tflite_ops(  # pylint: disable=protected-access
        args.work / 'compiled' / 'dec.tflite',
        [('prefill_128', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')]),
         ('decode', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')])],
    )
    g6_test._write_tflite_ops(  # pylint: disable=protected-access
        args.work / 'compiled_audio_encoder' / 'aud.tflite',
        [('encode', [
            (schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP'),
            (schema.BuiltinOperator.ADD, None),
        ])],
    )
    for name in ('embedder_direct.tflite', 'audio_adapter_fp16.tflite',
                 'auxiliary.tflite'):
      (args.export_dir / name).write_bytes(b'ok')

    kind = types.SimpleNamespace(
        TF_LITE_PREFILL_DECODE=1,
        TF_LITE_VISION_ENCODER=2,
        TF_LITE_AUDIO_ENCODER_HW=3,
        TF_LITE_EMBEDDER=4,
        TF_LITE_AUDIO_ADAPTER=5,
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
        build_audio.bundle(args)
    fake_builder_cls.assert_not_called()
    self.assertFalse((args.work / build_audio.BUNDLE).exists())


if __name__ == '__main__':
  absltest.main()
