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
import tempfile

from absl.testing import absltest
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
import numpy as np
import torch

import litert_torch
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.export_hf.model_ext import testing as ext_testing
import lfm3_g6_extension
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


if __name__ == '__main__':
  absltest.main()
