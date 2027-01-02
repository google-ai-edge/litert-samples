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

"""Offline unit tests for lfm3_speech_npu_export.py."""

import ast
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

try:
  import torch  # pylint: disable=g-import-not-at-top
  import lfm3_speech_npu_export as sp  # pylint: disable=g-import-not-at-top
except ImportError:
  torch = None
  sp = None


class Lfm3SpeechNpuExportTest(unittest.TestCase):

  def test_module_parses_and_has_no_lfm25_code(self):
    src = (HERE / "lfm3_speech_npu_export.py").read_text()
    tree = ast.parse(src)
    defs = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    for required in (
        "Lfm3FrameEmbedNpu",
        "Lfm3DepthProjNpu",
        "Lfm3DepthPassNpu",
        "Lfm3CodecChunkNpu",
        "export_lfm3_speech_graphs",
        "compile_speech_graphs",
        "speech_compile_sources",
    ):
      self.assertIn(required, defs)
    self.assertNotIn("Lfm25AudioVocoderNpu", defs)
    self.assertIn("qualcomm_vtcm_size=0", src)
    self.assertNotIn("qualcomm_vtcm_size=4", src)

  @unittest.skipIf(sp is None, "torch/safetensors not installed in test env")
  def test_speech_compile_sources_prefixes(self):
    root = Path("/tmp/speech")
    self.assertEqual(
        [p.name for p in sp.speech_compile_sources(root, prefix="lfm3_audio")],
        [
            "lfm3_audio_depth_proj_quantized.tflite",
            "lfm3_audio_depth_pass_quantized.tflite",
            "lfm3_audio_codec_decoder_f12_quantized.tflite",
        ],
    )
    self.assertEqual(
        [p.name for p in sp.speech_compile_sources(root, prefix="lfm3_omni")],
        [
            "lfm3_omni_depth_proj_quantized.tflite",
            "lfm3_omni_depth_pass_quantized.tflite",
            "lfm3_omni_codec_decoder_f12_quantized.tflite",
        ],
    )

  @unittest.skipIf(sp is None, "torch/safetensors not installed in test env")
  def test_rms_norm_and_rotation_helpers(self):
    x = torch.randn(1, 4, 8)
    w = torch.ones(8)
    y = sp.rms_norm_scaled(x, w, eps=1e-5)
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    self.assertTrue(torch.allclose(y, ref, atol=1e-5))

    rot = sp.rotate_half_matrix(8)
    self.assertEqual(tuple(rot.shape), (8, 8))
    self.assertTrue(torch.allclose(rot @ rot.T, torch.eye(8), atol=1e-6))


if __name__ == "__main__":
  unittest.main()
