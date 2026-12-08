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

"""Tests for lfm3_omni_g6_extension.py (CPU, no weights).

  python lfm3_omni_g6_extension_test.py

with the README's five folders on PYTHONPATH. The model is a tiny random
LFM3-Omni built from the checkpoint's own remote code (its code, configs,
processors, tokenizer and template are the only download): a 4-layer vision
tower, a 4-layer speech encoder and a 4-layer LFM3 decoder, 64 wide.
"""

import functools
import re

from absl.testing import absltest
from huggingface_hub import snapshot_download
import numpy as np
from PIL import Image
import torch
import transformers

from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.export_hf.model_ext import testing as ext_testing
import build_lfm3_omni_2b_g6 as build
import lfm3_audio_extension as audio_ext
import lfm3_audio_g6_extension as audio_g6
import lfm3_g6_extension
import lfm3_omni_g6_extension as omni
import lfm3_vl_extension as vl
import lfm3_vl_g6_extension as vl_g6


@functools.cache
def _source_dir():
  return snapshot_download(
      build.MODEL_ID, revision=build.REVISION,
      allow_patterns=[f for f in build.SOURCE_FILES
                      if f != 'model.safetensors'])


def _tiny_config():
  config = transformers.AutoConfig.from_pretrained(
      _source_dir(), trust_remote_code=True)
  vision = config.vision_config
  vision.hidden_size, vision.intermediate_size = 64, 96
  vision.num_attention_heads, vision.num_key_value_heads = 4, 2
  vision.layer_types = ['conv', 'full_attention', 'conv', 'full_attention']
  vision.num_hidden_layers = len(vision.layer_types)
  enc = config.audio_encoder_config
  enc.hidden_size, enc.conv_channels = 64, 16
  lfm = enc.text_config
  lfm.hidden_size, lfm.intermediate_size = 64, 96
  lfm.layer_types = ['conv', 'full_attention', 'conv', 'full_attention']
  lfm.num_hidden_layers = len(lfm.layer_types)
  lfm.num_attention_heads, lfm.num_key_value_heads = 4, 2
  text = config.text_config
  text.hidden_size, text.intermediate_size = 64, 96
  text.layer_types = ['conv', 'sliding_attention', 'conv', 'full_attention']
  text.num_hidden_layers = len(text.layer_types)
  text.num_attention_heads, text.num_key_value_heads, text.head_dim = 4, 2, 16
  text.sliding_window = 8
  depth = config.depth_config
  depth.hidden_size, depth.intermediate_size = 32, 48
  depth.num_attention_heads, depth.num_key_value_heads, depth.head_dim = 4, 2, 8
  config.projector_hidden_size = 80
  for c in (config, vision, enc, lfm, text, depth):
    c.dtype = torch.float32
    c._attn_implementation = 'eager'  # pylint: disable=protected-access
  return config


@functools.cache
def _tiny_model(seed=0):
  torch.manual_seed(seed)
  model = transformers.AutoModelForMultimodalLM.from_config(
      _tiny_config(), trust_remote_code=True, dtype=torch.float32).eval()
  # Non-trivial norm, conv and bias weights (their init is ones / small).
  with torch.no_grad():
    for name, p in model.named_parameters():
      if name.endswith('norm.weight'):
        p.copy_(1.0 + 0.3 * torch.randn_like(p))
      elif name.endswith('conv.conv.weight'):
        p.copy_(0.5 * torch.randn_like(p))
      elif name.endswith('bias'):
        p.copy_(0.1 * torch.randn_like(p))
  return model


def _picture():
  """A random 512 x 512 picture with a flat region."""
  u8 = np.random.default_rng(0).integers(
      0, 256, size=(vl.IMAGE_SIZE, vl.IMAGE_SIZE, 3), dtype=np.uint8)
  u8[: vl.IMAGE_SIZE // 4] = (12, 200, 77)
  return u8


def _clip(seconds):
  """Tones under noise, the last sample non-zero."""
  t = np.arange(int(seconds * audio_ext.SAMPLE_RATE)) / audio_ext.SAMPLE_RATE
  x = sum(0.2 * np.sin(2 * np.pi * f * t) for f in (180.0, 520.0, 1330.0))
  x = x + 0.02 * np.random.default_rng(1).standard_normal(t.size)
  x[-1] = 0.05
  return x.astype(np.float32)


def _encoders(model):
  """Both encoders and adapters, as the export builds them."""
  config = exportable_module_config.ExportableModuleConfig(model='dummy')
  return (vl_g6.Lfm3VlG6VisionEncoderExportable(model, config),
          vl.Lfm3VlVisionAdapterExportable(model, config, None),
          audio_g6.Lfm3AudioG6EncoderExportable(model, config),
          audio_g6.Lfm3AudioG6AdapterExportable(model, config, None))


def _rows(model, u8, pcm):
  """The image's and the clip's rows from the exportables."""
  vision, vision_adapter, audio, audio_adapter = _encoders(model)
  images = torch.from_numpy(u8.astype(np.float32) * np.float32(1 / 255))[None]
  window = np.zeros(audio_ext.WINDOW_ROWS * audio_ext.HOP, np.float32)
  window[:pcm.size] = pcm
  window = torch.from_numpy(window.reshape(1, -1, audio_ext.HOP))
  with torch.no_grad():
    image = vision_adapter(vision(images)['features'])['mm_embedding'][0]
    clip = audio_adapter(audio(window)['features'])['projected_features'][0]
  return image, clip


class Lfm3OmniG6ExtensionTest(ext_testing.ModelExtensionTestMixin,
                              absltest.TestCase):
  extension_cls = omni.Lfm3OmniG6Extension

  def test_encoders_match_transformers(self):
    """Both G6 encoders and adapters against transformers' tower, encoder and
    projectors, fed by the checkpoint's image processor and feature
    extractor."""
    model = _tiny_model()
    u8, pcm = _picture(), _clip(2.37)
    image, clip = _rows(model, u8, pcm)
    processed = transformers.AutoImageProcessor.from_pretrained(
        _source_dir(), trust_remote_code=True)(
            images=[Image.fromarray(u8)], do_resize=False, return_tensors='pt')
    features = transformers.AutoFeatureExtractor.from_pretrained(
        _source_dir(), trust_remote_code=True)(
            pcm, sampling_rate=audio_ext.SAMPLE_RATE, return_tensors='pt')
    with torch.no_grad():
      want_image = model.model.get_image_features(
          processed['pixel_values'], processed['image_grid_thw'])
      want_clip = model.model.get_audio_features(
          features['input_features'], features['feature_attention_mask'])
    # LiteRT-LM counts one audio token per 1,280 samples, rounded up.
    self.assertEqual(want_clip.shape[0], -(-pcm.size // 1280))
    for name, ours, want in (('image', image, want_image),
                             ('audio', clip[:want_clip.shape[0]], want_clip)):
      self.assertEqual(ours.shape, want.shape)
      delta = float((ours - want).abs().max())
      scale = float(want.abs().max())
      print(f'{name}: {want.shape[0]} tokens, max |d| {delta:.2e} of max |x|'
            f' {scale:.2e}')
      self.assertLessEqual(delta, 1e-5 * max(scale, 1.0))

  def test_decoder_extension_patches_only_the_language_model(self):
    """The resolver adds the G6 decoder extension, which patches the Omni
    model's language model, leaves both encoders as they are and restores
    the model on exit."""
    config = _tiny_config()
    # As build_lfm3_omni_2b_g6.py passes them.
    extension.load_extension_modules(
        ['lfm3_g6_extension', 'lfm3_omni_g6_extension'])
    resolved = extension.resolve_model_extension(config, None)
    self.assertEqual(
        [type(e) for e in resolved.extensions],
        [omni.Lfm3OmniG6Extension, lfm3_g6_extension.Lfm3G6Extension])
    export_config = exportable_module_config.ExportableModuleConfig(
        model='dummy', split_cache=True, externalize_embedder=True)
    self.assertIsNone(
        resolved.get_prefill_decode_exportables(config, export_config))
    model = _tiny_model(seed=1)
    language_model = model.model.language_model
    norm = language_model.embedding_norm
    u8, pcm = _picture(), _clip(1.0)
    want = _rows(model, u8, pcm)
    with resolved.patch_model(model, export_config):
      self.assertIsInstance(language_model.embedding_norm,
                            lfm3_g6_extension.PlainRMSNorm)
      got = _rows(model, u8, pcm)
    for a, b in zip(got, want):
      self.assertTrue(torch.equal(a, b))
    self.assertIs(language_model.embedding_norm, norm)

  def test_model_type_has_both_inputs(self):
    export_config = exportable_module_config.ExportableModuleConfig(
        model='dummy', task='multimodal_lm')
    generic = self.get_extension().get_llm_model_type_proto(
        None, export_config).generic_model
    self.assertTrue(generic.image_enabled)
    self.assertEqual((generic.image_tensor_height, generic.image_tensor_width),
                     (vl.IMAGE_SIZE, vl.IMAGE_SIZE))
    self.assertTrue(generic.audio_enabled)
    self.assertTrue(generic.skip_mel_spectrogram_extraction)
    self.assertEqual(
        re.findall(generic.delimiter_regex,
                   '<|vision_start|><image_soft_token><|vision_end|>'
                   '<|vision_start|><|audio|><|vision_end|>'),
        ['<image_soft_token>', '<|audio|>'])


if __name__ == '__main__':
  absltest.main()
