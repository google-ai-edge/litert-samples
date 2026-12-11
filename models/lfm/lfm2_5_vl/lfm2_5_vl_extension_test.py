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

"""Unit tests for lfm2_5_vl_extension.py (CPU, no checkpoint download).

Run with ../lfm2_5 on PYTHONPATH: some cases use the text recipe's extension
on a small LFM2-VL model.
"""

import os
import tempfile
import types

from absl.testing import absltest
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
import jinja2
import litert_torch
from litert_torch.generative.export_hf.core import exportable_module_config
import torch
from transformers.models.lfm2_vl import modeling_lfm2_vl

import lfm2_5_npu_extension as text_ext
import lfm2_5_vl_extension as ext


def _small_vl_model(projector_use_layernorm=False):
  torch.manual_seed(42)
  config = modeling_lfm2_vl.Lfm2VlConfig(
      vision_config={
          'model_type': 'siglip2_vision_model',
          'hidden_size': 64,
          'intermediate_size': 128,
          'num_hidden_layers': 2,
          'num_attention_heads': 4,
          'num_channels': 3,
          'patch_size': 16,
          'num_patches': 256,
          'hidden_act': 'gelu_pytorch_tanh',
          'layer_norm_eps': 1e-6,
          'vision_use_head': False,
      },
      text_config={
          'model_type': 'lfm2',
          'hidden_size': 96,
          'intermediate_size': 192,
          'block_auto_adjust_ff_dim': False,
          'num_hidden_layers': 2,
          'num_attention_heads': 4,
          'num_key_value_heads': 2,
          'vocab_size': 256,
          'layer_types': ['conv', 'full_attention'],
          'conv_L_cache': 3,
          'eos_token_id': 7,
      },
      projector_hidden_size=128,
      projector_hidden_act='gelu',
      projector_use_layernorm=projector_use_layernorm,
      downsample_factor=2,
  )
  model = modeling_lfm2_vl.Lfm2VlForConditionalGeneration(config).eval()
  model.set_attn_implementation('eager')
  return model


class Lfm25VlExtensionTest(absltest.TestCase):

  def test_encoder_and_adapter_match_get_image_features(self):
    model = _small_vl_model()
    encoder, adapter = ext.VisionEncoder(model), ext.VisionAdapter(model)
    torch.manual_seed(7)
    images = torch.randn(1, 1024, 768)
    with torch.no_grad():
      want = model.get_image_features(
          pixel_values=images,
          spatial_shapes=torch.tensor([[32, 32]]),
          pixel_attention_mask=torch.ones((1, 1024), dtype=torch.int32),
      ).pooler_output[0]
      features = encoder(images)
      got = adapter(features)
    # LiteRT-LM copies tokens * row width values into the adapter, tokens
    # being the 1,024 patches over 2 x 2: here every value of every row.
    self.assertEqual(tuple(features.shape), (1, 1024 // 4, 4 * 64))
    self.assertEqual(tuple(got.shape), (1, 256, 96))
    self.assertLess(float((got[0] - want).abs().max()), 2e-5)

  def test_plain_layer_norm_stays_in_range_in_16_bit_floats(self):
    x = torch.linspace(-1500.0, 1500.0, 64).unsqueeze(0)
    weight, bias = torch.randn(64), torch.randn(64)
    want = torch.nn.functional.layer_norm(x, (64,), weight, bias, 1e-6)
    norm = ext.PlainLayerNorm(weight, bias, 1e-6)
    with torch.no_grad():
      self.assertLess(float((norm(x) - want).abs().max()), 2e-5)
      constant = norm(torch.full((1, 64), 3.5))
      self.assertTrue(torch.equal(constant, bias.unsqueeze(0)))
      # Squares of x - mean(x) leave the 16-bit range; the plain form does not.
      d = (x - x.mean()).half()
      self.assertFalse(torch.isfinite(d.pow(2)).all())
      got = norm.half()(x.half()).float()
      self.assertTrue(torch.isfinite(got).all())
      self.assertLess(float((got - want).abs().max()), 2e-2)

  def test_vision_graphs_have_builtin_operators_only(self):
    model = _small_vl_model()
    cfg = exportable_module_config.ExportableModuleConfig(model='small')
    encoder = ext.VisionEncoderExportable(model, cfg).eval()
    adapter = ext.VisionAdapterExportable(model, cfg, tokenizer=None).eval()
    resize = schema.BuiltinOperator.RESIZE_BILINEAR
    composite = schema.BuiltinOperator.STABLEHLO_COMPOSITE
    with tempfile.TemporaryDirectory() as d:
      for name, module, key in ((
          'encoder', encoder, 'vision_768'), ('adapter', adapter,
                                              'vision_adapter')):
        sample = module.get_sample_inputs(model.config)[key][0]
        path = os.path.join(d, f'{name}.tflite')
        litert_torch.convert(module, sample_kwargs=sample,
                             strict_export=False).export(path)
        fb = flatbuffer_utils.read_model(path)
        codes = [fb.operatorCodes[op.opcodeIndex] for op in
                 fb.subgraphs[0].operators]
        self.assertEqual([c.customCode for c in codes if c.customCode], [],
                         name)
        self.assertNotIn(resize, [c.builtinCode for c in codes], name)
        self.assertNotIn(composite, [c.builtinCode for c in codes], name)

  def test_text_patch_reaches_the_vl_decoder_once_and_restores(self):
    model = _small_vl_model()
    lm_head = model.lm_head.weight.clone()
    split = types.SimpleNamespace(split_cache=True)
    language = model.model.language_model
    with text_ext.patch_lfm2_5_model(model, split):
      self.assertTrue(torch.equal(model.lm_head.weight, lm_head * 8))
      # litert-torch enters the patch again for an explicit model_extension.
      with text_ext.patch_lfm2_5_model(model, split):
        self.assertTrue(torch.equal(model.lm_head.weight, lm_head * 8))
      self.assertIsInstance(language.embedding_norm, text_ext.PlainRMSNorm)
      self.assertIsInstance(language.layers[0].conv,
                            text_ext.Lfm2LiteRTShortConv)
    self.assertTrue(torch.equal(model.lm_head.weight, lm_head))
    self.assertNotIsInstance(language.embedding_norm, text_ext.PlainRMSNorm)

  def test_llm_model_type_is_one_512_tile_of_16_pixel_patches(self):
    model = _small_vl_model()
    lfm2 = ext.Lfm25VlExtension().get_llm_model_type_proto(
        model.config, None).lfm2
    self.assertEqual(lfm2.start_of_image_token.token_str, '<|image_start|>')
    self.assertEqual(lfm2.end_of_image_token.token_str, '<|image_end|>')
    self.assertEqual((lfm2.patch_width, lfm2.patch_height), (16, 16))
    self.assertEqual(lfm2.max_num_patches, 1024)
    self.assertEqual(lfm2.pooling_kernel_size, 2)
    self.assertEqual((lfm2.image_tensor_height, lfm2.image_tensor_width),
                     (512, 512))
    self.assertSequenceAlmostEqual(lfm2.normalization_mean, [0.5] * 3)
    self.assertSequenceAlmostEqual(lfm2.normalization_std, [0.5] * 3)

  def test_refuses_a_projector_layer_norm(self):
    model = _small_vl_model(projector_use_layernorm=True)
    with self.assertRaisesRegex(ValueError, 'projector_use_layernorm'):
      ext.VisionAdapter(model)

  def test_vl_templates_drop_earlier_thoughts(self):
    # The thought conditions of the three LFM2.5-VL templates (450M and its
    # Extract; 1.6B and its Extract; 3B), after the exporter's own rewrites.
    turn = (
        '{%- for message in messages -%}'
        '{{- "<|im_start|>" + message.role + "\\n" -}}'
        '{%- if message.content is string -%}'
        '{%- set content = message.content -%}{%- else -%}'
        '{%- set content = "<image>" + message.content[-1].text -%}'
        '{%- endif -%}'
    )
    tail = (
        '{{- content + "<|im_end|>\\n" -}}{%- endfor -%}'
        '{%- if add_generation_prompt -%}'
        '{{- "<|im_start|>assistant\\n" -}}{%- endif -%}'
    )
    last_assistant = (
        '{%- set ns = namespace(last_assistant_index=-1) -%}'
        '{%- for message in messages -%}'
        '{%- if message.role == "assistant" -%}'
        '{%- set ns.last_assistant_index = loop.index0 -%}'
        '{%- endif -%}{%- endfor -%}'
    )
    templates = {
        '450m': last_assistant + turn + (
            '{%- if message.thinking is defined and (keep_past_thinking or'
            ' loop.index0 == ns.last_assistant_index) -%}'
            '{{- "<think>" + message.thinking + "</think>" -}}{%- endif -%}'
            '{%- if not keep_past_thinking and loop.index0 !='
            ' ns.last_assistant_index -%}'
            '{%- set content = content.split("</think>")[-1] | trim -%}'
            '{%- endif -%}') + tail,
        '1_6b': last_assistant + turn + (
            '{%- if message["role"] == "assistant" and not'
            ' keep_past_thinking and loop.index0 !='
            ' ns.last_assistant_index -%}'
            '{%- set content = content.split("</think>")[-1] | trim -%}'
            '{%- endif -%}') + tail,
        '3b': (
            '{%- set ns = namespace(last_user_index=-1) -%}'
            '{%- for message in messages -%}'
            '{%- if message.role == "user" -%}'
            '{%- set ns.last_user_index = loop.index0 -%}'
            '{%- endif -%}{%- endfor -%}') + turn + (
                '{%- set keep_thinking = preserve_thinking or loop.index0 >'
                ' ns.last_user_index -%}'
                '{%- if not keep_thinking -%}'
                '{%- set content = content.split("</think>")[-1] | trim -%}'
                '{%- endif -%}') + tail,
    }
    messages = [
        {'role': 'user', 'content': [{'type': 'image'},
                                     {'type': 'text', 'text': 'Read it.'}]},
        {'role': 'assistant', 'content': '<think>plan</think>11, 12',
         'thinking': 'plan'},
    ]
    follow_up = {'role': 'user', 'content': [{'type': 'text', 'text': 'Next?'}]}
    for name, template in templates.items():
      tpl = jinja2.Environment().from_string(
          text_ext.history_stable_template(template))
      first = tpl.render(messages=messages, add_generation_prompt=False)
      second = tpl.render(messages=[*messages, follow_up],
                          add_generation_prompt=True)
      self.assertNotIn('think>', first, name)
      self.assertTrue(second.startswith(first), name)
      self.assertIn('<|im_start|>user\n<image>Read it.<|im_end|>\n', first,
                    name)


if __name__ == '__main__':
  absltest.main()
