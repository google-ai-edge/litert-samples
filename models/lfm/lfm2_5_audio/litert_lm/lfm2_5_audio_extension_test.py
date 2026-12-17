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

"""Unit tests for lfm2_5_audio_extension.py (CPU, no checkpoint download).

Run with ../../lfm2_5 on PYTHONPATH: the metadata case composes the text
recipe's extension as the exporter does.
"""

import collections
import os
import tempfile
import types

from absl.testing import absltest
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
import jinja2
import litert_torch
from litert_lm_builder.runtime.proto import llm_metadata_pb2
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension
import numpy as np
import torch
import transformers

import lfm2_5_audio_extension as ext

# The checkpoint's template, shortened to the parts the rewrite touches.
_TEMPLATE = (
    '{{- bos_token -}}'
    '{%- set ns = namespace(system_prompt="") -%}'
    '{%- if messages[0]["role"] == "system" -%}'
    '{%- set ns.system_prompt = messages[0]["content"] -%}'
    '{%- set messages = messages[1:] -%}{%- endif -%}'
    '{%- if ns.system_prompt -%}'
    '{{- "<|im_start|>system\\n" + ns.system_prompt + "<|im_end|>\\n" -}}'
    '{%- endif -%}'
    '{%- for message in messages -%}'
    '{{- "<|im_start|>" + message["role"] + "\\n" -}}'
    '{%- set content = message["content"] -%}'
    '{%- if content is not string -%}'
    '{%- set content = content | tojson -%}{%- endif -%}'
    '{{- content + "<|im_end|>\\n" -}}'
    '{%- endfor -%}'
    '{%- if add_generation_prompt -%}'
    '{{- "<|im_start|>assistant\\n" -}}{%- endif -%}'
)


def _ops(path):
  model = flatbuffer_utils.read_model(path)
  names = {v: k for k, v in vars(schema.BuiltinOperator).items()
           if not k.startswith('_')}
  codes = [max(c.builtinCode, c.deprecatedBuiltinCode)
           for c in model.operatorCodes]
  return model, collections.Counter(
      names[codes[op.opcodeIndex]]
      for sg in model.subgraphs for op in sg.operators)


class Lfm25AudioExtensionTest(absltest.TestCase):

  def test_log_mel_matches_nemo_on_the_valid_rows(self):
    rows, valid = 64, 40
    raw = np.random.default_rng(42).integers(
        -15000, 15000, size=valid * ext.HOP, dtype=np.int16)
    raw[raw == 0] = 2
    pcm = torch.from_numpy(raw.astype(np.float32) / 32768.0)
    # NeMo's front end: pre-emphasis, centered STFT, Slaney mel, log with a
    # 2^-24 guard, per-feature mean and unbiased std over the clip's frames.
    pre = torch.cat([pcm[:1], pcm[1:] - ext.PREEMPH * pcm[:-1]])
    stft = torch.stft(
        pre, n_fft=ext.N_FFT, hop_length=ext.HOP, win_length=ext.WIN_LENGTH,
        window=torch.hann_window(ext.WIN_LENGTH, periodic=False),
        center=True, pad_mode='constant', return_complex=True)
    power = (stft.real**2 + stft.imag**2)[:, :valid]
    logmel = ext.NemoLogMel(rows).eval()
    mel = torch.log(power.T @ (logmel.mel_filters / 256.0) + 2.0**-24).T
    want = ((mel - mel.mean(-1, keepdim=True))
            / (mel.std(-1, unbiased=True, keepdim=True) + 1e-5))

    padded = torch.zeros(1, rows, ext.HOP)
    padded[0, :valid] = pcm.reshape(valid, ext.HOP)
    with torch.no_grad():
      got, v1 = logmel(padded)
    np.testing.assert_array_equal(v1[0].numpy(),
                                  (np.arange(rows) < valid).astype(np.float32))
    self.assertLess(float((got[0, :, :valid] - want).abs().max()), 2e-4)
    self.assertEqual(float(got[0, :, valid:].abs().max()), 0.0)

  def test_audio_graphs_have_builtin_operators_only(self):
    torch.manual_seed(0)
    cfg = ext.ConformerConfig(n_layers=2, d_model=64,
                              subsampling_conv_channels=32, n_heads=4)
    encoder = ext.AudioEncoder(cfg, rows=64).eval()
    adapter = ext.AudioAdapter(64, 128).eval()
    with tempfile.TemporaryDirectory() as td:
      enc_path = os.path.join(td, 'enc.tflite')
      adp_path = os.path.join(td, 'adp.tflite')
      litert_torch.signature(
          'encode', encoder, sample_kwargs={'audio': torch.zeros(1, 64, 160)}
      ).convert().export(enc_path)
      litert_torch.signature(
          'audio_adapter', adapter,
          sample_kwargs={'features': torch.zeros(1, 8, 64)}
      ).convert().export(adp_path)
      for path in (enc_path, adp_path):
        _, ops = _ops(path)
        for op in ('STABLEHLO_COMPOSITE', 'CUSTOM', 'CAST', 'SELECT_V2'):
          self.assertNotIn(op, ops, path)
      model, _ = _ops(enc_path)
      for t in model.subgraphs[0].tensors:
        data = model.buffers[t.buffer].data
        if t.type == schema.TensorType.FLOAT32 and data is not None and (
            len(data) == 4):
          value = abs(float(np.frombuffer(bytes(data), np.float32)[0]))
          if value:
            self.assertGreaterEqual(value, 2.0**-14, t.name)

  def test_refuses_other_encoder_settings(self):
    encoder = {**ext._ENCODER_SETTINGS, 'feat_in': 128, 'n_layers': 17,  # pylint: disable=protected-access
               'd_model': 512, 'subsampling_conv_channels': 256,
               'ff_expansion_factor': 4, 'n_heads': 8, 'conv_kernel_size': 9}
    self.assertEqual(ext.ConformerConfig.from_checkpoint(encoder).n_layers, 17)
    with self.assertRaisesRegex(ValueError, 'xscaling'):
      ext.ConformerConfig.from_checkpoint({**encoder, 'xscaling': True})

  def test_metadata_through_the_stock_resolver(self):
    config = transformers.PretrainedConfig(model_type='lfm2_audio')
    config.text_config = transformers.Lfm2Config(vocab_size=65536)
    export_config = exportable_module_config.ExportableModuleConfig(
        model='small',
        task=exportable_module_config.ExportTask.MULTIMODAL_LM,
        split_cache=True,
        export_audio_encoder=True,
        export_vision_encoder=False,
        extension_modules=['lfm2_5_npu_extension', 'lfm2_5_audio_extension'],
    )
    resolved = extension.resolve_model_extension(config, export_config)
    generic = resolved.get_llm_model_type_proto(
        config, export_config).generic_model
    self.assertTrue(generic.audio_enabled)
    self.assertTrue(generic.skip_mel_spectrogram_extraction)
    self.assertEqual((generic.audio_frame_length, generic.audio_hop_length),
                     (ext.HOP, ext.HOP))

    source = types.SimpleNamespace(
        model=types.SimpleNamespace(
            generation_config=transformers.GenerationConfig(
                eos_token_id=ext.STOP_IDS)),
        model_config=config, tokenizer=None)
    meta = resolved.build_llm_metadata(
        source, export_config, None,
        llm_metadata_pb2.LlmMetadata(jinja_prompt_template=_TEMPLATE))
    self.assertEqual([list(s.token_ids.ids) for s in meta.stop_tokens],
                     [[7], [130]])
    template = jinja2.Environment().from_string(meta.jinja_prompt_template)
    render = lambda content: template.render(
        messages=[{'role': 'system', 'content': 'Perform ASR.'},
                  {'role': 'user', 'content': content}],
        add_generation_prompt=True, bos_token='')
    self.assertEqual(
        render([{'type': 'audio'}, {'type': 'text', 'text': ' hi'}]),
        '<|im_start|>system\nPerform ASR.<|im_end|>\n'
        '<|im_start|>user\n<|audio|> hi<|im_end|>\n<|im_start|>assistant\n')
    self.assertEqual(render([{'type': 'text', 'text': 'hi'}]), render('hi'))


if __name__ == '__main__':
  absltest.main()
