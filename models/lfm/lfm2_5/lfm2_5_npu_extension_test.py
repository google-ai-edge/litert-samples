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

"""Unit tests for lfm2_5_npu_extension.py (CPU, no checkpoint download)."""

import copy
import json
import pathlib
import tempfile
import types
from unittest import mock

from absl.testing import absltest
from ai_edge_litert import schema_py_generated as schema
import flatbuffers
from flatbuffers import flexbuffers as flex
import jinja2
import numpy as np
import torch
from transformers.models.lfm2 import modeling_lfm2

from litert_torch.generative.export_hf import export
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import weights_loader
from litert_torch.generative.export_hf.core.split_cache import attention as _split_cache_attention  # pylint: disable=unused-import  # Registers lrt_split_cache_attention.
from litert_torch.generative.export_hf.core.split_cache import attention_mask
from litert_torch.generative.export_hf.core.split_cache import cache as split_cache
from litert_torch.generative.export_hf.experimental.composites import short_conv as short_conv_composite
from litert_torch.generative.export_hf.model_ext import metadata_builder
from litert_torch.generative.export_hf.model_ext import patches
from litert_torch.generative.export_hf.model_ext import testing as ext_testing
from litert_lm_builder.runtime.proto import llm_metadata_pb2

import build_lfm2_5
import lfm2_5_npu_extension as ext_mod

_NPU_SETTINGS = (
    'enable_neon_for_npu_greedy_sampling',
    'use_hw_masking_for_npu',
    'use_hw_cache_update_for_npu',
)

_SPLIT = types.SimpleNamespace(split_cache=True)


def _dummy_lfm2_config(
    vocab_size=64,
    hidden_size=64,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    conv_L_cache=3,
    conv_bias=False,
    bos_token_id=1,
    eos_token_id=7,
):
  return modeling_lfm2.Lfm2Config(
      vocab_size=vocab_size,
      hidden_size=hidden_size,
      intermediate_size=intermediate_size,
      block_auto_adjust_ff_dim=False,
      num_hidden_layers=3,
      num_attention_heads=num_attention_heads,
      num_key_value_heads=num_key_value_heads,
      conv_L_cache=conv_L_cache,
      conv_bias=conv_bias,
      layer_types=['conv', 'full_attention', 'conv'],
      full_attn_idxs=[1],
      bos_token_id=bos_token_id,
      eos_token_id=eos_token_id,
      pad_token_id=0,
  )


def _dummy_lfm2_model(**kwargs):
  torch.manual_seed(0)
  cfg = _dummy_lfm2_config(**kwargs)
  cfg._attn_implementation = 'eager'  # pylint: disable=protected-access
  model = modeling_lfm2.Lfm2ForCausalLM(cfg).eval()
  with torch.no_grad():
    for name, p in model.named_parameters():
      if name.endswith(('norm.weight', 'layernorm.weight')):
        p.copy_(0.5 + torch.rand_like(p))
      elif name.endswith('conv.conv.weight'):
        p.copy_(0.5 * torch.randn_like(p))
  return model


class PatchTest(absltest.TestCase):

  def test_short_conv_matches_composite(self):
    torch.manual_seed(0)
    cases = ((1, None), (8, None), (8, 8), (8, 5), (8, 1))
    for bias in (False, True):
      cfg = _dummy_lfm2_config(hidden_size=16, conv_L_cache=3, conv_bias=bias)
      original = modeling_lfm2.Lfm2ShortConv(cfg, layer_idx=0).eval()
      conv = ext_mod.Lfm2LiteRTShortConv(original)
      for t, real in cases:
        with self.subTest(bias=bias, t=t, real=real):
          x = torch.randn(1, t, 16)
          state = torch.randn(1, 2, 16)  # conv_L_cache - 1 = 2
          cache = types.SimpleNamespace(
              layers=[types.SimpleNamespace(conv_states=state)]
          )
          mask, num_valid = None, None
          if real is not None:
            mask = torch.arange(t)[None] < real
            num_valid = torch.tensor([real], dtype=torch.int32)
          with mock.patch.object(
              short_conv_composite,
              'short_conv',
              wraps=short_conv_composite.short_conv,
          ) as composite:
            got = conv(x, past_key_values=cache, attention_mask=mask)
          self.assertEqual(composite.call_count, int(t > 1 or real is not None))
          want, want_state = short_conv_composite.short_conv(
              in_proj_out=original.in_proj(x),
              conv_state=state,
              conv_weight=original.conv.weight,
              conv_bias=original.conv.bias,
              num_valid_tokens=num_valid,
          )
          torch.testing.assert_close(
              got, original.out_proj(want), rtol=1e-5, atol=1e-5
          )
          torch.testing.assert_close(
              cache.layers[0].conv_states, want_state, rtol=0, atol=0
          )

  def test_non_split_cache_export_stops(self):
    model = _dummy_lfm2_model()
    head = model.lm_head
    with self.assertRaisesRegex(NotImplementedError, 'split_cache'):
      with ext_mod.patch_lfm2_5_model(
          model, types.SimpleNamespace(split_cache=False)
      ):
        pass
    self.assertIs(model.lm_head, head)

  def test_moves_final_norm_scale_into_lm_head(self):
    model = _dummy_lfm2_model()
    table = model.model.embed_tokens.weight.detach().clone()
    norm_weight = model.model.embedding_norm.weight.detach().clone()
    eps = model.model.embedding_norm.variance_epsilon
    x = torch.randn(2, 3, 64) * 50
    want = model.lm_head(ext_mod.PlainRMSNorm(norm_weight, eps)(x))
    with ext_mod.patch_lfm2_5_model(model, _SPLIT):
      head, norm = model.lm_head, model.model.embedding_norm
      self.assertTrue(torch.equal(head.weight, table * 8))
      self.assertTrue(torch.equal(norm.weight, norm_weight / 8))
      self.assertTrue(torch.equal(model.model.embed_tokens.weight, table))
      self.assertTrue(torch.equal(head(norm(x)), want))
    self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)

  def test_moves_ffn_norm_scale_into_w1_w3(self):
    model = _dummy_lfm2_model()
    layer = model.model.layers[0]
    mlp = layer.feed_forward
    w1, w3 = (w.weight.detach().clone() for w in (mlp.w1, mlp.w3))
    norm_weight = layer.ffn_norm.weight.detach().clone()
    eps = layer.ffn_norm.variance_epsilon
    x = torch.randn(2, 3, 64) * 50
    want = mlp(ext_mod.PlainRMSNorm(norm_weight, eps)(x))
    with ext_mod.patch_lfm2_5_model(model, _SPLIT):
      self.assertTrue(torch.equal(mlp.w1.weight, w1 * 4))
      self.assertTrue(torch.equal(mlp.w3.weight, w3 * 4))
      self.assertTrue(torch.equal(layer.ffn_norm.weight, norm_weight / 4))
      self.assertTrue(torch.equal(mlp(layer.ffn_norm(x)), want))
    self.assertTrue(torch.equal(mlp.w1.weight, w1))
    self.assertIsInstance(layer.ffn_norm, modeling_lfm2.Lfm2RMSNorm)

  def test_fused_gate_up_mlp_stops_and_restores(self):
    model = _dummy_lfm2_model()
    layer = model.model.layers[0]
    norm, head = layer.ffn_norm, model.lm_head
    del layer.feed_forward.w1  # as the fused gate-up MLP has no w1 or w3
    with self.assertRaisesRegex(ValueError, 'fuse_gate_up'):
      with ext_mod.patch_lfm2_5_model(model, _SPLIT):
        pass
    self.assertIs(layer.ffn_norm, norm)
    self.assertIs(model.lm_head, head)

  def test_refuses_meta_weights(self):
    with weights_loader.init_params_on_meta():
      model = modeling_lfm2.Lfm2ForCausalLM(_dummy_lfm2_config())
    norm, head = model.model.embedding_norm, model.lm_head
    with self.assertRaisesRegex(ValueError, 'use_v2'):
      with ext_mod.patch_lfm2_5_model(model, _SPLIT):
        pass
    self.assertIs(model.model.embedding_norm, norm)
    self.assertIs(model.lm_head, head)

  def test_rotate_half_by_matmul(self):
    x = torch.randn(1, 16, 5, 64)
    torch.testing.assert_close(
        ext_mod.rotate_half_by_matmul(x),
        modeling_lfm2.rotate_half(x),
        rtol=0,
        atol=0,
    )

  def test_plain_rms_norm_matches_rms_norm_across_scales(self):
    weight = torch.nn.Parameter(torch.rand(64) + 0.5)
    norm = ext_mod.PlainRMSNorm(weight, 1e-5)
    for scale in (1e-4, 1e-2, 1.0, 100.0, 1000.0):
      x = torch.randn(2, 3, 64) * scale
      want = weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
      torch.testing.assert_close(norm(x), want, rtol=1e-5, atol=1e-6)

  def test_real_slots_from_split_mask(self):
    builder = attention_mask.SplitAttentionMask(context_size=16)
    valid = torch.tensor([[True] * 5 + [False] * 3])
    mask = builder(
        torch.zeros((1, 8), dtype=torch.int32), torch.tensor(4), valid
    )
    self.assertTrue(
        torch.equal(ext_mod._real_slots_from_split_mask(mask), valid)
    )
    causal = torch.ones(8, 8, dtype=torch.bool).tril()
    for masked in (-1e9, float('-inf')):
      block = torch.where(causal & valid, 0.0, masked)
      litert_mask = torch.cat([torch.zeros(8, 4), block], -1)[None, None]
      self.assertTrue(
          torch.equal(ext_mod._real_slots_from_split_mask(litert_mask), valid)
      )

  def test_query_blocks_equal_one_block(self):
    torch.manual_seed(0)
    cfg = _dummy_lfm2_config(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2
    )
    cfg._attn_implementation = 'lrt_split_cache_attention'  # pylint: disable=protected-access
    attention = modeling_lfm2.Lfm2Attention(cfg, layer_idx=0).eval()
    s, head_dim = 40, 16
    caches = (torch.randn(1, 2, s, head_dim), torch.randn(1, 2, head_dim, s))
    for t in (32, 64, 128):
      with self.subTest(t=t):
        hidden = torch.randn(1, t, 64)
        angles = torch.arange(t)[None, :, None] * torch.rand(1, 1, head_dim)
        mask = attention_mask.SplitAttentionMask(context_size=s)(
            torch.zeros((1, t), dtype=torch.int32),
            torch.tensor(10),
            torch.arange(t)[None] < t - 5,
        )
        run = lambda: ext_mod._attention_forward(
            attention,
            hidden,
            (angles.cos(), angles.sin()),
            mask,
            split_cache.LiteRTLMSplitCacheLayer(*caches),
            k_ts_idx=2,
            v_ts_idx=3,
        )[0]
        with mock.patch.object(ext_mod, '_QUERY_BLOCK', t):
          one_block = run()
        in_blocks = run()
        torch.testing.assert_close(in_blocks, one_block, rtol=1e-5, atol=1e-5)


class TemplateTest(absltest.TestCase):

  def _render_jinja(self, tpl, messages, add_generation_prompt=True):
    env = jinja2.Environment()
    env.globals['raise_exception'] = lambda m: (_ for _ in ()).throw(
        ValueError(m)
    )
    return env.from_string(tpl).render(
        messages=messages, add_generation_prompt=add_generation_prompt, bos_token=''
    )

  def test_older_lfm25_template_normalizes_litert_lm_content_list(self):
    # Exact pattern from LFM2.5-350M-Base / 1.2B-Base / 1.2B-JP-202606
    raw = (
        '{{- bos_token -}}{%- set system_prompt = "" -%}'
        '{%- set ns = namespace(system_prompt="") -%}'
        '{%- if messages[0]["role"] == "system" -%} '
        '{%- set ns.system_prompt = messages[0]["content"] -%} '
        '{%- set messages = messages[1:] -%}{%- endif -%}'
        '{%- if ns.system_prompt -%} '
        '{{- "<|im_start|>system\\n" + ns.system_prompt + "<|im_end|>\\n" -}}'
        '{%- endif -%}'
        '{%- for message in messages -%} '
        '{{- "<|im_start|>" + message["role"] + "\\n" -}} '
        '{%- set content = message["content"] -%} '
        '{%- if content is not string -%} {%- set content = content | tojson -%}'
        ' {%- endif -%} {{- content + "<|im_end|>\\n" -}}{%- endfor -%}'
        '{%- if add_generation_prompt -%} {{- "<|im_start|>assistant\\n" -}}'
        '{%- endif -%}'
    )
    fixed = ext_mod.history_stable_template(raw)
    str_msgs = [
        {'role': 'system', 'content': 'Be brief.'},
        {'role': 'user', 'content': 'What is 17 + 25?'},
    ]
    list_msgs = [
        {'role': 'system', 'content': [{'type': 'text', 'text': 'Be brief.'}]},
        {
            'role': 'user',
            'content': [{'type': 'text', 'text': 'What is 17 + 25?'}],
        },
    ]
    self.assertEqual(
        self._render_jinja(fixed, str_msgs), self._render_jinja(raw, str_msgs)
    )
    self.assertEqual(
        self._render_jinja(fixed, list_msgs), self._render_jinja(raw, str_msgs)
    )

  def test_history_thinking_dropped_across_all_variants(self):
    # Variant A: 350M / 1.2B-Instruct / 1.2B-Thinking (`last_assistant_index`)
    tpl_a = (
        '{{- bos_token -}}'
        '{%- set preserve_thinking = preserve_thinking | default(false) -%}'
        '{%- set ns = namespace(last_assistant_index=0) -%}'
        '{%- for message in messages -%}'
        '{{- "<|im_start|>" + message["role"] + "\\n" -}}'
        '{%- if message["role"] == "assistant" -%}'
        '{%- set keep_thinking = preserve_thinking or loop.index0 == ns.last_assistant_index -%}'
        '{%- if message["reasoning_content"] and keep_thinking -%}'
        '{{- "<think>" + message["reasoning_content"] + "</think>" -}}'
        '{%- endif -%}'
        '{{- message["content"] + "<|im_end|>\\n" -}}'
        '{%- else -%}{{- message["content"] + "<|im_end|>\\n" -}}{%- endif -%}'
        '{%- endfor -%}'
    )
    fixed_a = ext_mod.history_stable_template(tpl_a)
    msgs = [
        {'role': 'assistant', 'content': '42', 'reasoning_content': 'secret'},
        {'role': 'tool', 'content': 'ok'},
    ]
    self.assertNotIn('secret', self._render_jinja(fixed_a, msgs, False))

    # Variant B: 1.2B-JP (`keep_past_thinking` + `last_assistant_index`)
    tpl_jp = (
        '{{- bos_token -}}'
        '{%- set keep_past_thinking = keep_past_thinking | default(false) -%}'
        '{%- set ns = namespace(last_assistant_index=0) -%}'
        '{%- for message in messages -%}'
        '{%- set content = message["content"] -%}'
        '{%- if content is not string -%}{%- set content = content | tojson -%}{%- endif -%}'
        '{%- if message["role"] == "assistant" and not keep_past_thinking and loop.index0 != ns.last_assistant_index -%}'
        '{%- if "</think>" in content -%}{%- set content = content.split("</think>")[-1] | trim -%}{%- endif -%}'
        '{%- endif -%}'
        '{{- content -}}'
        '{%- endfor -%}'
    )
    fixed_jp = ext_mod.history_stable_template(tpl_jp)
    self.assertEqual(
        self._render_jinja(
            fixed_jp,
            [{'role': 'assistant', 'content': '<think>abc</think>\nこんにちは'}],
            False,
        ),
        'こんにちは',
    )


class Lfm25NpuExtensionTest(
    ext_testing.ModelExtensionTestMixin, absltest.TestCase
):
  extension_cls = ext_mod.Lfm25NpuExtension

  def get_sample_export_config(self):
    return exportable_module_config.ExportableModuleConfig(
        model='dummy', split_cache=True
    )

  def get_sample_model(self):
    return _dummy_lfm2_model()

  def _checkpoint(self):
    ckpt_dir = self.create_tempdir()
    ckpt_dir.create_file(
        'config.json', content=json.dumps({'model_type': 'lfm2'})
    )
    return ckpt_dir.full_path

  def test_split_cache_export_turns_on_handwritten_npu_components(self):
    plan = export.export(self._checkpoint(), split_cache=True, dry_run=True)
    self.assertEqual(plan.target, 'npu')
    for name in _NPU_SETTINGS:
      self.assertIs(plan.export_kwargs[name], True)
      self.assertEqual(plan.sources[name], export.SOURCE_MODEL)
    self.assertEqual(
        plan.export_kwargs['quantization_recipe'], 'weight_only_wi8_afp32'
    )
    self.assertTrue(plan.export_kwargs['use_jinja_template'])
    self.assertIsNone(plan.export_kwargs.get('litert_lm_llm_metadata_override'))

  def test_split_cache_padded_prefill_matches_decode(self):
    export_config = exportable_module_config.ExportableModuleConfig(
        model='dummy',
        prefill_lengths=[8],
        cache_length=16,
        cache_lengths=[16],
        split_cache=True,
        k_ts_idx=2,
        v_ts_idx=3,
    )
    config = _dummy_lfm2_config(
        vocab_size=32, hidden_size=16, intermediate_size=32
    )
    with patches.get_patch_context('lfm2', export_config):
      model = modeling_lfm2.Lfm2ForCausalLM(config).eval()
    programs = ext_testing.assert_tiny_prefill_decode_torch_export(
        self.get_extension(), model, export_config=export_config
    )

    head_dim = config.hidden_size // config.num_attention_heads

    def make_inputs(embeddings, valid_mask, time_step=0, cache=None):
      seq_len = embeddings.shape[1]
      return {
          'embeddings': embeddings,
          'pos_emb': {
              'cos': torch.ones(1, seq_len, 1, head_dim),
              'sin': torch.zeros(1, seq_len, 1, head_dim),
          },
          'mask': {
              'global': attention_mask.build_full_mask(
                  torch.zeros((1, seq_len), dtype=torch.int32),
                  None,
                  export_config.cache_length,
                  torch.tensor(time_step, dtype=torch.int32),
                  valid_mask,
              )
          },
          'kv_cache': cache
          or split_cache.LiteRTLMSplitCache.create_from_config(
              config, export_config
          ),
      }

    num_real = 5
    embeddings = torch.randn(1, 8, 16)
    valid_mask = (torch.arange(8) < num_real).unsqueeze(0)
    prefill_outs = programs['prefill_8'].module()(
        **make_inputs(embeddings, valid_mask)
    )
    self.assertEqual(
        set(prefill_outs),
        {'kv_slice_c_0', 'kv_slice_k_1', 'kv_slice_v_1', 'kv_slice_c_2'},
    )

    decode = programs['decode'].module()
    cache = split_cache.LiteRTLMSplitCache.create_from_config(
        config, export_config
    )
    for i in range(num_real):
      dec_outs = decode(
          **make_inputs(
              embeddings[:, i : i + 1],
              torch.ones(1, 1, dtype=torch.bool),
              time_step=i,
              cache=cache,
          )
      )
      cache.layers[0].conv_states = dec_outs['kv_slice_c_0']
      cache.layers[2].conv_states = dec_outs['kv_slice_c_2']
      cache.layers[1].keys[0][:, :, i : i + 1, :] = dec_outs['kv_slice_k_1']
      cache.layers[1].values[0][:, :, :, i : i + 1] = dec_outs['kv_slice_v_1']

    torch.testing.assert_close(
        prefill_outs['kv_slice_c_0'], cache.layers[0].conv_states, rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        prefill_outs['kv_slice_c_2'], cache.layers[2].conv_states, rtol=1e-5, atol=1e-5
    )

  def test_executor_metadata_has_conv_and_global_caches_and_npu_flags(self):
    config = _dummy_lfm2_config()
    source_model_artifacts = export_lib.SourceModelArtifacts(
        model=types.SimpleNamespace(config=config),
        model_config=config,
        text_model_config=config,
        tokenizer=types.SimpleNamespace(),
    )
    export_config = exportable_module_config.ExportableModuleConfig(
        model='dummy',
        split_cache=True,
        cache_length=2048,
        **self.get_extension().get_export_defaults({}).export_kwargs,
    )
    executor_metadata = metadata_builder.build_executor_metadata(
        source_model_artifacts,
        export_config,
        export_lib.ExportedModelArtifacts(),
    )
    llm_meta = executor_metadata.llm_executor_metadata
    buffers = {b.prefill_input_name: b for b in llm_meta.state_buffers}
    sb = metadata_builder.executor_metadata_pb2.StateBuffer
    self.assertEqual(buffers['kv_cache_c_0'].type, sb.TYPE_LINEAR_ATTENTION)
    self.assertEqual(buffers['kv_cache_c_2'].type, sb.TYPE_LINEAR_ATTENTION)
    self.assertEqual(buffers['kv_cache_k_1'].type, sb.TYPE_GLOBAL_KEY_CACHE)
    self.assertEqual(buffers['kv_cache_v_1'].type, sb.TYPE_GLOBAL_VALUE_CACHE)
    self.assertEqual(buffers['kv_cache_k_1'].maximum_sequence_length, 2048)
    npu_meta = executor_metadata.llm_npu_executor_metadata
    for name in _NPU_SETTINGS:
      self.assertTrue(getattr(npu_meta, name))

  def test_stops_come_from_eos_id_for_65k_and_128k_models(self):
    for eos in (7, [124900]):
      model = types.SimpleNamespace(
          generation_config=types.SimpleNamespace(eos_token_id=eos)
      )
      meta = llm_metadata_pb2.LlmMetadata()
      meta.stop_tokens.add().token_str = '<|im_end|>'
      meta.jinja_prompt_template = (
          '{{- bos_token -}}{%- if add_generation_prompt -%}'
          '{{- "<|im_start|>assistant\\n<think>" -}}{%- endif -%}'
      )
      meta = self.get_extension().build_llm_metadata(
          types.SimpleNamespace(model=model, tokenizer=None), None, None, meta
      )
      want = [eos] if isinstance(eos, int) else eos
      self.assertEqual(
          [list(t.token_ids.ids) for t in meta.stop_tokens], [[i] for i in want]
      )
      self.assertEqual(
          [(c.channel_name, c.start, c.end) for c in meta.channels],
          [('thought', '<think>', '</think>')],
      )

  def test_g6_split_subgraph_merge_remaps_signatures_and_64bit_offsets(self):

    def make_tensor(name: str) -> schema.TensorT:
      t = schema.TensorT()
      t.name = name
      t.shape = [1, 4]
      t.type = schema.TensorType.FLOAT32
      t.buffer = 0
      return t

    def make_tmap(arg: str, tidx: int) -> schema.TensorMapT:
      tm = schema.TensorMapT()
      tm.name = arg
      tm.tensorIndex = tidx
      return tm

    def pack_mt(mt: schema.ModelT) -> bytes:
      b = flatbuffers.Builder(4096)
      r = mt.Pack(b)
      b.Finish(r, file_identifier=b'TFL3')
      return bytes(b.Output())

    def flex_opts(name: str, off: int, sz: int) -> bytes:
      fb = flex.Builder()
      with fb.Map():
        fb.Key('bytecode_offset')
        fb.UInt(off, byte_width=8)
        fb.Key('bytecode_size')
        fb.UInt(sz, byte_width=8)
        fb.Key('name')
        fb.String(name)
      return bytes(fb.Finish())

    # Original uncompiled 2-subgraph model with intermediate tensors shifting output indices
    orig = schema.ModelT()
    orig.version = 3
    orig.buffers = [schema.BufferT()]
    oc_add = schema.OperatorCodeT()
    oc_add.builtinCode = schema.BuiltinOperator.ADD
    orig.operatorCodes = [oc_add]
    sg0_orig = schema.SubGraphT()
    sg0_orig.name = 'prefill_128'
    sg0_orig.tensors = [make_tensor('p_in'), make_tensor('p_mid'), make_tensor('p_out')]
    sg0_orig.inputs = [0]
    sg0_orig.outputs = [2]
    sg0_orig.operators = []
    sg1_orig = schema.SubGraphT()
    sg1_orig.name = 'decode'
    sg1_orig.tensors = [
        make_tensor('d_in'),
        make_tensor('d_mid1'),
        make_tensor('d_mid2'),
        make_tensor('d_out'),
    ]
    sg1_orig.inputs = [0]
    sg1_orig.outputs = [3]
    sg1_orig.operators = []
    orig.subgraphs = [sg0_orig, sg1_orig]

    sd0 = schema.SignatureDefT()
    sd0.signatureKey = 'prefill_128'
    sd0.subgraphIndex = 0
    sd0.inputs = [make_tmap('embeddings', 0)]
    sd0.outputs = [make_tmap('logits', 2)]
    sd1 = schema.SignatureDefT()
    sd1.signatureKey = 'decode'
    sd1.subgraphIndex = 1
    sd1.inputs = [make_tmap('embeddings', 0)]
    sd1.outputs = [make_tmap('logits', 3)]  # out-of-bounds once sg1 compacts to 2 tensors!
    orig.signatureDefs = [sd0, sd1]

    def build_single_dispatched_file(
        path: pathlib.Path, target_sgi: int, payload: bytes
    ) -> None:
      m = copy.deepcopy(orig)
      oc_disp = schema.OperatorCodeT()
      oc_disp.builtinCode = schema.BuiltinOperator.CUSTOM
      oc_disp.customCode = 'DISPATCH_OP'
      m.operatorCodes.append(oc_disp)
      in_name = 'p_in' if target_sgi == 0 else 'd_in'
      out_name = 'p_out' if target_sgi == 0 else 'd_out'
      comp_sg = schema.SubGraphT()
      comp_sg.name = m.subgraphs[target_sgi].name
      comp_sg.tensors = [make_tensor(in_name), make_tensor(out_name)]
      comp_sg.inputs = [0]
      comp_sg.outputs = [1]
      op = schema.OperatorT()
      op.opcodeIndex = 1
      op.inputs = [0]
      op.outputs = [1]
      op.customOptions = np.frombuffer(
          flex_opts(f'fn_{target_sgi}', 4096, len(payload)), dtype=np.uint8
      )
      comp_sg.operators = [op]
      # Simulate apply_plugin_main --subgraphs=target_sgi leaving the OTHER signature stale
      m.subgraphs[target_sgi] = comp_sg
      fb1 = pack_mt(m)
      off = (len(fb1) + 63) & ~63
      m.subgraphs[target_sgi].operators[0].customOptions = np.frombuffer(
          flex_opts(f'fn_{target_sgi}', off, len(payload)), dtype=np.uint8
      )
      fb2 = pack_mt(m)
      self.assertEqual(len(fb1), len(fb2))
      path.write_bytes(fb2 + b'\x00' * (off - len(fb2)) + payload)

    with tempfile.TemporaryDirectory() as td:
      td_p = pathlib.Path(td)
      orig_p = td_p / 'orig.tflite'
      sg0_p = td_p / 'sg0.tflite'
      sg1_p = td_p / 'sg1.tflite'
      merged_p = td_p / 'merged.tflite'
      orig_p.write_bytes(pack_mt(orig))
      p0, p1 = b'BYTECODE_PREFILL_0' * 17, b'BYTECODE_DECODE_1' * 23
      build_single_dispatched_file(sg0_p, 0, p0)
      build_single_dispatched_file(sg1_p, 1, p1)

      build_lfm2_5._merge_dispatched_subgraphs(
          orig_p, [sg0_p, sg1_p], merged_p
      )
      raw = merged_p.read_bytes()
      mm = schema.Model.GetRootAs(raw, 0)
      for sgi, payload in enumerate((p0, p1)):
        options = flex.Loads(
            mm.Subgraphs(sgi).Operators(0).CustomOptionsAsNumpy().tobytes()
        )
        offset = int(options['bytecode_offset'])
        self.assertEqual(offset % 64, 0)
        self.assertEqual(int(options['bytecode_size']), len(payload))
        self.assertEqual(raw[offset : offset + len(payload)], payload)
      for i in range(mm.SignatureDefsLength()):
        sd = mm.SignatureDefs(i)
        self.assertEqual(sd.Inputs(0).TensorIndex(), 0)
        self.assertEqual(sd.Outputs(0).TensorIndex(), 1)


if __name__ == '__main__':
  absltest.main()
