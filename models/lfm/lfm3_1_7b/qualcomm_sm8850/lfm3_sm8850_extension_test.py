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

"""Tests for lfm3_sm8850_extension.py and build_lfm3_1_7b_sm8850.py (CPU, no download).

  python lfm3_sm8850_extension_test.py
"""

import json
import os
from pathlib import Path
import sys
import types
from unittest import mock

from absl.testing import absltest
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
import numpy as np
import torch
import transformers
from transformers import modeling_utils

from litert_torch.generative.export_hf import export
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core.split_cache import attention as split_cache_attention
from litert_torch.generative.export_hf.core.split_cache import attention_mask
from litert_torch.generative.export_hf.core.split_cache import cache as split_cache
from litert_torch.generative.export_hf.experimental.composites import short_conv as short_conv_composite
from litert_torch.generative.export_hf.model_ext import metadata_builder
from litert_torch.generative.export_hf.model_ext import testing as ext_testing
from litert_torch.generative.export_hf.model_ext.lfm2 import patch as lfm2_patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_lfm3_1_7b_sm8850 as build_sm8850  # pylint: disable=g-import-not-at-top
import lfm3_sm8850_extension as sm8850_ext  # pylint: disable=g-import-not-at-top

_NPU_SETTINGS = (
    'enable_neon_for_npu_greedy_sampling',
    'use_hw_masking_for_npu',
    'use_hw_cache_update_for_npu',
)


def _rotate_half(x):
  """The native slice/neg/concat HF `rotate_half` preserved on SM8850."""
  x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
  return torch.cat((-x2, x1), dim=-1)


ALL_ATTENTION_FUNCTIONS = modeling_utils.ALL_ATTENTION_FUNCTIONS
eager_attention_forward = None
rotate_half = _rotate_half


def apply_rotary_pos_emb(q, k, cos, sin):
  cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
  return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class _Attention(torch.nn.Module):
  """Stand-in for `Lfm3Attention`: 4 query heads, 2 KV heads."""

  def __init__(self, hidden=64, heads=4, kv_heads=2, head_dim=16):
    super().__init__()
    linear = lambda n, m: torch.nn.Linear(n, m, bias=False)
    self.q_proj = linear(hidden, heads * head_dim)
    self.k_proj = linear(hidden, kv_heads * head_dim)
    self.v_proj = linear(hidden, kv_heads * head_dim)
    self.o_proj = linear(heads * head_dim, hidden)
    self.gate_proj = linear(hidden, heads)
    self.q_norm = torch.nn.RMSNorm(head_dim, eps=1e-5)
    self.k_norm = torch.nn.RMSNorm(head_dim, eps=1e-5)
    self.layer_idx, self.head_dim, self.sliding_window = 0, head_dim, None
    self.num_key_value_groups, self.scaling = heads // kv_heads, head_dim**-0.5
    self.config = types.SimpleNamespace(
        _attn_implementation='lrt_split_cache_attention'
    )


class _ShortConv(torch.nn.Module):
  """Stand-in for `Lfm3ShortConv` with kernel size 7."""

  def __init__(self, hidden, bias):
    super().__init__()
    self.layer_idx = 0
    self.in_proj = torch.nn.Linear(hidden, 3 * hidden, bias=bias)
    self.conv = torch.nn.Conv1d(hidden, hidden, 7, groups=hidden, bias=bias)
    self.out_proj = torch.nn.Linear(hidden, hidden, bias=bias)


class Lfm3RMSNorm(torch.nn.Module):

  def __init__(self, size):
    super().__init__()
    self.weight = torch.nn.Parameter(torch.rand(size) + 0.5)
    self.variance_epsilon = 1e-5


class Lfm3MLP(torch.nn.Module):

  def __init__(self, size, inter=24):
    super().__init__()
    self.w1 = torch.nn.Linear(size, inter, bias=False)
    self.w3 = torch.nn.Linear(size, inter, bias=False)
    self.w2 = torch.nn.Linear(inter, size, bias=False)

  def forward(self, x):
    return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))


class Lfm3DecoderLayer(torch.nn.Module):

  def __init__(self, size):
    super().__init__()
    self.ffn_norm = Lfm3RMSNorm(size)
    self.feed_forward = Lfm3MLP(size)


class Lfm3Model(torch.nn.Module):

  def __init__(self, vocab, size):
    super().__init__()
    self.embed_tokens = torch.nn.Embedding(vocab, size)
    self.layers = torch.nn.ModuleList([Lfm3DecoderLayer(size)])
    self.embedding_norm = Lfm3RMSNorm(size)


class Lfm3ForCausalLM(torch.nn.Module):

  def __init__(self, vocab=32, size=16):
    super().__init__()
    self.model = Lfm3Model(vocab, size)
    self.lm_head = torch.nn.Linear(size, vocab, bias=False)
    self.lm_head.weight = self.model.embed_tokens.weight  # tied, as in LFM3


_SPLIT = types.SimpleNamespace(split_cache=True)


class PatchTest(absltest.TestCase):

  def test_short_conv_matches_composite(self):
    torch.manual_seed(0)
    hidden = 16
    cases = ((1, None), (8, None), (8, 8), (8, 5), (8, 1))
    for bias in (False, True):
      original = _ShortConv(hidden, bias)
      conv = sm8850_ext.Lfm3LiteRTShortConv(original)
      for t, real in cases:
        with self.subTest(bias=bias, t=t, real=real):
          x = torch.randn(1, t, hidden)
          state = torch.randn(1, 6, hidden)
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
          self.assertEqual(composite.call_count, int(t > 1))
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
    model = Lfm3ForCausalLM()
    head = model.lm_head
    with self.assertRaisesRegex(NotImplementedError, 'split_cache'):
      with sm8850_ext.patch_lfm3_model(
          model, types.SimpleNamespace(split_cache=False)
      ):
        pass
    self.assertIs(model.lm_head, head)

  def test_keeps_composite_rms_norm_unscaled_weights_and_native_rope(self):
    model = Lfm3ForCausalLM()
    layer = model.model.layers[0]
    mlp = layer.feed_forward
    table = model.model.embed_tokens.weight.detach().clone()
    w1 = mlp.w1.weight.detach().clone()
    w3 = mlp.w3.weight.detach().clone()
    ffn_norm_w = layer.ffn_norm.weight.detach().clone()
    emb_norm_w = model.model.embedding_norm.weight.detach().clone()

    with sm8850_ext.patch_lfm3_model(model, _SPLIT):
      # RMSNorm uses the composite Lfm2RMSNorm (emits odml.rms_norm).
      self.assertIsInstance(layer.ffn_norm, lfm2_patch.Lfm2RMSNorm)
      self.assertIsInstance(model.model.embedding_norm, lfm2_patch.Lfm2RMSNorm)
      # All weights remain completely unscaled and lm_head stays tied.
      self.assertTrue(torch.equal(model.lm_head.weight, table))
      self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
      self.assertTrue(torch.equal(mlp.w1.weight, w1))
      self.assertTrue(torch.equal(mlp.w3.weight, w3))
      self.assertTrue(torch.equal(layer.ffn_norm.weight, ffn_norm_w))
      self.assertTrue(torch.equal(model.model.embedding_norm.weight, emb_norm_w))
      # Native slice/neg/concat rotate_half is preserved untouched.
      self.assertIs(rotate_half, _rotate_half)

    self.assertIsInstance(layer.ffn_norm, Lfm3RMSNorm)
    self.assertIsInstance(model.model.embedding_norm, Lfm3RMSNorm)

  def test_nested_patch_is_idempotent_and_restores(self):
    model = Lfm3ForCausalLM()
    orig_norm = model.model.embedding_norm
    with sm8850_ext.patch_lfm3_model(model, _SPLIT):
      patched_norm = model.model.embedding_norm
      with sm8850_ext.patch_lfm3_model(model, _SPLIT):
        self.assertIs(model.model.embedding_norm, patched_norm)
      self.assertIs(model.model.embedding_norm, patched_norm)
    self.assertIs(model.model.embedding_norm, orig_norm)

  def test_failed_patch_restores_the_model(self):
    layer = Lfm3ForCausalLM().model.layers[0]
    norm, w1 = layer.ffn_norm, layer.feed_forward.w1
    with self.assertRaisesRegex(ValueError, 'no Lfm3Model'):
      with sm8850_ext.patch_lfm3_model(layer, _SPLIT):
        pass
    self.assertIs(layer.ffn_norm, norm)
    self.assertIs(layer.feed_forward.w1, w1)

  def test_real_slots_from_split_mask(self):
    builder = attention_mask.SplitAttentionMask(context_size=16)
    valid = torch.tensor([[True] * 5 + [False] * 3])
    mask = builder(torch.zeros((1, 8), dtype=torch.int32), torch.tensor(4), valid)
    self.assertTrue(
        torch.equal(sm8850_ext._real_slots_from_split_mask(mask), valid)
    )

  def test_real_slots_from_split_mask_with_litert_lm_masks(self):
    valid = torch.tensor([[True] * 5 + [False] * 3])
    causal = torch.ones(8, 8, dtype=torch.bool).tril()
    for masked in (-1e9, float('-inf')):
      with self.subTest(masked=masked):
        block = torch.where(causal & valid, 0.0, masked)
        mask = torch.cat([torch.zeros(8, 4), block], -1)[None, None]
        self.assertTrue(
            torch.equal(sm8850_ext._real_slots_from_split_mask(mask), valid)
        )

  def test_single_block_prefill_attention_and_native_broadcast_gate(self):
    torch.manual_seed(0)
    attention, s, t, head_dim = _Attention(), 64, 128, 16
    caches = (torch.randn(1, 2, s, head_dim), torch.randn(1, 2, head_dim, s))
    hidden = torch.randn(1, t, 64)
    angles = torch.arange(t)[None, :, None] * torch.rand(1, 1, head_dim)
    mask = attention_mask.SplitAttentionMask(context_size=s)(
        torch.zeros((1, t), dtype=torch.int32),
        torch.tensor(10),
        torch.arange(t)[None] < t - 5,
    )
    query_chunks = []
    hook = attention.q_proj.register_forward_hook(
        lambda m, x, y: query_chunks.append(x[0].shape[1])
    )
    out, _ = sm8850_ext._attention_forward(
        attention,
        hidden,
        (angles.cos(), angles.sin()),
        mask,
        split_cache.LiteRTLMSplitCacheLayer(*caches),
        k_ts_idx=2,
        v_ts_idx=3,
    )
    hook.remove()
    # All 128 queries run in a single block (no query tiling).
    self.assertEqual(query_chunks, [128])
    self.assertEqual(out.shape, (1, 128, 64))
    self.assertTrue(torch.isfinite(out).all())

  def test_sliding_layer_floors_decode_mask(self):
    torch.manual_seed(0)
    attention, s, head_dim = _Attention(), 40, 16
    caches = (torch.randn(1, 2, s, head_dim), torch.randn(1, 2, head_dim, s))
    hidden, angles = torch.randn(1, 1, 64), torch.rand(1, 1, head_dim)
    mask = torch.full((1, 1, 1, s + 1), -1e9)
    mask[..., :10] = 0.0
    mask[..., -1] = 0.0
    seen = []

    def interface(module, query, key, value, attn_mask, **kwargs):
      seen.append(attn_mask)
      return split_cache_attention.split_cache_attention(
          module, query, key, value, attn_mask, **kwargs
      )

    outputs = []
    with mock.patch.dict(
        globals(),
        ALL_ATTENTION_FUNCTIONS=types.SimpleNamespace(
            get_interface=lambda *_: interface
        ),
    ):
      for window in (None, s):
        attention.sliding_window = window
        outputs.append(
            sm8850_ext._attention_forward(
                attention,
                hidden,
                (angles.cos(), angles.sin()),
                mask,
                split_cache.LiteRTLMSplitCacheLayer(*caches),
                k_ts_idx=2,
                v_ts_idx=3,
            )[0]
        )
    self.assertTrue(torch.equal(seen[0], mask))
    self.assertTrue(torch.equal(seen[1], mask.clamp(min=-3e4)))
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)


class Lfm3Sm8850ExtensionTest(
    ext_testing.ModelExtensionTestMixin, absltest.TestCase
):
  extension_cls = sm8850_ext.Lfm3Sm8850Extension

  def get_sample_export_config(self):
    return exportable_module_config.ExportableModuleConfig(
        model='dummy', split_cache=True
    )

  def get_sample_model(self):
    return Lfm3ForCausalLM()

  def _checkpoint(self):
    ckpt_dir = self.create_tempdir()
    ckpt_dir.create_file(
        'config.json', content=json.dumps({'model_type': 'lfm3'})
    )
    return ckpt_dir.full_path

  def test_split_cache_export_turns_on_handwritten_npu_components(self):
    plan = export.export(self._checkpoint(), split_cache=True, dry_run=True)
    self.assertEqual(plan.target, 'npu')
    for name in _NPU_SETTINGS:
      self.assertIs(plan.export_kwargs[name], True)
      self.assertEqual(plan.sources[name], export.SOURCE_MODEL)
    self.assertNotIn('use_hw_ple_for_npu', plan.export_kwargs)
    self.assertTrue(plan.export_kwargs['use_jinja_template'])

  def test_user_npu_setting_wins(self):
    plan = export.export(
        self._checkpoint(),
        split_cache=True,
        use_hw_masking_for_npu=False,
        dry_run=True,
    )
    self.assertIs(plan.export_kwargs['use_hw_masking_for_npu'], False)
    self.assertEqual(plan.sources['use_hw_masking_for_npu'], export.SOURCE_USER)
    self.assertIs(plan.export_kwargs['use_hw_cache_update_for_npu'], True)

  def test_ring_buffer_export_has_window_length_caches(self):
    config = transformers.PretrainedConfig()
    config.model_type = 'lfm3'
    config.num_hidden_layers = 3
    config.layer_types = ['conv', 'full_attention', 'sliding_attention']
    config.sliding_window = 256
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
        sliding_window_ring_buffer_size=256,
        **self.get_extension().get_export_defaults({}).export_kwargs,
    )
    executor_metadata = metadata_builder.build_executor_metadata(
        source_model_artifacts,
        export_config,
        export_lib.ExportedModelArtifacts(),
    )
    llm_metadata = executor_metadata.llm_executor_metadata
    buffers = {b.prefill_input_name: b for b in llm_metadata.state_buffers}
    state_buffer = metadata_builder.executor_metadata_pb2.StateBuffer
    for name, kind in (
        ('kv_cache_k_2', state_buffer.TYPE_LOCAL_KEY_CACHE),
        ('kv_cache_v_2', state_buffer.TYPE_LOCAL_VALUE_CACHE),
    ):
      self.assertEqual(buffers[name].type, kind)
      self.assertEqual(buffers[name].minimum_sequence_length, 256)
      self.assertEqual(buffers[name].maximum_sequence_length, 256)
    self.assertEqual(
        buffers['kv_cache_k_1'].type, state_buffer.TYPE_GLOBAL_KEY_CACHE
    )
    self.assertEqual(buffers['kv_cache_k_1'].maximum_sequence_length, 2048)
    npu_metadata = executor_metadata.llm_npu_executor_metadata
    for name in _NPU_SETTINGS:
      self.assertTrue(getattr(npu_metadata, name))
    self.assertFalse(npu_metadata.HasField('use_hw_ple_for_npu'))


def _write_tflite_ops(path: Path, signatures):
  """Writes a minimal TFLite model with one subgraph per (key, ops) entry."""
  model = schema.ModelT()
  model.version = 3
  model.buffers = [schema.BufferT()]
  model.operatorCodes = []
  op_index = {}
  model.subgraphs = []
  model.signatureDefs = []
  for sgi, (sig_key, ops_spec) in enumerate(signatures):
    sg = schema.SubGraphT()
    sg.tensors = []
    sg.inputs = []
    sg.outputs = []
    sg.operators = []
    for builtin_code, custom_code in ops_spec:
      key = (builtin_code, custom_code)
      if key not in op_index:
        oc = schema.OperatorCodeT()
        oc.builtinCode = builtin_code
        oc.deprecatedBuiltinCode = min(builtin_code, 127)
        oc.customCode = custom_code
        op_index[key] = len(model.operatorCodes)
        model.operatorCodes.append(oc)
      op = schema.OperatorT()
      op.opcodeIndex = op_index[key]
      op.inputs = []
      op.outputs = []
      sg.operators.append(op)
    model.subgraphs.append(sg)
    if sig_key is not None:
      sig = schema.SignatureDefT()
      sig.signatureKey = sig_key
      sig.subgraphIndex = sgi
      sig.inputs = []
      sig.outputs = []
      model.signatureDefs.append(sig)
  flatbuffer_utils.write_model(model, str(path))


def _write_fc_dequantize_model(path: Path):
  """Builds a TFLite graph with both a weight DEQUANTIZE and an activation one.

  Subgraph layout:
    t0: float32 input activation
    t1: int8 weight (constant)
    t2: float32 dequantized weight = DEQUANTIZE(t1)
    t3: int16 quantized activation = ... (input)
    t4: float32 dequantized activation = DEQUANTIZE(t3)
    t5: float32 fc_out = FULLY_CONNECTED(t0, t2)
    t6: float32 final_out = ADD(t5, t4)
  """
  model = schema.ModelT()
  model.version = 3
  model.buffers = [schema.BufferT(), schema.BufferT()]
  model.buffers[1].data = np.zeros(16, dtype=np.uint8)
  ops = schema.BuiltinOperator
  model.operatorCodes = []
  for code in (ops.DEQUANTIZE, ops.FULLY_CONNECTED, ops.ADD):
    oc = schema.OperatorCodeT()
    oc.builtinCode = code
    oc.deprecatedBuiltinCode = min(code, 127)
    model.operatorCodes.append(oc)

  def tensor(name, dtype, shape, buf=0):
    t = schema.TensorT()
    t.name = name
    t.type = dtype
    t.shape = shape
    t.buffer = buf
    return t

  sg = schema.SubGraphT()
  sg.tensors = [
      tensor('x', schema.TensorType.FLOAT32, [1, 4]),
      tensor('w_q', schema.TensorType.INT8, [4, 4], buf=1),
      tensor('w_f', schema.TensorType.FLOAT32, [4, 4]),
      tensor('act_q', schema.TensorType.INT16, [1, 4]),
      tensor('act_f', schema.TensorType.FLOAT32, [1, 4]),
      tensor('fc_out', schema.TensorType.FLOAT32, [1, 4]),
      tensor('out', schema.TensorType.FLOAT32, [1, 4]),
  ]
  sg.inputs = [0, 3]
  sg.outputs = [6]

  def make_op(opcode_idx, inputs, outputs):
    op = schema.OperatorT()
    op.opcodeIndex = opcode_idx
    op.inputs = inputs
    op.outputs = outputs
    return op

  sg.operators = [
      make_op(0, [1], [2]),  # weight DEQUANTIZE -> should be dropped
      make_op(0, [3], [4]),  # activation DEQUANTIZE -> must be kept
      make_op(1, [0, 2], [5]),  # FULLY_CONNECTED -> input 1 rewired to t1
      make_op(2, [5, 4], [6]),  # ADD reading activation DEQUANTIZE output t4
  ]
  model.subgraphs = [sg]
  flatbuffer_utils.write_model(model, str(path))


def _unpack_int4(packed, shape):
  """Unpacks 2-values-per-byte signed INT4 buffer produced by pack_data."""
  raw = np.frombuffer(packed, dtype=np.uint8)
  lo = (raw & 0x0F).astype(np.int8)
  hi = ((raw >> 4) & 0x0F).astype(np.int8)
  lo = np.where(lo >= 8, lo - 16, lo)
  hi = np.where(hi >= 8, hi - 16, hi)
  vals = np.empty(raw.size * 2, dtype=np.int8)
  vals[0::2] = lo
  vals[1::2] = hi
  return vals[: int(np.prod(shape))].reshape(shape)


class BuildLfm3Sm8850Test(absltest.TestCase):

  def test_parse_args_defaults_and_quantization_modes(self):
    args_wi8 = build_sm8850.parse_args(['compile', '--work', 'tmp_out'])
    self.assertEqual(args_wi8.quantization, 'wi8_afp32')
    self.assertEqual(args_wi8.compiled_dir.name, 'compiled')
    self.assertEqual(args_wi8.quantized_model.name, 'model_quantized.tflite')
    self.assertEqual(
        args_wi8.bundle_path.name, 'LFM3-1.7B_Qualcomm_SM8850.litertlm'
    )

    args_oct = build_sm8850.parse_args([
        'quantize',
        'compile',
        'bundle',
        '--quantization',
        'a16w4_oct',
        '--work',
        'tmp_out',
        '--num-threads',
        '4',
    ])
    self.assertEqual(args_oct.quantization, 'a16w4_oct')
    self.assertEqual(args_oct.stages, ['quantize', 'compile', 'bundle'])
    self.assertEqual(args_oct.num_threads, 4)
    self.assertEqual(args_oct.compiled_dir.name, 'compiled_a16w4_oct')
    self.assertEqual(args_oct.quantized_model.name, 'model_a16w4_oct.tflite')
    self.assertEqual(
        args_oct.bundle_path.name,
        'LFM3-1.7B_a16w4_oct_Qualcomm_SM8850.litertlm',
    )

    with self.assertRaises(SystemExit):
      build_sm8850.parse_args(['compile', '--quantization', 'invalid'])

  def test_octav_int4_reduces_mse_on_gaussian_weights_and_avoids_zero_scales(
      self,
  ):
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 1.0, size=(16, 2048)).astype(np.float32)
    w[0, :] = 0.0

    packed, scale = build_sm8850.octav_int4(w, iters=10)
    self.assertEqual(scale.shape, (16,))
    self.assertTrue(np.all(scale > 0.0))
    self.assertEqual(len(np.frombuffer(packed, dtype=np.uint8)), 16 * 2048 // 2)

    q_oct = _unpack_int4(packed, w.shape)
    self.assertGreaterEqual(int(q_oct.min()), -7)
    self.assertLessEqual(int(q_oct.max()), 7)
    w_oct = q_oct.astype(np.float32) * scale[:, None]
    self.assertTrue(np.all(w_oct[0] == 0.0))

    # Compare against naive min-max symmetric INT4 on nonzero rows.
    mm_scale = np.maximum(np.abs(w).max(axis=1), 1e-12) / 7.0
    q_mm = np.clip(np.round(w / mm_scale[:, None]), -7, 7)
    w_mm = q_mm * mm_scale[:, None]
    mse_oct = float(np.mean((w[1:] - w_oct[1:]) ** 2))
    mse_mm = float(np.mean((w[1:] - w_mm[1:]) ** 2))
    self.assertLess(mse_oct, mse_mm)

    with self.assertRaises(ValueError):
      build_sm8850.octav_int4(np.zeros((4,), dtype=np.float32))

  def test_apply_octav_int4_updates_only_int4_weights(self):
    root = Path(self.create_tempdir().full_path)
    fp32_path = root / 'fp32.tflite'
    raw_q_path = root / 'raw_q.tflite'
    out_path = root / 'octav.tflite'

    rng = np.random.default_rng(7)
    w_int4 = rng.normal(0.0, 0.2, size=(8, 32)).astype(np.float32)
    w_int4[:, 0] = 4.0
    w_int8 = rng.normal(0.0, 0.2, size=(4, 32)).astype(np.float32)

    # Build minimal FP32 model with both 2D weight tensors.
    fp32_m = schema.ModelT()
    fp32_m.version = 3
    b0, b1, b2 = schema.BufferT(), schema.BufferT(), schema.BufferT()
    b1.data = np.frombuffer(w_int4.tobytes(), dtype=np.uint8).copy()
    b2.data = np.frombuffer(w_int8.tobytes(), dtype=np.uint8).copy()
    fp32_m.buffers = [b0, b1, b2]
    sg = schema.SubGraphT()
    t1 = schema.TensorT()
    t1.name, t1.type, t1.shape, t1.buffer = 'fc_w', schema.TensorType.FLOAT32, [8, 32], 1
    t2 = schema.TensorT()
    t2.name, t2.type, t2.shape, t2.buffer = 'gate_w', schema.TensorType.FLOAT32, [4, 32], 2
    sg.tensors, sg.inputs, sg.outputs, sg.operators = [t1, t2], [], [], []
    fp32_m.subgraphs = [sg]
    flatbuffer_utils.write_model(fp32_m, str(fp32_path))

    # Build quantized model where fc_w is INT4 and gate_w is INT8.
    qm = schema.ModelT()
    qm.version = 3
    qb0, qb1, qb2 = schema.BufferT(), schema.BufferT(), schema.BufferT()
    qb1.data = np.zeros(8 * 32 // 2, dtype=np.uint8)
    orig_int8_bytes = np.arange(4 * 32, dtype=np.uint8)
    qb2.data = orig_int8_bytes.copy()
    qm.buffers = [qb0, qb1, qb2]
    qsg = schema.SubGraphT()
    qt1 = schema.TensorT()
    qt1.name, qt1.type, qt1.shape, qt1.buffer = 'fc_w', schema.TensorType.INT4, [8, 32], 1
    qt1.quantization = schema.QuantizationParametersT()
    qt1.quantization.scale = [1.0] * 8
    qt2 = schema.TensorT()
    qt2.name, qt2.type, qt2.shape, qt2.buffer = 'gate_w', schema.TensorType.INT8, [4, 32], 2
    qt2.quantization = schema.QuantizationParametersT()
    qt2.quantization.scale = [0.5] * 4
    qsg.tensors, qsg.inputs, qsg.outputs, qsg.operators = [qt1, qt2], [], [], []
    qm.subgraphs = [qsg]
    flatbuffer_utils.write_model(qm, str(raw_q_path))

    n_refined = build_sm8850.apply_octav_int4(fp32_path, raw_q_path, out_path)
    self.assertEqual(n_refined, 1)

    got = flatbuffer_utils.read_model(str(out_path))
    want_packed, want_scale = build_sm8850.octav_int4(w_int4)
    np.testing.assert_array_equal(
        got.buffers[1].data, np.frombuffer(want_packed, dtype=np.uint8)
    )
    np.testing.assert_allclose(
        got.subgraphs[0].tensors[0].quantization.scale, want_scale, rtol=1e-6
    )
    # INT8 tensor (gate_w) must stay completely untouched.
    np.testing.assert_array_equal(got.buffers[2].data, orig_int8_bytes)
    self.assertEqual(list(got.subgraphs[0].tensors[1].quantization.scale), [0.5] * 4)

  def test_fuse_weight_fc_dequantize_rewires_weight_and_keeps_activation_deq(self):
    root = Path(self.create_tempdir().full_path)
    src = root / 'in.tflite'
    dst = root / 'out.tflite'
    _write_fc_dequantize_model(src)

    rewired, dropped, remaining = build_sm8850.fuse_weight_fc_dequantize(
        src, dst
    )
    self.assertEqual((rewired, dropped, remaining), (1, 1, 1))

    out_m = flatbuffer_utils.read_model(str(dst))
    sg = out_m.subgraphs[0]
    ops = schema.BuiltinOperator
    op_codes = [
        out_m.operatorCodes[op.opcodeIndex].builtinCode for op in sg.operators
    ]
    self.assertEqual(op_codes, [ops.DEQUANTIZE, ops.FULLY_CONNECTED, ops.ADD])
    # Remaining DEQUANTIZE is the activation one (t3 -> t4).
    self.assertEqual(list(sg.operators[0].inputs), [3])
    self.assertEqual(list(sg.operators[0].outputs), [4])
    # FULLY_CONNECTED weight input is rewired directly to int8 tensor t1.
    self.assertEqual(list(sg.operators[1].inputs), [0, 1])

  def test_check_compiled_model_accepts_dispatch_and_rejects_invalid(self):
    root = Path(self.create_tempdir().full_path)
    ok = root / 'ok.tflite'
    _write_tflite_ops(
        ok,
        [
            ('prefill_128', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')]),
            ('decode', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')]),
        ],
    )
    build_sm8850.check_compiled_model(ok)

    empty = root / 'empty.tflite'
    empty.write_bytes(b'')
    with self.assertRaisesRegex(SystemExit, '0 bytes'):
      build_sm8850.check_compiled_model(empty)

    partial = root / 'partial.tflite'
    _write_tflite_ops(
        partial,
        [
            ('prefill_128', [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')]),
            (
                'decode',
                [
                    (schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP'),
                    (schema.BuiltinOperator.ADD, None),
                ],
            ),
        ],
    )
    with self.assertRaisesRegex(SystemExit, 'DISPATCH_OP'):
      build_sm8850.check_compiled_model(partial)

  def test_compile_model_passes_vtcm_zero_and_stages_atomically(self):
    for mode in ('ok', 'partial', 'crash'):
      with self.subTest(mode=mode):
        work = Path(self.create_tempdir().full_path)
        args = build_sm8850.parse_args(
            ['compile', '--quantization', 'a16w4_oct', '--work', str(work)]
        )
        args.export_dir.mkdir(parents=True)
        _write_fc_dequantize_model(args.quantized_model)

        seen_kwargs = {}

        class FakeApplyPlugin:

          def __init__(self, **init_kw):
            del init_kw

          def __call__(self, input_model, output_model, **kw):
            del input_model
            seen_kwargs.update(kw)
            if mode == 'crash':
              raise RuntimeError('compiler crash')
            _write_tflite_ops(
                output_model.path,
                [
                    (
                        'prefill_128',
                        [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')],
                    ),
                    (
                        'decode',
                        [(schema.BuiltinOperator.CUSTOM, 'DISPATCH_OP')],
                    ),
                ],
            )
            offloaded = 10 if mode == 'ok' else 9
            output_model.partition_stats = types.SimpleNamespace(
                subgraph_stats=[
                    types.SimpleNamespace(
                        num_ops_offloaded=offloaded, num_total_ops=10
                    )
                ]
            )

        fake_aot_types = types.SimpleNamespace(
            Model=types.SimpleNamespace(
                create_from_path=lambda p: types.SimpleNamespace(path=Path(p))
            )
        )
        fake_common = types.SimpleNamespace(
            get_resource=lambda p: Path('/fake/plugin/libQualcomm.so')
        )
        fake_sdk = types.SimpleNamespace(
            path_to_sdk_libs=lambda: Path('/fake/sdk')
        )
        fake_mods = {
            'ai_edge_litert_sdk_qualcomm': fake_sdk,
            'ai_edge_litert.aot': types.SimpleNamespace(),
            'ai_edge_litert.aot.core': types.SimpleNamespace(
                aot_types=fake_aot_types,
                common=fake_common,
                apply_plugin=types.SimpleNamespace(ApplyPlugin=FakeApplyPlugin),
            ),
            'ai_edge_litert.aot.core.aot_types': fake_aot_types,
            'ai_edge_litert.aot.core.common': fake_common,
            'ai_edge_litert.aot.core.apply_plugin': types.SimpleNamespace(
                ApplyPlugin=FakeApplyPlugin
            ),
        }
        with mock.patch.dict(sys.modules, fake_mods):
          if mode == 'ok':
            build_sm8850.compile_model(args)
          elif mode == 'partial':
            with self.assertRaisesRegex(SystemExit, 'SM8850 NPU'):
              build_sm8850.compile_model(args)
          else:
            with self.assertRaisesRegex(RuntimeError, 'compiler crash'):
              build_sm8850.compile_model(args)

        self.assertEqual(seen_kwargs['soc_manufacturer'], 'Qualcomm')
        self.assertEqual(seen_kwargs['soc_model'], 'SM8850')
        self.assertEqual(seen_kwargs['qualcomm_vtcm_size'], 0)
        self.assertEqual(seen_kwargs['qualcomm_optimization_level'], 'O3')
        self.assertEqual(seen_kwargs['qualcomm_enable_weight_sharing'], 'true')
        self.assertEqual(seen_kwargs['qualcomm_htp_dlbc_weights'], 'false')

        leftovers = [
            p for p in work.iterdir() if p.name.startswith('.compiled_')
        ]
        self.assertEqual(leftovers, [])
        if mode == 'ok':
          self.assertTrue(
              (args.compiled_dir / 'model_compiled_SM8850.tflite').is_file()
          )
        else:
          self.assertFalse(args.compiled_dir.exists())


if __name__ == '__main__':
  absltest.main()
