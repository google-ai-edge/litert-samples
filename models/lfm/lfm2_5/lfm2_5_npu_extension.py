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

"""Out-of-tree litert-torch `ModelExtension` for LiquidAI/LFM2.5 on an NPU.

build_lfm2_5.py hands it to the stock HF exporter (`--extension_modules`) for
a split-cache export of a `model_type="lfm2"` checkpoint, the form LiteRT-LM's
NPU executor runs; any other export stops in `patch_model`. One export serves
Google Tensor G6 and Qualcomm SM8850. It subclasses litert-torch's built-in
`Lfm2Extension`, whose fused-weight spec it keeps. Its own hooks:

  * `get_export_defaults`: int8 weights, the checkpoint's own Jinja template
    (no `litert_lm_llm_metadata_override`), and LiteRT-LM's handwritten NPU
    sampler, masks and cache update.
  * `patch_model`: the conv layers on the split cache, and forms the NPU
    compilers take and compute right in 16-bit floats:
    - the single-token convolution as one product with the stacked taps and a
      `tfl.sum` that keeps the reduced axis (litert-torch #1510);
    - every RMSNorm as plain ops on x / max|x| (no `odml.rms_norm` composite,
      and no squares that underflow in 16-bit floats);
    - `Lfm2Attention.forward` with the queries of a prefill longer than 26
      tokens in blocks of 26, and `rotate_half` as a matmul;
    - `lm_head` with a copy of its weight times 8 fed by the final norm with
      its weight over 8 (untied from the input embedding; same logits), and
      each MLP's `w1` and `w3` with copies of their weights times 4 fed by its
      `ffn_norm` with its weight over 4.
  * `build_llm_metadata`: the EOS id as the only stop, earlier assistant turns
    without their thought, and list-form message content rendered like a
    string (lfm2_5_cpu_extension.py reuses it).

Modules are matched by class name: the built-in `lfm2` patch swaps
transformers' `Lfm2ShortConv` and `Lfm2RMSNorm` for its own classes of the
same names before the model is built.
"""

import contextlib
import functools
import math
import re
import sys

import numpy as np
import torch
from transformers import modeling_outputs

from litert_torch.backend.torch_tfl import _ops as _  # Registers torch.ops.tfl.*
from litert_torch.generative.custom_ops import bmm_4d as bmm_lib
from litert_torch.generative.export_hf.experimental.composites import short_conv as short_conv_composite
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.export_hf.model_ext import patches as patches_lib
from litert_torch.generative.export_hf.model_ext.lfm2 import extension as lfm2_ext

# Queries per attention block of a longer prefill: Pixel 11's on-device
# compiler rejected LFM3-1.7B's attention against 2,048 + 128 keys at 32
# queries and more, and these bundles keep its block of 26.
_QUERY_BLOCK = 26

# The NPU sums an int8 fully connected layer in 16-bit floats before its
# per-row scale; lm_head and the MLP's w1 and w3 come closest to 65,504.
# Powers of two keep the float32 result the same.
_LM_HEAD_SCALE = 8.0
_FFN_SCALE = 4.0
_PATCHED = '_lfm2_5_npu_patched'

_PARSE_CONTENT_MACRO = (
    '{%- macro parse_content(content) -%}'
    '{%- if content is string -%}{{- content -}}'
    '{%- elif content is mapping and "text" in content -%}'
    '{{- (content["text"] or "") | string -}}'
    '{%- elif content is mapping -%}{{- content | tojson -}}'
    '{%- elif content is iterable -%}'
    '{%- set _ns = namespace(result="") -%}'
    '{%- for item in content -%}'
    '{%- if item is string -%}{%- set _ns.result = _ns.result + item -%}'
    '{%- elif item is mapping and item["type"] == "image" -%}'
    '{%- set _ns.result = _ns.result + "<image>" -%}'
    '{%- elif item is mapping and item["type"] == "text" -%}'
    '{%- set _ns.result = _ns.result + ((item["text"] or "") | string) -%}'
    '{%- else -%}{%- set _ns.result = _ns.result + (item | tojson) -%}'
    '{%- endif -%}'
    '{%- endfor -%}{{- _ns.result -}}'
    '{%- elif content is not none -%}{{- content | tojson -}}'
    '{%- endif -%}'
    '{%- endmacro -%}'
)

_HISTORY_THINKING_REWRITES = (
    (
        '{%- set keep_thinking = preserve_thinking or loop.index0 >'
        ' ns.last_user_index -%}',
        '{%- set keep_thinking = preserve_thinking -%}',
    ),
    (
        '{%- set keep_thinking = preserve_thinking or loop.index0 =='
        ' ns.last_assistant_index -%}',
        '{%- set keep_thinking = preserve_thinking -%}',
    ),
    (
        '(preserve_thinking or loop.index0 > ns.last_user_index)',
        'preserve_thinking',
    ),
    (
        '(keep_past_thinking or loop.index0 == ns.last_assistant_index)',
        'keep_past_thinking',
    ),
    (
        'not keep_past_thinking and loop.index0 != ns.last_assistant_index',
        'not keep_past_thinking',
    ),
)


def history_stable_template(template: str) -> str:
  """Rewrites an LFM2.5 chat template for prefix-stable LiteRT-LM execution.

  1. Drops turn-position conditions (`loop.index0 > ns.last_user_index`,
     `loop.index0 == ns.last_assistant_index`) so earlier assistant turns
     render without `<think>...</think>` regardless of later turns.
  2. Adds `parse_content` to older LFM2.5 templates (`350M-Base`, `1.2B-Base`,
     `1.2B-JP`, `1.2B-JP-202606`) that lack it, so LiteRT-LM's normalized
     `[{"type": "text", "text": "..."}]` message content renders identically to
     plain string content instead of being serialized with `| tojson`.
  """
  for left in ('.get(', 'generation -%}'):
    if left in template:
      raise ValueError(
          f'lfm2_5_npu_extension: {left!r} is still in the chat template;'
          ' apply exporter rewrites before history_stable_template.'
      )

  out = template
  for old, new in _HISTORY_THINKING_REWRITES:
    if old in out:
      out = out.replace(old, new)

  # Older LFM2.5 checkpoints (transformers 4.57) have no `parse_content` macro
  # and turn non-string `message["content"]` into JSON via `| tojson`.
  if 'macro parse_content' not in out and 'content is not string' in out:
    if out.startswith('{{- bos_token -}}'):
      out = (
          '{{- bos_token -}}'
          + _PARSE_CONTENT_MACRO
          + out[len('{{- bos_token -}}') :]
      )
    else:
      out = _PARSE_CONTENT_MACRO + out
    out = out.replace(
        'messages[0]["content"]', 'parse_content(messages[0]["content"])'
    )
    out = re.sub(
        r'\{%-\s*set\s+content\s*=\s*message\["content"\]\s*-%\}\s*'
        r'\{%-\s*if\s+content\s+is\s+not\s+string\s*-%\}\s*'
        r'\{%-\s*set\s+content\s*=\s*content\s*\|\s*tojson\s*-%\}\s*'
        r'\{%-\s*endif\s*-%\}',
        '{%- set content = parse_content(message["content"]) -%}',
        out,
    )

  return out


class Lfm2LiteRTShortConv(torch.nn.Module):
  """LFM2.5 gated short conv reading and writing the LiteRT split conv cache."""

  def __init__(self, original: torch.nn.Module):
    super().__init__()
    self.layer_idx = original.layer_idx
    self.in_proj = original.in_proj
    self.conv = original.conv
    self.out_proj = original.out_proj

  def forward(
      self, hidden_states, past_key_values=None, attention_mask=None, **kwargs
  ):
    """`attention_mask` is the `[1, T]` bool of real slots, or None (all real)."""
    past_key_values = patches_lib.resolve_cache(past_key_values, kwargs)
    del kwargs
    layer = past_key_values.layers[self.layer_idx]
    if attention_mask is None and hidden_states.shape[1] == 1:
      # Decode: one product with the stacked taps and one sum. `short_conv`
      # adds the taps one by one over overlapping one-row slices of the state,
      # which Pixel 11's on-device compiler fails on.
      b, c, x_proj = self.in_proj(hidden_states).chunk(3, dim=-1)
      padded = torch.cat([layer.conv_states, b * x_proj], dim=1)
      # The depthwise weight [hidden, 1, L] as channels-last [1, L, hidden].
      taps = self.conv.weight.squeeze(1).transpose(0, 1).unsqueeze(0)
      # `tfl.sum` (litert-torch #1510): the converter drops the kept axis of
      # `Tensor.sum` ahead of a mul.
      conv_out = torch.ops.tfl.sum(padded * taps, [1], True)
      if self.conv.bias is not None:
        conv_out = conv_out + self.conv.bias
      layer.conv_states = padded[:, 1:, :]
      return self.out_proj(c * conv_out)
    num_valid_tokens = None
    if attention_mask is not None:
      num_valid_tokens = (
          attention_mask.to(torch.float32).sum().to(torch.int32).reshape(1)
      )
    y, layer.conv_states = short_conv_composite.short_conv(
        in_proj_out=self.in_proj(hidden_states),
        conv_state=layer.conv_states,
        conv_weight=self.conv.weight,
        conv_bias=self.conv.bias,
        num_valid_tokens=num_valid_tokens,
    )
    return self.out_proj(y)


class PlainRMSNorm(torch.nn.Module):
  """RMSNorm without the `odml.rms_norm` composite, safe in 16-bit floats.

  Dividing by `max|x| + 1e-4` first prevents both fp16 square underflow on
  small activations (~1e-3) and fp16 square overflow on large activations
  (>256): `x / sqrt(mean(x^2) + eps) = y / sqrt(mean(y^2) + eps / m^2)`.
  """

  def __init__(self, weight: torch.nn.Parameter, eps: float):
    super().__init__()
    self.weight = weight
    self.variance_epsilon = eps

  def forward(self, hidden_states):
    dtype = hidden_states.dtype
    x = hidden_states.to(torch.float32)
    m = x.abs().amax(-1, keepdim=True) + 1e-4
    y = x / m
    eps_term = (math.sqrt(self.variance_epsilon) / m).pow(2)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps_term)
    return self.weight * y.to(dtype)


def _attention_forward(
    self,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    **kwargs,
):
  """`Lfm2Attention.forward` with 26-query prefill blocks for NPU compilers."""
  past_key_values = patches_lib.resolve_cache(past_key_values, kwargs)
  if hidden_states.shape[1] > _QUERY_BLOCK:
    return _query_block_attention_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values,
        **kwargs,
    )
  modeling = sys.modules[type(self).__module__]
  input_shape = hidden_states.shape[:-1]
  hidden_shape = (*input_shape, -1, self.head_dim)
  query_states = self.q_layernorm(
      self.q_proj(hidden_states).view(*hidden_shape)
  ).transpose(1, 2)
  key_states = self.k_layernorm(
      self.k_proj(hidden_states).view(*hidden_shape)
  ).transpose(1, 2)
  value_states = self.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)
  cos, sin = position_embeddings
  query_states, key_states = modeling.apply_rotary_pos_emb(
      query_states, key_states, cos, sin
  )
  if past_key_values is not None:
    key_states, value_states = past_key_values.update(
        key_states, value_states, self.layer_idx
    )
  attention_interface = modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
      self.config._attn_implementation, modeling.eager_attention_forward  # pylint: disable=protected-access
  )
  attn_output, attn_weights = attention_interface(
      self,
      query_states,
      key_states,
      value_states,
      attention_mask,
      dropout=0.0,
      scaling=self.scaling,
      **kwargs,
  )
  attn_output = attn_output.reshape(*input_shape, -1).contiguous()
  return self.out_proj(attn_output), attn_weights


def _query_block_attention_forward(
    self,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values,
    **kwargs,
):
  """`_attention_forward` of a split-cache prefill longer than 26 tokens."""
  if (kwargs.get('k_ts_idx'), kwargs.get('v_ts_idx')) != (2, 3):
    raise ValueError(
        'lfm2_5_npu_extension: query blocks need k_ts_idx=2 and v_ts_idx=3.'
    )
  modeling = sys.modules[type(self).__module__]
  t, head_dim = hidden_states.shape[1], self.head_dim
  groups = self.num_key_value_groups
  cos, sin = (x.unsqueeze(1).to(hidden_states.dtype) for x in position_embeddings)
  key_states = self.k_layernorm(
      self.k_proj(hidden_states).view(1, t, -1, head_dim)
  ).transpose(1, 2)
  key_states = key_states * cos + modeling.rotate_half(key_states) * sin
  value_states = (
      self.v_proj(hidden_states).view(1, t, -1, head_dim).transpose(1, 2)
  )
  (key_past, key), (value_past, value) = past_key_values.update(
      key_states, value_states, self.layer_idx
  )
  outputs = []
  for i in range(0, t, _QUERY_BLOCK):
    rows = slice(i, i + _QUERY_BLOCK)
    block = hidden_states[:, rows]
    query = self.q_layernorm(
        self.q_proj(block).view(*block.shape[:-1], -1, head_dim)
    ).transpose(1, 2)
    query = query * cos[:, :, rows] + modeling.rotate_half(query) * sin[
        :, :, rows
    ]
    mask = attention_mask[:, :, rows]
    _, heads, b, _ = query.shape
    query = query.reshape(1, heads // groups, groups * b, head_dim)
    query = query * self.scaling
    logits = torch.cat(
        [bmm_lib.bmm_4d(query, key_past), bmm_lib.bmm_4d(query, key)], dim=-1
    )
    probs = torch.softmax(logits + torch.cat([mask] * groups, dim=-2), dim=-1)
    encoded = bmm_lib.bmm_4d(probs[..., :-t], value_past) + bmm_lib.bmm_4d(
        probs[..., -t:], value
    )
    outputs.append(encoded.reshape(1, heads, b, head_dim).permute(0, 2, 1, 3))
  attn_output = torch.cat(outputs, dim=1).reshape(1, t, -1)
  return self.out_proj(attn_output), None


def rotate_half_by_matmul(x: torch.Tensor) -> torch.Tensor:
  """`rotate_half` as a matmul with a constant signed permutation.

  Pixel 11's on-device compiler rejects the half-width slices of a head.
  """
  d = x.shape[-1]
  half = np.arange(d // 2)
  r = np.zeros((d, d), dtype=np.float32)
  r[half + d // 2, half] = -1.0  # out[:half] = -x[half:]
  r[half, half + d // 2] = 1.0  # out[half:] = x[:half]
  return x @ torch.from_numpy(r).to(x.dtype)


def _real_slots_from_split_mask(mask: torch.Tensor) -> torch.Tensor:
  """`[1, T]` bool: the slots of a split-cache mask `[1, 1, T, S + T]` that see themselves.

  LiteRT-LM masks the column of every padding slot, so the diagonal of the
  last T columns is unmasked exactly on the real slots. A strided slice reads
  it (`torch.eye` lowers to `STABLEHLO_IOTA`, which LiteRT on the phone does
  not register), from the comparison: -1e9 is -inf in 16-bit floats.
  """
  t = mask.shape[2]
  visible = mask[0, 0, :, -t:] > -1.0
  return visible.reshape(-1)[:: t + 1].unsqueeze(0)


def _scaled_linear(linear: torch.nn.Linear, factor: float) -> torch.nn.Linear:
  """`linear` with a copy of its weight times `factor`, for an input over it."""
  out = torch.nn.Linear(
      linear.in_features,
      linear.out_features,
      bias=linear.bias is not None,
      device='meta',
  )
  out.weight = torch.nn.Parameter(
      linear.weight.detach() * factor, requires_grad=False
  )
  out.bias = linear.bias
  return out


def _model_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    use_cache=None,
    cache_position=None,
    valid_mask=None,
    **kwargs,
):
  """`Lfm2Model.forward` for split-cache export."""
  past_key_values = patches_lib.resolve_cache(past_key_values, kwargs)
  del use_cache, cache_position, valid_mask
  hidden_states = (
      self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
  )
  attn_mask = (
      attention_mask['full_attention']
      if isinstance(attention_mask, dict)
      else attention_mask
  )
  real_slots = None  # Decode: the single token is real.
  if hidden_states.shape[1] > 1:
    real_slots = _real_slots_from_split_mask(attn_mask)
  position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)
  for i, layer in enumerate(self.layers[: self.config.num_hidden_layers]):
    layer_type = self.config.layer_types[i]
    if layer_type == 'conv':
      hidden_states = layer(
          hidden_states,
          attention_mask=real_slots,
          past_key_values=past_key_values,
      )
      continue
    hidden_states = layer(
        hidden_states,
        attention_mask=attn_mask,
        position_embeddings=position_embeddings,
        position_ids=position_ids,
        past_key_values=past_key_values,
        **kwargs,
    )
  return modeling_outputs.BaseModelOutputWithPast(
      last_hidden_state=self.embedding_norm(hidden_states),
      past_key_values=past_key_values,
  )


@contextlib.contextmanager
def patch_lfm2_5_model(model, export_config):
  """Applies the NPU export patches to every LFM2 module under `model`."""
  if getattr(model, _PATCHED, False):
    # litert-torch composes the registered extension with an explicit
    # `model_extension` of the same class, which enters this patch twice; a
    # second pass would rescale lm_head, w1 and w3 again.
    yield
    return
  if not getattr(export_config, 'split_cache', False):
    raise NotImplementedError(
        'lfm2_5_npu_extension: split-cache exports only (--split_cache=True);'
        ' the CPU export is lfm2_5_cpu_extension.py'
    )
  if any(p.is_meta for p in model.parameters()):
    # Converter V2 loads meta weights from the checkpoint by name, which drops
    # the in-memory rescales below.
    raise ValueError(
        'lfm2_5_npu_extension: the norm, lm_head and MLP weights are rescaled'
        ' in memory, which use_v2 (meta-device weights) would drop; export'
        ' with use_v2=False.'
    )
  replaced = []  # (parent, attribute, original module)
  forwards = []  # modules given an instance `forward`
  functions = []  # (modeling module, original rotate_half)
  norm_scale = {'embedding_norm': _LM_HEAD_SCALE, 'ffn_norm': _FFN_SCALE}
  try:
    for parent in list(model.modules()):
      for name, child in list(parent.named_children()):
        kind = type(child).__name__
        if kind == 'Lfm2ShortConv':
          setattr(parent, name, Lfm2LiteRTShortConv(child))
          replaced.append((parent, name, child))
        elif kind in ('Lfm2RMSNorm', 'RMSNorm'):
          weight = child.weight
          if name in norm_scale:
            weight = torch.nn.Parameter(
                weight.detach() / norm_scale[name], requires_grad=False
            )
          setattr(parent, name, PlainRMSNorm(weight, child.variance_epsilon))
          replaced.append((parent, name, child))
        elif name == 'lm_head':
          setattr(parent, name, _scaled_linear(child, _LM_HEAD_SCALE))
          replaced.append((parent, name, child))
        elif type(parent).__name__ == 'Lfm2MLP' and name in ('w1', 'w3'):
          setattr(parent, name, _scaled_linear(child, _FFN_SCALE))
          replaced.append((parent, name, child))
    # Each ffn_norm over 4 needs its MLP's w1 and w3 times 4; the built-in
    # patch's fused gate-up MLP (--fuse_gate_up) has neither.
    names = [name for _, name, _ in replaced]
    if names.count('w1') + names.count('w3') != 2 * names.count('ffn_norm'):
      raise ValueError(
          'lfm2_5_npu_extension: an MLP without w1 and w3; export without'
          ' --fuse_gate_up.'
      )
    for module in model.modules():
      kind = type(module).__name__
      if kind == 'Lfm2Attention':
        module.forward = functools.partial(_attention_forward, module)
        forwards.append(module)
      elif kind == 'Lfm2Model':
        module.forward = functools.partial(_model_forward, module)
        forwards.append(module)
        modeling = sys.modules[type(module).__module__]
        if modeling.rotate_half is not rotate_half_by_matmul:
          functions.append((modeling, modeling.rotate_half))
          modeling.rotate_half = rotate_half_by_matmul
    if not any(type(m).__name__ == 'Lfm2Model' for m in forwards):
      raise ValueError(
          'lfm2_5_npu_extension: no Lfm2Model under the exported module.'
      )
    print(
        f'lfm2_5_npu_extension: {len(replaced)} modules replaced,'
        f' {len(forwards)} forwards'
    )
    setattr(model, _PATCHED, True)
    yield
  finally:
    if hasattr(model, _PATCHED):
      delattr(model, _PATCHED)
    for modeling, original in functions:
      modeling.rotate_half = original
    for module in forwards:
      del module.forward
    for parent, name, original in reversed(replaced):
      setattr(parent, name, original)


def _eos_ids(source_model_artifacts):
  """The generation config's EOS ids, else model config's, else tokenizer's."""
  gen = getattr(source_model_artifacts.model, 'generation_config', None)
  eos = getattr(gen, 'eos_token_id', None)
  if eos is None:
    cfg = getattr(source_model_artifacts, 'model_config', None) or getattr(
        source_model_artifacts.model, 'config', None
    )
    eos = getattr(cfg, 'eos_token_id', None)
  if eos is None:
    tokenizer = getattr(source_model_artifacts, 'tokenizer', None)
    eos = getattr(tokenizer, 'eos_token_id', None)
  if eos is None:
    return []
  if isinstance(eos, int):
    return [eos]
  # Some generation configs list the same id twice ([7, 7]).
  return list(dict.fromkeys(int(i) for i in eos))


@extension.register_model_extension()
class Lfm25NpuExtension(lfm2_ext.Lfm2Extension):
  """LFM2.5 split-cache export for LiteRT-LM's NPU executor."""

  model_types = ('lfm2',)

  def get_export_defaults(self, config_dict, task=None, target='cpu_gpu'):
    del config_dict, task, target
    return extension.ExportDefaults(
        task=extension.ExportTask.TEXT_GENERATION,
        export_kwargs={
            'quantization_recipe': 'weight_only_wi8_afp32',
            'use_jinja_template': True,
            'enable_neon_for_npu_greedy_sampling': True,
            'use_hw_masking_for_npu': True,
            'use_hw_cache_update_for_npu': True,
        },
    )

  def patch_model(self, model, export_config):
    return patch_lfm2_5_model(model, export_config)

  def build_llm_metadata(
      self,
      source_model_artifacts,
      export_config,
      exported_model_artifacts,
      llm_metadata,
  ):
    del export_config, exported_model_artifacts
    eos_ids = _eos_ids(source_model_artifacts)
    if eos_ids:
      del llm_metadata.stop_tokens[:]
      for token_id in eos_ids:
        llm_metadata.stop_tokens.add().token_ids.ids.append(token_id)
      print(f'lfm2_5_npu_extension: stop ids {eos_ids} (EOS only)')
    if llm_metadata.HasField('jinja_prompt_template'):
      llm_metadata.jinja_prompt_template = history_stable_template(
          llm_metadata.jinja_prompt_template
      )
      if (
          ('</think>' in llm_metadata.jinja_prompt_template
           or '<think>' in llm_metadata.jinja_prompt_template)
          and not llm_metadata.channels
      ):
        ch = llm_metadata.channels.add()
        ch.channel_name = 'thought'
        ch.start = '<think>'
        ch.end = '</think>'
      print(
          'lfm2_5_npu_extension: chat template normalized for prefix-stable'
          ' multi-turn & LiteRT-LM content lists'
      )
    return llm_metadata
