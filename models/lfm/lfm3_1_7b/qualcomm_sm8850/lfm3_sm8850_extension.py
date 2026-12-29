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

"""Out-of-tree litert-torch `ModelExtension` for LFM3-1.7B on Qualcomm SM8850.

build_lfm3_1_7b_sm8850.py hands it to the stock HF exporter
(`--extension_modules`) for a split-cache export targeting LiteRT-LM's NPU
executor on Qualcomm SM8850 (Hexagon v81); any non-split-cache export stops in
`patch_model`. It subclasses the CPU/GPU recipe's `Lfm3Extension`
(../converted/lfm3_extension.py) and keeps its `build_llm_metadata` (EOS-only
stop token and history-stable chat template).

Graph design for SM8850 HTP:
  * Keeps fused `odml.rms_norm` composites (natively fused on SM8850 HTP).
  * Keeps single-block 128-token prefill attention (fits 8 MB SM8850 VTCM).
  * Keeps native slice/neg/concat `rotate_half` via `apply_rotary_pos_emb`.
  * Keeps native broadcast per-head sigmoid gating.
  * Keeps unscaled weights across all layers and `lm_head`.
  * Replaces `Lfm3ShortConv` with `Lfm3LiteRTShortConv` for split-cache
    prefill (`short_conv` composite) and decode (stacked taps + `tfl.sum`).
  * Floors sliding-window decode attention masks at -3e4 so -1e9 does not
    become -inf in 16-bit floats.

Remote-code classes are distinct objects per checkpoint folder, so modules are
matched by class name.
"""

import contextlib
import functools
import os
import sys

import torch
from transformers import modeling_outputs

from litert_torch.backend.torch_tfl import _ops as _  # Registers torch.ops.tfl.*
from litert_torch.generative.export_hf.experimental.composites import short_conv as short_conv_composite
from litert_torch.generative.export_hf.model_ext import extension

_cpu_gpu = extension.load_extension_file(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        os.pardir,
        'converted',
        'lfm3_extension.py',
    )
)

# LiteRT-LM's -1e9 is -inf in 16-bit floats; -3e4 stays finite while still
# zeroing masked positions after softmax.
_MASK_FLOOR = -3e4
_PATCHED = '_lfm3_sm8850_patched'


class Lfm3LiteRTShortConv(torch.nn.Module):
  """LFM3 gated short conv reading and writing the LiteRT cache's conv state."""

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
    del kwargs
    layer = past_key_values.layers[self.layer_idx]
    if attention_mask is None and hidden_states.shape[1] == 1:
      # Decode: one product with the stacked taps and one keepdim sum for
      # single-partition static AOT lowering.
      b, c, x_proj = self.in_proj(hidden_states).chunk(3, dim=-1)
      padded = torch.cat([layer.conv_states, b * x_proj], dim=1)
      taps = self.conv.weight.squeeze(1).transpose(0, 1).unsqueeze(0)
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


def _attention_forward(
    self,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    **kwargs,
):
  """`Lfm3Attention.forward` for single-block SM8850 split-cache lowering."""
  modeling = sys.modules[type(self).__module__]
  input_shape = hidden_states.shape[:-1]
  hidden_shape = (*input_shape, -1, self.head_dim)
  query_states = self.q_norm(
      self.q_proj(hidden_states).view(*hidden_shape)
  ).transpose(1, 2)
  key_states = self.k_norm(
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
  if self.sliding_window and hidden_states.shape[1] == 1:
    attention_mask = torch.maximum(
        attention_mask, torch.full((), _MASK_FLOOR, dtype=attention_mask.dtype)
    )
  attention_interface = modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
      self.config._attn_implementation, modeling.eager_attention_forward
  )
  attn_output, attn_weights = attention_interface(
      self,
      query_states,
      key_states,
      value_states,
      attention_mask,
      dropout=0.0,
      scaling=self.scaling,
      sliding_window=self.sliding_window,
      **kwargs,
  )
  gate = torch.sigmoid(self.gate_proj(hidden_states)).unsqueeze(-1)
  attn_output = (attn_output * gate).reshape(*input_shape, -1)
  return self.o_proj(attn_output), attn_weights


def _real_slots_from_split_mask(mask: torch.Tensor) -> torch.Tensor:
  """`[1, T]` bool: the slots of a split-cache mask that may see themselves."""
  t = mask.shape[2]
  visible = mask[0, 0, :, -t:] > -1.0
  return visible.reshape(-1)[:: t + 1].unsqueeze(0)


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
  """`Lfm3Model.forward` for split-cache export."""
  del use_cache, cache_position, valid_mask
  hidden_states = (
      self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
  )
  if not isinstance(attention_mask, dict):
    attention_mask = {'full_attention': attention_mask}
  real_slots = None  # Decode: the single token is always real.
  if hidden_states.shape[1] > 1:
    real_slots = _real_slots_from_split_mask(attention_mask['full_attention'])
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
        attention_mask=attention_mask.get(
            layer_type, attention_mask['full_attention']
        ),
        position_embeddings=self.rotary_emb(
            hidden_states, position_ids, layer_type
        ),
        position_ids=position_ids,
        past_key_values=past_key_values,
        **kwargs,
    )
  return modeling_outputs.BaseModelOutputWithPast(
      last_hidden_state=self.embedding_norm(hidden_states),
      past_key_values=past_key_values,
  )


@contextlib.contextmanager
def patch_lfm3_model(model, export_config):
  """Applies the SM8850 split-cache patches to every LFM3 module under `model`."""
  if getattr(model, _PATCHED, False):
    yield
    return
  if not getattr(export_config, 'split_cache', False):
    raise NotImplementedError(
        'lfm3_sm8850_extension: split-cache exports only (--split_cache=True);'
        ' the CPU/GPU export is ../converted/lfm3_extension.py'
    )
  replaced = []  # (parent, attribute, original module)
  forwards = []  # modules given an instance `forward`
  try:
    for parent in list(model.modules()):
      for name, child in list(parent.named_children()):
        if type(child).__name__ == 'Lfm3ShortConv':
          setattr(parent, name, Lfm3LiteRTShortConv(child))
          replaced.append((parent, name, child))
    # Swap Lfm3RMSNorm to litert-torch composite RMSNorm (`odml.rms_norm`).
    _cpu_gpu._swap_rms_norms(model, replaced)  # pylint: disable=protected-access
    for module in model.modules():
      kind = type(module).__name__
      if kind == 'Lfm3Attention':
        module.forward = functools.partial(_attention_forward, module)
        forwards.append(module)
      elif kind == 'Lfm3Model':
        module.forward = functools.partial(_model_forward, module)
        forwards.append(module)
    if not any(type(m).__name__ == 'Lfm3Model' for m in forwards):
      raise ValueError(
          'lfm3_sm8850_extension: no Lfm3Model under the exported module.'
      )
    print(
        f'lfm3_sm8850_extension: {len(replaced)} modules replaced,'
        f' {len(forwards)} forwards',
        flush=True,
    )
    setattr(model, _PATCHED, True)
    yield
  finally:
    if hasattr(model, _PATCHED):
      delattr(model, _PATCHED)
    for module in forwards:
      del module.forward
    for parent, name, original in reversed(replaced):
      setattr(parent, name, original)


@extension.register_model_extension()
class Lfm3Sm8850Extension(_cpu_gpu.Lfm3Extension):
  """LFM3 split-cache export for LiteRT-LM's NPU executor on Qualcomm SM8850."""

  def get_export_defaults(self, config_dict, task=None, target='cpu_gpu'):
    del config_dict, task, target
    # LiteRT-LM's NPU executor uses its handwritten sampler, masks and cache
    # update only when the bundle asks for them.
    return extension.ExportDefaults(
        export_kwargs={
            'use_jinja_template': True,
            'enable_neon_for_npu_greedy_sampling': True,
            'use_hw_masking_for_npu': True,
            'use_hw_cache_update_for_npu': True,
        }
    )

  def patch_model(self, model, export_config):
    return patch_lfm3_model(model, export_config)
