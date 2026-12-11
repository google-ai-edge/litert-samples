# Copyright 2026 The LiteRT Torch Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Exportable PyTorch modules for OpenBMB VoxCPM1.5 (`openbmb/VoxCPM1.5`).

Reuses shared `litert_torch` layers (`normalization.RMSNorm`,
`modeling_flux2.Timesteps` / `TimestepEmbedding`, and `layers`) while
preserving 1:1 checkpoint `state_dict` keys and the 6-subgraph LiteRT Omni
tensor contract.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import math
from typing import Any

from litert_torch.generative.export_hf.core import layers as export_layers
from litert_torch.generative.export_hf.model_ext.bonsai_flux2 import modeling_flux2
from litert_torch.generative.layers import normalization
import torch
from torch import nn
import torch.nn.functional as F

_DEFAULT_LONGROPE_FACTORS: tuple[float, ...] = (
    1.0004360675811768,
    1.0668443441390991,
    1.1631425619125366,
    1.3025742769241333,
    1.5040205717086792,
    1.7941505908966064,
    2.2101221084594727,
    2.802666664123535,
    3.6389970779418945,
    4.804192543029785,
    6.39855432510376,
    8.527148246765137,
    11.277542114257812,
    14.684998512268066,
    18.69317054748535,
    23.13019371032715,
    27.72362518310547,
    32.1606559753418,
    36.168827056884766,
    39.57627868652344,
    42.32667541503906,
    44.45526885986328,
    46.04962921142578,
    47.21482849121094,
    48.05115509033203,
    48.64370346069336,
    49.05967712402344,
    49.34980392456055,
    49.551246643066406,
    49.69068145751953,
    49.78697967529297,
    49.85338592529297,
)


@dataclasses.dataclass(frozen=True)
class RopeScalingConfig:
  """LongRoPE frequency scaling configuration for MiniCPM-4."""

  scaling_type: str = 'longrope'
  long_factor: tuple[float, ...] = _DEFAULT_LONGROPE_FACTORS
  short_factor: tuple[float, ...] = _DEFAULT_LONGROPE_FACTORS
  original_max_position_embeddings: int = 32768

  @classmethod
  def from_dict(
      cls, cfg: Mapping[str, Any] | None, *, half_head_dim: int
  ) -> RopeScalingConfig:
    """Parses and validates a `rope_scaling` JSON dictionary."""
    if not cfg:
      raise ValueError(
          'Missing required `rope_scaling` configuration for MiniCPM-4 '
          'LongRoPE.'
      )
    raw_short = cfg.get('short_factor')
    raw_long = cfg.get('long_factor')
    if raw_short is None or raw_long is None:
      raise ValueError(
          'LongRoPE `rope_scaling` must provide both `short_factor` and '
          '`long_factor`.'
      )
    short_factor = tuple(float(v) for v in raw_short)
    long_factor = tuple(float(v) for v in raw_long)
    if len(short_factor) != half_head_dim or len(long_factor) != half_head_dim:
      raise ValueError(
          f'LongRoPE factor lengths (short={len(short_factor)}, '
          f'long={len(long_factor)}) must match head_dim // 2 '
          f'({half_head_dim}).'
      )
    return cls(
        scaling_type=str(cfg.get('type', 'longrope')),
        long_factor=long_factor,
        short_factor=short_factor,
        original_max_position_embeddings=int(
            cfg.get('original_max_position_embeddings', 32768)
        ),
    )


@dataclasses.dataclass(frozen=True)
class MiniCpm4Config:
  """Architecture hyperparameters for a MiniCPM-4 transformer stack."""

  hidden_size: int = 1024
  intermediate_size: int = 4096
  num_hidden_layers: int = 24
  num_attention_heads: int = 16
  num_key_value_heads: int = 2
  kv_channels: int | None = None
  vocab_size: int = 73448
  max_position_embeddings: int = 32768
  rms_norm_eps: float = 1e-5
  rope_theta: float = 10000.0
  rope_scaling: RopeScalingConfig = dataclasses.field(
      default_factory=RopeScalingConfig
  )
  use_mup: bool = True
  scale_emb: float = 12.0
  dim_model_base: int = 256
  scale_depth: float = 1.4
  no_rope: bool = False

  @property
  def head_dim(self) -> int:
    return (
        self.kv_channels
        if self.kv_channels is not None
        else self.hidden_size // self.num_attention_heads
    )

  @classmethod
  def from_dict(cls, cfg: Mapping[str, Any]) -> MiniCpm4Config:
    """Builds a `MiniCpm4Config` from a VoxCPM `lm_config` JSON dictionary."""
    hidden_size = int(cfg.get('hidden_size', 1024))
    num_heads = int(cfg.get('num_attention_heads', 16))
    kv_raw = cfg.get('kv_channels')
    kv_channels = int(kv_raw) if kv_raw is not None else None
    head_dim = (
        kv_channels if kv_channels is not None else hidden_size // num_heads
    )
    no_rope = bool(cfg.get('no_rope', False))
    if no_rope and not cfg.get('rope_scaling'):
      rope_scaling = RopeScalingConfig(
          long_factor=(1.0,) * (head_dim // 2),
          short_factor=(1.0,) * (head_dim // 2),
      )
    else:
      rope_scaling = RopeScalingConfig.from_dict(
          cfg.get('rope_scaling'), half_head_dim=head_dim // 2
      )
    return cls(
        hidden_size=hidden_size,
        intermediate_size=int(cfg.get('intermediate_size', 4096)),
        num_hidden_layers=int(cfg.get('num_hidden_layers', 24)),
        num_attention_heads=num_heads,
        num_key_value_heads=int(cfg.get('num_key_value_heads', 2)),
        kv_channels=kv_channels,
        vocab_size=int(cfg.get('vocab_size', 73448)),
        max_position_embeddings=int(cfg.get('max_position_embeddings', 32768)),
        rms_norm_eps=float(cfg.get('rms_norm_eps', 1e-5)),
        rope_theta=float(cfg.get('rope_theta', 10000.0)),
        rope_scaling=rope_scaling,
        use_mup=bool(cfg.get('use_mup', True)),
        scale_emb=float(cfg.get('scale_emb', 12.0)),
        dim_model_base=int(cfg.get('dim_model_base', 256)),
        scale_depth=float(cfg.get('scale_depth', 1.4)),
        no_rope=no_rope,
    )


@dataclasses.dataclass(frozen=True)
class AudioVaeConfig:
  """Architecture hyperparameters for VoxCPM's causal AudioVAE."""

  encoder_dim: int = 64
  encoder_rates: tuple[int, ...] = (2, 3, 6, 7, 7)
  latent_dim: int = 64
  decoder_dim: int = 2048
  decoder_rates: tuple[int, ...] = (7, 7, 6, 3, 2)
  depthwise: bool = True
  sample_rate: int = 44100
  use_noise_block: bool = False

  @property
  def hop_length(self) -> int:
    return math.prod(self.decoder_rates)

  @classmethod
  def from_dict(cls, cfg: Mapping[str, Any] | None) -> AudioVaeConfig:
    if not cfg:
      return cls()
    return cls(
        encoder_dim=int(cfg.get('encoder_dim', 64)),
        encoder_rates=tuple(
            int(r) for r in cfg.get('encoder_rates', (2, 3, 6, 7, 7))
        ),
        latent_dim=int(cfg.get('latent_dim', 64)),
        decoder_dim=int(cfg.get('decoder_dim', 2048)),
        decoder_rates=tuple(
            int(r) for r in cfg.get('decoder_rates', (7, 7, 6, 3, 2))
        ),
        depthwise=bool(cfg.get('depthwise', True)),
        sample_rate=int(cfg.get('sample_rate', 44100)),
        use_noise_block=bool(cfg.get('use_noise_block', False)),
    )


class MiniCpmLongRoPE(nn.Module):
  """LongRoPE `(cos, sin)` generator for MiniCPM-4 (WebGPU-safe, FP32)."""

  scaled_inv_freq: torch.Tensor

  def __init__(self, config: MiniCpm4Config, max_table_len: int):
    super().__init__()
    head_dim = config.head_dim
    half_dim = head_dim // 2
    if head_dim % 2 != 0 or max_table_len <= 0:
      raise ValueError(
          f'Invalid LongRoPE head_dim={head_dim} or max_len={max_table_len}'
      )

    orig_max_pos = config.rope_scaling.original_max_position_embeddings
    scale = config.max_position_embeddings / max(orig_max_pos, 1)
    self.scaling_factor = (
        math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        if (scale > 1.0 and orig_max_pos > 1)
        else 1.0
    )
    raw_factors = (
        config.rope_scaling.long_factor
        if config.max_position_embeddings > orig_max_pos
        else config.rope_scaling.short_factor
    )
    if len(raw_factors) != half_dim:
      raise ValueError(
          f'LongRoPE factor length ({len(raw_factors)}) != {half_dim}.'
      )

    ext_factors = torch.tensor(raw_factors, dtype=torch.float32)
    inv_freq = 1.0 / (
        config.rope_theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    # Compute `(cos, sin)` directly via elementwise FP32 ops (`MUL`/`COS`/`SIN`)
    # instead of table indexing: avoids `GATHER_ND` (unsupported on WebGPU) and
    # keeps RoPE in FP32 so quantizers never fuse it into `EMBEDDING_LOOKUP`.
    self.head_dim = head_dim
    self.register_buffer(
        'scaled_inv_freq',
        (1.0 / ext_factors) * inv_freq,
        persistent=False,
    )

  def forward(
      self, position_ids: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    pos_f = position_ids.to(torch.float32).unsqueeze(-1)
    freqs = pos_f * self.scaled_inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()
    sin = emb.sin()
    if self.scaling_factor != 1.0:
      cos = cos * self.scaling_factor
      sin = sin * self.scaling_factor
    return cos, sin


class MiniCpmAttention(nn.Module):
  """MiniCPM-4 grouped-query attention for bidirectional and cached paths."""

  def __init__(self, config: MiniCpm4Config):
    super().__init__()
    self.hidden_size = config.hidden_size
    self.num_heads = config.num_attention_heads
    self.head_dim = config.head_dim
    self.num_key_value_heads = config.num_key_value_heads
    if self.num_heads % self.num_key_value_heads != 0:
      raise ValueError(
          f'num_attention_heads ({self.num_heads}) must be divisible by '
          f'num_key_value_heads ({self.num_key_value_heads}).'
      )
    self.num_key_value_groups = self.num_heads // self.num_key_value_heads
    self.scale = self.head_dim**-0.5

    q_dim = self.num_heads * self.head_dim
    kv_dim = self.num_key_value_heads * self.head_dim
    self.q_proj = nn.Linear(self.hidden_size, q_dim, bias=False)
    self.k_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
    self.v_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
    self.o_proj = nn.Linear(q_dim, self.hidden_size, bias=False)

  def _project_qkv(
      self,
      hidden_states: torch.Tensor,
      cos: torch.Tensor | None,
      sin: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seq_len, _ = hidden_states.shape
    q = (
        self.q_proj(hidden_states)
        .view(bsz, seq_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    k = (
        self.k_proj(hidden_states)
        .view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        .transpose(1, 2)
    )
    v = (
        self.v_proj(hidden_states)
        .view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        .transpose(1, 2)
    )
    if cos is not None and sin is not None:
      q_rot, k_rot = export_layers.apply_rotary_pos_emb(
          q.float(), k.float(), cos, sin, unsqueeze_dim=None
      )
      q, k = q_rot.to(q.dtype), k_rot.to(k.dtype)
    return q, k, v

  def forward_bidirectional(
      self,
      hidden_states: torch.Tensor,
      cos: torch.Tensor | None,
      sin: torch.Tensor | None,
  ) -> torch.Tensor:
    bsz, seq_len, _ = hidden_states.shape
    q, k, v = self._project_qkv(hidden_states, cos, sin)
    attn_out = export_layers.sdpa_rank4(
        q, k, v, num_kv_groups=self.num_key_value_groups, scale=self.scale
    )
    return self.o_proj(
        attn_out.transpose(1, 2).reshape(
            bsz, seq_len, self.num_heads * self.head_dim
        )
    )

  def forward_cached(
      self,
      hidden_states: torch.Tensor,
      cos: torch.Tensor | None,
      sin: torch.Tensor | None,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
      attn_valid_mask: torch.Tensor,
      write_selector: torch.Tensor,
      keep_mask: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs causal GQA self-attention with functional KV cache update.

    Args:
      hidden_states: Input activations `[1, T, H]`.
      cos: Rotary cosine table `[1, 1, T, D]` or `None`.
      sin: Rotary sine table `[1, 1, T, D]` or `None`.
      k_cache: Per-layer key cache `[1, H_kv, C, D]`.
      v_cache: Per-layer value cache `[1, H_kv, C, D]`.
      attn_valid_mask: Boolean causal mask `[1, 1, T, C]`.
      write_selector: For single-token decode (`keep_mask is None`), a boolean
        selector `[1, 1, C, 1]` cast to float mask arithmetic (avoiding
        `SELECT_V2`). For chunked prefill (`keep_mask is not None`), a float
        one-hot scatter matrix `[1, 1, C, T]`.
      keep_mask: Optional float mask `[1, 1, C, 1]` preserving unwritten slots
        during chunked prefill.

    Returns:
      Tuple `(attn_output, k_cache_out, v_cache_out)`.
    """
    bsz, seq_len, _ = hidden_states.shape
    q, k_new, v_new = self._project_qkv(hidden_states, cos, sin)
    if keep_mask is None:
      write_mask = write_selector.to(k_cache.dtype)
      keep = 1.0 - write_mask
      k_updated = k_cache * keep + torch.matmul(write_mask, k_new)
      v_updated = v_cache * keep + torch.matmul(write_mask, v_new)
    else:
      k_updated = k_cache * keep_mask + torch.matmul(write_selector, k_new)
      v_updated = v_cache * keep_mask + torch.matmul(write_selector, v_new)

    attn_out = export_layers.sdpa_rank4(
        q,
        k_updated,
        v_updated,
        attention_mask=attn_valid_mask,
        num_kv_groups=self.num_key_value_groups,
        scale=self.scale,
    )
    out = self.o_proj(
        attn_out.transpose(1, 2).reshape(
            bsz, seq_len, self.num_heads * self.head_dim
        )
    )
    return out, k_updated, v_updated


class MiniCpmDecoderLayer(nn.Module):
  """Single MiniCPM-4 transformer layer with optional muP residual scaling."""

  def __init__(self, config: MiniCpm4Config):
    super().__init__()
    self.self_attn = MiniCpmAttention(config)
    self.mlp = export_layers.SwiGLUFeedForward(
        config.hidden_size, config.intermediate_size, bias=False, naming='hf'
    )
    self.input_layernorm = normalization.RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.post_attention_layernorm = normalization.RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.residual_scale = (
        config.scale_depth / math.sqrt(config.num_hidden_layers)
        if config.use_mup
        else 1.0
    )
    self.use_mup = config.use_mup

  def _add_residual(
      self, residual: torch.Tensor, delta: torch.Tensor
  ) -> torch.Tensor:
    return residual + (delta * self.residual_scale if self.use_mup else delta)

  def forward_bidirectional(
      self,
      hidden_states: torch.Tensor,
      cos: torch.Tensor | None,
      sin: torch.Tensor | None,
  ) -> torch.Tensor:
    hidden_states = self._add_residual(
        hidden_states,
        self.self_attn.forward_bidirectional(
            self.input_layernorm(hidden_states), cos, sin
        ),
    )
    return self._add_residual(
        hidden_states, self.mlp(self.post_attention_layernorm(hidden_states))
    )

  def forward_cached(
      self,
      hidden_states: torch.Tensor,
      cos: torch.Tensor | None,
      sin: torch.Tensor | None,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
      attn_valid_mask: torch.Tensor,
      write_selector: torch.Tensor,
      keep_mask: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    attn_out, k_out, v_out = self.self_attn.forward_cached(
        self.input_layernorm(hidden_states),
        cos,
        sin,
        k_cache,
        v_cache,
        attn_valid_mask,
        write_selector,
        keep_mask=keep_mask,
    )
    hidden_states = self._add_residual(hidden_states, attn_out)
    hidden_states = self._add_residual(
        hidden_states, self.mlp(self.post_attention_layernorm(hidden_states))
    )
    return hidden_states, k_out, v_out


class MiniCpmBackbone(nn.Module):
  """Embedding-free MiniCPM-4 layer stack (`layers.*` + `norm.weight`)."""

  def __init__(self, config: MiniCpm4Config, max_table_len: int):
    super().__init__()
    self.config = config
    self.num_layers = config.num_hidden_layers
    self.num_kv_heads = config.num_key_value_heads
    self.head_dim = config.head_dim
    self.layers = nn.ModuleList(
        [MiniCpmDecoderLayer(config) for _ in range(config.num_hidden_layers)]
    )
    self.norm = normalization.RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.rope_emb = (
        None
        if config.no_rope
        else MiniCpmLongRoPE(config, max_table_len=max_table_len)
    )

  def forward_bidirectional(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
    if self.rope_emb is not None:
      pos_ids = torch.arange(
          inputs_embeds.shape[1], device=inputs_embeds.device, dtype=torch.int32
      )
      cos, sin = self.rope_emb(pos_ids)
      cos, sin = cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
    else:
      cos, sin = None, None
    hidden_states = inputs_embeds
    for layer in self.layers:
      hidden_states = layer.forward_bidirectional(hidden_states, cos, sin)
    return self.norm(hidden_states)

  def _run_cached_layers(
      self,
      inputs_embeds: torch.Tensor,
      cos: torch.Tensor | None,
      sin: torch.Tensor | None,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
      attn_valid: torch.Tensor,
      write_selector: torch.Tensor,
      keep_mask: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k_layers = torch.split(k_cache, self.num_kv_heads, dim=1)
    v_layers = torch.split(v_cache, self.num_kv_heads, dim=1)
    k_outs: list[torch.Tensor] = []
    v_outs: list[torch.Tensor] = []
    hidden_states = inputs_embeds
    for layer, k_layer, v_layer in zip(
        self.layers, k_layers, v_layers, strict=True
    ):
      hidden_states, k_out, v_out = layer.forward_cached(
          hidden_states,
          cos,
          sin,
          k_layer,
          v_layer,
          attn_valid,
          write_selector,
          keep_mask=keep_mask,
      )
      k_outs.append(k_out)
      v_outs.append(v_out)
    return (
        self.norm(hidden_states),
        torch.cat(k_outs, dim=1),
        torch.cat(v_outs, dim=1),
    )

  def forward_cached_decode(
      self,
      inputs_embeds: torch.Tensor,
      position: torch.Tensor,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_cache_len = k_cache.shape[2]
    pos_i32 = position.to(torch.int32)
    if self.rope_emb is not None:
      cos, sin = self.rope_emb(pos_i32)
      cos = cos.view(1, 1, 1, self.head_dim)
      sin = sin.view(1, 1, 1, self.head_dim)
    else:
      cos, sin = None, None
    cache_pos = torch.arange(
        max_cache_len, device=inputs_embeds.device, dtype=torch.int32
    )
    pos_scalar = pos_i32.view(1, 1, 1, 1)
    write_mask = (cache_pos.view(1, 1, max_cache_len, 1) == pos_scalar).to(
        inputs_embeds.dtype
    )
    keep_mask = 1.0 - write_mask
    attn_valid = cache_pos.view(1, 1, 1, max_cache_len) <= pos_scalar
    return self._run_cached_layers(
        inputs_embeds,
        cos,
        sin,
        k_cache,
        v_cache,
        attn_valid,
        write_mask,
        keep_mask,
    )

  def forward_cached_prefill(
      self,
      inputs_embeds: torch.Tensor,
      positions: torch.Tensor,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = inputs_embeds.shape[1]
    max_cache_len = k_cache.shape[2]
    pos_i32 = positions.to(torch.int32)
    if self.rope_emb is not None:
      cos, sin = self.rope_emb(pos_i32)
      cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    else:
      cos, sin = None, None
    cache_pos = torch.arange(
        max_cache_len, device=inputs_embeds.device, dtype=torch.int32
    )
    write_oh = (
        cache_pos.view(1, 1, max_cache_len, 1) == pos_i32.view(1, 1, 1, seq_len)
    ).to(inputs_embeds.dtype)
    keep_mask = 1.0 - write_oh.sum(dim=-1, keepdim=True)
    attn_valid = cache_pos.view(1, 1, 1, max_cache_len) <= pos_i32.view(
        1, 1, seq_len, 1
    )
    return self._run_cached_layers(
        inputs_embeds,
        cos,
        sin,
        k_cache,
        v_cache,
        attn_valid,
        write_oh,
        keep_mask,
    )


class ScalarQuantizationLayer(nn.Module):
  """Finite Scalar Quantization bottleneck (`fsq_layer`)."""

  def __init__(
      self, in_dim: int, out_dim: int, latent_dim: int = 256, scale: int = 9
  ):
    super().__init__()
    self.scale = float(scale)
    self.in_proj = nn.Linear(in_dim, latent_dim, bias=True)
    self.out_proj = nn.Linear(latent_dim, out_dim, bias=True)

  def forward(self, hidden: torch.Tensor) -> torch.Tensor:
    hidden = torch.tanh(self.in_proj(hidden))
    return self.out_proj(torch.round(hidden * self.scale) / self.scale)


class VoxCpmTslmModule(nn.Module):
  """TSLM backbone (`base_lm`), gated FSQ, `stop_head`, and `lm_to_dit_proj`."""

  def __init__(
      self,
      lm_config: MiniCpm4Config,
      *,
      dit_hidden_dim: int,
      fsq_latent_dim: int = 256,
      fsq_scale: int = 9,
      max_cache_length: int = 512,
  ):
    super().__init__()
    h = lm_config.hidden_size
    self.base_lm = MiniCpmBackbone(lm_config, max_table_len=max_cache_length)
    self.fsq_layer = ScalarQuantizationLayer(
        h, h, latent_dim=fsq_latent_dim, scale=fsq_scale
    )
    self.stop_proj = nn.Linear(h, h, bias=True)
    self.stop_head = nn.Linear(h, 2, bias=False)
    self.lm_to_dit_proj = nn.Linear(h, dit_hidden_dim, bias=True)

  def _format_outputs(
      self,
      enc_out: torch.Tensor,
      gate: torch.Tensor,
      k_out: torch.Tensor,
      v_out: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    lm_hidden = gate * self.fsq_layer(enc_out) + (1.0 - gate) * enc_out
    return {
        'lm_hidden': lm_hidden,
        'dit_cond': self.lm_to_dit_proj(lm_hidden),
        'stop_logits': self.stop_head(F.silu(self.stop_proj(lm_hidden))),
        'k_cache_out': k_out,
        'v_cache_out': v_out,
    }

  def forward_decode(
      self,
      inputs_embeds: torch.Tensor,
      position: torch.Tensor,
      apply_fsq: torch.Tensor,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    enc_out, k_out, v_out = self.base_lm.forward_cached_decode(
        inputs_embeds, position, k_cache, v_cache
    )
    return self._format_outputs(enc_out, apply_fsq.view(1, 1, 1), k_out, v_out)

  def forward_prefill(
      self,
      inputs_embeds: torch.Tensor,
      positions: torch.Tensor,
      apply_fsq: torch.Tensor,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    enc_out, k_out, v_out = self.base_lm.forward_cached_prefill(
        inputs_embeds, positions, k_cache, v_cache
    )
    return self._format_outputs(enc_out, apply_fsq.unsqueeze(-1), k_out, v_out)


class VoxCpmRalmModule(nn.Module):
  """Residual Acoustic LM (`residual_lm`) + `res_to_dit_proj`."""

  def __init__(
      self,
      ralm_config: MiniCpm4Config,
      *,
      dit_hidden_dim: int,
      max_cache_length: int = 512,
  ):
    super().__init__()
    self.residual_lm = MiniCpmBackbone(
        ralm_config, max_table_len=max_cache_length
    )
    self.res_to_dit_proj = nn.Linear(
        ralm_config.hidden_size, dit_hidden_dim, bias=True
    )

  def forward_decode(
      self,
      inputs_embeds: torch.Tensor,
      position: torch.Tensor,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    hidden, k_out, v_out = self.residual_lm.forward_cached_decode(
        inputs_embeds, position, k_cache, v_cache
    )
    return {
        'dit_cond': self.res_to_dit_proj(hidden),
        'k_cache_out': k_out,
        'v_cache_out': v_out,
    }

  def forward_prefill(
      self,
      inputs_embeds: torch.Tensor,
      positions: torch.Tensor,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    hidden, k_out, v_out = self.residual_lm.forward_cached_prefill(
        inputs_embeds, positions, k_cache, v_cache
    )
    return {
        'dit_cond': self.res_to_dit_proj(hidden),
        'k_cache_out': k_out,
        'v_cache_out': v_out,
    }


class VoxCpmFeatEncoder(nn.Module):
  """Patch-level local encoder (`feat_encoder.*`)."""

  def __init__(
      self, encoder_config: MiniCpm4Config, *, feat_dim: int, patch_size: int
  ):
    super().__init__()
    self.special_token = nn.Parameter(
        torch.zeros(1, 1, 1, encoder_config.hidden_size)
    )
    self.in_proj = nn.Linear(feat_dim, encoder_config.hidden_size, bias=True)
    self.encoder = MiniCpmBackbone(encoder_config, max_table_len=1 + patch_size)

  def forward(self, feat: torch.Tensor) -> torch.Tensor:
    proj = self.in_proj(feat)
    cls_tok = self.special_token.reshape(1, 1, -1).expand(feat.shape[0], 1, -1)
    outputs = self.encoder.forward_bidirectional(
        torch.cat([cls_tok, proj], dim=1)
    )
    return outputs[:, 0:1, :]


class VoxCpmLocEncModule(nn.Module):
  """Local encoder (`feat_encoder`) and `enc_to_lm_proj` projection."""

  def __init__(
      self,
      encoder_config: MiniCpm4Config,
      *,
      lm_hidden_size: int,
      feat_dim: int,
      patch_size: int,
  ):
    super().__init__()
    self.feat_encoder = VoxCpmFeatEncoder(
        encoder_config, feat_dim=feat_dim, patch_size=patch_size
    )
    self.enc_to_lm_proj = nn.Linear(
        encoder_config.hidden_size, lm_hidden_size, bias=True
    )

  def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
    return {'curr_embed': self.enc_to_lm_proj(self.feat_encoder(feat))}


class VoxCpmLocDitModule(nn.Module):
  """Batched CFG (`B=2`) Local DiT estimator (`feat_decoder.estimator`)."""

  def __init__(
      self, dit_config: MiniCpm4Config, *, feat_dim: int, patch_size: int
  ):
    super().__init__()
    hidden_dim = dit_config.hidden_size
    self.in_proj = nn.Linear(feat_dim, hidden_dim, bias=True)
    self.cond_proj = nn.Linear(feat_dim, hidden_dim, bias=True)
    self.out_proj = nn.Linear(hidden_dim, feat_dim, bias=True)
    self.time_embeddings = modeling_flux2.Timesteps(
        num_channels=hidden_dim,
        flip_sin_to_cos=False,
        downscale_freq_shift=1.0,
        scale=1000,
    )
    self.time_mlp = modeling_flux2.TimestepEmbedding(hidden_dim, hidden_dim)
    self.delta_time_mlp = modeling_flux2.TimestepEmbedding(
        hidden_dim, hidden_dim
    )
    self.decoder = MiniCpmBackbone(dit_config, max_table_len=1 + 2 * patch_size)

  def forward(
      self,
      x: torch.Tensor,
      mu: torch.Tensor,
      t: torch.Tensor,
      cond: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    x_seq = self.in_proj(x.transpose(1, 2).contiguous())
    cond_seq = self.cond_proj(cond.transpose(1, 2).contiguous())
    t_emb = self.time_mlp(self.time_embeddings(t).to(x_seq.dtype))
    dt_emb = self.delta_time_mlp(
        self.time_embeddings(torch.zeros_like(t)).to(x_seq.dtype)
    )
    seq = torch.cat(
        [(mu + t_emb + dt_emb).unsqueeze(1), cond_seq, x_seq], dim=1
    )
    hidden = self.decoder.forward_bidirectional(seq)
    vel = self.out_proj(hidden[:, cond_seq.shape[1] + 1 :, :])
    return {'velocity': vel.transpose(1, 2).contiguous()}


class Snake1d(nn.Module):
  """Exportable plain-PyTorch Snake1d activation (no `@torch.jit.script`)."""

  def __init__(self, channels: int):
    super().__init__()
    self.alpha = nn.Parameter(torch.ones(1, channels, 1))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + (1.0 / (self.alpha + 1e-5)) * torch.sin(self.alpha * x).pow(2)


class CausalConv1d(nn.Conv1d):
  """Strictly causal 1D convolution with left-only zero padding (`2 * pad`)."""

  def __init__(
      self,
      in_channels: int,
      out_channels: int,
      kernel_size: int,
      *,
      stride: int = 1,
      padding: int = 0,
      dilation: int = 1,
      groups: int = 1,
      bias: bool = True,
  ):
    super().__init__(
        in_channels,
        out_channels,
        kernel_size,
        stride=stride,
        padding=0,
        dilation=dilation,
        groups=groups,
        bias=bias,
    )
    self.causal_pad = padding * 2

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    if self.causal_pad > 0:
      x = F.pad(x, (self.causal_pad, 0))
    return super().forward(x)


class CausalTransposeConv1d(nn.ConvTranspose1d):
  """Strictly causal 1D transposed convolution trimming right overhang."""

  def __init__(
      self,
      in_channels: int,
      out_channels: int,
      kernel_size: int,
      *,
      stride: int = 1,
      padding: int = 0,
      output_padding: int = 0,
      bias: bool = True,
  ):
    super().__init__(
        in_channels,
        out_channels,
        kernel_size,
        stride=stride,
        padding=0,
        output_padding=0,
        bias=bias,
    )
    self.right_trim = padding * 2 - output_padding

  def forward(  # pylint: disable=redefined-builtin
      self, input: torch.Tensor, output_size: list[int] | None = None
  ) -> torch.Tensor:
    y = super().forward(input, output_size=output_size)
    return y[..., : -self.right_trim] if self.right_trim > 0 else y


class CausalResidualUnit(nn.Module):
  """Causal dilated residual unit (`Snake1d -> Conv1d(7) -> Snake1d -> 1x1`)."""

  def __init__(
      self, dim: int, *, dilation: int = 1, kernel: int = 7, groups: int = 1
  ):
    super().__init__()
    pad = ((kernel - 1) * dilation) // 2
    self.block = nn.Sequential(
        Snake1d(dim),
        CausalConv1d(
            dim, dim, kernel, dilation=dilation, padding=pad, groups=groups
        ),
        Snake1d(dim),
        CausalConv1d(dim, dim, 1),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + self.block(x)


class CausalDecoderBlock(nn.Module):
  """Upsampling `Snake1d -> CausalTransposeConv1d` + 3 residual units."""

  def __init__(
      self, input_dim: int, output_dim: int, stride: int, *, groups: int = 1
  ):
    super().__init__()
    self.block = nn.Sequential(
        Snake1d(input_dim),
        CausalTransposeConv1d(
            input_dim,
            output_dim,
            2 * stride,
            stride=stride,
            padding=math.ceil(stride / 2),
            output_padding=stride % 2,
        ),
        CausalResidualUnit(output_dim, dilation=1, groups=groups),
        CausalResidualUnit(output_dim, dilation=3, groups=groups),
        CausalResidualUnit(output_dim, dilation=9, groups=groups),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.block(x)


class CausalDecoder(nn.Module):
  """Causal AudioVAE waveform decoder (`decoder.model.*`)."""

  def __init__(self, config: AudioVaeConfig):
    super().__init__()
    if config.use_noise_block:
      raise ValueError('Stochastic NoiseBlock is unsupported for export.')
    if config.depthwise:
      layers: list[nn.Module] = [
          CausalConv1d(
              config.latent_dim,
              config.latent_dim,
              7,
              padding=3,
              groups=config.latent_dim,
          ),
          CausalConv1d(config.latent_dim, config.decoder_dim, 1),
      ]
    else:
      layers = [
          CausalConv1d(config.latent_dim, config.decoder_dim, 7, padding=3)
      ]
    output_dim = config.decoder_dim
    for i, stride in enumerate(config.decoder_rates):
      input_dim = config.decoder_dim // (2**i)
      output_dim = config.decoder_dim // (2 ** (i + 1))
      groups = output_dim if config.depthwise else 1
      layers.append(
          CausalDecoderBlock(input_dim, output_dim, stride, groups=groups)
      )
    layers.extend([
        Snake1d(output_dim),
        CausalConv1d(output_dim, 1, 7, padding=3),
        nn.Tanh(),
    ])
    self.model = nn.Sequential(*layers)

  def forward(self, latents: torch.Tensor) -> torch.Tensor:
    return self.model(latents)


class VoxCpmAudioVaeDecoderModule(nn.Module):
  """Exportable AudioVAE decoder (`latents [1, D, L]` -> `waveform`)."""

  def __init__(self, config: AudioVaeConfig):
    super().__init__()
    self.decoder = CausalDecoder(config)

  def forward(self, latents: torch.Tensor) -> dict[str, torch.Tensor]:
    return {'waveform': self.decoder(latents)}


def fuse_weight_norm_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
  """Fuses legacy PyTorch `weight_norm` `(weight_g, weight_v)` to `.weight`."""
  g_prefixes = {
      k[: -len('.weight_g')] if k.endswith('.weight_g') else ''
      for k in state_dict
      if k == 'weight_g' or k.endswith('.weight_g')
  }
  v_prefixes = {
      k[: -len('.weight_v')] if k.endswith('.weight_v') else ''
      for k in state_dict
      if k == 'weight_v' or k.endswith('.weight_v')
  }
  if g_prefixes != v_prefixes:
    raise ValueError(
        'Mismatched weight_norm tensors in AudioVAE state_dict: '
        f'missing weight_v for {sorted(g_prefixes - v_prefixes)}, '
        f'missing weight_g for {sorted(v_prefixes - g_prefixes)}.'
    )

  fused = {
      k: t.to(torch.float32) if t.is_floating_point() else t
      for k, t in state_dict.items()
      if k not in ('weight_g', 'weight_v')
      and not k.endswith(('.weight_g', '.weight_v'))
  }
  for prefix in sorted(g_prefixes):
    w_key = f'{prefix}.weight' if prefix else 'weight'
    g_key = f'{prefix}.weight_g' if prefix else 'weight_g'
    v_key = f'{prefix}.weight_v' if prefix else 'weight_v'
    if w_key in fused:
      raise ValueError(
          f'Ambiguous AudioVAE weights: both {w_key} and {g_key}/{v_key} exist.'
      )
    g = state_dict[g_key].to(torch.float32)
    v = state_dict[v_key].to(torch.float32)
    reduce_dims = tuple(range(1, v.ndim))
    v_norm = torch.linalg.vector_norm(v, dim=reduce_dims, keepdim=True)
    fused[w_key] = g * (v / v_norm.clamp_min(1e-12))
  return fused
