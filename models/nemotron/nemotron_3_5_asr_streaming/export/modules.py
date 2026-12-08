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
"""Standalone exportable PyTorch modules for Nemotron-3.5-ASR-Streaming.

Implements static-shape cache-aware streaming FastConformer (`encode`), unrolled
2-layer LSTM prediction network (`predict`), and RNN-T joint network (`joint`)
matching `transformers`' `Nemotron3_5AsrForRNNT` without any `nemo_toolkit`
dependency.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from typing import Any

from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.core.speech import asr_model
import torch
from torch import nn
from torch.nn import functional as F

_ATTENTION_MASK_VALUE = -1e4


def _get_activation(name: str) -> nn.Module:
  """Returns an activation module matching HuggingFace `ACT2FN` names."""
  lowered = name.lower()
  if lowered == 'relu':
    return nn.ReLU()
  if lowered in ('silu', 'swish'):
    return nn.SiLU()
  if lowered == 'gelu':
    return nn.GELU()
  raise ValueError(f'Unsupported activation function: {name!r}')


def compute_subsampling_freq_dims(
    num_mel_bins: int,
    subsampling_factor: int,
    kernel_size: int = 3,
    stride: int = 2,
) -> tuple[list[int], int]:
  """Computes freq-padded input dims per subsampling conv stage and final dim.

  Args:
    num_mel_bins: Number of input mel spectrogram frequency bins.
    subsampling_factor: Total temporal/frequency downsampling factor (power of
      two, e.g. 8).
    kernel_size: Causal Conv2d kernel size (default 3).
    stride: Causal Conv2d stride (default 2).

  Returns:
    Tuple `(padded_freq_dims, out_freq_dim)` where `padded_freq_dims[i]` is the
    frequency dimension of `sub_cache_{i}` (after left/right frequency padding
    `(kernel_size - 1, stride - 1)`), and `out_freq_dim` is the frequency
    dimension after the final subsampling stage.
  """
  num_stages = int(round(math.log2(subsampling_factor)))
  if (1 << num_stages) != subsampling_factor:
    raise ValueError(
        f'subsampling_factor must be a power of 2, got {subsampling_factor}.'
    )
  freq_pad_total = (kernel_size - 1) + (stride - 1)
  padded_dims: list[int] = []
  cur = num_mel_bins
  for _ in range(num_stages):
    padded = cur + freq_pad_total
    padded_dims.append(padded)
    cur = (padded - kernel_size) // stride + 1
  return padded_dims, cur


def build_relative_pos_embedding(
    total_key_length: int,
    hidden_size: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
  """Builds sinusoidal Transformer-XL relative positional embeddings.

  Matches `NemotronAsrStreamingEncoderRelPositionalEncoding` for static key
  length `total_key_length = left_context_frames + chunk_frames`.

  Args:
    total_key_length: Static key sequence length `W + C`.
    hidden_size: Encoder hidden size (must be even).
    dtype: Output tensor dtype.

  Returns:
    Tensor of shape `[1, 2 * total_key_length - 1, hidden_size]`.
  """
  inv_freq = 1.0 / (
      10000.0
      ** (torch.arange(0, hidden_size, 2, dtype=torch.float32) / hidden_size)
  )
  position_ids = torch.arange(
      total_key_length - 1, -total_key_length, -1, dtype=torch.float32
  )
  freqs = position_ids[:, None] * inv_freq[None, :]
  pos_embed = torch.stack([freqs.sin(), freqs.cos()], dim=-1).reshape(
      1, 2 * total_key_length - 1, hidden_size
  )
  return pos_embed.to(dtype=dtype)


class StreamingSubsamplingConv2D(nn.Module):
  """Unified Chunk-0 + Step 8x causal depthwise-separable Conv2d subsampling.

  Always consumes fixed `mel_chunk` of shape `[1, 8 * C, F]` and
  `is_first_chunk` of shape `[1]` (`1.0` on Chunk 0 after the C++ frontend
  prepends 7 zero mel frames; `0.0` on subsequent chunks). Masking dummy
  Chunk-0 output frames (`y0[:, :, :3, :]` and `y1[:, :, :1, :]`) by
  `(1.0 - is_first_chunk)` reproduces HuggingFace's separate `left_pad_init=2`
  vs `left_pad=1` paths bit-for-bit across all `C >= 1`.
  """

  def __init__(self, encoder_config: Any):
    super().__init__()
    subsampling_factor = int(encoder_config.subsampling_factor)
    if subsampling_factor != 8:
      raise ValueError(
          f'Only subsampling_factor=8 is supported, got {subsampling_factor}.'
      )
    kernel_size = int(encoder_config.subsampling_conv_kernel_size)
    stride = int(encoder_config.subsampling_conv_stride)
    if kernel_size != 3 or stride != 2:
      raise ValueError(
          'Only subsampling kernel_size=3, stride=2 is supported, got '
          f'kernel_size={kernel_size}, stride={stride}.'
      )
    channels = int(encoder_config.subsampling_conv_channels)
    num_mel_bins = int(encoder_config.num_mel_bins)
    hidden_size = int(encoder_config.hidden_size)

    self.channels = channels
    self.num_mel_bins = num_mel_bins
    self.padded_freq_dims, out_freq = compute_subsampling_freq_dims(
        num_mel_bins, subsampling_factor, kernel_size, stride
    )

    self.conv_in = nn.Conv2d(1, channels, kernel_size=3, stride=2, padding=0)
    self.dw_conv_1 = nn.Conv2d(
        channels,
        channels,
        kernel_size=3,
        stride=2,
        padding=0,
        groups=channels,
    )
    self.pw_conv_1 = nn.Conv2d(channels, channels, kernel_size=1)
    self.dw_conv_2 = nn.Conv2d(
        channels,
        channels,
        kernel_size=3,
        stride=2,
        padding=0,
        groups=channels,
    )
    self.pw_conv_2 = nn.Conv2d(channels, channels, kernel_size=1)
    self.linear = nn.Linear(channels * out_freq, hidden_size, bias=True)

  def forward(
      self,
      mel_chunk: torch.Tensor,
      is_first_chunk: torch.Tensor,
      sub_cache_0: torch.Tensor,
      sub_cache_1: torch.Tensor,
      sub_cache_2: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Subsamples `[1, 8*C, F]` mel frames into `[1, C, hidden_size]`."""
    keep_dummy = 1.0 - is_first_chunk.reshape(1, 1, 1, 1)

    # Stage 0: [1, 1, 8*C, F] -> freq pad (2, 1) -> cat cache -> [1, 256, 4*C]
    x0 = F.pad(mel_chunk.unsqueeze(1), (2, 1))
    sub_cache_0_out = x0[:, :, -1:, :]
    y0 = F.relu(self.conv_in(torch.cat([sub_cache_0, x0], dim=2)))
    y0_steps = y0.shape[2]
    mask0 = torch.cat(
        [
            keep_dummy.expand(1, 1, 3, 1),
            torch.ones(
                (1, 1, y0_steps - 3, 1), dtype=y0.dtype, device=y0.device
            ),
        ],
        dim=2,
    )
    y0 = y0 * mask0

    # Stage 1: [1, 256, 4*C, F1] -> [1, 256, 2*C, F2]
    x1 = F.pad(y0, (2, 1))
    sub_cache_1_out = x1[:, :, -1:, :]
    y1 = self.dw_conv_1(torch.cat([sub_cache_1, x1], dim=2))
    y1 = F.relu(self.pw_conv_1(y1))
    y1_steps = y1.shape[2]
    mask1 = torch.cat(
        [
            keep_dummy,
            torch.ones(
                (1, 1, y1_steps - 1, 1), dtype=y1.dtype, device=y1.device
            ),
        ],
        dim=2,
    )
    y1 = y1 * mask1

    # Stage 2: [1, 256, 2*C, F2] -> [1, 256, C, F3]
    x2 = F.pad(y1, (2, 1))
    sub_cache_2_out = x2[:, :, -1:, :]
    y2 = self.dw_conv_2(torch.cat([sub_cache_2, x2], dim=2))
    y2 = F.relu(self.pw_conv_2(y2))

    out = y2.transpose(1, 2).reshape(y2.shape[0], y2.shape[2], -1)
    out = self.linear(out)
    return out, sub_cache_0_out, sub_cache_1_out, sub_cache_2_out


class StreamingRelPosAttention(nn.Module):
  """Cache-aware multi-head relative-position attention with static FIFO KV."""

  def __init__(self, encoder_config: Any):
    super().__init__()
    hidden_size = int(encoder_config.hidden_size)
    self.num_heads = int(encoder_config.num_attention_heads)
    num_kv_heads = int(
        getattr(encoder_config, 'num_key_value_heads', self.num_heads)
    )
    if num_kv_heads != self.num_heads:
      raise ValueError(
          'StreamingRelPosAttention requires num_key_value_heads == '
          f'num_attention_heads, got {num_kv_heads} vs {self.num_heads}.'
      )
    self.head_dim = int(
        getattr(encoder_config, 'head_dim', hidden_size // self.num_heads)
    )
    self.scaling = self.head_dim**-0.5
    self.left_context_frames = int(encoder_config.sliding_window) - 1
    attn_bias = bool(encoder_config.attention_bias)

    proj_dim = self.num_heads * self.head_dim
    self.q_proj = nn.Linear(hidden_size, proj_dim, bias=attn_bias)
    self.k_proj = nn.Linear(hidden_size, proj_dim, bias=attn_bias)
    self.v_proj = nn.Linear(hidden_size, proj_dim, bias=attn_bias)
    self.o_proj = nn.Linear(proj_dim, hidden_size, bias=attn_bias)
    self.relative_k_proj = nn.Linear(hidden_size, proj_dim, bias=False)
    self.bias_u = nn.Parameter(torch.zeros(self.num_heads, self.head_dim))
    self.bias_v = nn.Parameter(torch.zeros(self.num_heads, self.head_dim))

  def forward(
      self,
      hidden_states: torch.Tensor,
      pos_embed: torch.Tensor,
      attn_bias: torch.Tensor,
      cache_k: torch.Tensor,
      cache_v: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs rel-pos attention over `[cache_k, k_cur]` and shifts FIFO cache."""
    batch_size, query_len, _ = hidden_states.shape
    q = (
        self.q_proj(hidden_states)
        .reshape(batch_size, query_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    k_cur = (
        self.k_proj(hidden_states)
        .reshape(batch_size, query_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    v_cur = (
        self.v_proj(hidden_states)
        .reshape(batch_size, query_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )

    k_full = torch.cat([cache_k, k_cur], dim=2)
    v_full = torch.cat([cache_v, v_cur], dim=2)
    total_key_len = k_full.shape[2]

    cache_k_out = k_full[:, :, -self.left_context_frames :, :]
    cache_v_out = v_full[:, :, -self.left_context_frames :, :]

    bias_u = self.bias_u.reshape(1, self.num_heads, 1, self.head_dim)
    bias_v = self.bias_v.reshape(1, self.num_heads, 1, self.head_dim)
    q_with_u = q + bias_u
    q_with_v = q + bias_v

    rel_k = (
        self.relative_k_proj(pos_embed)
        .reshape(batch_size, -1, self.num_heads, self.head_dim)
        .permute(0, 2, 3, 1)
    )
    pos_len = rel_k.shape[-1]

    # Terms (b) + (d): relative positional scores with Shaw/Transformer-XL shift
    matrix_bd = torch.matmul(q_with_v, rel_k)
    matrix_bd = F.pad(matrix_bd, (1, 0))
    matrix_bd = matrix_bd.reshape(batch_size, self.num_heads, -1, query_len)
    matrix_bd = matrix_bd[:, :, 1:, :].reshape(
        batch_size, self.num_heads, query_len, pos_len
    )
    matrix_bd = matrix_bd[..., :total_key_len]

    # Terms (a) + (c): content-based scores + relative position scores + mask
    matrix_ac = torch.matmul(q_with_u, k_full.transpose(2, 3))
    scores = (matrix_ac + matrix_bd) * self.scaling + attn_bias
    weights = F.softmax(scores, dim=-1)
    out = torch.matmul(weights, v_full)
    out = out.transpose(1, 2).reshape(batch_size, query_len, -1)
    out = self.o_proj(out)
    return out, cache_k_out, cache_v_out


class StreamingConformerConvModule(nn.Module):
  """Cache-aware causal Conformer convolution module with LayerNorm."""

  def __init__(self, encoder_config: Any):
    super().__init__()
    channels = int(encoder_config.hidden_size)
    kernel_size = int(encoder_config.conv_kernel_size)
    conv_bias = bool(encoder_config.convolution_bias)

    self.left_pad = kernel_size - 1
    self.pointwise_conv1 = nn.Conv1d(
        channels,
        2 * channels,
        kernel_size=1,
        stride=1,
        padding=0,
        bias=conv_bias,
    )
    self.depthwise_conv = nn.Conv1d(
        channels,
        channels,
        kernel_size=kernel_size,
        stride=1,
        padding=0,
        groups=channels,
        bias=conv_bias,
    )
    self.norm = nn.LayerNorm(channels)
    self.activation = _get_activation(str(encoder_config.hidden_act))
    self.pointwise_conv2 = nn.Conv1d(
        channels, channels, kernel_size=1, stride=1, padding=0, bias=conv_bias
    )

  def forward(
      self,
      hidden_states: torch.Tensor,
      cache_conv: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs causal depthwise Conv1d with `[1, C_dim, left_pad]` cache."""
    x = hidden_states.transpose(1, 2)
    x = self.pointwise_conv1(x)
    x = F.glu(x, dim=1)

    padded = torch.cat([cache_conv, x], dim=2)
    cache_conv_out = padded[:, :, -self.left_pad :]
    x = self.depthwise_conv(padded)

    x = x.transpose(1, 2)
    x = self.norm(x)
    x = self.activation(x)
    x = x.transpose(1, 2)
    x = self.pointwise_conv2(x)
    return x.transpose(1, 2), cache_conv_out


class StreamingConformerFeedForward(nn.Module):
  """Macaron Conformer feed-forward block."""

  def __init__(self, encoder_config: Any):
    super().__init__()
    hidden_size = int(encoder_config.hidden_size)
    intermediate_size = int(encoder_config.intermediate_size)
    ff_bias = bool(encoder_config.attention_bias)

    self.linear1 = nn.Linear(hidden_size, intermediate_size, bias=ff_bias)
    self.activation = _get_activation(str(encoder_config.hidden_act))
    self.linear2 = nn.Linear(intermediate_size, hidden_size, bias=ff_bias)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.linear2(self.activation(self.linear1(hidden_states)))


class StreamingConformerBlock(nn.Module):
  """Single cache-aware streaming FastConformer layer."""

  def __init__(self, encoder_config: Any):
    super().__init__()
    hidden_size = int(encoder_config.hidden_size)
    self.norm_feed_forward1 = nn.LayerNorm(hidden_size)
    self.feed_forward1 = StreamingConformerFeedForward(encoder_config)
    self.norm_self_att = nn.LayerNorm(hidden_size)
    self.self_attn = StreamingRelPosAttention(encoder_config)
    self.norm_conv = nn.LayerNorm(hidden_size)
    self.conv = StreamingConformerConvModule(encoder_config)
    self.norm_feed_forward2 = nn.LayerNorm(hidden_size)
    self.feed_forward2 = StreamingConformerFeedForward(encoder_config)
    self.norm_out = nn.LayerNorm(hidden_size)

  def forward(
      self,
      hidden_states: torch.Tensor,
      pos_embed: torch.Tensor,
      attn_bias: torch.Tensor,
      cache_k: torch.Tensor,
      cache_v: torch.Tensor,
      cache_conv: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Executes one Macaron Conformer block and returns updated caches."""
    x = hidden_states + 0.5 * self.feed_forward1(
        self.norm_feed_forward1(hidden_states)
    )
    attn_out, cache_k_out, cache_v_out = self.self_attn(
        self.norm_self_att(x), pos_embed, attn_bias, cache_k, cache_v
    )
    x = x + attn_out
    conv_out, cache_conv_out = self.conv(self.norm_conv(x), cache_conv)
    x = x + conv_out
    x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
    x = self.norm_out(x)
    return x, cache_k_out, cache_v_out, cache_conv_out


class StreamingPromptProjector(nn.Module):
  """Post-encoder language-prompt fusion MLP (`cat([h, one_hot]) -> h`)."""

  def __init__(self, config: Any):
    super().__init__()
    enc_hidden = int(config.encoder_config.hidden_size)
    num_prompts = int(config.num_prompts)
    prompt_intermediate = int(config.prompt_intermediate_size)
    self.linear_1 = nn.Linear(enc_hidden + num_prompts, prompt_intermediate)
    self.act = nn.ReLU()
    self.linear_2 = nn.Linear(prompt_intermediate, enc_hidden)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return self.linear_2(self.act(self.linear_1(hidden_states)))


class StreamingConformerEncoder(nn.Module):
  """Exportable `encode` subgraph: subsampling + FastConformer + projectors."""

  def __init__(self, config: Any, num_lookahead_tokens: int):
    super().__init__()
    enc_cfg = config.encoder_config
    self.num_layers = int(enc_cfg.num_hidden_layers)
    self.hidden_size = int(enc_cfg.hidden_size)
    self.num_heads = int(enc_cfg.num_attention_heads)
    self.head_dim = int(
        getattr(enc_cfg, 'head_dim', self.hidden_size // self.num_heads)
    )
    self.left_context_frames = int(enc_cfg.sliding_window) - 1
    self.conv_left_pad = int(enc_cfg.conv_kernel_size) - 1
    self.subsampling_factor = int(enc_cfg.subsampling_factor)
    self.num_mel_bins = int(enc_cfg.num_mel_bins)
    self.num_prompts = int(config.num_prompts)
    self.decoder_hidden_size = int(config.decoder_hidden_size)
    self.input_scale = (
        math.sqrt(self.hidden_size) if bool(enc_cfg.scale_input) else 1.0
    )

    self.subsampling = StreamingSubsamplingConv2D(enc_cfg)
    self.layers = nn.ModuleList(
        [StreamingConformerBlock(enc_cfg) for _ in range(self.num_layers)]
    )
    self.prompt_projector = StreamingPromptProjector(config)
    self.encoder_projector = nn.Linear(
        self.hidden_size, self.decoder_hidden_size, bias=True
    )

    self.num_lookahead_tokens = 0
    self.chunk_frames = 0
    self.register_buffer('pos_embed', torch.empty(0), persistent=False)
    self.register_buffer('key_positions', torch.empty(0), persistent=False)
    self.set_num_lookahead_tokens(num_lookahead_tokens)

  def set_num_lookahead_tokens(self, num_lookahead_tokens: int) -> None:
    """Rebuilds static positional and key-index buffers for lookahead `r`."""
    if num_lookahead_tokens < 0:
      raise ValueError(
          f'num_lookahead_tokens must be >= 0, got {num_lookahead_tokens}.'
      )
    self.num_lookahead_tokens = int(num_lookahead_tokens)
    self.chunk_frames = self.num_lookahead_tokens + 1
    total_key_len = self.left_context_frames + self.chunk_frames
    pos_embed = build_relative_pos_embedding(total_key_len, self.hidden_size)
    key_positions = torch.arange(total_key_len, dtype=torch.int32).reshape(
        1, 1, 1, total_key_len
    )
    self.register_buffer('pos_embed', pos_embed, persistent=False)
    self.register_buffer('key_positions', key_positions, persistent=False)

  def forward(
      self,
      mel_chunk: torch.Tensor,
      is_first_chunk: torch.Tensor,
      cache_k: torch.Tensor,
      cache_v: torch.Tensor,
      cache_conv: torch.Tensor,
      sub_cache_0: torch.Tensor,
      sub_cache_1: torch.Tensor,
      sub_cache_2: torch.Tensor,
      cache_len: torch.Tensor,
      prompt_one_hot: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    """Runs one cache-aware streaming encoder chunk."""
    x, sub_cache_0_out, sub_cache_1_out, sub_cache_2_out = self.subsampling(
        mel_chunk, is_first_chunk, sub_cache_0, sub_cache_1, sub_cache_2
    )
    if self.input_scale != 1.0:
      x = x * self.input_scale

    min_valid_key = self.left_context_frames - cache_len.reshape(1, 1, 1, 1)
    valid_mask = self.key_positions >= min_valid_key
    attn_bias = torch.where(
        valid_mask,
        torch.zeros((), dtype=x.dtype, device=x.device),
        torch.full((), _ATTENTION_MASK_VALUE, dtype=x.dtype, device=x.device),
    )

    next_k_list: list[torch.Tensor] = []
    next_v_list: list[torch.Tensor] = []
    next_conv_list: list[torch.Tensor] = []
    for layer_idx, layer in enumerate(self.layers):
      layer_k = cache_k[layer_idx : layer_idx + 1]
      layer_v = cache_v[layer_idx : layer_idx + 1]
      layer_conv = cache_conv[layer_idx]
      x, k_out, v_out, conv_out = layer(
          x, self.pos_embed, attn_bias, layer_k, layer_v, layer_conv
      )
      next_k_list.append(k_out)
      next_v_list.append(v_out)
      next_conv_list.append(conv_out)

    one_hot = prompt_one_hot.unsqueeze(1).expand(-1, x.shape[1], -1)
    fused = self.prompt_projector(torch.cat([x, one_hot], dim=-1))
    enc_out = self.encoder_projector(fused)

    return {
        'enc_out': enc_out,
        'cache_k_out': torch.cat(next_k_list, dim=0),
        'cache_v_out': torch.cat(next_v_list, dim=0),
        'cache_conv_out': torch.stack(next_conv_list, dim=0),
        'sub_cache_0_out': sub_cache_0_out,
        'sub_cache_1_out': sub_cache_1_out,
        'sub_cache_2_out': sub_cache_2_out,
    }


class UnrolledLstmCell(nn.Module):
  """Single-step LSTM cell lowered purely to Linear + elementwise ops.

  Fuses `bias_ih + bias_hh` into `ih.bias` so TFLite emits standard
  `FULLY_CONNECTED` + `LOGISTIC`/`TANH`/`MUL`/`ADD` ops with zero custom LSTM
  kernels and full INT8 dynamic-range quantization compatibility.
  """

  def __init__(self, input_size: int, hidden_size: int):
    super().__init__()
    self.ih = nn.Linear(input_size, 4 * hidden_size, bias=True)
    self.hh = nn.Linear(hidden_size, 4 * hidden_size, bias=False)

  def forward(
      self,
      x: torch.Tensor,
      h_prev: torch.Tensor,
      c_prev: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    gates = self.ih(x) + self.hh(h_prev)
    i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=-1)
    i_gate = torch.sigmoid(i_gate)
    f_gate = torch.sigmoid(f_gate)
    g_gate = torch.tanh(g_gate)
    o_gate = torch.sigmoid(o_gate)
    c_new = f_gate * c_prev + i_gate * g_gate
    h_new = o_gate * torch.tanh(c_new)
    return h_new, c_new


class StreamingRnntPredictor(nn.Module):
  """Exportable `predict` subgraph: embedding + unrolled LSTM + projector."""

  def __init__(self, config: Any):
    super().__init__()
    self.vocab_size = int(config.vocab_size)
    self.hidden_size = int(config.decoder_hidden_size)
    self.num_layers = int(config.num_decoder_layers)

    self.embedding = nn.Embedding(self.vocab_size, self.hidden_size)
    self.cells = nn.ModuleList([
        UnrolledLstmCell(self.hidden_size, self.hidden_size)
        for _ in range(self.num_layers)
    ])
    self.decoder_projector = nn.Linear(
        self.hidden_size, self.hidden_size, bias=True
    )

  def forward(
      self,
      token_id: torch.Tensor,
      h_in: torch.Tensor,
      c_in: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    """Advances the RNN-T prediction network by one non-blank token."""
    x = self.embedding(token_id).squeeze(1)
    h_out_list: list[torch.Tensor] = []
    c_out_list: list[torch.Tensor] = []
    for layer_idx, cell in enumerate(self.cells):
      h_new, c_new = cell(x, h_in[layer_idx], c_in[layer_idx])
      x = h_new
      h_out_list.append(h_new)
      c_out_list.append(c_new)
    dec_out = self.decoder_projector(x)
    return {
        'dec_out': dec_out,
        'h_out': torch.stack(h_out_list, dim=0),
        'c_out': torch.stack(c_out_list, dim=0),
    }


class StreamingRnntJoint(nn.Module):
  """Exportable `joint` subgraph: `head(activation(enc_frame + dec_out))`."""

  def __init__(self, config: Any):
    super().__init__()
    self.hidden_size = int(config.decoder_hidden_size)
    self.vocab_size = int(config.vocab_size)
    self.activation = _get_activation(str(config.hidden_act))
    self.head = nn.Linear(self.hidden_size, self.vocab_size, bias=True)

  def forward(
      self,
      enc_frame: torch.Tensor,
      dec_out: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    """Computes vocabulary + blank logits for one `(enc_frame, dec_out)`."""
    return {'logits': self.head(self.activation(enc_frame + dec_out))}


def replace_layernorms_with_asr_composite(module: nn.Module) -> None:
  """Replaces `nn.LayerNorm` leaves with `AsrLayerNorm` (`odml.group_norm`)."""
  for name, child in list(module.named_children()):
    if isinstance(child, nn.LayerNorm):
      if not child.elementwise_affine:
        raise ValueError(f'LayerNorm {name!r} must have elementwise_affine.')
      setattr(
          module,
          name,
          asr_model.AsrLayerNorm(
              child.normalized_shape, child.eps, child.weight, child.bias
          ),
      )
    else:
      replace_layernorms_with_asr_composite(child)


def _load_linear(
    linear: nn.Linear,
    prefix: str,
    get_tensor: Callable[[str], torch.Tensor],
) -> None:
  checkpoint_utils.copy_tensor_checked(
      linear.weight, get_tensor(f'{prefix}.weight'), f'{prefix}.weight'
  )
  if linear.bias is not None:
    checkpoint_utils.copy_tensor_checked(
        linear.bias, get_tensor(f'{prefix}.bias'), f'{prefix}.bias'
    )


def _load_conv(
    conv: nn.Conv1d | nn.Conv2d,
    prefix: str,
    get_tensor: Callable[[str], torch.Tensor],
) -> None:
  checkpoint_utils.copy_tensor_checked(
      conv.weight, get_tensor(f'{prefix}.weight'), f'{prefix}.weight'
  )
  if conv.bias is not None:
    checkpoint_utils.copy_tensor_checked(
        conv.bias, get_tensor(f'{prefix}.bias'), f'{prefix}.bias'
    )


def _load_layernorm(
    norm: nn.LayerNorm,
    prefix: str,
    get_tensor: Callable[[str], torch.Tensor],
) -> None:
  checkpoint_utils.copy_tensor_checked(
      norm.weight, get_tensor(f'{prefix}.weight'), f'{prefix}.weight'
  )
  if norm.bias is not None:
    checkpoint_utils.copy_tensor_checked(
        norm.bias, get_tensor(f'{prefix}.bias'), f'{prefix}.bias'
    )


@torch.no_grad()
def load_streaming_weights(
    encoder: StreamingConformerEncoder,
    predictor: StreamingRnntPredictor,
    joint: StreamingRnntJoint,
    get_tensor: Callable[[str], torch.Tensor],
) -> None:
  """Loads HuggingFace `Nemotron3_5AsrForRNNT` tensors into streaming modules.

  Args:
    encoder: Target `StreamingConformerEncoder` (before `AsrLayerNorm` swap).
    predictor: Target `StreamingRnntPredictor`.
    joint: Target `StreamingRnntJoint`.
    get_tensor: Callable returning a `torch.Tensor` for each checkpoint key
      (e.g. `HFCheckpointWeightsLoader` or `state_dict.__getitem__`).
  """
  # 1. Encoder subsampling (12 tensors).
  sub = encoder.subsampling
  _load_conv(sub.conv_in, 'encoder.subsampling.conv_in', get_tensor)
  _load_conv(
      sub.dw_conv_1, 'encoder.subsampling.layers.0.depthwise_conv', get_tensor
  )
  _load_conv(
      sub.pw_conv_1, 'encoder.subsampling.layers.0.pointwise_conv', get_tensor
  )
  _load_conv(
      sub.dw_conv_2, 'encoder.subsampling.layers.1.depthwise_conv', get_tensor
  )
  _load_conv(
      sub.pw_conv_2, 'encoder.subsampling.layers.1.pointwise_conv', get_tensor
  )
  _load_linear(sub.linear, 'encoder.subsampling.linear', get_tensor)

  # 2. Encoder Conformer layers (24 * 26 = 624 tensors on the 0.6B checkpoint).
  for i, layer in enumerate(encoder.layers):
    assert isinstance(layer, StreamingConformerBlock)
    p = f'encoder.layers.{i}'
    _load_layernorm(
        layer.norm_feed_forward1, f'{p}.norm_feed_forward1', get_tensor
    )
    _load_linear(
        layer.feed_forward1.linear1, f'{p}.feed_forward1.linear1', get_tensor
    )
    _load_linear(
        layer.feed_forward1.linear2, f'{p}.feed_forward1.linear2', get_tensor
    )
    _load_layernorm(layer.norm_self_att, f'{p}.norm_self_att', get_tensor)
    _load_linear(layer.self_attn.q_proj, f'{p}.self_attn.q_proj', get_tensor)
    _load_linear(layer.self_attn.k_proj, f'{p}.self_attn.k_proj', get_tensor)
    _load_linear(layer.self_attn.v_proj, f'{p}.self_attn.v_proj', get_tensor)
    _load_linear(layer.self_attn.o_proj, f'{p}.self_attn.o_proj', get_tensor)
    _load_linear(
        layer.self_attn.relative_k_proj,
        f'{p}.self_attn.relative_k_proj',
        get_tensor,
    )
    checkpoint_utils.copy_tensor_checked(
        layer.self_attn.bias_u,
        get_tensor(f'{p}.self_attn.bias_u'),
        f'{p}.self_attn.bias_u',
    )
    checkpoint_utils.copy_tensor_checked(
        layer.self_attn.bias_v,
        get_tensor(f'{p}.self_attn.bias_v'),
        f'{p}.self_attn.bias_v',
    )
    _load_layernorm(layer.norm_conv, f'{p}.norm_conv', get_tensor)
    _load_conv(
        layer.conv.pointwise_conv1, f'{p}.conv.pointwise_conv1', get_tensor
    )
    _load_conv(
        layer.conv.depthwise_conv, f'{p}.conv.depthwise_conv', get_tensor
    )
    _load_layernorm(layer.conv.norm, f'{p}.conv.norm', get_tensor)
    _load_conv(
        layer.conv.pointwise_conv2, f'{p}.conv.pointwise_conv2', get_tensor
    )
    _load_layernorm(
        layer.norm_feed_forward2, f'{p}.norm_feed_forward2', get_tensor
    )
    _load_linear(
        layer.feed_forward2.linear1, f'{p}.feed_forward2.linear1', get_tensor
    )
    _load_linear(
        layer.feed_forward2.linear2, f'{p}.feed_forward2.linear2', get_tensor
    )
    _load_layernorm(layer.norm_out, f'{p}.norm_out', get_tensor)

  # 3. Prompt & encoder projectors (4 + 2 = 6 tensors).
  _load_linear(
      encoder.prompt_projector.linear_1, 'prompt_projector.linear_1', get_tensor
  )
  _load_linear(
      encoder.prompt_projector.linear_2, 'prompt_projector.linear_2', get_tensor
  )
  _load_linear(encoder.encoder_projector, 'encoder_projector', get_tensor)

  # 4. RNN-T prediction network (11 tensors; fuses bias_ih + bias_hh per layer).
  checkpoint_utils.copy_tensor_checked(
      predictor.embedding.weight,
      get_tensor('decoder.embedding.weight'),
      'decoder.embedding.weight',
  )
  for layer_idx, cell in enumerate(predictor.cells):
    assert isinstance(cell, UnrolledLstmCell)
    checkpoint_utils.copy_tensor_checked(
        cell.ih.weight,
        get_tensor(f'decoder.lstm.weight_ih_l{layer_idx}'),
        f'decoder.lstm.weight_ih_l{layer_idx}',
    )
    checkpoint_utils.copy_tensor_checked(
        cell.hh.weight,
        get_tensor(f'decoder.lstm.weight_hh_l{layer_idx}'),
        f'decoder.lstm.weight_hh_l{layer_idx}',
    )
    b_ih = get_tensor(f'decoder.lstm.bias_ih_l{layer_idx}')
    b_hh = get_tensor(f'decoder.lstm.bias_hh_l{layer_idx}')
    checkpoint_utils.copy_tensor_checked(
        cell.ih.bias,
        b_ih.float() + b_hh.float(),
        f'decoder.lstm.bias_ih_l{layer_idx}+bias_hh_l{layer_idx}',
    )
  _load_linear(
      predictor.decoder_projector, 'decoder.decoder_projector', get_tensor
  )

  # 5. RNN-T joint head (2 tensors).
  _load_linear(joint.head, 'joint.head', get_tensor)


def load_streaming_weights_from_state_dict(
    encoder: StreamingConformerEncoder,
    predictor: StreamingRnntPredictor,
    joint: StreamingRnntJoint,
    state_dict: Mapping[str, torch.Tensor],
) -> None:
  """Loads weights from an in-memory `state_dict` (useful for parity tests)."""
  load_streaming_weights(encoder, predictor, joint, state_dict.__getitem__)
