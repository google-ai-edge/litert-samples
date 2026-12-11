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
"""Self-contained PyTorch export modules for NVIDIA-Nemotron-Parse-2.0.

Re-implements the C-RADIOv2-H vision encoder (with constant-folded CPE
positional embeddings and query-block chunked SDPA), Linear-rewritten
`RadioWithNeck`, static per-page cross-attention K/V projector, and 1-token
stateful mBART NoPE decoder step using pure PyTorch and `litert_torch` custom
ops (`dynamic_update_slice`), without `timm`, `open_clip_torch`, `einops`, or
`trust_remote_code=True`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import math

from litert_torch.generative.custom_ops import dynamic_update_slice as tfl_dus
from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.core import layers
import torch
from torch import nn
import torch.nn.functional as F

DEFAULT_IMAGE_HEIGHT = 1280
DEFAULT_IMAGE_WIDTH = 1024
DEFAULT_PATCH_SIZE = 16
DEFAULT_VISION_EMBED_DIM = 1280
DEFAULT_VISION_NUM_HEADS = 16
DEFAULT_VISION_NUM_LAYERS = 32
DEFAULT_VISION_MLP_DIM = 5120
DEFAULT_VISION_NUM_CLS_TOKENS = 4
DEFAULT_VISION_NUM_REGISTERS = 4
DEFAULT_VISION_POS_EMBED_SIZE = 128
DEFAULT_VISION_QUERY_BLOCK_SIZE = 512
DEFAULT_HIDDEN_SIZE = 1024
DEFAULT_DECODER_NUM_LAYERS = 10
DEFAULT_DECODER_NUM_HEADS = 16
DEFAULT_DECODER_HEAD_DIM = 64
DEFAULT_DECODER_FFN_DIM = 4096
DEFAULT_VOCAB_SIZE = 72256
DEFAULT_MAX_CACHE_LENGTH = 4096
DEFAULT_MAX_NEW_TOKENS = 4096
DEFAULT_BOS_TOKEN_ID = 0
DEFAULT_PAD_TOKEN_ID = 1
DEFAULT_EOS_TOKEN_ID = 2
DEFAULT_REPETITION_PENALTY = 1.1
DEFAULT_PROMPT = (
    '</s><s><predict_bbox><predict_classes><output_markdown>'
    '<predict_no_text_in_pic>'
)

_VIT_LAYER_NORM_EPS = 1e-6
_DECODER_LAYER_NORM_EPS = 1e-5
_CAUSAL_MASK_VALUE = -1e4

# RadioWithNeck horizontal compression factor (`conv2` kernel/stride = (1, 4)).
_NECK_WIDTH_COMPRESSION = 4


@dataclasses.dataclass(frozen=True)
class NemotronParse2ArchConfig:
  """Static architecture dimensions for Nemotron-Parse-2.0 export subgraphs."""

  image_height: int = DEFAULT_IMAGE_HEIGHT
  image_width: int = DEFAULT_IMAGE_WIDTH
  patch_size: int = DEFAULT_PATCH_SIZE
  vision_embed_dim: int = DEFAULT_VISION_EMBED_DIM
  vision_num_heads: int = DEFAULT_VISION_NUM_HEADS
  vision_num_layers: int = DEFAULT_VISION_NUM_LAYERS
  vision_mlp_dim: int = DEFAULT_VISION_MLP_DIM
  vision_num_cls_tokens: int = DEFAULT_VISION_NUM_CLS_TOKENS
  vision_num_registers: int = DEFAULT_VISION_NUM_REGISTERS
  vision_pos_embed_size: int = DEFAULT_VISION_POS_EMBED_SIZE
  vision_summary_idxs: tuple[int, ...] = (0, 1, 2)
  vision_split_layer: int = DEFAULT_VISION_NUM_LAYERS // 2
  vision_query_block_size: int = DEFAULT_VISION_QUERY_BLOCK_SIZE
  hidden_size: int = DEFAULT_HIDDEN_SIZE
  decoder_num_layers: int = DEFAULT_DECODER_NUM_LAYERS
  decoder_num_heads: int = DEFAULT_DECODER_NUM_HEADS
  decoder_head_dim: int = DEFAULT_DECODER_HEAD_DIM
  decoder_ffn_dim: int = DEFAULT_DECODER_FFN_DIM
  vocab_size: int = DEFAULT_VOCAB_SIZE
  max_cache_length: int = DEFAULT_MAX_CACHE_LENGTH
  max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
  bos_token_id: int = DEFAULT_BOS_TOKEN_ID
  pad_token_id: int = DEFAULT_PAD_TOKEN_ID
  eos_token_id: int = DEFAULT_EOS_TOKEN_ID
  repetition_penalty: float = DEFAULT_REPETITION_PENALTY
  scale_embedding: bool = True
  default_prompt: str = DEFAULT_PROMPT

  def __post_init__(self) -> None:
    width_div = self.patch_size * _NECK_WIDTH_COMPRESSION
    if self.image_height <= 0 or self.image_height % self.patch_size != 0:
      raise ValueError(
          f'image_height ({self.image_height}) must be positive and divisible'
          f' by patch_size ({self.patch_size}).'
      )
    if self.image_width <= 0 or self.image_width % width_div != 0:
      raise ValueError(
          f'image_width ({self.image_width}) must be positive and divisible by'
          f' patch_size * 4 ({width_div}).'
      )
    if not 0 < self.vision_split_layer <= self.vision_num_layers:
      raise ValueError(
          f'vision_split_layer ({self.vision_split_layer}) must be in'
          f' [1, {self.vision_num_layers}].'
      )
    if self.decoder_num_heads * self.decoder_head_dim != self.hidden_size:
      raise ValueError(
          'decoder_num_heads * decoder_head_dim must equal hidden_size.'
      )

  @property
  def grid_height(self) -> int:
    return self.image_height // self.patch_size

  @property
  def grid_width(self) -> int:
    return self.image_width // self.patch_size

  @property
  def num_skip_tokens(self) -> int:
    return self.vision_num_cls_tokens + self.vision_num_registers

  @property
  def num_vit_tokens(self) -> int:
    return self.num_skip_tokens + self.grid_height * self.grid_width

  @property
  def num_encoder_tokens(self) -> int:
    return self.grid_height * (self.grid_width // _NECK_WIDTH_COMPRESSION) + 1

  @property
  def is_two_shard_vision(self) -> bool:
    return self.vision_split_layer < self.vision_num_layers


def fold_cpe_pos_embed(
    pos_embed: torch.Tensor,
    image_height: int,
    image_width: int,
    patch_size: int,
) -> torch.Tensor:
  """Pre-interpolates C-RADIOv2-H CPE `pos_embed` for static `(H, W)`.

  Matches upstream `ViTPatchGenerator._get_pos_embeddings` (eval mode,
  `cpe_mode=True`): square bilinear interpolation to `(max(gh, gw), max(gh,
  gw))` with `align_corners=True`, followed by top-left `window_select` to
  `(gh, gw)`.

  Args:
    pos_embed: Checkpoint tensor of shape `[1, S * S, embed_dim]`.
    image_height: Target input image height.
    image_width: Target input image width.
    patch_size: Vision patch size (`16`).

  Returns:
    Folded positional embedding of shape `[1, gh * gw, embed_dim]` in float32.
  """
  if pos_embed.ndim != 3 or pos_embed.shape[0] != 1:
    raise ValueError(
        f'Expected pos_embed shape [1, N, D], got {tuple(pos_embed.shape)}.'
    )
  num_patches = pos_embed.shape[1]
  src_side = math.isqrt(num_patches)
  if src_side * src_side != num_patches:
    raise ValueError(
        f'pos_embed token count ({num_patches}) must be a perfect square.'
    )
  input_dims = (image_height // patch_size, image_width // patch_size)
  if (src_side, src_side) == input_dims:
    return pos_embed.detach().to(torch.float32).contiguous()

  pe = (
      pos_embed.detach()
      .to(torch.float32)
      .reshape(1, src_side, src_side, -1)
      .permute(0, 3, 1, 2)
  )
  max_dim = max(input_dims)
  pe = F.interpolate(
      pe, size=(max_dim, max_dim), mode='bilinear', align_corners=True
  )
  if input_dims[0] < pe.shape[-2]:
    pe = pe[..., : input_dims[0], :]
  if input_dims[1] < pe.shape[-1]:
    pe = pe[..., :, : input_dims[1]]
  if pe.shape[-2:] != input_dims:
    pe = F.interpolate(pe, size=input_dims, mode='bilinear', align_corners=True)
  return pe.flatten(2).permute(0, 2, 1).contiguous()


def reshape_conv2_weight_to_linear(conv2_weight: torch.Tensor) -> torch.Tensor:
  """Converts `RadioWithNeck.conv2` weight `[O, I, 1, 4]` to `[O, 4 * I]`.

  In `RadioWithNeck`, `conv2` convolves 4 adjacent horizontal tokens
  `(w_out * 4 + k, c)` for `k in 0..3`. Reshaping `[1, gh * gw, I]` directly to
  `[1, gh * (gw // 4), 4 * I]` places `k` outside `c`, so `conv2.weight`
  `[O, I, 1, 4]` must be permuted to `[O, 4, I]` before flattening to
  `[O, 4 * I]`.

  Args:
    conv2_weight: Tensor of shape `[out_channels, in_channels, 1, 4]`.

  Returns:
    Bit-equivalent `nn.Linear` weight of shape `[out_channels, 4 *
    in_channels]`.
  """
  if conv2_weight.ndim != 4 or conv2_weight.shape[2:] != (1, 4):
    raise ValueError(
        'Expected conv2 weight shape [O, I, 1, 4], got'
        f' {tuple(conv2_weight.shape)}.'
    )
  out_c, in_c = conv2_weight.shape[:2]
  return (
      conv2_weight.squeeze(2)
      .permute(0, 2, 1)
      .contiguous()
      .reshape(out_c, _NECK_WIDTH_COMPRESSION * in_c)
  )


class _ChunkedViTBlock(nn.Module):
  """C-RADIOv2-H Pre-LN ViT block with query-block chunked global SDPA."""

  def __init__(
      self,
      embed_dim: int,
      num_heads: int,
      mlp_dim: int,
      query_block_size: int,
  ):
    super().__init__()
    self.embed_dim = embed_dim
    self.num_heads = num_heads
    self.head_dim = embed_dim // num_heads
    self.scale = self.head_dim**-0.5
    self.query_block_size = query_block_size

    self.norm1 = nn.LayerNorm(embed_dim, eps=_VIT_LAYER_NORM_EPS)
    self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
    self.proj = nn.Linear(embed_dim, embed_dim, bias=True)
    self.norm2 = nn.LayerNorm(embed_dim, eps=_VIT_LAYER_NORM_EPS)
    self.fc1 = nn.Linear(embed_dim, mlp_dim, bias=True)
    self.fc2 = nn.Linear(mlp_dim, embed_dim, bias=True)

  def _chunked_sdpa(
      self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
  ) -> torch.Tensor:
    n_tokens = q.shape[2]
    half_scale = math.sqrt(self.scale)
    q_scaled = q * half_scale
    k_t = (k * half_scale).transpose(-2, -1)
    if n_tokens <= self.query_block_size:
      scores = torch.matmul(q_scaled, k_t)
      return torch.matmul(F.softmax(scores, dim=-1), v)
    chunks: list[torch.Tensor] = []
    for start in range(0, n_tokens, self.query_block_size):
      end = min(start + self.query_block_size, n_tokens)
      scores = torch.matmul(q_scaled[:, :, start:end, :], k_t)
      chunks.append(torch.matmul(F.softmax(scores, dim=-1), v))
    return torch.cat(chunks, dim=2)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    n_tokens = x.shape[1]
    h = self.norm1(x)
    q, k, v = self.qkv(h).chunk(3, dim=-1)
    q = q.reshape(1, n_tokens, self.num_heads, self.head_dim).transpose(1, 2)
    k = k.reshape(1, n_tokens, self.num_heads, self.head_dim).transpose(1, 2)
    v = v.reshape(1, n_tokens, self.num_heads, self.head_dim).transpose(1, 2)
    attn_out = self._chunked_sdpa(q, k, v)
    attn_out = attn_out.transpose(1, 2).reshape(1, n_tokens, self.embed_dim)
    x = x + self.proj(attn_out)

    h = self.norm2(x)
    x = x + self.fc2(F.gelu(self.fc1(h), approximate='none'))
    return x


class _RadioNeck(nn.Module):
  """Linear-rewritten `RadioWithNeck` feature projection and 4x compression."""

  def __init__(self, config: NemotronParse2ArchConfig):
    super().__init__()
    self.num_skip_tokens = config.num_skip_tokens
    self.summary_idxs = tuple(config.vision_summary_idxs)
    self.grid_height = config.grid_height
    self.grid_width = config.grid_width
    self.hidden_size = config.hidden_size

    self.conv1_proj = nn.Linear(
        config.vision_embed_dim, config.hidden_size, bias=True
    )
    self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=_VIT_LAYER_NORM_EPS)
    self.conv2_proj = nn.Linear(
        _NECK_WIDTH_COMPRESSION * config.hidden_size,
        config.hidden_size,
        bias=False,
    )
    self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=_VIT_LAYER_NORM_EPS)
    self.sum_proj = nn.Linear(
        len(self.summary_idxs) * config.vision_embed_dim,
        config.hidden_size,
        bias=True,
    )
    self.layer_norm3 = nn.LayerNorm(config.hidden_size, eps=_VIT_LAYER_NORM_EPS)

  def forward(self, vit_hidden_states: torch.Tensor) -> torch.Tensor:
    if self.summary_idxs == tuple(range(len(self.summary_idxs))):
      summary = vit_hidden_states[:, : len(self.summary_idxs), :].reshape(1, -1)
    else:
      summary = torch.cat(
          [vit_hidden_states[:, i : i + 1, :] for i in self.summary_idxs],
          dim=1,
      ).reshape(1, -1)

    features = vit_hidden_states[:, self.num_skip_tokens :, :]
    out = self.layer_norm1(self.conv1_proj(features))
    out = out.reshape(
        1,
        self.grid_height * (self.grid_width // _NECK_WIDTH_COMPRESSION),
        _NECK_WIDTH_COMPRESSION * self.hidden_size,
    )
    out = self.layer_norm2(self.conv2_proj(out))
    summary_out = self.layer_norm3(self.sum_proj(summary)).unsqueeze(1)
    return torch.cat([out, summary_out], dim=1)


class NemotronParse2VisionShard0(nn.Module):
  """C-RADIOv2-H stem, folded CPE `pos_embed`, and ViT blocks `0..split-1`."""

  def __init__(self, config: NemotronParse2ArchConfig):
    super().__init__()
    self.config = config
    patch_dim = 3 * config.patch_size * config.patch_size
    self.embedder = nn.Linear(patch_dim, config.vision_embed_dim, bias=False)
    self.register_buffer(
        'folded_pos_embed',
        torch.zeros(
            1,
            config.grid_height * config.grid_width,
            config.vision_embed_dim,
            dtype=torch.float32,
        ),
    )
    self.cls_token = nn.Parameter(
        torch.zeros(
            config.num_skip_tokens,
            config.vision_embed_dim,
            dtype=torch.float32,
        )
    )
    self.blocks = nn.ModuleList([
        _ChunkedViTBlock(
            embed_dim=config.vision_embed_dim,
            num_heads=config.vision_num_heads,
            mlp_dim=config.vision_mlp_dim,
            query_block_size=config.vision_query_block_size,
        )
        for _ in range(config.vision_split_layer)
    ])
    self.neck = None if config.is_two_shard_vision else _RadioNeck(config)

  def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
    p = self.config.patch_size
    gh = self.config.grid_height
    gw = self.config.grid_width
    patches = (
        pixel_values.reshape(3, gh, p, gw * p)
        .permute(1, 0, 2, 3)
        .reshape(gh, 3 * p, gw, p)
        .permute(0, 2, 1, 3)
        .reshape(1, gh * gw, 3 * p * p)
    )
    d = self.config.vision_embed_dim
    # Keep both operands 4D `[1, gh, gw, d]` around the positional-embedding
    # add so TFLite's `FULLY_CONNECTED(keep_num_dims=false)` cannot collapse
    # the runtime input to 2D `[gh*gw, d]` against a 3D `[1, gh*gw, d]` const.
    x = self.embedder(patches).reshape(1, gh, gw, d)
    x = x + self.folded_pos_embed.reshape(1, gh, gw, d)
    x = x.reshape(1, gh * gw, d)
    cls_tok = self.cls_token.unsqueeze(0)
    x = torch.cat([cls_tok, x], dim=1)
    for block in self.blocks:
      x = block(x)
    if self.neck is not None:
      return {'encoder_hidden_states': self.neck(x)}
    return {'vit_hidden_states': x}


class NemotronParse2VisionShard1(nn.Module):
  """C-RADIOv2-H ViT blocks `split..N-1` plus Linear `RadioWithNeck`."""

  def __init__(self, config: NemotronParse2ArchConfig):
    super().__init__()
    self.config = config
    num_remaining = config.vision_num_layers - config.vision_split_layer
    self.blocks = nn.ModuleList([
        _ChunkedViTBlock(
            embed_dim=config.vision_embed_dim,
            num_heads=config.vision_num_heads,
            mlp_dim=config.vision_mlp_dim,
            query_block_size=config.vision_query_block_size,
        )
        for _ in range(num_remaining)
    ])
    self.neck = _RadioNeck(config)

  def forward(self, vit_hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
    x = vit_hidden_states
    for block in self.blocks:
      x = block(x)
    return {'encoder_hidden_states': self.neck(x)}


class NemotronParse2CrossKvProjector(nn.Module):
  """Per-page cross-attention K/V linear projections for all decoder layers."""

  def __init__(self, config: NemotronParse2ArchConfig):
    super().__init__()
    self.config = config
    self.k_projs = nn.ModuleList([
        nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        for _ in range(config.decoder_num_layers)
    ])
    self.v_projs = nn.ModuleList([
        nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        for _ in range(config.decoder_num_layers)
    ])

  def forward(
      self, encoder_hidden_states: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    n_enc = self.config.num_encoder_tokens
    h = self.config.decoder_num_heads
    d = self.config.decoder_head_dim
    outputs: dict[str, torch.Tensor] = {}
    for layer_idx in range(self.config.decoder_num_layers):
      k = (
          self.k_projs[layer_idx](encoder_hidden_states)
          .reshape(1, n_enc, h, d)
          .permute(0, 2, 1, 3)
      )
      v = (
          self.v_projs[layer_idx](encoder_hidden_states)
          .reshape(1, n_enc, h, d)
          .permute(0, 2, 1, 3)
      )
      outputs[f'cross_k_{layer_idx}'] = k
      outputs[f'cross_v_{layer_idx}'] = v
    return outputs


class _MBartDecoderStepLayer(nn.Module):
  """Single 1-token mBART Pre-LN cross-attention decoder layer."""

  def __init__(self, config: NemotronParse2ArchConfig):
    super().__init__()
    d_model = config.hidden_size
    self.num_heads = config.decoder_num_heads
    self.head_dim = config.decoder_head_dim
    self.scale = self.head_dim**-0.5

    self.self_attn_layer_norm = nn.LayerNorm(
        d_model, eps=_DECODER_LAYER_NORM_EPS
    )
    self.self_attn_q_proj = nn.Linear(d_model, d_model, bias=True)
    self.self_attn_k_proj = nn.Linear(d_model, d_model, bias=True)
    self.self_attn_v_proj = nn.Linear(d_model, d_model, bias=True)
    self.self_attn_out_proj = nn.Linear(d_model, d_model, bias=True)

    self.encoder_attn_layer_norm = nn.LayerNorm(
        d_model, eps=_DECODER_LAYER_NORM_EPS
    )
    self.encoder_attn_q_proj = nn.Linear(d_model, d_model, bias=True)
    self.encoder_attn_out_proj = nn.Linear(d_model, d_model, bias=True)

    self.final_layer_norm = nn.LayerNorm(d_model, eps=_DECODER_LAYER_NORM_EPS)
    self.fc1 = nn.Linear(d_model, config.decoder_ffn_dim, bias=True)
    self.fc2 = nn.Linear(config.decoder_ffn_dim, d_model, bias=True)

  def forward(
      self,
      hidden_states: torch.Tensor,
      cross_k: torch.Tensor,
      cross_v: torch.Tensor,
      self_k: torch.Tensor,
      self_v: torch.Tensor,
      causal_mask: torch.Tensor,
      start_indices: Sequence[torch.Tensor],
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # 1. Self-attention with static KV cache updated via dynamic_update_slice.
    residual = hidden_states
    h = self.self_attn_layer_norm(hidden_states)
    q = (
        self.self_attn_q_proj(h)
        .reshape(1, 1, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    k_new = (
        self.self_attn_k_proj(h)
        .reshape(1, 1, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    v_new = (
        self.self_attn_v_proj(h)
        .reshape(1, 1, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    next_k = tfl_dus.dynamic_update_slice(self_k, k_new, start_indices)
    next_v = tfl_dus.dynamic_update_slice(self_v, v_new, start_indices)

    self_attn = layers.sdpa_rank4(
        q,
        next_k,
        next_v,
        attention_mask=causal_mask,
        scale=self.scale,
        mask_value=_CAUSAL_MASK_VALUE,
    )
    self_attn = self_attn.transpose(1, 2).reshape(1, 1, -1)
    hidden_states = residual + self.self_attn_out_proj(self_attn)

    # 2. Cross-attention against pre-projected static encoder K/V tensors.
    residual = hidden_states
    h = self.encoder_attn_layer_norm(hidden_states)
    cross_q = (
        self.encoder_attn_q_proj(h)
        .reshape(1, 1, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    cross_attn = layers.sdpa_rank4(cross_q, cross_k, cross_v, scale=self.scale)
    cross_attn = cross_attn.transpose(1, 2).reshape(1, 1, -1)
    hidden_states = residual + self.encoder_attn_out_proj(cross_attn)

    # 3. Pre-LN feed-forward network with exact GELU.
    residual = hidden_states
    h = self.final_layer_norm(hidden_states)
    h = F.gelu(self.fc1(h), approximate='none')
    hidden_states = residual + self.fc2(h)

    return hidden_states, next_k, next_v


class NemotronParse2DecoderStep(nn.Module):
  """1-token stateful mBART NoPE cross-attention decoder step."""

  def __init__(self, config: NemotronParse2ArchConfig):
    super().__init__()
    self.config = config
    self.embed_scale = (
        math.sqrt(config.hidden_size) if config.scale_embedding else 1.0
    )
    self.embed_tokens = nn.Embedding(
        config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
    )
    self.layernorm_embedding = nn.LayerNorm(
        config.hidden_size, eps=_DECODER_LAYER_NORM_EPS
    )
    self.layers = nn.ModuleList([
        _MBartDecoderStepLayer(config) for _ in range(config.decoder_num_layers)
    ])
    self.layer_norm = nn.LayerNorm(
        config.hidden_size, eps=_DECODER_LAYER_NORM_EPS
    )
    self.register_buffer(
        'cache_positions',
        torch.arange(config.max_cache_length, dtype=torch.int32).reshape(
            1, 1, 1, config.max_cache_length
        ),
    )

  def forward(self, **inputs: torch.Tensor) -> dict[str, torch.Tensor]:
    input_ids = inputs['input_ids'].to(torch.int32)
    step = inputs['step'].reshape(1).to(torch.int32)

    hidden_states = self.embed_tokens(input_ids) * self.embed_scale
    hidden_states = self.layernorm_embedding(hidden_states)

    zeros = torch.zeros((), dtype=torch.int32, device=step.device)
    start_indices = [zeros, zeros, step.reshape(()), zeros]
    causal_mask = self.cache_positions <= step.reshape(1, 1, 1, 1)

    outputs: dict[str, torch.Tensor] = {}
    next_self_kv: dict[str, torch.Tensor] = {}
    for layer_idx, layer in enumerate(self.layers):
      hidden_states, next_k, next_v = layer(
          hidden_states=hidden_states,
          cross_k=inputs[f'cross_k_{layer_idx}'],
          cross_v=inputs[f'cross_v_{layer_idx}'],
          self_k=inputs[f'self_k_{layer_idx}'],
          self_v=inputs[f'self_v_{layer_idx}'],
          causal_mask=causal_mask,
          start_indices=start_indices,
      )
      next_self_kv[f'next_self_k_{layer_idx}'] = next_k
      next_self_kv[f'next_self_v_{layer_idx}'] = next_v

    hidden_states = self.layer_norm(hidden_states)
    logits = F.linear(hidden_states, self.embed_tokens.weight)
    next_step = step + torch.ones(1, dtype=torch.int32, device=step.device)

    outputs['logits'] = logits
    outputs['next_step'] = next_step
    outputs.update(next_self_kv)
    return outputs


def _load_vit_blocks(
    blocks: nn.ModuleList,
    start_layer: int,
    read_tensor: Callable[[str], torch.Tensor],
) -> set[str]:
  """Loads checkpoint weights for ViT blocks `[start_layer, end)`."""
  consumed: set[str] = set()
  prefix = 'encoder.model_encoder.radio_model.model.blocks'
  for offset, block in enumerate(blocks):
    idx = start_layer + offset
    mapping = {
        f'{prefix}.{idx}.norm1.weight': block.norm1.weight,
        f'{prefix}.{idx}.norm1.bias': block.norm1.bias,
        f'{prefix}.{idx}.attn.qkv.weight': block.qkv.weight,
        f'{prefix}.{idx}.attn.qkv.bias': block.qkv.bias,
        f'{prefix}.{idx}.attn.proj.weight': block.proj.weight,
        f'{prefix}.{idx}.attn.proj.bias': block.proj.bias,
        f'{prefix}.{idx}.norm2.weight': block.norm2.weight,
        f'{prefix}.{idx}.norm2.bias': block.norm2.bias,
        f'{prefix}.{idx}.mlp.fc1.weight': block.fc1.weight,
        f'{prefix}.{idx}.mlp.fc1.bias': block.fc1.bias,
        f'{prefix}.{idx}.mlp.fc2.weight': block.fc2.weight,
        f'{prefix}.{idx}.mlp.fc2.bias': block.fc2.bias,
    }
    for key, dst in mapping.items():
      checkpoint_utils.copy_tensor_checked(dst, read_tensor(key), key)
      consumed.add(key)
  return consumed


def _load_radio_neck(
    neck: _RadioNeck,
    read_tensor: Callable[[str], torch.Tensor],
) -> set[str]:
  """Loads `RadioWithNeck` checkpoint weights into `_RadioNeck`."""
  consumed: set[str] = set()
  conv1_w = read_tensor('encoder.conv1.weight')
  if conv1_w.ndim != 3 or conv1_w.shape[2] != 1:
    raise ValueError(
        'Expected encoder.conv1.weight shape [O, I, 1], got'
        f' {tuple(conv1_w.shape)}.'
    )
  checkpoint_utils.copy_tensor_checked(
      neck.conv1_proj.weight, conv1_w.squeeze(-1), 'encoder.conv1.weight'
  )
  consumed.add('encoder.conv1.weight')

  conv2_w = read_tensor('encoder.conv2.weight')
  checkpoint_utils.copy_tensor_checked(
      neck.conv2_proj.weight,
      reshape_conv2_weight_to_linear(conv2_w),
      'encoder.conv2.weight',
  )
  consumed.add('encoder.conv2.weight')

  direct = {
      'encoder.conv1.bias': neck.conv1_proj.bias,
      'encoder.layer_norm1.weight': neck.layer_norm1.weight,
      'encoder.layer_norm1.bias': neck.layer_norm1.bias,
      'encoder.layer_norm2.weight': neck.layer_norm2.weight,
      'encoder.layer_norm2.bias': neck.layer_norm2.bias,
      'encoder.sum_proj.weight': neck.sum_proj.weight,
      'encoder.sum_proj.bias': neck.sum_proj.bias,
      'encoder.layer_norm3.weight': neck.layer_norm3.weight,
      'encoder.layer_norm3.bias': neck.layer_norm3.bias,
  }
  for key, dst in direct.items():
    checkpoint_utils.copy_tensor_checked(dst, read_tensor(key), key)
    consumed.add(key)
  return consumed


def load_vision_shard0_weights(
    mod: NemotronParse2VisionShard0,
    read_tensor: Callable[[str], torch.Tensor],
) -> set[str]:
  """Loads stem, folded CPE `pos_embed`, blocks `0..split-1`, and neck."""
  consumed: set[str] = set()
  pg = 'encoder.model_encoder.radio_model.model.patch_generator'
  checkpoint_utils.copy_tensor_checked(
      mod.embedder.weight,
      read_tensor(f'{pg}.embedder.weight'),
      f'{pg}.embedder.weight',
  )
  consumed.add(f'{pg}.embedder.weight')

  pos_key = f'{pg}.pos_embed'
  folded_pe = fold_cpe_pos_embed(
      read_tensor(pos_key),
      mod.config.image_height,
      mod.config.image_width,
      mod.config.patch_size,
  )
  checkpoint_utils.copy_tensor_checked(mod.folded_pos_embed, folded_pe, pos_key)
  consumed.add(pos_key)

  cls_key = f'{pg}.cls_token.token'
  checkpoint_utils.copy_tensor_checked(
      mod.cls_token, read_tensor(cls_key), cls_key
  )
  consumed.add(cls_key)

  consumed.update(_load_vit_blocks(mod.blocks, 0, read_tensor))
  if mod.neck is not None:
    consumed.update(_load_radio_neck(mod.neck, read_tensor))
  return consumed


def load_vision_shard1_weights(
    mod: NemotronParse2VisionShard1,
    read_tensor: Callable[[str], torch.Tensor],
) -> set[str]:
  """Loads ViT blocks `split..N-1` and `RadioWithNeck` weights."""
  consumed = _load_vit_blocks(
      mod.blocks, mod.config.vision_split_layer, read_tensor
  )
  consumed.update(_load_radio_neck(mod.neck, read_tensor))
  return consumed


def load_cross_kv_projector_weights(
    mod: NemotronParse2CrossKvProjector,
    read_tensor: Callable[[str], torch.Tensor],
) -> set[str]:
  """Loads `decoder.layers.{l}.encoder_attn.{k,v}_proj` weights."""
  consumed: set[str] = set()
  for layer_idx in range(mod.config.decoder_num_layers):
    base = f'decoder.layers.{layer_idx}.encoder_attn'
    mapping = {
        f'{base}.k_proj.weight': mod.k_projs[layer_idx].weight,
        f'{base}.k_proj.bias': mod.k_projs[layer_idx].bias,
        f'{base}.v_proj.weight': mod.v_projs[layer_idx].weight,
        f'{base}.v_proj.bias': mod.v_projs[layer_idx].bias,
    }
    for key, dst in mapping.items():
      checkpoint_utils.copy_tensor_checked(dst, read_tensor(key), key)
      consumed.add(key)
  return consumed


def load_decoder_step_weights(
    mod: NemotronParse2DecoderStep,
    read_tensor: Callable[[str], torch.Tensor],
) -> set[str]:
  """Loads mBART decoder embeddings, layer norms, self/cross attn, and FFN."""
  consumed: set[str] = set()
  top_level = {
      'decoder.embed_tokens.weight': mod.embed_tokens.weight,
      'decoder.layernorm_embedding.weight': mod.layernorm_embedding.weight,
      'decoder.layernorm_embedding.bias': mod.layernorm_embedding.bias,
      'decoder.layer_norm.weight': mod.layer_norm.weight,
      'decoder.layer_norm.bias': mod.layer_norm.bias,
  }
  for key, dst in top_level.items():
    checkpoint_utils.copy_tensor_checked(dst, read_tensor(key), key)
    consumed.add(key)

  for layer_idx, layer in enumerate(mod.layers):
    base = f'decoder.layers.{layer_idx}'
    mapping = {
        f'{base}.self_attn_layer_norm.weight': (
            layer.self_attn_layer_norm.weight
        ),
        f'{base}.self_attn_layer_norm.bias': layer.self_attn_layer_norm.bias,
        f'{base}.self_attn.q_proj.weight': layer.self_attn_q_proj.weight,
        f'{base}.self_attn.q_proj.bias': layer.self_attn_q_proj.bias,
        f'{base}.self_attn.k_proj.weight': layer.self_attn_k_proj.weight,
        f'{base}.self_attn.k_proj.bias': layer.self_attn_k_proj.bias,
        f'{base}.self_attn.v_proj.weight': layer.self_attn_v_proj.weight,
        f'{base}.self_attn.v_proj.bias': layer.self_attn_v_proj.bias,
        f'{base}.self_attn.out_proj.weight': layer.self_attn_out_proj.weight,
        f'{base}.self_attn.out_proj.bias': layer.self_attn_out_proj.bias,
        f'{base}.encoder_attn_layer_norm.weight': (
            layer.encoder_attn_layer_norm.weight
        ),
        f'{base}.encoder_attn_layer_norm.bias': (
            layer.encoder_attn_layer_norm.bias
        ),
        f'{base}.encoder_attn.q_proj.weight': layer.encoder_attn_q_proj.weight,
        f'{base}.encoder_attn.q_proj.bias': layer.encoder_attn_q_proj.bias,
        f'{base}.encoder_attn.out_proj.weight': (
            layer.encoder_attn_out_proj.weight
        ),
        f'{base}.encoder_attn.out_proj.bias': layer.encoder_attn_out_proj.bias,
        f'{base}.final_layer_norm.weight': layer.final_layer_norm.weight,
        f'{base}.final_layer_norm.bias': layer.final_layer_norm.bias,
        f'{base}.fc1.weight': layer.fc1.weight,
        f'{base}.fc1.bias': layer.fc1.bias,
        f'{base}.fc2.weight': layer.fc2.weight,
        f'{base}.fc2.bias': layer.fc2.bias,
    }
    for key, dst in mapping.items():
      checkpoint_utils.copy_tensor_checked(dst, read_tensor(key), key)
      consumed.add(key)
  return consumed
