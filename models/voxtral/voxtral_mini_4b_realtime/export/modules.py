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
"""Exportable PyTorch modules and tokenizer helpers for Voxtral Realtime."""

import base64
from collections.abc import Mapping
import dataclasses
import json
import math
from typing import Any

from litert_torch.generative.export_hf.core import layers
from litert_torch.generative.layers import normalization
from litert_torch.generative.layers import rotary_position_embedding as rope_lib
import torch
from torch import nn
from torch.nn import functional as F

_MASK_MIN_VALUE = -1e4


@dataclasses.dataclass(frozen=True)
class VoxtralAudioEncoderConfig:
  """Architecture config for the causal streaming audio encoder + projector."""

  num_mel_bins: int = 128
  hidden_size: int = 1280
  intermediate_size: int = 5120
  num_hidden_layers: int = 32
  num_attention_heads: int = 32
  num_key_value_heads: int = 32
  head_dim: int = 64
  sliding_window: int = 750
  rope_theta: float = 1_000_000.0
  rms_norm_eps: float = 1e-5
  downsample_factor: int = 4
  mel_frames_per_token: int = 8
  llm_hidden_size: int = 3072
  hidden_act: str = "silu"
  projector_hidden_act: str = "gelu"

  @classmethod
  def from_hf_config(
      cls, config_dict: Mapping[str, Any]
  ) -> "VoxtralAudioEncoderConfig":
    """Builds encoder config from a HuggingFace VoxtralRealtime config.json."""
    audio_cfg = config_dict.get("audio_config") or {}
    text_cfg = config_dict.get("text_config") or {}
    rope_params = audio_cfg.get("rope_parameters") or {}
    rope_theta = float(
        rope_params.get("rope_theta", audio_cfg.get("rope_theta", 1_000_000.0))
    )
    num_layers = int(
        audio_cfg.get("num_hidden_layers", audio_cfg.get("encoder_layers", 32))
    )
    num_heads = int(audio_cfg.get("num_attention_heads", 32))
    num_kv_heads = int(audio_cfg.get("num_key_value_heads", num_heads))
    hidden_size = int(audio_cfg.get("hidden_size", 1280))
    head_dim = int(audio_cfg.get("head_dim", hidden_size // num_heads))
    downsample_factor = int(config_dict.get("downsample_factor", 4))
    # Conv2 has stride 2, so 1 audio token = downsample_factor * 2 mel frames.
    mel_frames_per_token = downsample_factor * 2
    return cls(
        num_mel_bins=int(audio_cfg.get("num_mel_bins", 128)),
        hidden_size=hidden_size,
        intermediate_size=int(audio_cfg.get("intermediate_size", 5120)),
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        sliding_window=int(audio_cfg.get("sliding_window", 750)),
        rope_theta=rope_theta,
        rms_norm_eps=float(audio_cfg.get("rms_norm_eps", 1e-5)),
        downsample_factor=downsample_factor,
        mel_frames_per_token=mel_frames_per_token,
        llm_hidden_size=int(text_cfg.get("hidden_size", 3072)),
        hidden_act=str(audio_cfg.get("hidden_act", "silu")),
        projector_hidden_act=str(
            config_dict.get("projector_hidden_act", "gelu")
        ),
    )


def _apply_activation(x: torch.Tensor, name: str) -> torch.Tensor:
  """Applies a named activation matching HuggingFace ACT2FN."""
  if name == "silu":
    return F.silu(x)
  if name == "gelu":
    return F.gelu(x)
  if name == "gelu_tanh":
    return F.gelu(x, approximate="tanh")
  if name == "relu":
    return F.relu(x)
  raise ValueError(f"Unsupported activation function: {name!r}")


class VoxtralCausalConvEmbedder(nn.Module):
  """Causal two-layer Conv1d stem matching HF `VoxtralRealtimeEmbedder`."""

  def __init__(self, config: VoxtralAudioEncoderConfig):
    super().__init__()
    self.conv1 = nn.Conv1d(
        config.num_mel_bins, config.hidden_size, kernel_size=3, stride=1
    )
    self.conv2 = nn.Conv1d(
        config.hidden_size, config.hidden_size, kernel_size=3, stride=2
    )

  def forward(
      self,
      mel: torch.Tensor,
      conv1_state: torch.Tensor,
      conv2_state: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs causal conv stem on 1 audio token of mel frames.

    Args:
      mel: `[1, n_mels, mel_frames_per_token]` log-mel chunk.
      conv1_state: `[1, n_mels, 2]` left context for conv1 (k=3, s=1).
      conv2_state: `[1, encoder_dim, 1]` left context for conv2 (k=3, s=2).

    Returns:
      Tuple `(hidden_states, conv1_state_out, conv2_state_out)` where
      `hidden_states` has shape `[1, downsample_factor, encoder_dim]`.
    """
    x1 = torch.cat([conv1_state, mel], dim=-1)
    h1 = F.gelu(self.conv1(x1))
    conv1_state_out = mel[:, :, -2:]

    x2 = torch.cat([conv2_state, h1], dim=-1)
    h2 = F.gelu(self.conv2(x2))
    conv2_state_out = h1[:, :, -1:]

    return h2.permute(0, 2, 1), conv1_state_out, conv2_state_out


class VoxtralCausalEncoderAttention(nn.Module):
  """Causal sliding-window self-attention for Voxtral audio encoder."""

  def __init__(self, config: VoxtralAudioEncoderConfig):
    super().__init__()
    self.num_heads = config.num_attention_heads
    self.num_kv_heads = config.num_key_value_heads
    self.head_dim = config.head_dim
    self.num_kv_groups = self.num_heads // self.num_kv_heads
    self.scaling = float(self.head_dim**-0.5)

    # Match HF VoxtralRealtimeAttention bias flags: q/v/o biased, k unbiased.
    self.q_proj = nn.Linear(
        config.hidden_size, self.num_heads * self.head_dim, bias=True
    )
    self.k_proj = nn.Linear(
        config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
    )
    self.v_proj = nn.Linear(
        config.hidden_size, self.num_kv_heads * self.head_dim, bias=True
    )
    self.o_proj = nn.Linear(
        self.num_heads * self.head_dim, config.hidden_size, bias=True
    )

  def forward(
      self,
      hidden_states: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      attn_mask: torch.Tensor,
      cache_k: torch.Tensor,
      cache_v: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs one sliding-window causal attention step.

    Args:
      hidden_states: `[1, T, encoder_dim]` where `T = downsample_factor`.
      cos: `[1, T, head_dim // 2]` RoPE cosine table.
      sin: `[1, T, head_dim // 2]` RoPE sine table.
      attn_mask: `[1, 1, T, sliding_window + T]` additive mask.
      cache_k: `[1, num_kv_heads, sliding_window, head_dim]` incoming K cache.
      cache_v: `[1, num_kv_heads, sliding_window, head_dim]` incoming V cache.

    Returns:
      Tuple `(attn_output, cache_k_out, cache_v_out)`.
    """
    bsz, seq_len, _ = hidden_states.shape
    q = self.q_proj(hidden_states).view(
        bsz, seq_len, self.num_heads, self.head_dim
    )
    k = self.k_proj(hidden_states).view(
        bsz, seq_len, self.num_kv_heads, self.head_dim
    )
    v = (
        self.v_proj(hidden_states)
        .view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        .transpose(1, 2)
    )

    # Reuse litert_torch's half-split RoPE (expects [B, T, H, D]).
    q, k = rope_lib.apply_rope_inline(q, k, cos, sin)
    q = q.transpose(1, 2)  # [1, H, T, D]
    k = k.transpose(1, 2)  # [1, H_kv, T, D]

    # Concatenate incoming SW keys with new T keys so query 0 still attends to
    # all SW=750 previous positions [pos - SW + 1 .. pos], then shift left by T.
    k_all = torch.cat([cache_k, k], dim=2)
    v_all = torch.cat([cache_v, v], dim=2)
    cache_k_out = k_all[:, :, seq_len:, :]
    cache_v_out = v_all[:, :, seq_len:, :]

    attn_out = layers.sdpa_rank4(
        q,
        k_all,
        v_all,
        attention_mask=attn_mask,
        num_kv_groups=self.num_kv_groups,
        scale=self.scaling,
    )
    attn_out = attn_out.transpose(1, 2).reshape(
        bsz, seq_len, self.num_heads * self.head_dim
    )
    return self.o_proj(attn_out), cache_k_out, cache_v_out


class VoxtralCausalEncoderMLP(nn.Module):
  """SwiGLU MLP matching HF `VoxtralRealtimeMLP` (bias on down_proj only)."""

  def __init__(self, config: VoxtralAudioEncoderConfig):
    super().__init__()
    self.hidden_act = config.hidden_act
    self.gate_proj = nn.Linear(
        config.hidden_size, config.intermediate_size, bias=False
    )
    self.up_proj = nn.Linear(
        config.hidden_size, config.intermediate_size, bias=False
    )
    self.down_proj = nn.Linear(
        config.intermediate_size, config.hidden_size, bias=True
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.down_proj(
        _apply_activation(self.gate_proj(x), self.hidden_act) * self.up_proj(x)
    )


class VoxtralCausalEncoderLayer(nn.Module):
  """Single causal audio encoder transformer layer."""

  def __init__(self, config: VoxtralAudioEncoderConfig):
    super().__init__()
    self.self_attn = VoxtralCausalEncoderAttention(config)
    self.self_attn_layer_norm = normalization.RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.final_layer_norm = normalization.RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.mlp = VoxtralCausalEncoderMLP(config)

  def forward(
      self,
      hidden_states: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      attn_mask: torch.Tensor,
      cache_k: torch.Tensor,
      cache_v: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    residual = hidden_states
    normed = self.self_attn_layer_norm(hidden_states)
    attn_out, cache_k_out, cache_v_out = self.self_attn(
        normed, cos, sin, attn_mask, cache_k, cache_v
    )
    hidden_states = residual + attn_out

    residual = hidden_states
    hidden_states = residual + self.mlp(self.final_layer_norm(hidden_states))
    return hidden_states, cache_k_out, cache_v_out


class VoxtralMultiModalProjector(nn.Module):
  """Adapter projecting downsampled audio frames into LLM hidden space."""

  def __init__(self, config: VoxtralAudioEncoderConfig):
    super().__init__()
    self.projector_hidden_act = config.projector_hidden_act
    self.linear_1 = nn.Linear(
        config.hidden_size * config.downsample_factor,
        config.llm_hidden_size,
        bias=False,
    )
    self.linear_2 = nn.Linear(
        config.llm_hidden_size, config.llm_hidden_size, bias=False
    )

  def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
    h = self.linear_1(audio_features)
    h = _apply_activation(h, self.projector_hidden_act)
    return self.linear_2(h)


class VoxtralCausalAudioEncoder(nn.Module):
  """Exportable stateful causal streaming audio encoder + projector.

  Parameter names match HuggingFace `model.audio_tower.*` and
  `model.multi_modal_projector.*` so `HFCheckpointWeightsLoader` streams weights
  directly with `extra_prefixes=('model.audio_tower.', 'model.')`.
  """

  def __init__(self, config: VoxtralAudioEncoderConfig):
    super().__init__()
    self.config = config
    self.embedder = VoxtralCausalConvEmbedder(config)
    self.layers = nn.ModuleList([
        VoxtralCausalEncoderLayer(config)
        for _ in range(config.num_hidden_layers)
    ])
    self.norm = normalization.RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.multi_modal_projector = VoxtralMultiModalProjector(config)

    seq_len = config.downsample_factor
    sliding_window = config.sliding_window
    q_offsets = torch.arange(seq_len, dtype=torch.float32).reshape(1, seq_len)
    k_offsets = (
        torch.arange(sliding_window + seq_len, dtype=torch.float32)
        - float(sliding_window)
    ).reshape(1, sliding_window + seq_len)
    q_col = q_offsets.reshape(1, 1, seq_len, 1)
    k_row = k_offsets.reshape(1, 1, 1, sliding_window + seq_len)
    causal_window_valid = (
        (k_row <= q_col) & ((q_col - k_row) < float(sliding_window))
    ).to(torch.float32)
    freq_exponents = (2.0 / config.head_dim) * torch.arange(
        config.head_dim // 2, dtype=torch.float32
    )
    rope_inv_freq = (
        1.0 / (float(int(config.rope_theta)) ** freq_exponents)
    ).reshape(1, 1, -1)
    self._q_offsets_2d: torch.Tensor
    self._k_offsets_2d: torch.Tensor
    self._causal_window_valid: torch.Tensor
    self._rope_inv_freq: torch.Tensor
    self.register_buffer("_q_offsets_2d", q_offsets, persistent=False)
    self.register_buffer("_k_offsets_2d", k_offsets, persistent=False)
    self.register_buffer(
        "_causal_window_valid", causal_window_valid, persistent=False
    )
    self.register_buffer("_rope_inv_freq", rope_inv_freq, persistent=False)

  def forward(
      self,
      mel: torch.Tensor,
      conv1_state: torch.Tensor,
      conv2_state: torch.Tensor,
      cache_k: torch.Tensor,
      cache_v: torch.Tensor,
      pos: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    """Encodes 1 streaming audio token (8 mel frames -> 1 LLM embedding).

    Args:
      mel: Float32 `[1, n_mels, mel_frames_per_token]`.
      conv1_state: Float32 `[1, n_mels, 2]`.
      conv2_state: Float32 `[1, encoder_dim, 1]`.
      cache_k: Float32 `[1, L * H_kv, sliding_window, head_dim]`.
      cache_v: Float32 `[1, L * H_kv, sliding_window, head_dim]`.
      pos: Int32 `[1]` current 50 Hz encoder frame position (0, 4, 8, ...).

    Returns:
      Dictionary with keys `audio_embeds`, `conv1_state_out`,
      `conv2_state_out`, `cache_k_out`, and `cache_v_out`.
    """
    hidden_states, conv1_state_out, conv2_state_out = self.embedder(
        mel, conv1_state, conv2_state
    )
    seq_len = self.config.downsample_factor
    sliding_window = self.config.sliding_window

    # Build 50 Hz frame positions [pos, pos+1, ..., pos+seq_len-1] using 2D
    # `[1, 1] + [1, N]` tensors so ML Drift WebGPU maps `N` to Channel `C`
    # instead of Batch `B` (avoiding 1D-constant `Tensor<Linear>` collapse).
    pos_scalar = pos.to(torch.float32).reshape(1, 1)
    query_pos = pos_scalar + self._q_offsets_2d  # [1, T]
    # Multiply by precomputed inverse frequencies (in `(1.54e-6, 1.0]` for
    # `rope_theta=1e6`, `head_dim=64`) instead of dividing by `timescale`
    # (up to ~6.49e5 > FP16 max 65,504), which overflows constants to `+inf`
    # under FP16/FP16_32 GPU precision.
    radians = query_pos.unsqueeze(-1) * self._rope_inv_freq
    cos = torch.cos(radians)
    sin = torch.sin(radians)

    # `k_row <= q_col` and `q_col - k_row < sliding_window` are independent of
    # `pos` and precomputed in `_causal_window_valid`. Only `pos + k_off >= 0`
    # depends on `pos`, and for `pos >= sliding_window` it is always true, so
    # clamping `pos` to `sliding_window` keeps the check exact in FP16 forever.
    pos_clamped = (
        torch.clamp(pos, max=sliding_window).to(torch.float32).reshape(1, 1)
    )
    valid_start = (
        ((pos_clamped + self._k_offsets_2d) >= 0.0)
        .to(torch.float32)
        .reshape(1, 1, 1, sliding_window + seq_len)
    )
    attn_mask = (
        1.0 - valid_start * self._causal_window_valid
    ) * _MASK_MIN_VALUE

    num_layers = self.config.num_hidden_layers
    k_chunks = torch.chunk(cache_k, num_layers, dim=1)
    v_chunks = torch.chunk(cache_v, num_layers, dim=1)
    k_outs: list[torch.Tensor] = []
    v_outs: list[torch.Tensor] = []

    for idx, layer in enumerate(self.layers):
      hidden_states, k_out, v_out = layer(
          hidden_states, cos, sin, attn_mask, k_chunks[idx], v_chunks[idx]
      )
      k_outs.append(k_out)
      v_outs.append(v_out)

    hidden_states = self.norm(hidden_states)
    pooled = hidden_states.reshape(
        1, 1, self.config.hidden_size * self.config.downsample_factor
    )
    audio_embeds = self.multi_modal_projector(pooled)

    return {
        "audio_embeds": audio_embeds.to(torch.float32),
        "conv1_state_out": conv1_state_out.to(torch.float32),
        "conv2_state_out": conv2_state_out.to(torch.float32),
        "cache_k_out": torch.cat(k_outs, dim=1).to(torch.float32),
        "cache_v_out": torch.cat(v_outs, dim=1).to(torch.float32),
    }


def compute_time_embedding(
    delay_tokens: int, dim: int, theta: float = 10000.0
) -> torch.Tensor:
  """Computes fixed sinusoidal time embedding matching HF Voxtral."""
  if dim <= 0 or dim % 2 != 0:
    raise ValueError(f"dim must be a positive even integer, got {dim}.")
  half_dim = dim // 2
  inv_freq = torch.exp(
      -math.log(theta) * torch.arange(half_dim, dtype=torch.float32) / half_dim
  )
  emb = inv_freq * float(delay_tokens)
  return torch.cat((emb.cos(), emb.sin()), dim=0)


def fold_ada_rms_norm_weight(
    norm_weight: torch.Tensor,
    linear1_weight: torch.Tensor,
    linear2_weight: torch.Tensor,
    t_cond: torch.Tensor,
) -> torch.Tensor:
  """Folds `1 + ada_rms_norm(t_cond)` into `post_attention_layernorm`."""
  t_vec = t_cond.to(dtype=torch.float32, device=norm_weight.device)
  w1 = linear1_weight.to(dtype=torch.float32, device=norm_weight.device)
  w2 = linear2_weight.to(dtype=torch.float32, device=norm_weight.device)
  ada_scale = 1.0 + F.linear(F.gelu(F.linear(t_vec, w1)), w2)
  return (norm_weight.to(torch.float32) * ada_scale).to(norm_weight.dtype)


def _gpt2_bytes_to_unicode() -> dict[int, str]:
  """Returns the standard GPT-2 byte-to-unicode reversible mapping."""
  bs = (
      list(range(ord("!"), ord("~") + 1))
      + list(range(ord("¡"), ord("¬") + 1))
      + list(range(ord("®"), ord("ÿ") + 1))
  )
  cs = list(bs)
  next_code = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + next_code)
      next_code += 1
  return {b: chr(c) for b, c in zip(bs, cs)}


def convert_tekken_to_hf_tokenizer_json(
    tekken_path: str, output_path: str
) -> str:
  """Converts Mistral `tekken.json` into a standard HF `tokenizer.json`.

  Pure Python implementation matching `transformers` Tekken-to-ByteLevel BPE
  conversion without requiring `mistral-common`.

  Args:
    tekken_path: Path to input `tekken.json`.
    output_path: Destination path for HF `tokenizer.json`.

  Returns:
    `output_path`.
  """
  with open(tekken_path, "r", encoding="utf-8") as f:
    raw = json.load(f)

  config = raw.get("config") or {}
  pattern = str(config.get("pattern", r"\s+|\S+"))
  raw_specials = raw.get("special_tokens") or []
  raw_vocab = raw.get("vocab") or []

  num_special_tokens = int(
      config.get("default_num_special_tokens", len(raw_specials))
  )
  default_vocab_size = int(
      config.get("default_vocab_size", len(raw_vocab) + num_special_tokens)
  )
  if default_vocab_size < num_special_tokens:
    raise ValueError(
        f"Invalid tekken.json: default_vocab_size ({default_vocab_size}) < "
        f"default_num_special_tokens ({num_special_tokens})."
    )

  special_by_rank: dict[int, str] = {}
  for entry in raw_specials:
    rank = int(entry["rank"])
    if rank < num_special_tokens:
      special_by_rank[rank] = str(entry["token_str"])

  added_tokens: list[dict[str, Any]] = []
  vocab: dict[str, int] = {}
  for idx in range(num_special_tokens):
    token_str = special_by_rank.get(idx, f"<SPECIAL_{idx}>")
    vocab[token_str] = idx
    added_tokens.append({
        "id": idx,
        "content": token_str,
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
        "special": True,
    })

  byte_encoder = _gpt2_bytes_to_unicode()
  max_bpe_tokens = default_vocab_size - num_special_tokens
  bpe_ranks: dict[bytes, int] = {}
  for entry in raw_vocab[:max_bpe_tokens]:
    rank = int(entry["rank"])
    token_bytes = base64.b64decode(entry["token_bytes"])
    token_id = rank + num_special_tokens
    token_str = "".join(byte_encoder[b] for b in token_bytes)
    vocab[token_str] = token_id
    bpe_ranks[token_bytes] = rank

  # Extract all valid BPE splits matching `MistralConverter._extract_merges`.
  merges_with_rank: list[tuple[int, int, int, str, str]] = []
  for token_bytes, rank in bpe_ranks.items():
    if len(token_bytes) < 2:
      continue
    local: list[tuple[int, int, int, str, str]] = []
    for split_idx in range(1, len(token_bytes)):
      left = token_bytes[:split_idx]
      right = token_bytes[split_idx:]
      left_rank = bpe_ranks.get(left)
      right_rank = bpe_ranks.get(right)
      if left_rank is None or right_rank is None:
        continue
      left_s = "".join(byte_encoder[b] for b in left)
      right_s = "".join(byte_encoder[b] for b in right)
      local.append((rank, left_rank, right_rank, left_s, right_s))
    local.sort(key=lambda item: (item[1], item[2]))
    merges_with_rank.extend(local)

  merges_with_rank.sort(key=lambda item: item[0])
  merges = [[item[3], item[4]] for item in merges_with_rank]

  hf_tokenizer = {
      "version": "1.0",
      "truncation": None,
      "padding": None,
      "added_tokens": added_tokens,
      "normalizer": None,
      "pre_tokenizer": {
          "type": "Sequence",
          "pretokenizers": [
              {
                  "type": "Split",
                  "pattern": {"Regex": pattern},
                  "behavior": "Isolated",
                  "invert": False,
              },
              {
                  "type": "ByteLevel",
                  "add_prefix_space": False,
                  "trim_offsets": True,
                  "use_regex": False,
              },
          ],
      },
      "post_processor": {
          "type": "ByteLevel",
          "add_prefix_space": True,
          "trim_offsets": False,
          "use_regex": True,
      },
      "decoder": {
          "type": "ByteLevel",
          "add_prefix_space": True,
          "trim_offsets": True,
          "use_regex": True,
      },
      "model": {
          "type": "BPE",
          "dropout": None,
          "unk_token": None,
          "continuing_subword_prefix": None,
          "end_of_word_suffix": None,
          "fuse_unk": False,
          "byte_fallback": False,
          "ignore_merges": True,
          "vocab": vocab,
          "merges": merges,
      },
  }

  with open(output_path, "w", encoding="utf-8") as f:
    json.dump(hf_tokenizer, f, ensure_ascii=False)
  return output_path
