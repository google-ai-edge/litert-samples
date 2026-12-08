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
"""Shared synthetic Voxtral Realtime checkpoint fixtures for unit/E2E tests."""

import base64
import json
import os
from typing import Any

import safetensors.torch
import torch


def make_tiny_config_dict(
    *,
    num_mel_bins: int = 16,
    encoder_sliding_window: int = 8,
    tie_word_embeddings: bool = True,
    llm_max_position_embeddings: int = 256,
) -> dict[str, Any]:
  """Creates a compact VoxtralRealtime HF config dict for fast tests."""
  return {
      "model_type": "voxtral_realtime",
      "architectures": ["VoxtralRealtimeForConditionalGeneration"],
      "downsample_factor": 4,
      "projector_hidden_act": "gelu",
      "audio_config": {
          "model_type": "voxtral_realtime_encoder",
          "num_mel_bins": num_mel_bins,
          "hidden_size": 16,
          "intermediate_size": 32,
          "num_hidden_layers": 2,
          "encoder_layers": 2,
          "num_attention_heads": 2,
          "num_key_value_heads": 2,
          "head_dim": 8,
          "sliding_window": encoder_sliding_window,
          "rms_norm_eps": 1e-5,
          "hidden_act": "silu",
          "activation_function": "gelu",
          "max_position_embeddings": 256 if num_mel_bins == 128 else 128,
          "rope_parameters": {
              "rope_type": "default",
              "rope_theta": 1000000.0,
          },
      },
      "text_config": {
          "model_type": "voxtral_realtime_text",
          "vocab_size": 64,
          "hidden_size": 16,
          "intermediate_size": 32,
          "num_hidden_layers": 2,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 4,
          "hidden_act": "silu",
          "rms_norm_eps": 1e-5,
          "max_position_embeddings": llm_max_position_embeddings,
          "sliding_window": 128,
          "tie_word_embeddings": tie_word_embeddings,
          "bos_token_id": 1,
          "eos_token_id": 2,
          "rope_parameters": {
              "rope_type": "default",
              "rope_theta": 1000000.0,
          },
      },
  }


def write_tiny_tekken_json(
    path: str,
    *,
    vocab_size: int = 64,
    num_special_tokens: int = 4,
    for_e2e: bool = False,
) -> None:
  """Writes a minimal valid Mistral `tekken.json`."""
  special_tokens = [
      {"rank": 0, "token_str": "<unk>", "is_control": True},
      {"rank": 1, "token_str": "<s>", "is_control": True},
      {"rank": 2, "token_str": "</s>", "is_control": True},
      {"rank": 3, "token_str": "[STREAMING_PAD]", "is_control": True},
  ][:num_special_tokens]

  if for_e2e:
    vocab_entries: list[dict[str, Any]] = [
        {
            "rank": 0,
            "token_bytes": base64.b64encode(b" hello").decode("ascii"),
        },
        {
            "rank": 1,
            "token_bytes": base64.b64encode(b" world").decode("ascii"),
        },
    ]
    for rank in range(2, vocab_size - num_special_tokens):
      vocab_entries.append({
          "rank": rank,
          "token_bytes": (
              base64.b64encode(f" tok{rank}".encode("ascii")).decode("ascii")
          ),
      })
  else:
    vocab_entries = []
    base_tokens: list[bytes] = [
        b" ",
        b"h",
        b"e",
        b"l",
        b"o",
        b"w",
        b"r",
        b"d",
        b"!",
        b",",
        b".",
        b"a",
        b"b",
        b"c",
        b"\xe4",
        b"\xb8",
        b"\xad",
        b"\xe6",
        b"\x96",
        b"\x87",
        b"he",
        b"ll",
        b"hel",
        b"hell",
        b"hello",
        b" wor",
        b" world",
        "中".encode("utf-8"),
        "文".encode("utf-8"),
        "中文".encode("utf-8"),
    ]
    for rank, tok_bytes in enumerate(base_tokens):
      if rank >= vocab_size - num_special_tokens:
        break
      vocab_entries.append({
          "rank": rank,
          "token_bytes": base64.b64encode(tok_bytes).decode("ascii"),
      })
    next_rank = len(vocab_entries)
    while len(vocab_entries) < vocab_size - num_special_tokens:
      tok_bytes = f"t{next_rank}".encode("ascii")
      vocab_entries.append({
          "rank": next_rank,
          "token_bytes": base64.b64encode(tok_bytes).decode("ascii"),
      })
      next_rank += 1

  payload = {
      "config": {
          "pattern": r"\s+|\S+",
          "default_vocab_size": vocab_size,
          "default_num_special_tokens": num_special_tokens,
          "version": "v7",
      },
      "special_tokens": special_tokens,
      "vocab": vocab_entries,
  }
  with open(path, "w", encoding="utf-8") as f:
    json.dump(payload, f)


def write_tiny_voxtral_checkpoint(
    checkpoint_dir: str,
    *,
    encoder_sliding_window: int = 8,
    include_consolidated_distractor: bool = False,
    for_e2e: bool = False,
) -> dict[str, Any]:
  """Writes a deterministic tiny HF VoxtralRealtime checkpoint on disk."""
  os.makedirs(checkpoint_dir, exist_ok=True)
  gen = torch.Generator().manual_seed(123 if for_e2e else 42)
  n_mels = 128 if for_e2e else 16
  sliding_window = 16 if for_e2e else encoder_sliding_window
  cfg_dict = make_tiny_config_dict(
      num_mel_bins=n_mels, encoder_sliding_window=sliding_window
  )

  enc_dim, enc_ff, enc_layers = 16, 32, 2
  enc_heads, enc_head_dim, downsample_factor = 2, 8, 4
  llm_vocab, llm_dim, llm_ff, llm_layers = 64, 16, 32, 2
  llm_heads, llm_kv_heads, llm_head_dim = 4, 2, 4

  def _rand(shape: tuple[int, ...], scale: float = 0.05) -> torch.Tensor:
    return scale * torch.randn(shape, generator=gen, dtype=torch.float32)

  def _norm1d(dim: int) -> torch.Tensor:
    if for_e2e:
      return torch.ones((dim,), dtype=torch.float32)
    return torch.ones((dim,), dtype=torch.float32) + 0.1 * torch.randn(
        (dim,), generator=gen, dtype=torch.float32
    )

  w_scale = 0.02 if for_e2e else 0.05
  tensors: dict[str, torch.Tensor] = {
      "model.audio_tower.embedder.conv1.weight": _rand(
          (enc_dim, n_mels, 3), w_scale
      ),
      "model.audio_tower.embedder.conv1.bias": (
          torch.full((enc_dim,), 0.1) if for_e2e else _rand((enc_dim,))
      ),
      "model.audio_tower.embedder.conv2.weight": _rand(
          (enc_dim, enc_dim, 3), w_scale
      ),
      "model.audio_tower.embedder.conv2.bias": (
          torch.full((enc_dim,), 0.2) if for_e2e else _rand((enc_dim,))
      ),
      "model.audio_tower.norm.weight": _norm1d(enc_dim),
      "model.multi_modal_projector.linear_1.weight": _rand(
          (llm_dim, enc_dim * downsample_factor), w_scale
      ),
      "model.multi_modal_projector.linear_2.weight": _rand(
          (llm_dim, llm_dim), w_scale
      ),
      "model.language_model.norm.weight": _norm1d(llm_dim),
  }
  for i in range(enc_layers):
    p = f"model.audio_tower.layers.{i}"
    tensors[f"{p}.self_attn_layer_norm.weight"] = _norm1d(enc_dim)
    tensors[f"{p}.final_layer_norm.weight"] = _norm1d(enc_dim)
    tensors[f"{p}.self_attn.q_proj.weight"] = _rand(
        (enc_heads * enc_head_dim, enc_dim), w_scale
    )
    tensors[f"{p}.self_attn.q_proj.bias"] = (
        torch.zeros((enc_heads * enc_head_dim,))
        if for_e2e
        else _rand((enc_heads * enc_head_dim,))
    )
    tensors[f"{p}.self_attn.k_proj.weight"] = _rand(
        (enc_heads * enc_head_dim, enc_dim), w_scale
    )
    tensors[f"{p}.self_attn.v_proj.weight"] = _rand(
        (enc_heads * enc_head_dim, enc_dim), w_scale
    )
    tensors[f"{p}.self_attn.v_proj.bias"] = (
        torch.zeros((enc_heads * enc_head_dim,))
        if for_e2e
        else _rand((enc_heads * enc_head_dim,))
    )
    tensors[f"{p}.self_attn.o_proj.weight"] = _rand(
        (enc_dim, enc_heads * enc_head_dim), w_scale
    )
    tensors[f"{p}.self_attn.o_proj.bias"] = (
        torch.zeros((enc_dim,)) if for_e2e else _rand((enc_dim,))
    )
    tensors[f"{p}.mlp.gate_proj.weight"] = _rand((enc_ff, enc_dim), w_scale)
    tensors[f"{p}.mlp.up_proj.weight"] = _rand((enc_ff, enc_dim), w_scale)
    tensors[f"{p}.mlp.down_proj.weight"] = _rand((enc_dim, enc_ff), w_scale)
    tensors[f"{p}.mlp.down_proj.bias"] = (
        torch.zeros((enc_dim,)) if for_e2e else _rand((enc_dim,))
    )

  if for_e2e:
    emb = _rand((llm_vocab, llm_dim), 0.01)
    emb[:, 0] = 0.5
    emb[4, 0] = 4.0
    emb[2, 0] = -2.0
    tensors["model.language_model.embed_tokens.weight"] = emb
  else:
    tensors["model.language_model.embed_tokens.weight"] = _rand(
        (llm_vocab, llm_dim), w_scale
    )

  for i in range(llm_layers):
    p = f"model.language_model.layers.{i}"
    tensors[f"{p}.input_layernorm.weight"] = _norm1d(llm_dim)
    tensors[f"{p}.post_attention_layernorm.weight"] = _norm1d(llm_dim)
    tensors[f"{p}.ada_rms_norm.linear1.weight"] = _rand((32, llm_dim), w_scale)
    tensors[f"{p}.ada_rms_norm.linear2.weight"] = _rand((llm_dim, 32), w_scale)
    tensors[f"{p}.self_attn.q_proj.weight"] = _rand(
        (llm_heads * llm_head_dim, llm_dim), w_scale
    )
    tensors[f"{p}.self_attn.k_proj.weight"] = _rand(
        (llm_kv_heads * llm_head_dim, llm_dim), w_scale
    )
    tensors[f"{p}.self_attn.v_proj.weight"] = _rand(
        (llm_kv_heads * llm_head_dim, llm_dim), w_scale
    )
    tensors[f"{p}.self_attn.o_proj.weight"] = _rand(
        (llm_dim, llm_heads * llm_head_dim), w_scale
    )
    tensors[f"{p}.mlp.gate_proj.weight"] = _rand((llm_ff, llm_dim), w_scale)
    tensors[f"{p}.mlp.up_proj.weight"] = _rand((llm_ff, llm_dim), w_scale)
    tensors[f"{p}.mlp.down_proj.weight"] = _rand((llm_dim, llm_ff), w_scale)

  with open(
      os.path.join(checkpoint_dir, "config.json"), "w", encoding="utf-8"
  ) as f:
    json.dump(cfg_dict, f)
  write_tiny_tekken_json(
      os.path.join(checkpoint_dir, "tekken.json"),
      vocab_size=llm_vocab,
      num_special_tokens=4,
      for_e2e=for_e2e,
  )
  safetensors.torch.save_file(
      tensors, os.path.join(checkpoint_dir, "model.safetensors")
  )
  if include_consolidated_distractor:
    safetensors.torch.save_file(
        {"mistral.legacy.unexpected": torch.zeros((2, 2))},
        os.path.join(checkpoint_dir, "consolidated.safetensors"),
    )
  return cfg_dict
