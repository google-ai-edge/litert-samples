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
"""Shared synthetic checkpoint and tokenizer fixtures for Janus-Pro tests."""

from __future__ import annotations

import json
import os
from typing import Any

from litert_torch.generative.export_hf.model_ext import omni_testing
import safetensors.torch
import torch

_E2E_SPECIAL_TOKENS: tuple[str, ...] = (
    "<｜▁pad▁｜>",
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<begin_of_image>",
    "<end_of_image>",
    "<image_placeholder>",
    "<|User|>",
    "<|Assistant|>",
)

_E2E_BASE_TOKENS: tuple[tuple[str, int], ...] = (
    ("<｜▁pad▁｜>", 0),
    ("<｜begin▁of▁sentence｜>", 1),
    ("<｜end▁of▁sentence｜>", 2),
    ("Hello", 3),
    ("world", 4),
    ("<begin_of_image>", 5),
    ("<end_of_image>", 6),
    ("<image_placeholder>", 7),
    ("<|User|>", 8),
    ("<|Assistant|>", 9),
    ("\n", 10),
    (":", 11),
    ("Describe", 12),
    ("fox", 13),
)


def tiny_janus_pro_config_dict(
    *, max_position_embeddings: int = 128
) -> dict[str, Any]:
  """Returns a tiny Janus-Pro `config.json` dictionary for tests."""
  return {
      "model_type": "multi_modality",
      "architectures": ["MultiModalityCausalLM"],
      "vision_config": {
          "cls": "CLIPVisionTower",
          "params": {
              "image_size": 32,
              "patch_size": 16,
              "width": 32,
              "layers": 1,
              "heads": 2,
              "mlp_ratio": 2,
          },
      },
      "aligner_config": {
          "cls": "MlpProjector",
          "params": {
              "depth": 2,
              "input_dim": 32,
              "n_embed": 32,
              "projector_type": "mlp_gelu",
          },
      },
      "gen_vision_config": {
          "cls": "VQ-16",
          "params": {
              "image_token_size": 64,
              "n_embed": 8,
              "z_channels": 8,
              "base_channels": 32,
              "num_res_blocks": 1,
          },
      },
      "gen_aligner_config": {
          "cls": "MlpProjector",
          "params": {
              "depth": 2,
              "input_dim": 8,
              "n_embed": 32,
              "projector_type": "mlp_gelu",
          },
      },
      "gen_head_config": {
          "cls": "vision_head",
          "params": {
              "image_token_embed": 32,
              "image_token_size": 64,
              "n_embed": 32,
          },
      },
      "language_config": {
          "model_type": "llama",
          "hidden_size": 32,
          "intermediate_size": 64,
          "num_hidden_layers": 1,
          "num_attention_heads": 2,
          "num_key_value_heads": 2,
          "vocab_size": 64,
          "max_position_embeddings": max_position_embeddings,
          "rms_norm_eps": 1e-6,
          "rope_theta": 10000.0,
          "bos_token_id": 1,
          "eos_token_id": 2,
          "tie_word_embeddings": False,
      },
  }


def write_tiny_config_and_tokenizer(
    model_dir: str,
    *,
    include_e2e_tokens: bool = False,
    max_position_embeddings: int = 128,
) -> None:
  """Writes a tiny Janus-Pro `config.json` and `tokenizer.json`."""
  os.makedirs(model_dir, exist_ok=True)
  with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as f:
    json.dump(
        tiny_janus_pro_config_dict(
            max_position_embeddings=max_position_embeddings
        ),
        f,
    )
  if include_e2e_tokens:
    omni_testing.write_tiny_wordlevel_tokenizer(
        model_dir,
        vocab_size=64,
        base_tokens=dict(_E2E_BASE_TOKENS),
        special_tokens=_E2E_SPECIAL_TOKENS,
        unk_token="<｜▁pad▁｜>",
    )
  else:
    omni_testing.write_tiny_wordlevel_tokenizer(
        model_dir,
        vocab_size=64,
        base_tokens={"<unk>": 0, "<bos>": 1, "<eos>": 2, "hello": 3},
        special_tokens=(),
        unk_token="<unk>",
    )


def build_tiny_checkpoint_tensors(
    *, deterministic_e2e: bool = False
) -> dict[str, torch.Tensor]:
  """Builds a complete synthetic checkpoint tensor dict for tiny Janus-Pro."""
  torch.manual_seed(42)
  scale = 0.01 if deterministic_e2e else 0.1
  llm_scale = 0.005 if deterministic_e2e else 0.1
  vq_scale = 0.005 if deterministic_e2e else 0.1
  bias_scale = 0.0 if deterministic_e2e else 0.1

  def _bias(size: int) -> torch.Tensor:
    if bias_scale == 0.0:
      return torch.zeros(size)
    return torch.randn(size) * bias_scale

  vt = "vision_model.vision_tower"
  tensors: dict[str, torch.Tensor] = {
      f"{vt}.patch_embed.proj.weight": torch.randn(32, 3, 16, 16) * scale,
      f"{vt}.patch_embed.proj.bias": _bias(32),
      f"{vt}.pos_embed": torch.randn(1, 4, 32) * scale,
      f"{vt}.blocks.0.norm1.weight": torch.ones(32),
      f"{vt}.blocks.0.norm1.bias": torch.zeros(32),
      f"{vt}.blocks.0.attn.qkv.weight": torch.randn(96, 32) * scale,
      f"{vt}.blocks.0.attn.qkv.bias": _bias(96),
      f"{vt}.blocks.0.attn.proj.weight": torch.randn(32, 32) * scale,
      f"{vt}.blocks.0.attn.proj.bias": _bias(32),
      f"{vt}.blocks.0.norm2.weight": torch.ones(32),
      f"{vt}.blocks.0.norm2.bias": torch.zeros(32),
      f"{vt}.blocks.0.mlp.fc1.weight": torch.randn(64, 32) * scale,
      f"{vt}.blocks.0.mlp.fc1.bias": _bias(64),
      f"{vt}.blocks.0.mlp.fc2.weight": torch.randn(32, 64) * scale,
      f"{vt}.blocks.0.mlp.fc2.bias": _bias(32),
      f"{vt}.norm.weight": torch.ones(32),
      f"{vt}.norm.bias": torch.zeros(32),
      "aligner.layers.0.weight": torch.randn(32, 32) * scale,
      "aligner.layers.0.bias": _bias(32),
      "aligner.layers.2.weight": torch.randn(32, 32) * scale,
      "aligner.layers.2.bias": _bias(32),
      "gen_embed.weight": torch.randn(64, 8) * scale,
      "gen_aligner.layers.0.weight": torch.randn(32, 8) * scale,
      "gen_aligner.layers.0.bias": _bias(32),
      "gen_aligner.layers.2.weight": torch.randn(32, 32) * scale,
      "gen_aligner.layers.2.bias": _bias(32),
      "gen_head.output_mlp_projector.weight": torch.randn(32, 32) * scale,
      "gen_head.output_mlp_projector.bias": _bias(32),
      "gen_head.vision_head.weight": torch.randn(64, 32) * scale,
      "gen_head.vision_head.bias": (
          torch.full((64,), -5.0) if deterministic_e2e else _bias(64)
      ),
      "language_model.model.embed_tokens.weight": torch.randn(64, 32) * scale,
      "language_model.model.layers.0.input_layernorm.weight": torch.ones(32),
      "language_model.model.layers.0.self_attn.q_proj.weight": (
          torch.randn(32, 32) * llm_scale
      ),
      "language_model.model.layers.0.self_attn.k_proj.weight": (
          torch.randn(32, 32) * llm_scale
      ),
      "language_model.model.layers.0.self_attn.v_proj.weight": (
          torch.randn(32, 32) * llm_scale
      ),
      "language_model.model.layers.0.self_attn.o_proj.weight": (
          torch.randn(32, 32) * llm_scale
      ),
      "language_model.model.layers.0.post_attention_layernorm.weight": (
          torch.ones(32)
      ),
      "language_model.model.layers.0.mlp.gate_proj.weight": (
          torch.randn(64, 32) * llm_scale
      ),
      "language_model.model.layers.0.mlp.up_proj.weight": (
          torch.randn(64, 32) * llm_scale
      ),
      "language_model.model.layers.0.mlp.down_proj.weight": (
          torch.randn(32, 64) * llm_scale
      ),
      "language_model.model.norm.weight": torch.ones(32),
      "language_model.lm_head.weight": torch.randn(64, 32) * scale,
  }

  if deterministic_e2e:
    # Bias text embeddings & lm_head so greedy decode predicts token 3 ("Hello")
    # rather than EOS (2), and gen_head selects VQ codebook index 7.
    tensors["language_model.model.embed_tokens.weight"][:, 0] = 1.0
    tensors["language_model.lm_head.weight"][3, 0] = 5.0
    tensors["language_model.lm_head.weight"][2, 0] = -5.0
    tensors["gen_head.vision_head.bias"][7] = 10.0

  gv = "gen_vision_model"
  base_ch = 32
  top_ch = base_ch * 4
  tensors[f"{gv}.quantize.embedding.weight"] = torch.randn(64, 8) * scale
  tensors[f"{gv}.post_quant_conv.weight"] = torch.randn(8, 8, 1, 1) * scale
  tensors[f"{gv}.post_quant_conv.bias"] = torch.zeros(8)
  tensors[f"{gv}.decoder.conv_in.weight"] = torch.randn(top_ch, 8, 3, 3) * scale
  tensors[f"{gv}.decoder.conv_in.bias"] = torch.zeros(top_ch)

  def _add_res(prefix: str, in_ch: int, out_ch: int) -> None:
    tensors[f"{prefix}.norm1.weight"] = torch.ones(in_ch)
    tensors[f"{prefix}.norm1.bias"] = torch.zeros(in_ch)
    tensors[f"{prefix}.conv1.weight"] = (
        torch.randn(out_ch, in_ch, 3, 3) * vq_scale
    )
    tensors[f"{prefix}.conv1.bias"] = torch.zeros(out_ch)
    tensors[f"{prefix}.norm2.weight"] = torch.ones(out_ch)
    tensors[f"{prefix}.norm2.bias"] = torch.zeros(out_ch)
    tensors[f"{prefix}.conv2.weight"] = (
        torch.randn(out_ch, out_ch, 3, 3) * vq_scale
    )
    tensors[f"{prefix}.conv2.bias"] = torch.zeros(out_ch)
    if in_ch != out_ch:
      tensors[f"{prefix}.nin_shortcut.weight"] = (
          torch.randn(out_ch, in_ch, 1, 1) * vq_scale
      )
      tensors[f"{prefix}.nin_shortcut.bias"] = torch.zeros(out_ch)

  def _add_attn(prefix: str, ch: int) -> None:
    tensors[f"{prefix}.norm.weight"] = torch.ones(ch)
    tensors[f"{prefix}.norm.bias"] = torch.zeros(ch)
    for proj in ("q", "k", "v", "proj_out"):
      tensors[f"{prefix}.{proj}.weight"] = torch.randn(ch, ch, 1, 1) * vq_scale
      tensors[f"{prefix}.{proj}.bias"] = torch.zeros(ch)

  _add_res(f"{gv}.decoder.mid.0", top_ch, top_ch)
  _add_attn(f"{gv}.decoder.mid.1", top_ch)
  _add_res(f"{gv}.decoder.mid.2", top_ch, top_ch)

  ch_mult = (1, 1, 2, 2, 4)
  block_in = top_ch
  for level_idx, mult in enumerate(reversed(ch_mult)):
    block_out = base_ch * mult
    lp = f"{gv}.decoder.conv_blocks.{level_idx}"
    for r_idx in range(2):
      _add_res(
          f"{lp}.res.{r_idx}",
          block_in if r_idx == 0 else block_out,
          block_out,
      )
    if level_idx == 0:
      for a_idx in range(2):
        _add_attn(f"{lp}.attn.{a_idx}", block_out)
    if level_idx < len(ch_mult) - 1:
      tensors[f"{lp}.upsample.conv.weight"] = (
          torch.randn(block_out, block_out, 3, 3) * vq_scale
      )
      tensors[f"{lp}.upsample.conv.bias"] = torch.zeros(block_out)
    block_in = block_out

  tensors[f"{gv}.decoder.norm_out.weight"] = torch.ones(base_ch)
  tensors[f"{gv}.decoder.norm_out.bias"] = torch.zeros(base_ch)
  out_scale = 0.001 if deterministic_e2e else 0.1
  tensors[f"{gv}.decoder.conv_out.weight"] = (
      torch.randn(3, base_ch, 3, 3) * out_scale
  )
  tensors[f"{gv}.decoder.conv_out.bias"] = (
      torch.tensor([1.0, 0.0, -1.0], dtype=torch.float32)
      if deterministic_e2e
      else torch.zeros(3)
  )
  return tensors


def write_tiny_checkpoint(
    model_dir: str,
    *,
    deterministic_e2e: bool = False,
    max_position_embeddings: int = 128,
) -> dict[str, torch.Tensor]:
  """Writes a complete tiny Janus-Pro safetensors checkpoint and tokenizer."""
  write_tiny_config_and_tokenizer(
      model_dir,
      include_e2e_tokens=deterministic_e2e,
      max_position_embeddings=max_position_embeddings,
  )
  tensors = build_tiny_checkpoint_tensors(deterministic_e2e=deterministic_e2e)
  safetensors.torch.save_file(
      tensors, os.path.join(model_dir, "model.safetensors")
  )
  return tensors
