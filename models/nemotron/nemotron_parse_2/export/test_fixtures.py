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
"""Shared synthetic checkpoint fixtures for Nemotron-Parse-2.0 tests."""

from __future__ import annotations

import json
import os
from typing import Any

from litert_torch.generative.export_hf.model_ext import omni_testing
import safetensors.torch
import torch

from models.nemotron.nemotron_parse_2.export import modules


def make_tiny_arch(
    *,
    image_height: int = 32,
    image_width: int = 64,
    vision_num_layers: int = 2,
    vision_split_layer: int = 1,
    vision_query_block_size: int = 4,
    decoder_num_layers: int = 2,
    max_cache_length: int = 12,
    max_new_tokens: int = 8,
) -> modules.NemotronParse2ArchConfig:
  """Constructs a small deterministic architecture config for fast tests."""
  return modules.NemotronParse2ArchConfig(
      image_height=image_height,
      image_width=image_width,
      patch_size=8,
      vision_embed_dim=24,
      vision_num_heads=4,
      vision_num_layers=vision_num_layers,
      vision_mlp_dim=48,
      vision_num_cls_tokens=4,
      vision_num_registers=4,
      vision_pos_embed_size=8,
      vision_summary_idxs=(0, 1, 2),
      vision_split_layer=vision_split_layer,
      vision_query_block_size=vision_query_block_size,
      hidden_size=16,
      decoder_num_layers=decoder_num_layers,
      decoder_num_heads=4,
      decoder_head_dim=4,
      decoder_ffn_dim=32,
      vocab_size=40,
      max_cache_length=max_cache_length,
      max_new_tokens=max_new_tokens,
  )


def build_synthetic_tensors(
    arch: modules.NemotronParse2ArchConfig,
    seed: int = 17,
    *,
    weight_scale: float = 0.05,
    zero_biases: bool = False,
    bias_for_e2e_decode: bool = False,
) -> dict[str, torch.Tensor]:
  """Generates realistic non-zero checkpoint tensors matching real HF keys."""
  gen = torch.Generator().manual_seed(seed)

  def randn(*shape: int, scale: float = weight_scale) -> torch.Tensor:
    return torch.randn(shape, generator=gen, dtype=torch.float32) * scale

  def bias_tensor(*shape: int) -> torch.Tensor:
    return torch.zeros(shape) if zero_biases else randn(*shape)

  pg = 'encoder.model_encoder.radio_model.model.patch_generator'
  v_dim = arch.vision_embed_dim
  h_dim = arch.hidden_size
  tensors: dict[str, torch.Tensor] = {
      f'{pg}.embedder.weight': randn(v_dim, 3 * arch.patch_size**2),
      f'{pg}.pos_embed': randn(1, arch.vision_pos_embed_size**2, v_dim),
      f'{pg}.cls_token.token': randn(arch.num_skip_tokens, v_dim),
      'encoder.model_encoder.radio_model.summary_idxs': torch.tensor(
          list(arch.vision_summary_idxs), dtype=torch.int64
      ),
      'encoder.model_encoder.radio_model.input_conditioner.norm_mean': (
          torch.tensor([0.48145466, 0.4578275, 0.40821073]).reshape(3, 1, 1)
      ),
      'encoder.model_encoder.radio_model.input_conditioner.norm_std': (
          torch.tensor([0.26862954, 0.26130258, 0.27577711]).reshape(3, 1, 1)
      ),
      'encoder.conv1.weight': randn(h_dim, v_dim, 1),
      'encoder.conv1.bias': bias_tensor(h_dim),
      'encoder.layer_norm1.weight': (
          torch.ones(h_dim)
          if zero_biases
          else torch.ones(h_dim) + randn(h_dim, scale=0.02)
      ),
      'encoder.layer_norm1.bias': bias_tensor(h_dim),
      'encoder.conv2.weight': randn(h_dim, h_dim, 1, 4),
      'encoder.layer_norm2.weight': (
          torch.ones(h_dim)
          if zero_biases
          else torch.ones(h_dim) + randn(h_dim, scale=0.02)
      ),
      'encoder.layer_norm2.bias': bias_tensor(h_dim),
      'encoder.sum_proj.weight': randn(
          h_dim, len(arch.vision_summary_idxs) * v_dim
      ),
      'encoder.sum_proj.bias': bias_tensor(h_dim),
      'encoder.layer_norm3.weight': (
          torch.ones(h_dim)
          if zero_biases
          else torch.ones(h_dim) + randn(h_dim, scale=0.02)
      ),
      'encoder.layer_norm3.bias': bias_tensor(h_dim),
      'decoder.embed_tokens.weight': randn(
          arch.vocab_size,
          h_dim,
          scale=0.15 if bias_for_e2e_decode else 0.1,
      ),
      'decoder.layernorm_embedding.weight': torch.ones(h_dim),
      'decoder.layernorm_embedding.bias': bias_tensor(h_dim),
      'decoder.layer_norm.weight': torch.ones(h_dim),
      'decoder.layer_norm.bias': bias_tensor(h_dim),
  }

  v_prefix = 'encoder.model_encoder.radio_model.model.blocks'
  for i in range(arch.vision_num_layers):
    tensors[f'{v_prefix}.{i}.norm1.weight'] = torch.ones(v_dim)
    tensors[f'{v_prefix}.{i}.norm1.bias'] = bias_tensor(v_dim)
    tensors[f'{v_prefix}.{i}.attn.qkv.weight'] = randn(3 * v_dim, v_dim)
    tensors[f'{v_prefix}.{i}.attn.qkv.bias'] = bias_tensor(3 * v_dim)
    tensors[f'{v_prefix}.{i}.attn.proj.weight'] = randn(v_dim, v_dim)
    tensors[f'{v_prefix}.{i}.attn.proj.bias'] = bias_tensor(v_dim)
    tensors[f'{v_prefix}.{i}.norm2.weight'] = torch.ones(v_dim)
    tensors[f'{v_prefix}.{i}.norm2.bias'] = bias_tensor(v_dim)
    tensors[f'{v_prefix}.{i}.mlp.fc1.weight'] = randn(
        arch.vision_mlp_dim, v_dim
    )
    tensors[f'{v_prefix}.{i}.mlp.fc1.bias'] = bias_tensor(arch.vision_mlp_dim)
    tensors[f'{v_prefix}.{i}.mlp.fc2.weight'] = randn(
        v_dim, arch.vision_mlp_dim
    )
    tensors[f'{v_prefix}.{i}.mlp.fc2.bias'] = bias_tensor(v_dim)

  for i in range(arch.decoder_num_layers):
    base = f'decoder.layers.{i}'
    for ln in (
        'self_attn_layer_norm',
        'encoder_attn_layer_norm',
        'final_layer_norm',
    ):
      tensors[f'{base}.{ln}.weight'] = torch.ones(h_dim)
      tensors[f'{base}.{ln}.bias'] = bias_tensor(h_dim)
    for attn in ('self_attn', 'encoder_attn'):
      for proj in ('q_proj', 'k_proj', 'v_proj', 'out_proj'):
        tensors[f'{base}.{attn}.{proj}.weight'] = randn(h_dim, h_dim)
        tensors[f'{base}.{attn}.{proj}.bias'] = bias_tensor(h_dim)
    tensors[f'{base}.fc1.weight'] = randn(arch.decoder_ffn_dim, h_dim)
    tensors[f'{base}.fc1.bias'] = bias_tensor(arch.decoder_ffn_dim)
    tensors[f'{base}.fc2.weight'] = randn(h_dim, arch.decoder_ffn_dim)
    tensors[f'{base}.fc2.bias'] = bias_tensor(h_dim)

  if bias_for_e2e_decode:
    # Keep special tokens (0..8, including EOS=2) smaller in norm than content
    # tokens (9..39) so greedy decoding emits non-special tokens without biases.
    tensors['decoder.embed_tokens.weight'][:9] *= 0.05
  return tensors


def write_synthetic_checkpoint(
    model_dir: str,
    arch: modules.NemotronParse2ArchConfig,
    *,
    sharded: bool = False,
    fixed_padding_len: int = 9000,
    extra_keys: dict[str, torch.Tensor] | None = None,
    omit_keys: set[str] | None = None,
    seed: int = 17,
    weight_scale: float = 0.05,
    zero_biases: bool = False,
    bias_for_e2e_decode: bool = False,
    write_extra_aux_file: bool = True,
) -> dict[str, torch.Tensor]:
  """Writes `config.json`, `tokenizer.json`, and safetensors to `model_dir`."""
  os.makedirs(model_dir, exist_ok=True)
  cfg: dict[str, Any] = {
      'architectures': ['NemotronParseForConditionalGeneration'],
      'model_type': 'nemotron_parse',
      'bos_token_id': arch.bos_token_id,
      'pad_token_id': arch.pad_token_id,
      'eos_token_id': arch.eos_token_id,
      'decoder_start_token_id': arch.eos_token_id,
      'image_size': [arch.image_height, arch.image_width],
      'tie_word_embeddings': True,
      'vocab_size': arch.vocab_size,
      'encoder': {
          'patch_size': arch.patch_size,
          'embed_dim': arch.vision_embed_dim,
          'num_heads': arch.vision_num_heads,
          'num_hidden_layers': arch.vision_num_layers,
          'mlp_dim': arch.vision_mlp_dim,
          'processor_normalizes': True,
      },
      'decoder': {
          'model_type': 'nemotron_parse_text',
          'd_model': arch.hidden_size,
          'hidden_size': arch.hidden_size,
          'decoder_layers': arch.decoder_num_layers,
          'decoder_attention_heads': arch.decoder_num_heads,
          'decoder_ffn_dim': arch.decoder_ffn_dim,
          'vocab_size': arch.vocab_size,
          'scale_embedding': arch.scale_embedding,
          'bos_token_id': arch.bos_token_id,
          'pad_token_id': arch.pad_token_id,
          'eos_token_id': arch.eos_token_id,
          'tie_word_embeddings': True,
      },
  }
  with open(os.path.join(model_dir, 'config.json'), 'w', encoding='utf-8') as f:
    json.dump(cfg, f)
  with open(
      os.path.join(model_dir, 'generation_config.json'), 'w', encoding='utf-8'
  ) as f:
    json.dump({'repetition_penalty': arch.repetition_penalty}, f)

  base_tokens = {
      '<s>': 0,
      '<pad>': 1,
      '</s>': 2,
      '<unk>': 3,
      '<output_markdown>': 4,
      '<predict_bbox>': 5,
      '<predict_classes>': 6,
      '<predict_no_text_in_pic>': 7,
      '<output_plain>': 8,
      '<x_0.10>': 9,
      '<y_0.20>': 10,
      '<class_Text>': 11,
      'Invoice': 12,
      'Total': 13,
  }
  special_tokens = [tok for tok, tid in base_tokens.items() if tid <= 8]
  tok_path = omni_testing.write_tiny_wordlevel_tokenizer(
      model_dir,
      vocab_size=arch.vocab_size,
      base_tokens=base_tokens,
      special_tokens=special_tokens,
      unk_token='<unk>',
  )
  with open(tok_path, 'r', encoding='utf-8') as f:
    tok_json = json.load(f)
  for tid, content in (
      (9, '<x_0.10>'),
      (10, '<y_0.20>'),
      (11, '<class_Text>'),
  ):
    tok_json['added_tokens'].append({
        'id': tid,
        'content': content,
        'single_word': False,
        'lstrip': False,
        'rstrip': False,
        'normalized': False,
        'special': False,
    })
  if fixed_padding_len > 0:
    tok_json['padding'] = {
        'strategy': {'Fixed': fixed_padding_len},
        'direction': 'Right',
        'pad_id': 1,
        'pad_type_id': 0,
        'pad_token': '<pad>',
    }
  with open(tok_path, 'w', encoding='utf-8') as f:
    json.dump(tok_json, f)

  tensors = build_synthetic_tensors(
      arch,
      seed=seed,
      weight_scale=weight_scale,
      zero_biases=zero_biases,
      bias_for_e2e_decode=bias_for_e2e_decode,
  )
  if omit_keys:
    for k in omit_keys:
      tensors.pop(k, None)
  if extra_keys:
    tensors.update(extra_keys)

  if sharded:
    keys = sorted(tensors.keys())
    mid = len(keys) // 2
    s1 = {k: tensors[k] for k in keys[:mid]}
    s2 = {k: tensors[k] for k in keys[mid:]}
    safetensors.torch.save_file(
        s1, os.path.join(model_dir, 'model-00001-of-00002.safetensors')
    )
    safetensors.torch.save_file(
        s2, os.path.join(model_dir, 'model-00002-of-00002.safetensors')
    )
    weight_map = {
        **{k: 'model-00001-of-00002.safetensors' for k in s1},
        **{k: 'model-00002-of-00002.safetensors' for k in s2},
    }
    with open(
        os.path.join(model_dir, 'model.safetensors.index.json'),
        'w',
        encoding='utf-8',
    ) as f:
      json.dump({'metadata': {}, 'weight_map': weight_map}, f)
  else:
    safetensors.torch.save_file(
        tensors, os.path.join(model_dir, 'model.safetensors')
    )
  if write_extra_aux_file:
    # Training-only auxiliary file must be ignored by `verify_checkpoint_keys`.
    safetensors.torch.save_file(
        {'decoder.extra_heads.0.weight': torch.zeros(4, 4)},
        os.path.join(model_dir, 'auxiliary_prediction_heads.safetensors.extra'),
    )
  return tensors
