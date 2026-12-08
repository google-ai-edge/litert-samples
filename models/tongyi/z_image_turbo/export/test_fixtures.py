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
"""Shared tiny checkpoint and tokenizer fixtures for Z-Image-Turbo tests."""

from __future__ import annotations

import json
import os
from typing import Any

from litert_torch.generative.export_hf.model_ext import omni_testing
import safetensors.torch
import torch
import transformers

from models.tongyi.z_image_turbo.export import modeling

_TOKENIZER_BASE_TOKENS: tuple[tuple[str, int], ...] = (
    ('<|endoftext|>', 0),
    ('<|im_start|>', 1),
    ('<|im_end|>', 2),
    ('\n', 3),
    ('assistant', 4),
    ('user', 5),
    ('a', 6),
    ('red', 7),
    ('fox', 8),
    ('in', 9),
    ('snow', 10),
    ('cat', 11),
)

_TOKENIZER_SPECIAL_TOKENS: tuple[str, ...] = (
    '<|endoftext|>',
    '<|im_start|>',
    '<|im_end|>',
    '\n',
)


def tiny_qwen_cfg_dict() -> dict[str, Any]:
  """Returns a tiny Qwen3 text encoder config dictionary."""
  return {
      'model_type': 'qwen3',
      'vocab_size': 64,
      'hidden_size': 32,
      'intermediate_size': 64,
      'num_hidden_layers': 3,
      'num_attention_heads': 4,
      'num_key_value_heads': 2,
      'head_dim': 8,
      'tie_word_embeddings': False,
  }


def tiny_dit_cfg_dict() -> dict[str, Any]:
  """Returns a tiny Z-Image S3-DiT config dictionary."""
  return {
      'all_patch_size': [2],
      'all_f_patch_size': [1],
      'in_channels': 4,
      'dim': 24,
      'n_layers': 6,
      'n_refiner_layers': 1,
      'n_heads': 2,
      'n_kv_heads': 2,
      'norm_eps': 1e-5,
      'qk_norm': True,
      'cap_feat_dim': 32,
      'rope_theta': 256.0,
      't_scale': 1000.0,
      'axes_dims': [4, 4, 4],
      'axes_lens': [64, 32, 32],
  }


def tiny_vae_cfg_dict() -> dict[str, Any]:
  """Returns a tiny Z-Image AutoencoderKL config dictionary."""
  return {
      'in_channels': 3,
      'out_channels': 3,
      'down_block_types': [
          'DownEncoderBlock2D',
          'DownEncoderBlock2D',
          'DownEncoderBlock2D',
          'DownEncoderBlock2D',
      ],
      'up_block_types': [
          'UpDecoderBlock2D',
          'UpDecoderBlock2D',
          'UpDecoderBlock2D',
          'UpDecoderBlock2D',
      ],
      'block_out_channels': [8, 16, 32, 32],
      'layers_per_block': 1,
      'latent_channels': 4,
      'norm_num_groups': 4,
      'scaling_factor': 0.3611,
      'shift_factor': 0.1159,
      'use_quant_conv': False,
      'use_post_quant_conv': False,
  }


def write_tiny_wordlevel_tokenizer(
    tokenizer_dir: str,
    *,
    vocab_size: int = 64,
) -> None:
  """Writes a minimal WordLevel tokenizer with Qwen3 framing tokens."""
  os.makedirs(tokenizer_dir, exist_ok=True)
  with open(
      os.path.join(tokenizer_dir, 'tokenizer_config.json'),
      'w',
      encoding='utf-8',
  ) as f:
    json.dump({'tokenizer_class': 'PreTrainedTokenizerFast'}, f)
  omni_testing.write_tiny_wordlevel_tokenizer(
      tokenizer_dir,
      vocab_size=vocab_size,
      base_tokens=dict(_TOKENIZER_BASE_TOKENS),
      special_tokens=_TOKENIZER_SPECIAL_TOKENS,
      unk_token='<|endoftext|>',
  )


def _init_small_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
  """Returns a deterministic small-magnitude float32 state_dict for E2E runs."""
  sd: dict[str, torch.Tensor] = {}
  for key, val in module.state_dict().items():
    if (
        key.endswith('norm.weight')
        or key.endswith('norm1.weight')
        or key.endswith('norm2.weight')
        or key.endswith('norm_q.weight')
        or key.endswith('norm_k.weight')
        or key.endswith('norm_out.weight')
        or key.endswith('cap_embedder.0.weight')
    ):
      sd[key] = torch.ones_like(val, dtype=torch.float32)
    elif key.endswith('.bias'):
      sd[key] = torch.zeros_like(val, dtype=torch.float32)
    else:
      sd[key] = torch.randn_like(val, dtype=torch.float32) * 0.02
  return sd


def write_split_checkpoint(
    model_dir: str,
    *,
    deterministic_e2e: bool = False,
) -> tuple[
    transformers.Qwen3ForCausalLM,
    modeling.ZImageTransformer2DModel,
    modeling.ZImageAutoencoderKL,
]:
  """Writes a valid Diffusers split-directory Z-Image-Turbo checkpoint."""
  for sub in ('tokenizer', 'text_encoder', 'transformer', 'vae', 'scheduler'):
    os.makedirs(os.path.join(model_dir, sub), exist_ok=True)
  with open(
      os.path.join(model_dir, 'model_index.json'), 'w', encoding='utf-8'
  ) as f:
    json.dump({'_class_name': 'ZImagePipeline'}, f)
  with open(
      os.path.join(model_dir, 'scheduler', 'scheduler_config.json'),
      'w',
      encoding='utf-8',
  ) as f:
    json.dump({'shift': 3.0, 'use_dynamic_shifting': False}, f)
  write_tiny_wordlevel_tokenizer(os.path.join(model_dir, 'tokenizer'))

  torch.manual_seed(42 if deterministic_e2e else 0)
  qwen_cfg_dict = tiny_qwen_cfg_dict()
  with open(
      os.path.join(model_dir, 'text_encoder', 'config.json'),
      'w',
      encoding='utf-8',
  ) as f:
    json.dump(qwen_cfg_dict, f)
  qwen_cfg = transformers.Qwen3Config(
      **{k: v for k, v in qwen_cfg_dict.items() if k != 'model_type'}
  )
  qwen_lm = transformers.Qwen3ForCausalLM(qwen_cfg).eval()
  te_sd = (
      _init_small_state_dict(qwen_lm)
      if deterministic_e2e
      else {k: v.contiguous() for k, v in qwen_lm.state_dict().items()}
  )
  safetensors.torch.save_file(
      te_sd,
      os.path.join(model_dir, 'text_encoder', 'model.safetensors'),
  )

  dit_cfg_dict = tiny_dit_cfg_dict()
  with open(
      os.path.join(model_dir, 'transformer', 'config.json'),
      'w',
      encoding='utf-8',
  ) as f:
    json.dump(dit_cfg_dict, f)
  dit = modeling.ZImageTransformer2DModel(**dit_cfg_dict).eval()
  dit_sd = (
      _init_small_state_dict(dit)
      if deterministic_e2e
      else {k: v.contiguous() for k, v in dit.state_dict().items()}
  )
  safetensors.torch.save_file(
      dit_sd,
      os.path.join(
          model_dir, 'transformer', 'diffusion_pytorch_model.safetensors'
      ),
  )

  vae_cfg_dict = tiny_vae_cfg_dict()
  with open(
      os.path.join(model_dir, 'vae', 'config.json'), 'w', encoding='utf-8'
  ) as f:
    json.dump(vae_cfg_dict, f)
  vae = modeling.ZImageAutoencoderKL(**vae_cfg_dict).eval()
  vae_sd = (
      _init_small_state_dict(vae)
      if deterministic_e2e
      else {k: v.contiguous() for k, v in vae.state_dict().items()}
  )
  if deterministic_e2e:
    # Bias decoder output so generated PNG pixels are non-zero.
    vae_sd['decoder.conv_out.bias'] = torch.tensor(
        [0.25, -0.1, 0.5], dtype=torch.float32
    )
  safetensors.torch.save_file(
      vae_sd,
      os.path.join(model_dir, 'vae', 'diffusion_pytorch_model.safetensors'),
  )
  return qwen_lm, dit, vae
