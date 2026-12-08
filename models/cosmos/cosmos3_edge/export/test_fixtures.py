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
"""Shared synthetic checkpoint fixtures for Cosmos3-Edge unit and E2E tests."""

from __future__ import annotations

import json
import os

from litert_torch.generative.export_hf.model_ext import omni_testing
import safetensors.torch
import torch

from models.cosmos.cosmos3_edge.export import modules


def make_tiny_config(*, gen_seq_len: int = 16) -> modules.Cosmos3EdgeConfig:
  """Returns a tiny Cosmos3-Edge config with non-trivial GQA/M-RoPE/VAE dims."""
  return modules.Cosmos3EdgeConfig(
      hidden_size=32,
      intermediate_size=64,
      num_hidden_layers=2,
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=8,
      vocab_size=64,
      rms_norm_eps=1e-5,
      rope_theta=10000.0,
      mrope_section=(2, 1, 1),
      temporal_modality_margin=15000,
      use_und_k_norm_for_gen=True,
      vision_hidden_size=16,
      vision_intermediate_size=32,
      vision_num_layers=1,
      vision_num_heads=2,
      vision_patch_size=8,
      vision_num_patches=16,
      vision_layer_norm_eps=1e-6,
      spatial_merge_size=2,
      projector_hidden_size=32,
      vision_image_size=32,
      gen_image_size=32,
      gen_seq_len=gen_seq_len,
      latent_channels=4,
      latent_patch_size=2,
      vae_scale_factor_spatial=8,
      vae_decoder_base_dim=8,
      vae_dim_mult=(1, 2, 2),
      vae_num_res_blocks=1,
      vae_temperal_downsample=(False, True),
      vae_patch_size=2,
      vae_out_channels=12,
      vae_is_residual=True,
      vae_latents_mean=(0.1, -0.1, 0.05, -0.05),
      vae_latents_std=(0.5, 0.8, 1.1, 0.7),
      default_steps=2,
      cfg_weight=3.0,
      use_karras_sigmas=True,
      flow_shift=1.0,
      sigma_min=0.147,
      sigma_max=200.0,
      num_train_timesteps=1000,
      timestep_scale=0.001,
      time_embed_channels=256,
      action_gen=True,
  )


def write_tiny_tokenizer_json(model_dir: str, vocab_size: int = 64) -> str:
  """Writes a minimal HF WordLevel `tokenizer.json` with Cosmos3 special IDs."""
  base_tokens = {
      '<unk>': 0,
      '<s>': 1,
      'system': 2,
      'user': 3,
      'assistant': 4,
      '\n': 5,
      'hello': 6,
      'world': 7,
      'ok': 8,
      'scene': 9,
      '<|im_start|>': 10,
      '<|im_end|>': 11,
      '<think>': 12,
      '</think>': 13,
      'This': 14,
      'image': 15,
      'is': 16,
      'of': 17,
      '<|video_pad|>': 18,
      '<|image_pad|>': 19,
      '<|vision_start|>': 20,
      '<|vision_end|>': 21,
  }
  return omni_testing.write_tiny_wordlevel_tokenizer(
      model_dir,
      vocab_size=vocab_size,
      base_tokens=base_tokens,
      unk_token='<unk>',
  )


def build_synthetic_state_dicts(
    cfg: modules.Cosmos3EdgeConfig,
    seed: int = 0,
    *,
    weight_scale: float = 0.05,
    e2e_bias: bool = False,
) -> tuple[
    dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]
]:
  """Creates deterministic `(vision, transformer, vae)` checkpoint dicts."""
  gen = torch.Generator().manual_seed(seed)

  def _randn(*shape: int) -> torch.Tensor:
    return torch.randn(shape, generator=gen, dtype=torch.float32) * weight_scale

  # Vision tensors (prefixed `model.visual.*` and `model.projector.*`).
  v_mod = modules.Cosmos3EdgeVisionEncoder(cfg)
  vis_sd = {f'model.{n}': _randn(*p.shape) for n, p in v_mod.named_parameters()}
  vis_sd['model.visual.embeddings.position_embedding.weight'] = _randn(
      cfg.vision_num_patches, cfg.vision_hidden_size
  )

  # Transformer tensors (understanding + generation + 5 action keys).
  emb_mod = modules.Cosmos3EdgeTextEmbedder(cfg.vocab_size, cfg.hidden_size)
  und_mod = modules.Cosmos3EdgeUndBackbone(cfg)
  gen_mod = modules.Cosmos3EdgeGenDiT(cfg)
  tx_sd: dict[str, torch.Tensor] = {}
  for mod in (emb_mod, und_mod, gen_mod):
    for name, param in mod.named_parameters():
      if name not in tx_sd:
        tx_sd[name] = _randn(*param.shape)
  if e2e_bias:
    # Steer lm_head row 6 ("hello") strongly so greedy Mode A decode emits
    # real non-empty text within max_new_tokens.
    tx_sd['lm_head.weight'][6] = torch.full((cfg.hidden_size,), 0.5)
  if cfg.action_gen:
    tx_sd['action_modality_embed'] = _randn(cfg.hidden_size)
    tx_sd['action_proj_in.fc.weight'] = _randn(2, 16)
    tx_sd['action_proj_in.bias.weight'] = _randn(2, cfg.hidden_size)
    tx_sd['action_proj_out.fc.weight'] = _randn(2, 16)
    tx_sd['action_proj_out.bias.weight'] = _randn(2, 4)

  # VAE tensors (5D causal 3D conv kernels + 4D gammas + encoder + time_conv).
  vae_mod = modules.Cosmos3EdgeWanVaeDecoder2D(cfg)
  vae_sd: dict[str, torch.Tensor] = {}
  for name, param in vae_mod.named_parameters():
    if name.endswith('.gamma'):
      if 'attentions' in name:
        vae_sd[name] = _randn(param.shape[1], 1, 1) + 1.0
      else:
        vae_sd[name] = _randn(param.shape[1], 1, 1, 1) + 1.0
    elif name.endswith('.weight') and param.ndim == 4:
      if param.shape[2] == 3 and 'upsampler.resample' not in name:
        vae_sd[name] = _randn(
            param.shape[0], param.shape[1], 3, param.shape[2], param.shape[3]
        )
      elif param.shape[2] == 1 and (
          'post_quant_conv' in name or 'conv_shortcut' in name
      ):
        vae_sd[name] = _randn(param.shape[0], param.shape[1], 1, 1, 1)
      else:
        vae_sd[name] = _randn(*param.shape)
    else:
      vae_sd[name] = _randn(*param.shape)
  if e2e_bias:
    vae_sd['decoder.conv_out.bias'] = torch.linspace(
        -0.4, 0.5, cfg.vae_out_channels
    )
  vae_sd['encoder.conv_in.weight'] = _randn(8, 12, 3, 3, 3)
  vae_sd['quant_conv.weight'] = _randn(8, 8, 1, 1, 1)
  dim_mult = list(cfg.vae_dim_mult)
  dims = [cfg.vae_decoder_base_dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
  temperal_upsample = list(cfg.vae_temperal_downsample)[::-1]
  for i, out_dim in enumerate(dims[1:]):
    if i != len(dim_mult) - 1 and temperal_upsample[i]:
      vae_sd[f'decoder.up_blocks.{i}.upsampler.time_conv.weight'] = _randn(
          out_dim * 2, out_dim, 3, 1, 1
      )
      vae_sd[f'decoder.up_blocks.{i}.upsampler.time_conv.bias'] = _randn(
          out_dim * 2
      )

  return vis_sd, tx_sd, vae_sd


def write_tiny_checkpoint(
    model_dir: str,
    cfg: modules.Cosmos3EdgeConfig,
    *,
    split_dirs: bool = True,
    seed: int = 0,
    weight_scale: float = 0.05,
    e2e_bias: bool = False,
) -> tuple[
    dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]
]:
  """Writes a tiny Cosmos3-Edge checkpoint (configs, weights, tokenizer)."""
  os.makedirs(model_dir, exist_ok=True)
  vis_sd, tx_sd, vae_sd = build_synthetic_state_dicts(
      cfg, seed=seed, weight_scale=weight_scale, e2e_bias=e2e_bias
  )

  root_cfg = {
      'architectures': ['Cosmos3EdgeForConditionalGeneration'],
      'model_type': 'cosmos3_edge',
      'text_config': {
          'hidden_size': cfg.hidden_size,
          'intermediate_size': cfg.intermediate_size,
          'num_hidden_layers': cfg.num_hidden_layers,
          'num_attention_heads': cfg.num_attention_heads,
          'num_key_value_heads': cfg.num_key_value_heads,
          'head_dim': cfg.head_dim,
          'vocab_size': cfg.vocab_size,
          'rms_norm_eps': cfg.rms_norm_eps,
          'rope_parameters': {
              'mrope_section': list(cfg.mrope_section),
              'rope_theta': cfg.rope_theta,
          },
      },
      'vision_config': {
          'hidden_size': cfg.vision_hidden_size,
          'intermediate_size': cfg.vision_intermediate_size,
          'num_hidden_layers': cfg.vision_num_layers,
          'num_attention_heads': cfg.vision_num_heads,
          'patch_size': cfg.vision_patch_size,
          'num_patches': cfg.vision_num_patches,
          'layer_norm_eps': cfg.vision_layer_norm_eps,
          'spatial_merge_size': cfg.spatial_merge_size,
      },
      'projector_config': {
          'merger_intermediate_size': cfg.projector_hidden_size,
          'spatial_merge_size': cfg.spatial_merge_size,
          'use_postshuffle_norm': False,
      },
  }
  tx_cfg = {
      '_class_name': 'Cosmos3OmniTransformer',
      'hidden_size': cfg.hidden_size,
      'intermediate_size': cfg.intermediate_size,
      'num_hidden_layers': cfg.num_hidden_layers,
      'num_attention_heads': cfg.num_attention_heads,
      'num_key_value_heads': cfg.num_key_value_heads,
      'head_dim': cfg.head_dim,
      'vocab_size': cfg.vocab_size,
      'rms_norm_eps': cfg.rms_norm_eps,
      'rope_theta': cfg.rope_theta,
      'rope_axes_dim': list(cfg.mrope_section),
      'unified_3d_mrope_temporal_modality_margin': cfg.temporal_modality_margin,
      'use_und_k_norm_for_gen': cfg.use_und_k_norm_for_gen,
      'latent_channel': cfg.latent_channels,
      'latent_patch_size': cfg.latent_patch_size,
      'timestep_scale': cfg.timestep_scale,
      'action_gen': cfg.action_gen,
  }
  vae_cfg = {
      '_class_name': 'AutoencoderKLWan',
      'z_dim': cfg.latent_channels,
      'decoder_base_dim': cfg.vae_decoder_base_dim,
      'dim_mult': list(cfg.vae_dim_mult),
      'num_res_blocks': cfg.vae_num_res_blocks,
      'temperal_downsample': list(cfg.vae_temperal_downsample),
      'patch_size': cfg.vae_patch_size,
      'out_channels': cfg.vae_out_channels,
      'is_residual': cfg.vae_is_residual,
      'scale_factor_spatial': cfg.vae_scale_factor_spatial,
      'latents_mean': list(cfg.vae_latents_mean),
      'latents_std': list(cfg.vae_latents_std),
  }
  sched_cfg = {
      'use_karras_sigmas': cfg.use_karras_sigmas,
      'flow_shift': cfg.flow_shift,
      'sigma_min': cfg.sigma_min,
      'sigma_max': cfg.sigma_max,
      'num_train_timesteps': cfg.num_train_timesteps,
  }

  with open(os.path.join(model_dir, 'config.json'), 'w') as f:
    json.dump(root_cfg, f)
  for sub, data in (
      ('transformer', tx_cfg),
      ('vae', vae_cfg),
      ('scheduler', sched_cfg),
  ):
    os.makedirs(os.path.join(model_dir, sub), exist_ok=True)
    with open(os.path.join(model_dir, sub, 'config.json'), 'w') as f:
      json.dump(data, f)
  write_tiny_tokenizer_json(model_dir, cfg.vocab_size)

  if split_dirs:
    os.makedirs(os.path.join(model_dir, 'vision_encoder'), exist_ok=True)
    safetensors.torch.save_file(
        vis_sd, os.path.join(model_dir, 'vision_encoder', 'model.safetensors')
    )
    safetensors.torch.save_file(
        tx_sd,
        os.path.join(
            model_dir, 'transformer', 'diffusion_pytorch_model.safetensors'
        ),
    )
    safetensors.torch.save_file(
        vae_sd,
        os.path.join(model_dir, 'vae', 'diffusion_pytorch_model.safetensors'),
    )
  else:
    merged = {}
    merged.update(vis_sd)
    merged.update(tx_sd)
    merged.update({f'vae.{k}': v for k, v in vae_sd.items()})
    safetensors.torch.save_file(
        merged, os.path.join(model_dir, 'model.safetensors')
    )
  return vis_sd, tx_sd, vae_sd
