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
"""Shared synthetic VoxCPM1.5 checkpoint fixtures for unit and E2E tests."""

from collections.abc import Mapping
import json
import os
from typing import Any

from litert_torch.generative.export_hf.model_ext import omni_testing
import safetensors.torch
import torch


def build_expected_main_schema(
    *,
    vocab_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_kv_heads: int,
    head_dim: int,
    base_layers: int,
    ralm_layers: int,
    enc_layers: int,
    dit_layers: int,
    feat_dim: int,
    fsq_latent_dim: int,
) -> dict[str, tuple[int, ...]]:
  """Independently builds expected `model.safetensors` key -> shape mapping."""
  kv_dim = num_kv_heads * head_dim
  h = hidden_size
  schema: dict[str, tuple[int, ...]] = {
      'base_lm.embed_tokens.weight': (vocab_size, h),
      'base_lm.norm.weight': (h,),
      'fsq_layer.in_proj.weight': (fsq_latent_dim, h),
      'fsq_layer.in_proj.bias': (fsq_latent_dim,),
      'fsq_layer.out_proj.weight': (h, fsq_latent_dim),
      'fsq_layer.out_proj.bias': (h,),
      'stop_proj.weight': (h, h),
      'stop_proj.bias': (h,),
      'stop_head.weight': (2, h),
      'lm_to_dit_proj.weight': (h, h),
      'lm_to_dit_proj.bias': (h,),
      'residual_lm.norm.weight': (h,),
      'res_to_dit_proj.weight': (h, h),
      'res_to_dit_proj.bias': (h,),
      'feat_encoder.special_token': (1, 1, 1, h),
      'feat_encoder.in_proj.weight': (h, feat_dim),
      'feat_encoder.in_proj.bias': (h,),
      'feat_encoder.encoder.norm.weight': (h,),
      'enc_to_lm_proj.weight': (h, h),
      'enc_to_lm_proj.bias': (h,),
      'feat_decoder.estimator.in_proj.weight': (h, feat_dim),
      'feat_decoder.estimator.in_proj.bias': (h,),
      'feat_decoder.estimator.cond_proj.weight': (h, feat_dim),
      'feat_decoder.estimator.cond_proj.bias': (h,),
      'feat_decoder.estimator.out_proj.weight': (feat_dim, h),
      'feat_decoder.estimator.out_proj.bias': (feat_dim,),
      'feat_decoder.estimator.decoder.norm.weight': (h,),
  }
  for mlp_name in ('time_mlp', 'delta_time_mlp'):
    for lin in ('linear_1', 'linear_2'):
      p = f'feat_decoder.estimator.{mlp_name}.{lin}'
      schema[f'{p}.weight'] = (h, h)
      schema[f'{p}.bias'] = (h,)
  for prefix, count in (
      ('base_lm', base_layers),
      ('residual_lm', ralm_layers),
      ('feat_encoder.encoder', enc_layers),
      ('feat_decoder.estimator.decoder', dit_layers),
  ):
    for i in range(count):
      p = f'{prefix}.layers.{i}'
      schema.update({
          f'{p}.input_layernorm.weight': (h,),
          f'{p}.post_attention_layernorm.weight': (h,),
          f'{p}.self_attn.q_proj.weight': (h, h),
          f'{p}.self_attn.k_proj.weight': (kv_dim, h),
          f'{p}.self_attn.v_proj.weight': (kv_dim, h),
          f'{p}.self_attn.o_proj.weight': (h, h),
          f'{p}.mlp.gate_proj.weight': (intermediate_size, h),
          f'{p}.mlp.up_proj.weight': (intermediate_size, h),
          f'{p}.mlp.down_proj.weight': (h, intermediate_size),
      })
  return schema


def build_expected_audiovae_schema(
    *,
    encoder_dim: int,
    encoder_rates: tuple[int, ...],
    latent_dim: int,
    decoder_dim: int,
    decoder_rates: tuple[int, ...],
    depthwise: bool = True,
) -> dict[str, tuple[int, ...]]:
  """Independently builds raw weight-normed `audiovae.pth` key -> shape map."""
  schema: dict[str, tuple[int, ...]] = {}

  def _add_wn_conv(
      prefix: str, out_c: int, in_c: int, k: int, groups: int = 1
  ) -> None:
    schema[f'{prefix}.bias'] = (out_c,)
    schema[f'{prefix}.weight_g'] = (out_c, 1, 1)
    schema[f'{prefix}.weight_v'] = (out_c, in_c // groups, k)

  def _add_wn_conv_t(prefix: str, in_c: int, out_c: int, k: int) -> None:
    schema[f'{prefix}.bias'] = (out_c,)
    schema[f'{prefix}.weight_g'] = (in_c, 1, 1)
    schema[f'{prefix}.weight_v'] = (in_c, out_c, k)

  def _add_res_units(base_prefix: str, start_idx: int, dim: int) -> None:
    groups = dim if depthwise else 1
    for res_idx in range(3):
      rp = f'{base_prefix}.{start_idx + res_idx}.block'
      schema[f'{rp}.0.alpha'] = (1, dim, 1)
      _add_wn_conv(f'{rp}.1', dim, dim, 7, groups=groups)
      schema[f'{rp}.2.alpha'] = (1, dim, 1)
      _add_wn_conv(f'{rp}.3', dim, dim, 1)

  d_model = encoder_dim
  _add_wn_conv('encoder.block.0', d_model, 1, 7)
  for i, stride in enumerate(encoder_rates):
    in_dim = d_model
    d_model *= 2
    b_idx = i + 1
    _add_res_units(f'encoder.block.{b_idx}.block', 0, in_dim)
    schema[f'encoder.block.{b_idx}.block.3.alpha'] = (1, in_dim, 1)
    _add_wn_conv(f'encoder.block.{b_idx}.block.4', d_model, in_dim, 2 * stride)
  _add_wn_conv('encoder.fc_mu', latent_dim, d_model, 3)
  _add_wn_conv('encoder.fc_logvar', latent_dim, d_model, 3)

  if depthwise:
    _add_wn_conv(
        'decoder.model.0', latent_dim, latent_dim, 7, groups=latent_dim
    )
    _add_wn_conv('decoder.model.1', decoder_dim, latent_dim, 1)
    block_offset = 2
  else:
    _add_wn_conv('decoder.model.0', decoder_dim, latent_dim, 7)
    block_offset = 1

  out_dim = decoder_dim
  for i, stride in enumerate(decoder_rates):
    in_dim = decoder_dim // (2**i)
    out_dim = decoder_dim // (2 ** (i + 1))
    bp = f'decoder.model.{block_offset + i}.block'
    schema[f'{bp}.0.alpha'] = (1, in_dim, 1)
    _add_wn_conv_t(f'{bp}.1', in_dim, out_dim, 2 * stride)
    _add_res_units(bp, 2, out_dim)

  final_idx = block_offset + len(decoder_rates)
  schema[f'decoder.model.{final_idx}.alpha'] = (1, out_dim, 1)
  _add_wn_conv(f'decoder.model.{final_idx + 1}', 1, out_dim, 7)
  return schema


def make_deterministic_tensors(
    schema: Mapping[str, tuple[int, ...]],
    *,
    seed: int,
    weight_g_val: float = 0.2,
    weight_scale: float = 0.05,
) -> dict[str, torch.Tensor]:
  """Synthesizes deterministic FP32 tensors matching `schema`."""
  gen = torch.Generator().manual_seed(seed)
  tensors: dict[str, torch.Tensor] = {}
  for key, shape in sorted(schema.items()):
    if key.endswith(('norm.weight', '.alpha')):
      tensors[key] = torch.ones(shape, dtype=torch.float32)
    elif key.endswith('.weight_g'):
      tensors[key] = torch.full(shape, weight_g_val, dtype=torch.float32)
    elif key.endswith('.bias'):
      tensors[key] = torch.zeros(shape, dtype=torch.float32)
    else:
      tensors[key] = (
          torch.randn(shape, generator=gen, dtype=torch.float32) * weight_scale
      )
  return tensors


def write_tiny_voxcpm_checkpoint(
    model_dir: str,
    *,
    vae_layout: str = 'single_pth',
    sharded_main: bool = False,
    use_mup: bool = False,
    decoder_rates: tuple[int, ...] = (7, 7),
    encoder_rates: tuple[int, ...] = (7, 7),
    decoder_dim: int = 32,
    fsq_latent_dim: int = 16,
    for_e2e: bool = False,
) -> dict[str, Any]:
  """Writes a tiny deterministic VoxCPM1.5 checkpoint in the given layout."""
  os.makedirs(model_dir, exist_ok=True)
  vocab_size, hidden_size, intermediate_size = 32, 32, 64
  num_heads, num_kv_heads = 4, 2
  head_dim = hidden_size // num_heads
  base_layers, ralm_layers, enc_layers, dit_layers = 2, 1, 1, 1
  feat_dim, patch_size, encoder_dim = 8, 2, 8

  rope_factors = [1.0 + 0.1 * i for i in range(head_dim // 2)]
  vae_cfg = {
      'encoder_dim': encoder_dim,
      'encoder_rates': list(encoder_rates),
      'latent_dim': feat_dim,
      'decoder_dim': decoder_dim,
      'decoder_rates': list(decoder_rates),
      'depthwise': True,
      'sample_rate': 44100,
  }
  config_dict: dict[str, Any] = {
      'architecture': 'voxcpm',
      'lm_config': {
          'bos_token_id': 1,
          'eos_token_id': 2,
          'hidden_size': hidden_size,
          'intermediate_size': intermediate_size,
          'max_position_embeddings': 256,
          'num_attention_heads': num_heads,
          'num_hidden_layers': base_layers,
          'num_key_value_heads': num_kv_heads,
          'rms_norm_eps': 1e-5,
          'rope_theta': 10000,
          'rope_scaling': {
              'type': 'longrope',
              'long_factor': rope_factors,
              'short_factor': rope_factors,
              'original_max_position_embeddings': 256,
          },
          'vocab_size': vocab_size,
          'scale_emb': 12.0,
          'dim_model_base': 256,
          'scale_depth': 1.4,
          'use_mup': use_mup,
      },
      'patch_size': patch_size,
      'feat_dim': feat_dim,
      'scalar_quantization_latent_dim': fsq_latent_dim,
      'scalar_quantization_scale': 9,
      'residual_lm_num_layers': ralm_layers,
      'encoder_config': {
          'hidden_dim': hidden_size,
          'ffn_dim': intermediate_size,
          'num_heads': num_heads,
          'num_layers': enc_layers,
      },
      'dit_config': {
          'hidden_dim': hidden_size,
          'ffn_dim': intermediate_size,
          'num_heads': num_heads,
          'num_layers': dit_layers,
          'cfm_config': {'inference_cfg_rate': 2.0},
      },
      'audio_vae_config': vae_cfg,
  }
  with open(os.path.join(model_dir, 'config.json'), 'w', encoding='utf-8') as f:
    json.dump(config_dict, f)
  omni_testing.write_tiny_wordlevel_tokenizer(
      model_dir,
      vocab_size=vocab_size,
      base_tokens={
          '<unk>': 0,
          'Hello': 1,
          'world': 2,
          '你': 3,
          '好': 4,
          '世': 5,
          '界': 6,
          '你好世界': 7,
          '<|audio_start|>': 15,
      },
      special_tokens=('<unk>', '<|audio_start|>'),
  )

  main_schema = build_expected_main_schema(
      vocab_size=vocab_size,
      hidden_size=hidden_size,
      intermediate_size=intermediate_size,
      num_kv_heads=num_kv_heads,
      head_dim=head_dim,
      base_layers=base_layers,
      ralm_layers=ralm_layers,
      enc_layers=enc_layers,
      dit_layers=dit_layers,
      feat_dim=feat_dim,
      fsq_latent_dim=fsq_latent_dim,
  )
  main_tensors = make_deterministic_tensors(
      main_schema, seed=42 if for_e2e else 101
  )
  if for_e2e:
    # Bias stop predictor so generation terminates cleanly right after
    # `min_patches = 2` (step 3 -> 4 patches).
    main_tensors['stop_proj.weight'].zero_()
    main_tensors['stop_proj.bias'].fill_(2.0)
    main_tensors['stop_head.weight'][0].fill_(-1.0)
    main_tensors['stop_head.weight'][1].fill_(1.0)

  if sharded_main:
    sorted_keys = sorted(main_tensors.keys())
    mid = len(sorted_keys) // 2
    s0_name, s1_name = (
        'model-00001-of-00002.safetensors',
        'model-00002-of-00002.safetensors',
    )
    shard_0 = {k: main_tensors[k] for k in sorted_keys[:mid]}
    shard_1 = {k: main_tensors[k] for k in sorted_keys[mid:]}
    safetensors.torch.save_file(shard_0, os.path.join(model_dir, s0_name))
    safetensors.torch.save_file(shard_1, os.path.join(model_dir, s1_name))
    weight_map = {k: s0_name for k in shard_0} | {k: s1_name for k in shard_1}
    with open(
        os.path.join(model_dir, 'model.safetensors.index.json'),
        'w',
        encoding='utf-8',
    ) as f:
      json.dump({'metadata': {}, 'weight_map': weight_map}, f)
  else:
    safetensors.torch.save_file(
        main_tensors, os.path.join(model_dir, 'model.safetensors')
    )

  vae_tensors = make_deterministic_tensors(
      build_expected_audiovae_schema(
          encoder_dim=encoder_dim,
          encoder_rates=encoder_rates,
          latent_dim=feat_dim,
          decoder_dim=decoder_dim,
          decoder_rates=decoder_rates,
      ),
      seed=43 if for_e2e else 202,
      weight_g_val=1.0 if for_e2e else 0.2,
      weight_scale=0.2 if for_e2e else 0.05,
  )
  if vae_layout == 'single_pth':
    torch.save(
        {
            'metadata': {'kwargs': {'sample_rate': 44100}},
            'state_dict': vae_tensors,
        },
        os.path.join(model_dir, 'audiovae.pth'),
    )
  elif vae_layout == 'single_safetensors':
    safetensors.torch.save_file(
        vae_tensors, os.path.join(model_dir, 'audiovae.safetensors')
    )
  elif vae_layout == 'split_pth':
    vae_dir = os.path.join(model_dir, 'audiovae')
    os.makedirs(vae_dir, exist_ok=True)
    with open(os.path.join(vae_dir, 'config.json'), 'w', encoding='utf-8') as f:
      json.dump(vae_cfg, f)
    torch.save(
        {'state_dict': vae_tensors}, os.path.join(vae_dir, 'audiovae.pth')
    )
  elif vae_layout == 'split_safetensors':
    vae_dir = os.path.join(model_dir, 'audiovae')
    os.makedirs(vae_dir, exist_ok=True)
    safetensors.torch.save_file(
        vae_tensors, os.path.join(vae_dir, 'model.safetensors')
    )
  elif vae_layout != 'none':
    raise ValueError(f'Unknown vae_layout: {vae_layout}')
  return config_dict
