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
"""Shared synthetic checkpoint and schema fixtures for LFM2.5-Audio tests."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from typing import Any

from litert_torch.generative.export_hf.model_ext import omni_testing
import safetensors.torch
import torch


def build_expected_checkpoint_schema(
    *,
    conformer_layers: int,
    conformer_d_model: int,
    conformer_conv_channels: int,
    conformer_heads: int,
    adapter_hidden: int,
    llm_vocab_size: int,
    llm_hidden_size: int,
    llm_ff_dim: int,
    llm_kv_dim: int,
    llm_layer_types: Sequence[str],
    codebooks: int,
    audio_vocab_size: int,
    df_layers: int,
    df_dim: int,
    df_ff_dim: int,
    df_qkv_dim: int,
    df_head_dim: int,
    detok_vocab_size: int,
    detok_hidden_size: int,
    detok_ff_dim: int,
    detok_kv_dim: int,
    detok_head_dim: int,
    detok_n_fft: int,
    detok_layer_types: Sequence[str],
) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
  """Builds the independent HF safetensors key->shape schema."""
  c_ff = conformer_d_model * (4 if conformer_d_model == 512 else 2)
  c_head_dim = conformer_d_model // conformer_heads
  main: dict[str, tuple[int, ...]] = {
      'conformer.pre_encode.conv.0.weight': (conformer_conv_channels, 1, 3, 3),
      'conformer.pre_encode.conv.0.bias': (conformer_conv_channels,),
      'conformer.pre_encode.conv.2.weight': (conformer_conv_channels, 1, 3, 3),
      'conformer.pre_encode.conv.2.bias': (conformer_conv_channels,),
      'conformer.pre_encode.conv.3.weight': (
          conformer_conv_channels,
          conformer_conv_channels,
          1,
          1,
      ),
      'conformer.pre_encode.conv.3.bias': (conformer_conv_channels,),
      'conformer.pre_encode.conv.5.weight': (conformer_conv_channels, 1, 3, 3),
      'conformer.pre_encode.conv.5.bias': (conformer_conv_channels,),
      'conformer.pre_encode.conv.6.weight': (
          conformer_conv_channels,
          conformer_conv_channels,
          1,
          1,
      ),
      'conformer.pre_encode.conv.6.bias': (conformer_conv_channels,),
      'conformer.pre_encode.out.weight': (
          conformer_d_model,
          conformer_conv_channels * 16,
      ),
      'conformer.pre_encode.out.bias': (conformer_d_model,),
      'audio_adapter.model.0.weight': (conformer_d_model,),
      'audio_adapter.model.0.bias': (conformer_d_model,),
      'audio_adapter.model.1.weight': (adapter_hidden, conformer_d_model),
      'audio_adapter.model.1.bias': (adapter_hidden,),
      'audio_adapter.model.3.weight': (llm_hidden_size, adapter_hidden),
      'audio_adapter.model.3.bias': (llm_hidden_size,),
      'lfm.embed_tokens.weight': (llm_vocab_size, llm_hidden_size),
      'lfm.embedding_norm.weight': (llm_hidden_size,),
      'depth_linear.weight': (codebooks * df_dim, llm_hidden_size),
      'depth_linear.bias': (codebooks * df_dim,),
      'audio_embedding.embedding.weight': (
          codebooks * audio_vocab_size,
          llm_hidden_size,
      ),
      'audio_embedding.embedding_norm.weight': (llm_hidden_size,),
      'audio_embedding.to_logits.weight': (
          codebooks * audio_vocab_size,
          llm_hidden_size,
      ),
      'codebook_offsets': (codebooks,),
      'audio_loss_weights': (codebooks,),
  }
  for i in range(conformer_layers):
    p = f'conformer.layers.{i}'
    main.update({
        f'{p}.norm_feed_forward1.weight': (conformer_d_model,),
        f'{p}.norm_feed_forward1.bias': (conformer_d_model,),
        f'{p}.feed_forward1.linear1.weight': (c_ff, conformer_d_model),
        f'{p}.feed_forward1.linear1.bias': (c_ff,),
        f'{p}.feed_forward1.linear2.weight': (conformer_d_model, c_ff),
        f'{p}.feed_forward1.linear2.bias': (conformer_d_model,),
        f'{p}.norm_self_att.weight': (conformer_d_model,),
        f'{p}.norm_self_att.bias': (conformer_d_model,),
        f'{p}.self_attn.linear_q.weight': (
            conformer_d_model,
            conformer_d_model,
        ),
        f'{p}.self_attn.linear_q.bias': (conformer_d_model,),
        f'{p}.self_attn.linear_k.weight': (
            conformer_d_model,
            conformer_d_model,
        ),
        f'{p}.self_attn.linear_k.bias': (conformer_d_model,),
        f'{p}.self_attn.linear_v.weight': (
            conformer_d_model,
            conformer_d_model,
        ),
        f'{p}.self_attn.linear_v.bias': (conformer_d_model,),
        f'{p}.self_attn.linear_out.weight': (
            conformer_d_model,
            conformer_d_model,
        ),
        f'{p}.self_attn.linear_out.bias': (conformer_d_model,),
        f'{p}.self_attn.linear_pos.weight': (
            conformer_d_model,
            conformer_d_model,
        ),
        f'{p}.self_attn.pos_bias_u': (conformer_heads, c_head_dim),
        f'{p}.self_attn.pos_bias_v': (conformer_heads, c_head_dim),
        f'{p}.norm_conv.weight': (conformer_d_model,),
        f'{p}.norm_conv.bias': (conformer_d_model,),
        f'{p}.conv.pointwise_conv1.weight': (
            2 * conformer_d_model,
            conformer_d_model,
            1,
        ),
        f'{p}.conv.pointwise_conv1.bias': (2 * conformer_d_model,),
        f'{p}.conv.depthwise_conv.weight': (conformer_d_model, 1, 9),
        f'{p}.conv.depthwise_conv.bias': (conformer_d_model,),
        f'{p}.conv.batch_norm.weight': (conformer_d_model,),
        f'{p}.conv.batch_norm.bias': (conformer_d_model,),
        f'{p}.conv.batch_norm.running_mean': (conformer_d_model,),
        f'{p}.conv.batch_norm.running_var': (conformer_d_model,),
        f'{p}.conv.batch_norm.num_batches_tracked': (),
        f'{p}.conv.pointwise_conv2.weight': (
            conformer_d_model,
            conformer_d_model,
            1,
        ),
        f'{p}.conv.pointwise_conv2.bias': (conformer_d_model,),
        f'{p}.norm_feed_forward2.weight': (conformer_d_model,),
        f'{p}.norm_feed_forward2.bias': (conformer_d_model,),
        f'{p}.feed_forward2.linear1.weight': (c_ff, conformer_d_model),
        f'{p}.feed_forward2.linear1.bias': (c_ff,),
        f'{p}.feed_forward2.linear2.weight': (conformer_d_model, c_ff),
        f'{p}.feed_forward2.linear2.bias': (conformer_d_model,),
        f'{p}.norm_out.weight': (conformer_d_model,),
        f'{p}.norm_out.bias': (conformer_d_model,),
    })
  llm_head_dim = 64 if llm_hidden_size == 2048 else 8
  for i, lt in enumerate(llm_layer_types):
    p = f'lfm.layers.{i}'
    main.update({
        f'{p}.operator_norm.weight': (llm_hidden_size,),
        f'{p}.ffn_norm.weight': (llm_hidden_size,),
        f'{p}.feed_forward.w1.weight': (llm_ff_dim, llm_hidden_size),
        f'{p}.feed_forward.w2.weight': (llm_hidden_size, llm_ff_dim),
        f'{p}.feed_forward.w3.weight': (llm_ff_dim, llm_hidden_size),
    })
    if lt == 'conv':
      main.update({
          f'{p}.conv.conv.weight': (llm_hidden_size, 1, 3),
          f'{p}.conv.in_proj.weight': (3 * llm_hidden_size, llm_hidden_size),
          f'{p}.conv.out_proj.weight': (llm_hidden_size, llm_hidden_size),
      })
    else:
      main.update({
          f'{p}.self_attn.q_proj.weight': (llm_hidden_size, llm_hidden_size),
          f'{p}.self_attn.k_proj.weight': (llm_kv_dim, llm_hidden_size),
          f'{p}.self_attn.v_proj.weight': (llm_kv_dim, llm_hidden_size),
          f'{p}.self_attn.out_proj.weight': (llm_hidden_size, llm_hidden_size),
          f'{p}.self_attn.q_layernorm.weight': (llm_head_dim,),
          f'{p}.self_attn.k_layernorm.weight': (llm_head_dim,),
      })
  for i in range(df_layers):
    p = f'depthformer.layers.{i}'
    main.update({
        f'{p}.operator_norm.weight': (df_dim,),
        f'{p}.ffn_norm.weight': (df_dim,),
        f'{p}.operator.qkv_proj.weight': (df_qkv_dim, df_dim),
        f'{p}.operator.out_proj.weight': (df_dim, df_dim),
        f'{p}.operator.bounded_attention.q_layernorm.weight': (df_head_dim,),
        f'{p}.operator.bounded_attention.k_layernorm.weight': (df_head_dim,),
        f'{p}.feed_forward.w1.weight': (df_ff_dim, df_dim),
        f'{p}.feed_forward.w2.weight': (df_dim, df_ff_dim),
        f'{p}.feed_forward.w3.weight': (df_ff_dim, df_dim),
    })
  for k in range(codebooks):
    main.update({
        f'depth_embeddings.{k}.embedding.weight': (audio_vocab_size, df_dim),
        f'depth_embeddings.{k}.embedding_norm.weight': (df_dim,),
        f'depth_embeddings.{k}.to_logits.weight': (audio_vocab_size, df_dim),
    })

  detok: dict[str, tuple[int, ...]] = {
      'emb.emb.weight': (codebooks * detok_vocab_size, detok_hidden_size),
      'lfm.embed_tokens.weight': (llm_vocab_size, detok_hidden_size),
      'lfm.embedding_norm.weight': (detok_hidden_size,),
      'lin.weight': (detok_n_fft + 2, detok_hidden_size),
      'lin.bias': (detok_n_fft + 2,),
      'istft.window': (detok_n_fft,),
  }
  for i, lt in enumerate(detok_layer_types):
    p = f'lfm.layers.{i}'
    detok.update({
        f'{p}.operator_norm.weight': (detok_hidden_size,),
        f'{p}.ffn_norm.weight': (detok_hidden_size,),
        f'{p}.feed_forward.w1.weight': (detok_ff_dim, detok_hidden_size),
        f'{p}.feed_forward.w2.weight': (detok_hidden_size, detok_ff_dim),
        f'{p}.feed_forward.w3.weight': (detok_ff_dim, detok_hidden_size),
    })
    if lt == 'conv':
      detok.update({
          f'{p}.conv.conv.weight': (detok_hidden_size, 1, 3),
          f'{p}.conv.in_proj.weight': (
              3 * detok_hidden_size,
              detok_hidden_size,
          ),
          f'{p}.conv.out_proj.weight': (detok_hidden_size, detok_hidden_size),
      })
    else:
      detok.update({
          f'{p}.self_attn.q_proj.weight': (
              detok_hidden_size,
              detok_hidden_size,
          ),
          f'{p}.self_attn.k_proj.weight': (detok_kv_dim, detok_hidden_size),
          f'{p}.self_attn.v_proj.weight': (detok_kv_dim, detok_hidden_size),
          f'{p}.self_attn.out_proj.weight': (
              detok_hidden_size,
              detok_hidden_size,
          ),
          f'{p}.self_attn.q_layernorm.weight': (detok_head_dim,),
          f'{p}.self_attn.k_layernorm.weight': (detok_head_dim,),
      })
  return main, detok


def write_tiny_lfm2_audio_checkpoint(
    model_dir: str,
    *,
    single_file_detokenizer: bool = False,
    llm_vocab_size: int = 64,
    seed: int = 1234,
    weight_scale: float = 0.02,
    write_tokenizer: bool = False,
    bias_for_e2e_decode: bool = False,
) -> None:
  """Writes a tiny LFM2.5-Audio checkpoint matching real safetensors keys."""
  os.makedirs(model_dir, exist_ok=True)
  detok_dir = os.path.join(model_dir, 'audio_detokenizer')
  if not single_file_detokenizer:
    os.makedirs(detok_dir, exist_ok=True)

  codebooks = 8
  audio_vocab_size = 33
  df_dim = 32
  config_dict: dict[str, Any] = {
      'architectures': ['Lfm2AudioForConditionalGeneration'],
      'codebooks': codebooks,
      'audio_vocab_size': audio_vocab_size,
      'tie_audio_embeddings': False,
      'semantic_codebook_factor': 100.0,
      'codebook_weight': 'log',
      'interleaved_n_text': 6,
      'interleaved_n_audio': 12,
      'audio_adapter_hidden_size': 32,
      'encoder': {
          'feat_in': 128,
          'n_layers': 2,
          'd_model': 32,
          'feat_out': -1,
          'subsampling': 'dw_striding',
          'subsampling_factor': 8,
          'subsampling_conv_channels': 16,
          'ff_expansion_factor': 2,
          'self_attention_model': 'rel_pos',
          'n_heads': 4,
          'xscaling': False,
          'untie_biases': True,
          'pos_emb_max_len': 128,
          'conv_kernel_size': 9,
      },
      'lfm': {
          'architectures': ['Lfm2ForCausalLM'],
          'model_type': 'lfm2',
          'vocab_size': llm_vocab_size,
          'hidden_size': 32,
          'intermediate_size': 64,
          'num_hidden_layers': 2,
          'num_attention_heads': 4,
          'num_key_value_heads': 2,
          'conv_L_cache': 3,
          'conv_bias': False,
          'block_auto_adjust_ff_dim': True,
          'block_ffn_dim_multiplier': 1.0,
          'block_multiple_of': 16,
          'norm_eps': 1e-5,
          'rope_theta': 1000000.0,
          'tie_word_embeddings': True,
          'layer_types': ['conv', 'full_attention'],
      },
      'depthformer': {
          'layers': 2,
          'dim': df_dim,
          'ff_dim': 64,
          'num_heads': 4,
          'gqa_dim': 2,
          'tie': True,
      },
  }
  detok_config_dict = {
      'codebooks': codebooks,
      'vocab_size': 32,
      'upsample_factor': 6,
      'n_fft': 64,
      'hop_length': 16,
      'lfm': {
          'model_type': 'lfm2',
          'vocab_size': llm_vocab_size,
          'hidden_size': 32,
          'intermediate_size': 64,
          'num_hidden_layers': 2,
          'num_attention_heads': 4,
          'num_key_value_heads': 2,
          'conv_L_cache': 3,
          'conv_bias': False,
          'block_auto_adjust_ff_dim': True,
          'block_ffn_dim_multiplier': 1.0,
          'block_multiple_of': 16,
          'norm_eps': 1e-5,
          'rope_theta': 1000000.0,
          'sliding_window': 8,
          'layer_types': ['conv', 'sliding_attention'],
      },
  }
  if single_file_detokenizer:
    config_dict['audio_detokenizer'] = detok_config_dict
  else:
    with open(os.path.join(detok_dir, 'config.json'), 'w') as f:
      json.dump(detok_config_dict, f)
  with open(os.path.join(model_dir, 'config.json'), 'w') as f:
    json.dump(config_dict, f)

  if write_tokenizer:
    base_tokens = {
        '<|pad|>': 0,
        '<|startoftext|>': 1,
        't2': 2,
        'Hello': 3,
        'world': 4,
        '\n': 5,
        '<|im_start|>': 6,
        '<|im_end|>': 7,
        'Respond': 8,
        'with': 9,
        'interleaved': 10,
        'text': 11,
        'and': 12,
        'audio.': 13,
        'system': 14,
        'user': 15,
        'assistant': 16,
        '<|audio_start|>': 128,
        '<|text_end|>': 130,
    }
    special_tokens = (
        '<|pad|>',
        '<|startoftext|>',
        '\n',
        '<|im_start|>',
        '<|im_end|>',
        '<|audio_start|>',
        '<|text_end|>',
    )
    omni_testing.write_tiny_wordlevel_tokenizer(
        model_dir,
        vocab_size=llm_vocab_size,
        base_tokens=base_tokens,
        special_tokens=special_tokens,
        unk_token='<|pad|>',
    )

  torch.manual_seed(seed)
  tiny_main_schema, tiny_detok_schema = build_expected_checkpoint_schema(
      conformer_layers=2,
      conformer_d_model=32,
      conformer_conv_channels=16,
      conformer_heads=4,
      adapter_hidden=32,
      llm_vocab_size=llm_vocab_size,
      llm_hidden_size=32,
      llm_ff_dim=48,
      llm_kv_dim=16,
      llm_layer_types=('conv', 'full_attention'),
      codebooks=codebooks,
      audio_vocab_size=audio_vocab_size,
      df_layers=2,
      df_dim=df_dim,
      df_ff_dim=48,
      df_qkv_dim=64,
      df_head_dim=8,
      detok_vocab_size=32,
      detok_hidden_size=32,
      detok_ff_dim=48,
      detok_kv_dim=16,
      detok_head_dim=8,
      detok_n_fft=64,
      detok_layer_types=('conv', 'sliding_attention'),
  )

  def _make_tensor(key: str, shape: tuple[int, ...]) -> torch.Tensor:
    if key.endswith('num_batches_tracked') or key == 'codebook_offsets':
      return torch.zeros(shape, dtype=torch.int64)
    if key.endswith('running_var') or key.endswith('norm.weight'):
      return torch.ones(shape, dtype=torch.float32)
    if key.endswith('running_mean') or key.endswith('.bias'):
      return torch.zeros(shape, dtype=torch.float32)
    if key == 'istft.window':
      return torch.hann_window(shape[0], dtype=torch.float32)
    return torch.randn(shape, dtype=torch.float32) * weight_scale

  main_tensors = {
      k: _make_tensor(k, s) for k, s in sorted(tiny_main_schema.items())
  }
  if bias_for_e2e_decode:
    # Bias tied LFM2 text embeddings so decode favors "Hello" (token 3) over
    # <|im_end|> (7) and <|text_end|> (130), guaranteeing interleaved output.
    emb = main_tensors['lfm.embed_tokens.weight']
    emb[:, 0] = 0.25
    emb[3, 0] = 2.5
    emb[7, 0] = -2.5
    emb[130, 0] = -2.5

    # Bias Depthformer conditioning and output heads so codebook sampling
    # strongly prefers code 0 over EOAudio (audio_vocab_size - 1 = 32).
    depth_bias = main_tensors['depth_linear.bias'].view(codebooks, df_dim)
    depth_bias[:, 0] = 5.0
    for k in range(codebooks):
      df_w = main_tensors[f'depth_embeddings.{k}.embedding.weight']
      df_w.zero_()
      df_w[0, 0] = 10.0
      df_w[audio_vocab_size - 1, 0] = -10.0
      main_tensors[f'depth_embeddings.{k}.to_logits.weight'] = (
          df_w.detach().clone()
      )
  else:
    for k in range(codebooks):
      main_tensors[f'depth_embeddings.{k}.to_logits.weight'] = (
          main_tensors[f'depth_embeddings.{k}.embedding.weight']
          .detach()
          .clone()
      )

  detok_tensors = {
      k: _make_tensor(k, s) for k, s in sorted(tiny_detok_schema.items())
  }
  if single_file_detokenizer:
    for k, v in detok_tensors.items():
      main_tensors[f'audio_detokenizer.{k}'] = v
    safetensors.torch.save_file(
        main_tensors, os.path.join(model_dir, 'model.safetensors')
    )
  else:
    safetensors.torch.save_file(
        main_tensors, os.path.join(model_dir, 'model.safetensors')
    )
    safetensors.torch.save_file(
        detok_tensors, os.path.join(detok_dir, 'model.safetensors')
    )
