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
"""Shared synthetic Nemotron-3.5-ASR-Streaming checkpoint fixtures."""

import json
import os
from typing import Any

from litert_torch.generative.export_hf.model_ext import omni_testing
import safetensors.torch
import torch


def _subsampling_out_freq(num_mel_bins: int) -> int:
  cur = num_mel_bins
  for _ in range(3):
    cur = (cur + 3 - 3) // 2 + 1
  return cur


def _build_expected_schema(
    config_dict: dict[str, Any],
) -> dict[str, tuple[int, ...]]:
  """Builds expected `model.safetensors` key -> shape map for tiny config."""
  enc = config_dict['encoder_config']
  vocab_size = int(config_dict['vocab_size'])
  dec_hidden = int(config_dict['decoder_hidden_size'])
  num_prompts = int(config_dict['num_prompts'])
  prompt_inter = int(config_dict['prompt_intermediate_size'])
  enc_layers = int(enc['num_hidden_layers'])
  enc_hidden = int(enc['hidden_size'])
  enc_heads = int(enc['num_attention_heads'])
  enc_head_dim = enc_hidden // enc_heads
  enc_ff = int(enc['intermediate_size'])
  conv_k = int(enc['conv_kernel_size'])
  sub_ch = int(enc['subsampling_conv_channels'])
  out_freq = _subsampling_out_freq(int(enc['num_mel_bins']))

  schema: dict[str, tuple[int, ...]] = {
      'encoder.subsampling.conv_in.weight': (sub_ch, 1, 3, 3),
      'encoder.subsampling.conv_in.bias': (sub_ch,),
      'encoder.subsampling.layers.0.depthwise_conv.weight': (sub_ch, 1, 3, 3),
      'encoder.subsampling.layers.0.depthwise_conv.bias': (sub_ch,),
      'encoder.subsampling.layers.0.pointwise_conv.weight': (
          sub_ch,
          sub_ch,
          1,
          1,
      ),
      'encoder.subsampling.layers.0.pointwise_conv.bias': (sub_ch,),
      'encoder.subsampling.layers.1.depthwise_conv.weight': (sub_ch, 1, 3, 3),
      'encoder.subsampling.layers.1.depthwise_conv.bias': (sub_ch,),
      'encoder.subsampling.layers.1.pointwise_conv.weight': (
          sub_ch,
          sub_ch,
          1,
          1,
      ),
      'encoder.subsampling.layers.1.pointwise_conv.bias': (sub_ch,),
      'encoder.subsampling.linear.weight': (enc_hidden, sub_ch * out_freq),
      'encoder.subsampling.linear.bias': (enc_hidden,),
      'prompt_projector.linear_1.weight': (
          prompt_inter,
          enc_hidden + num_prompts,
      ),
      'prompt_projector.linear_1.bias': (prompt_inter,),
      'prompt_projector.linear_2.weight': (enc_hidden, prompt_inter),
      'prompt_projector.linear_2.bias': (enc_hidden,),
      'encoder_projector.weight': (dec_hidden, enc_hidden),
      'encoder_projector.bias': (dec_hidden,),
      'decoder.embedding.weight': (vocab_size, dec_hidden),
      'decoder.decoder_projector.weight': (dec_hidden, dec_hidden),
      'decoder.decoder_projector.bias': (dec_hidden,),
      'joint.head.weight': (vocab_size, dec_hidden),
      'joint.head.bias': (vocab_size,),
  }
  for i in range(enc_layers):
    p = f'encoder.layers.{i}'
    schema.update({
        f'{p}.norm_feed_forward1.weight': (enc_hidden,),
        f'{p}.norm_feed_forward1.bias': (enc_hidden,),
        f'{p}.feed_forward1.linear1.weight': (enc_ff, enc_hidden),
        f'{p}.feed_forward1.linear2.weight': (enc_hidden, enc_ff),
        f'{p}.norm_self_att.weight': (enc_hidden,),
        f'{p}.norm_self_att.bias': (enc_hidden,),
        f'{p}.self_attn.q_proj.weight': (enc_hidden, enc_hidden),
        f'{p}.self_attn.k_proj.weight': (enc_hidden, enc_hidden),
        f'{p}.self_attn.v_proj.weight': (enc_hidden, enc_hidden),
        f'{p}.self_attn.o_proj.weight': (enc_hidden, enc_hidden),
        f'{p}.self_attn.relative_k_proj.weight': (enc_hidden, enc_hidden),
        f'{p}.self_attn.bias_u': (enc_heads, enc_head_dim),
        f'{p}.self_attn.bias_v': (enc_heads, enc_head_dim),
        f'{p}.norm_conv.weight': (enc_hidden,),
        f'{p}.norm_conv.bias': (enc_hidden,),
        f'{p}.conv.pointwise_conv1.weight': (2 * enc_hidden, enc_hidden, 1),
        f'{p}.conv.depthwise_conv.weight': (enc_hidden, 1, conv_k),
        f'{p}.conv.norm.weight': (enc_hidden,),
        f'{p}.conv.norm.bias': (enc_hidden,),
        f'{p}.conv.pointwise_conv2.weight': (enc_hidden, enc_hidden, 1),
        f'{p}.norm_feed_forward2.weight': (enc_hidden,),
        f'{p}.norm_feed_forward2.bias': (enc_hidden,),
        f'{p}.feed_forward2.linear1.weight': (enc_ff, enc_hidden),
        f'{p}.feed_forward2.linear2.weight': (enc_hidden, enc_ff),
        f'{p}.norm_out.weight': (enc_hidden,),
        f'{p}.norm_out.bias': (enc_hidden,),
    })
  for l_idx in range(int(config_dict['num_decoder_layers'])):
    schema.update({
        f'decoder.lstm.weight_ih_l{l_idx}': (4 * dec_hidden, dec_hidden),
        f'decoder.lstm.weight_hh_l{l_idx}': (4 * dec_hidden, dec_hidden),
        f'decoder.lstm.bias_ih_l{l_idx}': (4 * dec_hidden,),
        f'decoder.lstm.bias_hh_l{l_idx}': (4 * dec_hidden,),
    })
  return schema


def write_tiny_nemotron_checkpoint(
    ckpt_dir: str,
    *,
    num_mel_bins: int = 32,
    sliding_window: int = 57,
    num_prompts: int = 8,
    default_prompt_id: int = 5,
    max_symbols_per_step: int = 4,
    sharded: bool = False,
    for_e2e: bool = False,
) -> dict[str, Any]:
  """Writes a tiny deterministic Nemotron-3.5-ASR HF checkpoint + tokenizer."""
  os.makedirs(ckpt_dir, exist_ok=True)
  vocab_size = 32
  blank_id = 31
  dec_hidden = 24
  enc_layers = 2
  enc_hidden = 32
  enc_heads = 4
  enc_ff = 64
  sub_ch = 16
  conv_k = 5
  prompt_inter = 32
  if for_e2e:
    num_mel_bins = 128
    sliding_window = 9
    num_prompts = 16
    default_prompt_id = 10
    max_symbols_per_step = 3

  config_dict: dict[str, Any] = {
      'architectures': ['Nemotron3_5AsrForRNNT'],
      'model_type': 'nemotron3_5_asr',
      'vocab_size': vocab_size,
      'decoder_hidden_size': dec_hidden,
      'num_decoder_layers': 2,
      'hidden_act': 'relu',
      'max_symbols_per_step': max_symbols_per_step,
      'pad_token_id': 0,
      'blank_token_id': blank_id,
      'is_encoder_decoder': True,
      'num_prompts': num_prompts,
      'prompt_intermediate_size': prompt_inter,
      'default_prompt_id': default_prompt_id,
      'encoder_config': {
          'model_type': 'nemotron_asr_streaming_encoder',
          'hidden_size': enc_hidden,
          'num_hidden_layers': enc_layers,
          'num_attention_heads': enc_heads,
          'intermediate_size': enc_ff,
          'hidden_act': 'silu',
          'attention_bias': False,
          'convolution_bias': False,
          'conv_kernel_size': conv_k,
          'subsampling_factor': 8,
          'subsampling_conv_channels': sub_ch,
          'num_mel_bins': num_mel_bins,
          'subsampling_conv_kernel_size': 3,
          'subsampling_conv_stride': 2,
          'dropout': 0.0,
          'dropout_positions': 0.0,
          'layerdrop': 0.0,
          'activation_dropout': 0.0,
          'attention_dropout': 0.0,
          'max_position_embeddings': 256 if for_e2e else 512,
          'scale_input': False,
          'sliding_window': sliding_window,
          'default_num_lookahead_tokens': 3,
      },
  }
  with open(os.path.join(ckpt_dir, 'config.json'), 'w', encoding='utf-8') as f:
    json.dump(config_dict, f)

  prompt_dict = {
      'en-US': 0,
      'en': 0,
      'auto': default_prompt_id,
  }
  if not for_e2e:
    prompt_dict['zh-CN'] = 4
  processor_cfg = {
      'default_num_lookahead_tokens': 3,
      'supported_num_lookahead_tokens': [3, 0, 6, 13],
      'num_prompts': num_prompts,
      'prompt_dictionary': prompt_dict,
      'feature_extractor': {
          'sampling_rate': 16000,
          'feature_size': num_mel_bins,
          'n_fft': 512,
          'hop_length': 160,
          'win_length': 400,
          'preemphasis': 0.97,
          'log_zero_guard_value': 2.0**-24,
      },
  }
  with open(
      os.path.join(ckpt_dir, 'processor_config.json'), 'w', encoding='utf-8'
  ) as f:
    json.dump(processor_cfg, f)

  if for_e2e:
    base_tokens = {
        '<unk>': 0,
        '▁hello': 1,
        '▁world': 2,
        '<blank>': blank_id,
    }
    tok_path = omni_testing.write_tiny_wordlevel_tokenizer(
        ckpt_dir,
        vocab_size=vocab_size,
        base_tokens=base_tokens,
        special_tokens=('<unk>', '<blank>'),
    )
    with open(tok_path, 'r', encoding='utf-8') as f:
      tok_payload = json.load(f)
    tok_payload['pre_tokenizer'] = {'type': 'Metaspace', 'replacement': '▁'}
    tok_payload['decoder'] = {'type': 'Metaspace', 'replacement': '▁'}
    with open(tok_path, 'w', encoding='utf-8') as f:
      json.dump(tok_payload, f)
  else:
    omni_testing.write_tiny_wordlevel_tokenizer(
        ckpt_dir,
        vocab_size=vocab_size,
        base_tokens={
            '<unk>': 0,
            'hello': 1,
            'world': 2,
            '<blank>': blank_id,
        },
        special_tokens=('<unk>', '<blank>'),
    )

  with open(
      os.path.join(ckpt_dir, 'tokenizer_config.json'), 'w', encoding='utf-8'
  ) as f:
    json.dump(
        {
            'tokenizer_class': 'PreTrainedTokenizerFast',
            'unk_token': '<unk>',
            'pad_token': '<unk>',
        },
        f,
    )

  schema = _build_expected_schema(config_dict)
  gen = torch.Generator().manual_seed(2026 if for_e2e else 1234)
  state: dict[str, torch.Tensor] = {}
  for key, shape in sorted(schema.items()):
    if 'norm' in key and key.endswith('.weight'):
      state[key] = torch.ones(shape, dtype=torch.float32)
    elif key.endswith('.bias'):
      state[key] = torch.zeros(shape, dtype=torch.float32)
    else:
      state[key] = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.02

  if for_e2e:
    # Keep encoder projector small so decoder state deterministically drives the
    # RNN-T emission ("hello" on blank-primed state, then <blank>) with zero
    # joint head bias.
    state['encoder_projector.weight'] *= 0.05
    state['encoder_projector.bias'].zero_()
    state['decoder.embedding.weight'].zero_()
    state['decoder.embedding.weight'][blank_id, 0] = 6.0
    state['decoder.embedding.weight'][1, 1] = 6.0

    for l_idx in range(2):
      w_ih = torch.zeros((4 * dec_hidden, dec_hidden), dtype=torch.float32)
      w_hh = torch.zeros((4 * dec_hidden, dec_hidden), dtype=torch.float32)
      b_ih = torch.zeros((4 * dec_hidden,), dtype=torch.float32)
      b_hh = torch.zeros((4 * dec_hidden,), dtype=torch.float32)
      b_ih[0:dec_hidden] = 4.0
      b_ih[dec_hidden : 2 * dec_hidden] = -4.0
      b_ih[3 * dec_hidden : 4 * dec_hidden] = 4.0
      w_ih[2 * dec_hidden + 0, 0] = 2.0
      w_ih[2 * dec_hidden + 1, 1] = 2.0
      state[f'decoder.lstm.weight_ih_l{l_idx}'] = w_ih
      state[f'decoder.lstm.weight_hh_l{l_idx}'] = w_hh
      state[f'decoder.lstm.bias_ih_l{l_idx}'] = b_ih
      state[f'decoder.lstm.bias_hh_l{l_idx}'] = b_hh

    state['decoder.decoder_projector.weight'] = torch.eye(
        dec_hidden, dtype=torch.float32
    )
    state['decoder.decoder_projector.bias'].zero_()

    state['joint.head.weight'].zero_()
    state['joint.head.bias'].zero_()
    state['joint.head.weight'][1, 0] = 5.0
    state['joint.head.weight'][blank_id, 1] = 5.0

  if not sharded:
    safetensors.torch.save_file(
        state, os.path.join(ckpt_dir, 'model.safetensors')
    )
  else:
    keys = sorted(state.keys())
    mid = len(keys) // 2
    shard0 = {k: state[k] for k in keys[:mid]}
    shard1 = {k: state[k] for k in keys[mid:]}
    s0_name = 'model-00001-of-00002.safetensors'
    s1_name = 'model-00002-of-00002.safetensors'
    safetensors.torch.save_file(shard0, os.path.join(ckpt_dir, s0_name))
    safetensors.torch.save_file(shard1, os.path.join(ckpt_dir, s1_name))
    weight_map = {k: s0_name for k in shard0} | {k: s1_name for k in shard1}
    with open(
        os.path.join(ckpt_dir, 'model.safetensors.index.json'),
        'w',
        encoding='utf-8',
    ) as f:
      json.dump({'metadata': {}, 'weight_map': weight_map}, f)

  return config_dict
