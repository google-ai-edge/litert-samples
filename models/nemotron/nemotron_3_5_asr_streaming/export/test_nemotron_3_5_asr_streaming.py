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
"""Unit and numerical-parity tests for Nemotron-3.5-ASR-Streaming exporter."""

import importlib
import json
import os

from absl.testing import absltest
from google.protobuf import text_format
from litert_torch.generative.export_hf import export as export_hf_export
from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import omni_testing
import numpy as np
import safetensors.torch
import torch
from transformers.models.nemotron3_5_asr import configuration_nemotron3_5_asr
from transformers.models.nemotron3_5_asr import modeling_nemotron3_5_asr
from transformers.models.nemotron_asr_streaming import configuration_nemotron_asr_streaming

from models.nemotron.nemotron_3_5_asr_streaming.export import extension as nemotron_ext
from models.nemotron.nemotron_3_5_asr_streaming.export import modules
from models.nemotron.nemotron_3_5_asr_streaming.export import nemotron_3_5_asr_streaming as nemotron_lib
from models.nemotron.nemotron_3_5_asr_streaming.export import test_fixtures
from models.nemotron.nemotron_3_5_asr_streaming.runner import nemotron_3_5_asr_streaming_pb2
from ai_edge_litert.compiled_model import CompiledModel
from litert_lm_builder.runtime.proto import speech2text_metadata_pb2

_EXPECTED_ENCODE_INPUTS = frozenset({
    'mel_chunk',
    'is_first_chunk',
    'cache_k',
    'cache_v',
    'cache_conv',
    'sub_cache_0',
    'sub_cache_1',
    'sub_cache_2',
    'cache_len',
    'prompt_one_hot',
})
_EXPECTED_ENCODE_OUTPUTS = frozenset({
    'enc_out',
    'cache_k_out',
    'cache_v_out',
    'cache_conv_out',
    'sub_cache_0_out',
    'sub_cache_1_out',
    'sub_cache_2_out',
})
_EXPECTED_PREDICT_INPUTS = frozenset({'token_id', 'h_in', 'c_in'})
_EXPECTED_PREDICT_OUTPUTS = frozenset({'dec_out', 'h_out', 'c_out'})
_EXPECTED_JOINT_INPUTS = frozenset({'enc_frame', 'dec_out'})
_EXPECTED_JOINT_OUTPUTS = frozenset({'logits'})


def _make_tiny_config(
    *,
    num_mel_bins: int = 32,
    sliding_window: int = 57,
    num_hidden_layers: int = 2,
    hidden_size: int = 32,
    num_attention_heads: int = 4,
    intermediate_size: int = 64,
    conv_kernel_size: int = 5,
    subsampling_conv_channels: int = 16,
    decoder_hidden_size: int = 24,
    vocab_size: int = 32,
    blank_token_id: int = 31,
    num_prompts: int = 8,
    prompt_intermediate_size: int = 32,
    default_prompt_id: int = 5,
    default_num_lookahead_tokens: int = 3,
) -> configuration_nemotron3_5_asr.Nemotron3_5AsrConfig:
  """Builds a small deterministic `Nemotron3_5AsrConfig` matching real flags."""
  enc_cfg = (
      configuration_nemotron_asr_streaming.NemotronAsrStreamingEncoderConfig(
          hidden_size=hidden_size,
          num_hidden_layers=num_hidden_layers,
          num_attention_heads=num_attention_heads,
          intermediate_size=intermediate_size,
          hidden_act='silu',
          attention_bias=False,
          convolution_bias=False,
          conv_kernel_size=conv_kernel_size,
          subsampling_factor=8,
          subsampling_conv_channels=subsampling_conv_channels,
          num_mel_bins=num_mel_bins,
          subsampling_conv_kernel_size=3,
          subsampling_conv_stride=2,
          dropout=0.0,
          dropout_positions=0.0,
          layerdrop=0.0,
          activation_dropout=0.0,
          attention_dropout=0.0,
          max_position_embeddings=512,
          scale_input=False,
          sliding_window=sliding_window,
          default_num_lookahead_tokens=default_num_lookahead_tokens,
      )
  )
  return configuration_nemotron3_5_asr.Nemotron3_5AsrConfig(
      vocab_size=vocab_size,
      decoder_hidden_size=decoder_hidden_size,
      num_decoder_layers=2,
      hidden_act='relu',
      max_symbols_per_step=4,
      encoder_config=enc_cfg,
      pad_token_id=0,
      blank_token_id=blank_token_id,
      num_prompts=num_prompts,
      prompt_intermediate_size=prompt_intermediate_size,
      default_prompt_id=default_prompt_id,
  )


class Nemotron35AsrStreamingTest(absltest.TestCase):
  """Tests extension registration, key validation, parity, and LiteRT export."""

  def test_extension_discovery_and_dry_run(self):
    """Verifies extension lookup, checkpoint matching, and dry-run defaults."""
    ext = extension_lib.get_model_extension('nemotron3_5_asr')
    self.assertIsInstance(ext, nemotron_ext.Nemotron35AsrStreamingExtension)
    self.assertTrue(
        nemotron_ext.Nemotron35AsrStreamingExtension.match_checkpoint(
            'nvidia/nemotron-3.5-asr-streaming-0.6b',
            task='automatic_speech_recognition',
            config_dict={'model_type': 'nemotron3_5_asr'},
        )
    )
    self.assertTrue(
        nemotron_ext.Nemotron35AsrStreamingExtension.match_checkpoint(
            '/tmp/custom_dir',
            config_dict={'architectures': ['Nemotron3_5AsrForRNNT']},
        )
    )
    self.assertFalse(
        nemotron_ext.Nemotron35AsrStreamingExtension.match_checkpoint(
            'some/other-model',
            task='text_generation',
            config_dict={'model_type': 'llama'},
        )
    )

    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    test_fixtures.write_tiny_nemotron_checkpoint(ckpt_dir)

    plan = nemotron_ext.export(ckpt_dir, dry_run=True)
    self.assertEqual(plan.model_type, 'nemotron3_5_asr')
    self.assertEqual(plan.task, 'automatic_speech_recognition')
    self.assertEqual(
        plan.export_kwargs.get('quantization_recipe'), 'dynamic_wi8_afp32'
    )

    hf_plan = export_hf_export.export(ckpt_dir, dry_run=True)
    self.assertEqual(hf_plan.model_type, 'nemotron3_5_asr')
    self.assertEqual(hf_plan.task, 'automatic_speech_recognition')

  def test_extension_export_is_self_contained_on_fresh_import(self):
    """Verifies importing `extension` registers itself for `export()`."""
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    test_fixtures.write_tiny_nemotron_checkpoint(ckpt_dir)

    self.assertFalse(hasattr(nemotron_lib, 'export'))
    saved = {}
    for mt in nemotron_ext.Nemotron35AsrStreamingExtension.model_types:
      removed = extension_lib.unregister_model_extension(mt)
      if removed is not None:
        saved[mt] = removed
    try:
      self.assertIsNone(extension_lib.get_model_extension('nemotron3_5_asr'))
      reloaded = importlib.reload(nemotron_ext)
      plan = reloaded.export(ckpt_dir, dry_run=True)
      self.assertEqual(plan.model_type, 'nemotron3_5_asr')
      self.assertEqual(plan.task, 'automatic_speech_recognition')
      self.assertEqual(
          plan.export_kwargs.get('quantization_recipe'), 'dynamic_wi8_afp32'
      )
    finally:
      for mt, ext_obj in saved.items():
        if extension_lib.get_model_extension(mt) is None:
          extension_lib.register_model_extension(mt)(ext_obj)

  def test_generic_asr_sample_input_raises_not_implemented(self):
    """Prevents silent broken export via generic `export_asr_models`."""
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    test_fixtures.write_tiny_nemotron_checkpoint(ckpt_dir)

    # dry_run=True via export_hf still resolves the plan cleanly.
    hf_plan = export_hf_export.export(ckpt_dir, dry_run=True)
    self.assertEqual(hf_plan.model_type, 'nemotron3_5_asr')

    model = nemotron_lib.Nemotron35AsrStreaming(ckpt_dir)
    with self.assertRaisesRegex(
        NotImplementedError, 'extension\\.export.*export_main'
    ):
      model.get_encoder_sample_input(processed_audio=None)
    with self.assertRaisesRegex(
        NotImplementedError, 'extension\\.export.*export_main'
    ):
      model.get_decoder_sample_input(encoder_output=None, num_tokens=1)

  def test_expected_checkpoint_keys_full_model_count(self):
    """Verifies the full 0.6B config requires all 655 safetensors keys."""
    full_enc = (
        configuration_nemotron_asr_streaming.NemotronAsrStreamingEncoderConfig(
            hidden_size=1024,
            num_hidden_layers=24,
            num_attention_heads=8,
            intermediate_size=4096,
            attention_bias=False,
            convolution_bias=False,
            conv_kernel_size=9,
            subsampling_factor=8,
            subsampling_conv_channels=256,
            num_mel_bins=128,
            scale_input=False,
            sliding_window=57,
            default_num_lookahead_tokens=3,
        )
    )
    full_cfg = configuration_nemotron3_5_asr.Nemotron3_5AsrConfig(
        vocab_size=13088,
        decoder_hidden_size=640,
        num_decoder_layers=2,
        encoder_config=full_enc,
        blank_token_id=13087,
        num_prompts=128,
        prompt_intermediate_size=2048,
        default_prompt_id=101,
    )
    keys = nemotron_lib.expected_checkpoint_keys(full_cfg)
    self.assertLen(keys, 655)

  def test_verify_checkpoint_keys_single_sharded_missing_extra(self):
    """Verifies single/sharded key checks and missing/extra key rejections."""
    tmpdir = self.create_tempdir().full_path
    cfg = _make_tiny_config()

    single_dir = os.path.join(tmpdir, 'single')
    test_fixtures.write_tiny_nemotron_checkpoint(single_dir, sharded=False)
    nemotron_lib.verify_checkpoint_keys(single_dir, cfg)

    sharded_dir = os.path.join(tmpdir, 'sharded')
    test_fixtures.write_tiny_nemotron_checkpoint(sharded_dir, sharded=True)
    nemotron_lib.verify_checkpoint_keys(sharded_dir, cfg)

    # Reject missing key.
    missing_dir = os.path.join(tmpdir, 'missing')
    test_fixtures.write_tiny_nemotron_checkpoint(missing_dir, sharded=False)
    state = safetensors.torch.load_file(
        os.path.join(missing_dir, 'model.safetensors')
    )
    state.pop('joint.head.bias')
    safetensors.torch.save_file(
        state, os.path.join(missing_dir, 'model.safetensors')
    )
    with self.assertRaisesRegex(ValueError, 'missing keys.*joint.head.bias'):
      nemotron_lib.verify_checkpoint_keys(missing_dir, cfg)

    # Reject unexpected extra key.
    extra_dir = os.path.join(tmpdir, 'extra')
    test_fixtures.write_tiny_nemotron_checkpoint(extra_dir, sharded=False)
    state = safetensors.torch.load_file(
        os.path.join(extra_dir, 'model.safetensors')
    )
    state['unexpected.extra.weight'] = torch.zeros((2, 2), dtype=torch.float32)
    safetensors.torch.save_file(
        state, os.path.join(extra_dir, 'model.safetensors')
    )
    with self.assertRaisesRegex(
        ValueError, 'unexpected keys.*unexpected.extra.weight'
    ):
      nemotron_lib.verify_checkpoint_keys(extra_dir, cfg)

  def test_list_checkpoint_keys_rejects_path_traversal_and_invalid_shards(self):
    """Rejects relative traversal, absolute paths, symlinks, and non-strings."""
    tmpdir = self.create_tempdir().full_path
    outside_shard = os.path.join(tmpdir, 'outside.safetensors')
    safetensors.torch.save_file(
        {'dummy.weight': torch.zeros((2, 2), dtype=torch.float32)},
        outside_shard,
    )

    # 1. Parent directory traversal (`../outside.safetensors`).
    traversal_dir = os.path.join(tmpdir, 'traversal')
    os.makedirs(traversal_dir)
    with open(
        os.path.join(traversal_dir, 'model.safetensors.index.json'), 'w'
    ) as f:
      json.dump({'weight_map': {'dummy.weight': '../outside.safetensors'}}, f)
    with self.assertRaisesRegex(
        ValueError, 'Shard path escapes checkpoint directory'
    ):
      checkpoint_utils.list_checkpoint_keys(traversal_dir)

    # 2. Absolute shard path (`/abs/path.safetensors`).
    abs_dir = os.path.join(tmpdir, 'abs_path')
    os.makedirs(abs_dir)
    with open(os.path.join(abs_dir, 'model.safetensors.index.json'), 'w') as f:
      json.dump({'weight_map': {'dummy.weight': outside_shard}}, f)
    with self.assertRaisesRegex(
        ValueError,
        'Absolute shard path is not allowed|Shard path escapes checkpoint'
        ' directory',
    ):
      checkpoint_utils.list_checkpoint_keys(abs_dir)

    # 3. Symlink inside checkpoint dir pointing outside.
    symlink_dir = os.path.join(tmpdir, 'symlink_escape')
    os.makedirs(symlink_dir)
    os.symlink(outside_shard, os.path.join(symlink_dir, 'linked.safetensors'))
    with open(
        os.path.join(symlink_dir, 'model.safetensors.index.json'), 'w'
    ) as f:
      json.dump({'weight_map': {'dummy.weight': 'linked.safetensors'}}, f)
    with self.assertRaisesRegex(
        ValueError, 'Shard path escapes checkpoint directory'
    ):
      checkpoint_utils.list_checkpoint_keys(symlink_dir)

    # 4. Non-string shard entry in weight_map.
    bad_type_dir = os.path.join(tmpdir, 'bad_type')
    os.makedirs(bad_type_dir)
    with open(
        os.path.join(bad_type_dir, 'model.safetensors.index.json'), 'w'
    ) as f:
      json.dump({'weight_map': {'dummy.weight': 123}}, f)
    with self.assertRaisesRegex(ValueError, 'Invalid shard name'):
      checkpoint_utils.list_checkpoint_keys(bad_type_dir)

  def test_streaming_parity_vs_hf_transformers_all_lookaheads(self):
    """Verifies streaming parity vs HF Nemotron3_5AsrForRNNT (r=0,3,6,13)."""
    cfg = _make_tiny_config(sliding_window=57, num_mel_bins=32)
    torch.manual_seed(7)
    hf_model = (
        modeling_nemotron3_5_asr.Nemotron3_5AsrForRNNT(cfg).float().eval()
    )

    encoder = modules.StreamingConformerEncoder(cfg, num_lookahead_tokens=3)
    predictor = modules.StreamingRnntPredictor(cfg)
    joint = modules.StreamingRnntJoint(cfg)
    modules.load_streaming_weights_from_state_dict(
        encoder, predictor, joint, hf_model.state_dict()
    )
    encoder.eval()
    predictor.eval()
    joint.eval()

    prompt_id = 4
    prompt_ids_hf = torch.tensor([prompt_id], dtype=torch.long)
    prompt_one_hot = torch.zeros((1, int(cfg.num_prompts)), dtype=torch.float32)
    prompt_one_hot[0, prompt_id] = 1.0

    left_ctx = int(cfg.encoder_config.sliding_window) - 1
    num_layers = int(cfg.encoder_config.num_hidden_layers)
    num_heads = int(cfg.encoder_config.num_attention_heads)
    hidden_size = int(cfg.encoder_config.hidden_size)
    head_dim = hidden_size // num_heads
    conv_left_pad = int(cfg.encoder_config.conv_kernel_size) - 1
    sub_ch = int(cfg.encoder_config.subsampling_conv_channels)
    padded_freqs, _ = modules.compute_subsampling_freq_dims(
        int(cfg.encoder_config.num_mel_bins), 8
    )

    with torch.no_grad():
      for lookahead in (0, 3, 6, 13):
        encoder.set_num_lookahead_tokens(lookahead)
        chunk_frames = lookahead + 1
        mel_step = 8 * chunk_frames
        mel_first = 1 + 8 * lookahead

        cache_k = torch.zeros(
            (num_layers, num_heads, left_ctx, head_dim), dtype=torch.float32
        )
        cache_v = torch.zeros_like(cache_k)
        cache_conv = torch.zeros(
            (num_layers, 1, hidden_size, conv_left_pad), dtype=torch.float32
        )
        sub_c0 = torch.zeros((1, 1, 1, padded_freqs[0]), dtype=torch.float32)
        sub_c1 = torch.zeros(
            (1, sub_ch, 1, padded_freqs[1]), dtype=torch.float32
        )
        sub_c2 = torch.zeros(
            (1, sub_ch, 1, padded_freqs[2]), dtype=torch.float32
        )
        seen_frames = 0

        hf_past_kv = None
        hf_pad_cache = None

        # Run enough chunks to exceed `left_ctx` for r in {3, 6, 13} so FIFO
        # KV-cache eviction/shift is verified directly against HF Transformers.
        num_chunks = 3 if lookahead == 0 else (left_ctx // chunk_frames) + 2
        for chunk_idx in range(num_chunks):
          real_len = mel_first if chunk_idx == 0 else mel_step
          mel_real = torch.randn(
              (1, real_len, int(cfg.encoder_config.num_mel_bins)),
              dtype=torch.float32,
          )
          hf_out = hf_model.get_audio_features(
              input_features=mel_real,
              prompt_ids=prompt_ids_hf,
              use_cache=True,
              past_key_values=hf_past_kv,
              padding_cache=hf_pad_cache,
              num_lookahead_tokens=lookahead,
          )
          hf_past_kv = hf_out.past_key_values
          hf_pad_cache = hf_out.padding_cache

          if chunk_idx == 0:
            mel_in = torch.cat(
                [
                    torch.zeros(
                        (1, 7, int(cfg.encoder_config.num_mel_bins)),
                        dtype=torch.float32,
                    ),
                    mel_real,
                ],
                dim=1,
            )
            is_first = torch.ones((1,), dtype=torch.float32)
          else:
            mel_in = mel_real
            is_first = torch.zeros((1,), dtype=torch.float32)

          our_out = encoder(
              mel_chunk=mel_in,
              is_first_chunk=is_first,
              cache_k=cache_k,
              cache_v=cache_v,
              cache_conv=cache_conv,
              sub_cache_0=sub_c0,
              sub_cache_1=sub_c1,
              sub_cache_2=sub_c2,
              cache_len=torch.tensor(
                  [min(left_ctx, seen_frames)], dtype=torch.int32
              ),
              prompt_one_hot=prompt_one_hot,
          )
          torch.testing.assert_close(
              our_out['enc_out'],
              hf_out.pooler_output,
              atol=1e-4,
              rtol=1e-4,
              msg=f'Mismatch for lookahead={lookahead}, chunk_idx={chunk_idx}',
          )
          cache_k = our_out['cache_k_out']
          cache_v = our_out['cache_v_out']
          cache_conv = our_out['cache_conv_out']
          sub_c0 = our_out['sub_cache_0_out']
          sub_c1 = our_out['sub_cache_1_out']
          sub_c2 = our_out['sub_cache_2_out']
          seen_frames += chunk_frames

        self.assertGreater(
            seen_frames if lookahead > 0 else left_ctx + 1,
            left_ctx,
            f'Expected FIFO KV eviction for lookahead={lookahead}',
        )

      # Also verify FIFO KV-cache eviction for `r = 0` (`chunk_frames = 1`)
      # using a compact sliding_window=5 (`left_ctx = 4`) across 7 chunks.
      small_win_cfg = _make_tiny_config(sliding_window=5, num_mel_bins=32)
      torch.manual_seed(11)
      hf_small = (
          modeling_nemotron3_5_asr.Nemotron3_5AsrForRNNT(small_win_cfg)
          .float()
          .eval()
      )
      enc_small = modules.StreamingConformerEncoder(
          small_win_cfg, num_lookahead_tokens=0
      )
      pred_small = modules.StreamingRnntPredictor(small_win_cfg)
      joint_small = modules.StreamingRnntJoint(small_win_cfg)
      modules.load_streaming_weights_from_state_dict(
          enc_small, pred_small, joint_small, hf_small.state_dict()
      )
      enc_small.eval()
      s_left = 4
      s_k = torch.zeros(
          (num_layers, num_heads, s_left, head_dim), dtype=torch.float32
      )
      s_v = torch.zeros_like(s_k)
      s_conv = torch.zeros(
          (num_layers, 1, hidden_size, conv_left_pad), dtype=torch.float32
      )
      s_c0 = torch.zeros((1, 1, 1, padded_freqs[0]), dtype=torch.float32)
      s_c1 = torch.zeros((1, sub_ch, 1, padded_freqs[1]), dtype=torch.float32)
      s_c2 = torch.zeros((1, sub_ch, 1, padded_freqs[2]), dtype=torch.float32)
      hf_skv, hf_spad = None, None
      for chunk_idx in range(7):
        real_len = 1 if chunk_idx == 0 else 8
        mel_real = torch.randn((1, real_len, 32), dtype=torch.float32)
        hf_out = hf_small.get_audio_features(
            input_features=mel_real,
            prompt_ids=prompt_ids_hf,
            use_cache=True,
            past_key_values=hf_skv,
            padding_cache=hf_spad,
            num_lookahead_tokens=0,
        )
        hf_skv, hf_spad = hf_out.past_key_values, hf_out.padding_cache
        if chunk_idx == 0:
          mel_in = torch.cat(
              [torch.zeros((1, 7, 32), dtype=torch.float32), mel_real], dim=1
          )
          is_first = torch.ones((1,), dtype=torch.float32)
        else:
          mel_in = mel_real
          is_first = torch.zeros((1,), dtype=torch.float32)
        our_out = enc_small(
            mel_chunk=mel_in,
            is_first_chunk=is_first,
            cache_k=s_k,
            cache_v=s_v,
            cache_conv=s_conv,
            sub_cache_0=s_c0,
            sub_cache_1=s_c1,
            sub_cache_2=s_c2,
            cache_len=torch.tensor([min(s_left, chunk_idx)], dtype=torch.int32),
            prompt_one_hot=prompt_one_hot,
        )
        torch.testing.assert_close(
            our_out['enc_out'],
            hf_out.pooler_output,
            atol=1e-4,
            rtol=1e-4,
            msg=f'Eviction mismatch for r=0, chunk_idx={chunk_idx}',
        )
        s_k = our_out['cache_k_out']
        s_v = our_out['cache_v_out']
        s_conv = our_out['cache_conv_out']
        s_c0 = our_out['sub_cache_0_out']
        s_c1 = our_out['sub_cache_1_out']
        s_c2 = our_out['sub_cache_2_out']

      # Verify predictor + joint numerical parity over multiple RNN-T steps.
      h_state = torch.zeros(
          (int(cfg.num_decoder_layers), 1, int(cfg.decoder_hidden_size)),
          dtype=torch.float32,
      )
      c_state = torch.zeros_like(h_state)
      hf_dec_cache = modeling_nemotron3_5_asr.Nemotron3_5AsrRNNTDecoderCache(
          cfg
      )
      enc_frame = torch.randn(
          (1, int(cfg.decoder_hidden_size)), dtype=torch.float32
      )
      for tok in (int(cfg.blank_token_id), 1, 2, 5):
        pred_out = predictor(
            token_id=torch.tensor([[tok]], dtype=torch.int32),
            h_in=h_state,
            c_in=c_state,
        )
        h_state = pred_out['h_out']
        c_state = pred_out['c_out']
        our_logits = joint(enc_frame=enc_frame, dec_out=pred_out['dec_out'])[
            'logits'
        ]

        hf_dec_out = hf_model.decoder(
            torch.tensor([[tok]], dtype=torch.long), cache=hf_dec_cache
        )
        hf_logits = hf_model.joint(
            decoder_hidden_states=hf_dec_out[:, 0, :],
            encoder_hidden_states=enc_frame,
        )
        torch.testing.assert_close(
            pred_out['dec_out'], hf_dec_out[:, 0, :], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(our_logits, hf_logits, atol=1e-5, rtol=1e-5)

  def test_export_litertlm_compiled_model_parity_and_peek(self):
    """Verifies .litertlm peek, CompiledModel parity, and INT8 quantization."""
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    out_fp32 = os.path.join(tmpdir, 'out_fp32')
    out_int8 = os.path.join(tmpdir, 'out_int8')
    test_fixtures.write_tiny_nemotron_checkpoint(
        ckpt_dir, sliding_window=9, num_mel_bins=32, sharded=False
    )

    # 1. FP32 export + keep intermediate .tflite for direct CompiledModel check.
    plan = nemotron_ext.export(
        ckpt_dir,
        output_dir=out_fp32,
        quantization_recipe='none',
        num_lookahead_tokens=3,
        bundle_litert_lm=True,
        keep_temporary_files=True,
    )
    litertlm_path = os.path.join(out_fp32, 'model.litertlm')
    self.assertTrue(os.path.exists(litertlm_path))
    self.assertIsNotNone(plan.artifacts)
    tflite_path = plan.artifacts.prefill_decode_model_path
    self.assertTrue(tflite_path and os.path.exists(tflite_path))

    # 2. Verify `.litertlm` structure & unpacked custom proto via litertlm_peek.
    dump_dir = os.path.join(tmpdir, 'unpacked')
    os.makedirs(dump_dir, exist_ok=True)
    peek_text = omni_testing.inspect_litertlm_bundle(
        litertlm_path, dump_files_dir=dump_dir
    )
    self.assertIn('Speech2TextMetadataProto', peek_text)
    self.assertIn('HF_Tokenizer_Zlib', peek_text)
    self.assertIn('tf_lite_encoder_decoder', peek_text)
    self.assertIn(
        'type.googleapis.com/litert.lm.proto.Nemotron35AsrStreaming', peek_text
    )

    pbtext_path = os.path.join(dump_dir, 'Speech2TextMetadataProto.pbtext')
    self.assertTrue(os.path.exists(pbtext_path))
    with open(pbtext_path, 'r') as f:
      s2t_meta = text_format.Parse(
          f.read(), speech2text_metadata_pb2.Speech2TextMetadata()
      )
    self.assertEqual(s2t_meta.sample_rate_hz, 16000)
    self.assertEqual(s2t_meta.vocab_size, 32)
    self.assertEqual(s2t_meta.blank_token_id, 31)
    self.assertEqual(list(s2t_meta.decode_start_token_ids), [31])
    self.assertTrue(s2t_meta.asr_model_type.HasField('custom_model'))
    custom_cfg = nemotron_3_5_asr_streaming_pb2.Nemotron35AsrStreaming()
    self.assertTrue(s2t_meta.asr_model_type.custom_model.Unpack(custom_cfg))
    self.assertEqual(custom_cfg.num_mel_bins, 32)
    self.assertEqual(custom_cfg.left_context_frames, 8)
    self.assertEqual(custom_cfg.num_lookahead_tokens, 3)
    self.assertEqual(custom_cfg.default_prompt_id, 5)
    self.assertEqual(custom_cfg.prompt_dictionary['en-US'], 0)
    self.assertEqual(custom_cfg.prompt_dictionary['auto'], 5)

    # 3. Verify LiteRT CompiledModel signatures, exact tensor names & parity.
    ref_wrapper = nemotron_lib.Nemotron35AsrStreaming(
        ckpt_dir, num_lookahead_tokens=3
    )
    with CompiledModel.from_file(tflite_path) as cm:
      sigs = cm.get_signature_list()
      self.assertEqual(set(sigs.keys()), {'encode', 'predict', 'joint'})
      self.assertEqual(set(sigs['encode']['inputs']), _EXPECTED_ENCODE_INPUTS)
      self.assertEqual(set(sigs['encode']['outputs']), _EXPECTED_ENCODE_OUTPUTS)
      self.assertEqual(set(sigs['predict']['inputs']), _EXPECTED_PREDICT_INPUTS)
      self.assertEqual(
          set(sigs['predict']['outputs']), _EXPECTED_PREDICT_OUTPUTS
      )
      self.assertEqual(set(sigs['joint']['inputs']), _EXPECTED_JOINT_INPUTS)
      self.assertEqual(set(sigs['joint']['outputs']), _EXPECTED_JOINT_OUTPUTS)

      rng = np.random.RandomState(42)
      enc_in_pt = ref_wrapper.get_encode_sample_kwargs()
      enc_in_pt['mel_chunk'] = torch.from_numpy(
          rng.randn(*enc_in_pt['mel_chunk'].shape).astype(np.float32)
      )
      enc_in_pt['mel_chunk'][:, :7, :] = 0.0
      enc_in_np = {k: v.numpy() for k, v in enc_in_pt.items()}

      with torch.no_grad():
        ref_enc0 = ref_wrapper.get_encoder()(**enc_in_pt)
      lrt_enc0 = omni_testing.run_tflite_signature(
          cm, enc_in_np, signature_name='encode'
      )
      for out_name, ref_tensor in ref_enc0.items():
        np.testing.assert_allclose(
            lrt_enc0[out_name],
            ref_tensor.numpy(),
            rtol=1e-4,
            atol=1e-4,
            err_msg=f'Chunk-0 mismatch on encode output {out_name}',
        )

      # Run Chunk 1 using ping-ponged caches from Chunk 0.
      enc_in_pt_1 = dict(enc_in_pt)
      enc_in_pt_1['mel_chunk'] = torch.from_numpy(
          rng.randn(*enc_in_pt['mel_chunk'].shape).astype(np.float32)
      )
      enc_in_pt_1['is_first_chunk'] = torch.zeros((1,), dtype=torch.float32)
      enc_in_pt_1['cache_len'] = torch.tensor([4], dtype=torch.int32)
      enc_in_pt_1['cache_k'] = ref_enc0['cache_k_out']
      enc_in_pt_1['cache_v'] = ref_enc0['cache_v_out']
      enc_in_pt_1['cache_conv'] = ref_enc0['cache_conv_out']
      enc_in_pt_1['sub_cache_0'] = ref_enc0['sub_cache_0_out']
      enc_in_pt_1['sub_cache_1'] = ref_enc0['sub_cache_1_out']
      enc_in_pt_1['sub_cache_2'] = ref_enc0['sub_cache_2_out']
      with torch.no_grad():
        ref_enc1 = ref_wrapper.get_encoder()(**enc_in_pt_1)
      lrt_enc1 = omni_testing.run_tflite_signature(
          cm,
          {k: v.numpy() for k, v in enc_in_pt_1.items()},
          signature_name='encode',
      )
      np.testing.assert_allclose(
          lrt_enc1['enc_out'], ref_enc1['enc_out'].numpy(), rtol=1e-4, atol=1e-4
      )

      # Verify predict + joint parity.
      pred_in_pt = ref_wrapper.get_predict_sample_kwargs()
      pred_in_pt['token_id'] = torch.tensor([[2]], dtype=torch.int32)
      ref_pred = omni_testing.assert_tflite_parity(
          tflite_path,
          ref_wrapper.get_predictor(),
          pred_in_pt,
          signature_name='predict',
      )
      omni_testing.assert_tflite_parity(
          tflite_path,
          ref_wrapper.get_joint(),
          {
              'enc_frame': ref_enc1['enc_out'][:, 0, :],
              'dec_out': torch.from_numpy(ref_pred['dec_out']),
          },
          signature_name='joint',
      )

    # 4. Verify default INT8 dynamic quantization succeeds cleanly.
    int8_plan = nemotron_ext.export(
        ckpt_dir,
        output_dir=out_int8,
        quantization_recipe='dynamic_wi8_afp32',
        num_lookahead_tokens=3,
        bundle_litert_lm=True,
        keep_temporary_files=True,
    )
    int8_litertlm = os.path.join(out_int8, 'model.litertlm')
    self.assertTrue(os.path.exists(int8_litertlm))
    self.assertLess(
        os.path.getsize(int8_litertlm), os.path.getsize(litertlm_path)
    )
    # `keep_temporary_files=True` must preserve the intermediate FP32 model.
    fp32_intermediate = os.path.join(out_int8, 'asr_model.tflite')
    self.assertTrue(os.path.exists(fp32_intermediate))
    self.assertNotEqual(
        int8_plan.artifacts.prefill_decode_model_path, fp32_intermediate
    )
    with CompiledModel.from_file(
        int8_plan.artifacts.prefill_decode_model_path
    ) as cm_int8:
      self.assertEqual(
          set(cm_int8.get_signature_list().keys()),
          {'encode', 'predict', 'joint'},
      )

    # 5. Verify `bundle_litert_lm=False` writes `.tflite` into output_dir.
    out_raw = os.path.join(tmpdir, 'out_raw_tflite')
    raw_plan = nemotron_ext.export(
        ckpt_dir,
        output_dir=out_raw,
        quantization_recipe='none',
        num_lookahead_tokens=3,
        bundle_litert_lm=False,
        keep_temporary_files=False,
    )
    self.assertIsNotNone(raw_plan.artifacts)
    raw_tflite = raw_plan.artifacts.prefill_decode_model_path
    self.assertEqual(raw_tflite, os.path.join(out_raw, 'asr_model.tflite'))
    self.assertTrue(os.path.exists(raw_tflite))

    # 6. Verify `keep_temporary_files=False` cleans up FP32 intermediate on
    # quantized export.
    out_int8_clean = os.path.join(tmpdir, 'out_int8_clean')
    clean_plan = nemotron_ext.export(
        ckpt_dir,
        output_dir=out_int8_clean,
        quantization_recipe='dynamic_wi8_afp32',
        num_lookahead_tokens=3,
        bundle_litert_lm=False,
        keep_temporary_files=False,
    )
    self.assertIsNotNone(clean_plan.artifacts)
    self.assertTrue(
        os.path.exists(clean_plan.artifacts.prefill_decode_model_path)
    )
    self.assertFalse(
        os.path.exists(os.path.join(out_int8_clean, 'asr_model.tflite'))
    )


if __name__ == '__main__':
  absltest.main()
