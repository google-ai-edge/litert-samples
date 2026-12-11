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
"""Unit, key-schema, and LiteRT parity tests for OpenBMB VoxCPM1.5 exporter."""

import json
import math
import os
import shutil
import tempfile
from typing import Any

from absl.testing import absltest
from google.protobuf import text_format
from litert_torch.generative.export_hf import export as export_script
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import exportables
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import omni_testing
from litert_torch.generative.export_hf.model_ext.bonsai_flux2 import modeling_flux2
import numpy as np
import safetensors.torch
import torch
import torch.nn.functional as F
from torch.nn.utils import weight_norm

from models.openbmb.voxcpm.export import export_main
from models.openbmb.voxcpm.export import extension as voxcpm_ext
from models.openbmb.voxcpm.export import modules
from models.openbmb.voxcpm.export import test_fixtures
from models.openbmb.voxcpm.export import voxcpm
from models.openbmb.voxcpm.runner import voxcpm_pb2
from ai_edge_litert.compiled_model import CompiledModel
from litert_lm_builder.runtime.proto import text2speech_metadata_pb2
from ai_edge_litert import schema_py_generated as schema_fb


def _run_reference_minicpm4_backbone(
    backbone: modules.MiniCpmBackbone,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    is_causal: bool,
) -> torch.Tensor:
  """Independent PyTorch reference using `F.scaled_dot_product_attention`."""
  cfg = backbone.config
  bsz, seq_len, _ = hidden_states.shape
  head_dim = cfg.head_dim

  orig_max_pos = cfg.rope_scaling.original_max_position_embeddings
  scale = cfg.max_position_embeddings / max(orig_max_pos, 1)
  scaling_factor = (
      math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
      if (scale > 1.0 and orig_max_pos > 1)
      else 1.0
  )
  factors = (
      cfg.rope_scaling.long_factor
      if cfg.max_position_embeddings > orig_max_pos
      else cfg.rope_scaling.short_factor
  )
  inv_freq = 1.0 / (
      cfg.rope_theta
      ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
  )
  t = torch.arange(int(position_ids.max().item()) + 1, dtype=torch.float32)
  freqs = (
      torch.outer(t, 1.0 / torch.tensor(factors, dtype=torch.float32))
      * inv_freq
  )
  emb = torch.cat((freqs, freqs), dim=-1)
  pos = position_ids.to(torch.long)
  cos = (emb.cos() * scaling_factor)[pos].unsqueeze(1)
  sin = (emb.sin() * scaling_factor)[pos].unsqueeze(1)

  def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    xf = x.to(torch.float32)
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)
    return (xf * rms).to(x.dtype) * weight

  def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

  residual_scale = (
      cfg.scale_depth / math.sqrt(cfg.num_hidden_layers) if cfg.use_mup else 1.0
  )
  h = hidden_states
  for layer in backbone.layers:
    normed = _rms_norm(h, layer.input_layernorm.weight)
    q = (
        layer.self_attn.q_proj(normed)
        .view(bsz, seq_len, cfg.num_attention_heads, head_dim)
        .transpose(1, 2)
    )
    k = (
        layer.self_attn.k_proj(normed)
        .view(bsz, seq_len, cfg.num_key_value_heads, head_dim)
        .transpose(1, 2)
    )
    v = (
        layer.self_attn.v_proj(normed)
        .view(bsz, seq_len, cfg.num_key_value_heads, head_dim)
        .transpose(1, 2)
    )
    if not cfg.no_rope:
      q = q * cos + _rotate_half(q) * sin
      k = k * cos + _rotate_half(k) * sin
    attn_out = F.scaled_dot_product_attention(
        q, k, v, is_causal=is_causal, enable_gqa=True
    )
    attn_out = layer.self_attn.o_proj(
        attn_out.transpose(1, 2).reshape(bsz, seq_len, cfg.hidden_size)
    )
    h = h + attn_out * residual_scale
    mlp_in = _rms_norm(h, layer.post_attention_layernorm.weight)
    mlp_out = layer.mlp.down_proj(
        F.silu(layer.mlp.gate_proj(mlp_in)) * layer.mlp.up_proj(mlp_in)
    )
    h = h + mlp_out * residual_scale
  return _rms_norm(h, backbone.norm.weight)


def _inspect_tflite_rope_and_fc_types(
    tflite_path: str, expected_inv_freq: np.ndarray
) -> tuple[int, set[int], bool]:
  """Verifies FlatBuffer has 0 EMBEDDING_LOOKUP and FP32 RoPE inv_freq."""
  with open(tflite_path, 'rb') as f:
    buf = bytearray(f.read())
  model = schema_fb.Model.GetRootAsModel(buf, 0)
  opcodes = [
      (oc := model.OperatorCodes(i)).BuiltinCode() or oc.DeprecatedBuiltinCode()
      for i in range(model.OperatorCodesLength())
  ]
  embedding_lookup_count = 0
  fc_weight_types: set[int] = set()
  found_fp32_inv_freq = False
  inv_freq_flat = np.ascontiguousarray(
      expected_inv_freq, dtype=np.float32
  ).reshape(-1)

  for sg_idx in range(model.SubgraphsLength()):
    sg = model.Subgraphs(sg_idx)
    for op_idx in range(sg.OperatorsLength()):
      op = sg.Operators(op_idx)
      builtin = opcodes[op.OpcodeIndex()]
      if builtin == schema_fb.BuiltinOperator.EMBEDDING_LOOKUP:
        embedding_lookup_count += 1
      elif builtin == schema_fb.BuiltinOperator.FULLY_CONNECTED:
        fc_weight_types.add(sg.Tensors(op.Inputs(1)).Type())

    for t_idx in range(sg.TensorsLength()):
      tensor = sg.Tensors(t_idx)
      b_idx = tensor.Buffer()
      if (
          tensor.Type() != schema_fb.TensorType.FLOAT32
          or b_idx <= 0
          or b_idx >= model.BuffersLength()
      ):
        continue
      raw_buf = model.Buffers(b_idx)
      if raw_buf.DataLength() != inv_freq_flat.nbytes:
        continue
      vals = np.frombuffer(bytes(raw_buf.DataAsNumpy()), dtype=np.float32)
      if np.allclose(vals, inv_freq_flat, rtol=1e-6, atol=1e-6):
        found_fp32_inv_freq = True
  return embedding_lookup_count, fc_weight_types, found_fp32_inv_freq


def _assert_voxcpm_gpu_compatible(tflite_path: str) -> None:
  """Asserts 0 GATHER_ND/BROADCAST_TO/SELECT_V2, rank <= 4, 1D INT32 GATHER."""
  omni_testing.assert_gpu_compatible_tflite(
      tflite_path,
      max_rank=4,
      forbidden_ops=(
          schema_fb.BuiltinOperator.BROADCAST_TO,
          schema_fb.BuiltinOperator.GATHER_ND,
          schema_fb.BuiltinOperator.SELECT_V2,
      ),
  )
  with open(tflite_path, 'rb') as f:
    buf = f.read()
  model = schema_fb.Model.GetRootAsModel(buf, 0)
  opcodes = [
      max(
          (oc := model.OperatorCodes(i)).BuiltinCode(),
          oc.DeprecatedBuiltinCode(),
      )
      for i in range(model.OperatorCodesLength())
  ]
  for sg_idx in range(model.SubgraphsLength()):
    sg = model.Subgraphs(sg_idx)
    for op_idx in range(sg.OperatorsLength()):
      op = sg.Operators(op_idx)
      if opcodes[op.OpcodeIndex()] == schema_fb.BuiltinOperator.GATHER:
        idx_tensor = sg.Tensors(op.Inputs(1))
        if idx_tensor.ShapeLength() != 1:
          raise AssertionError(
              f'GATHER indices tensor {idx_tensor.Name()!r} has rank '
              f'{idx_tensor.ShapeLength()} != 1 in {tflite_path}.'
          )
        if idx_tensor.Type() != schema_fb.TensorType.INT32:
          raise AssertionError(
              f'GATHER indices tensor {idx_tensor.Name()!r} has type '
              f'{idx_tensor.Type()} != INT32 in {tflite_path}.'
          )


class VoxCpmTest(absltest.TestCase):
  """Tests for OpenBMB VoxCPM1.5 modules, schema verification, and export."""

  def test_extension_auto_discovery_and_dry_run(self):
    """Verifies extension auto-discovery, checkpoint matching, and dry-run."""
    ext = extension_lib.get_model_extension('voxcpm')
    self.assertIsInstance(ext, voxcpm_ext.VoxCpmExtension)
    self.assertIs(exportables.get_tts_model_cls('voxcpm'), voxcpm.VoxCpm)
    self.assertTrue(
        voxcpm_ext.VoxCpmExtension.match_checkpoint(
            '/tmp/any',
            task='text_to_speech',
            config_dict={'architecture': 'voxcpm'},
        )
    )
    self.assertTrue(
        voxcpm_ext.VoxCpmExtension.match_checkpoint(
            '/tmp/any',
            task='text_to_speech',
            config_dict={
                'lm_config': {},
                'dit_config': {},
                'audio_vae_config': {},
            },
        )
    )
    self.assertTrue(
        voxcpm_ext.VoxCpmExtension.match_checkpoint(
            'openbmb/VoxCPM1.5', task='text_to_speech'
        )
    )
    self.assertFalse(
        voxcpm_ext.VoxCpmExtension.match_checkpoint(
            'openbmb/VoxCPM1.5', task=None
        )
    )
    self.assertFalse(
        voxcpm_ext.VoxCpmExtension.match_checkpoint(
            '/tmp/llama',
            task='text_to_speech',
            config_dict={'model_type': 'llama'},
        )
    )
    self.assertFalse(
        voxcpm_ext.VoxCpmExtension.match_checkpoint(
            'openbmb/VoxCPM1.5', task='text_to_image'
        )
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt_dir = os.path.join(tmpdir, 'ckpt')
      test_fixtures.write_tiny_voxcpm_checkpoint(ckpt_dir)
      plan_hf = export_script.export(model=ckpt_dir, dry_run=True)
      plan_cli = export_main.export_voxcpm(model_path=ckpt_dir, dry_run=True)
      self.assertEqual(plan_hf.model_type, 'voxcpm')
      self.assertEqual(plan_hf.task, 'text_to_speech')
      self.assertEqual(plan_hf.model_type, plan_cli.model_type)
      self.assertEqual(plan_hf.task, plan_cli.task)
      self.assertEqual(
          dict(plan_hf.export_kwargs), dict(plan_cli.export_kwargs)
      )

  def test_full_scale_voxcpm1_5_schema_467_main_and_299_vae_keys(self):
    """Verifies full-scale VoxCPM1.5 key count and tensor shapes on meta."""
    real_config = {
        'architecture': 'voxcpm',
        'lm_config': {
            'hidden_size': 1024,
            'intermediate_size': 4096,
            'max_position_embeddings': 32768,
            'num_attention_heads': 16,
            'num_hidden_layers': 24,
            'num_key_value_heads': 2,
            'rms_norm_eps': 1e-5,
            'rope_theta': 10000,
            'rope_scaling': {
                'type': 'longrope',
                'long_factor': list(modules.RopeScalingConfig().long_factor),
                'short_factor': list(modules.RopeScalingConfig().short_factor),
                'original_max_position_embeddings': 32768,
            },
            'vocab_size': 73448,
            'scale_emb': 12,
            'dim_model_base': 256,
            'scale_depth': 1.4,
            'use_mup': False,
        },
        'patch_size': 4,
        'feat_dim': 64,
        'scalar_quantization_latent_dim': 256,
        'scalar_quantization_scale': 9,
        'residual_lm_num_layers': 8,
        'encoder_config': {
            'hidden_dim': 1024,
            'ffn_dim': 4096,
            'num_heads': 16,
            'num_layers': 8,
        },
        'dit_config': {
            'hidden_dim': 1024,
            'ffn_dim': 4096,
            'num_heads': 16,
            'num_layers': 8,
            'cfm_config': {'inference_cfg_rate': 2.0},
        },
        'audio_vae_config': {
            'encoder_dim': 64,
            'encoder_rates': [2, 3, 6, 7, 7],
            'latent_dim': 64,
            'decoder_dim': 2048,
            'decoder_rates': [7, 7, 6, 3, 2],
            'sample_rate': 44100,
        },
    }
    with tempfile.TemporaryDirectory() as tmpdir:
      with open(
          os.path.join(tmpdir, 'config.json'), 'w', encoding='utf-8'
      ) as f:
        json.dump(real_config, f)
      exporter = voxcpm.VoxCpm(tmpdir)
      self.assertEqual(exporter.audio_vae_config.hop_length, 1764)

      with torch.device('meta'):
        text_emb = exporter.build_text_embedder_module(use_random_weights=True)
        tslm = exporter.build_tslm_module(
            max_cache_length=16, use_random_weights=True
        )
        ralm = exporter.build_ralm_module(
            max_cache_length=16, use_random_weights=True
        )
        loc_enc = exporter.build_loc_enc_module(use_random_weights=True)
        loc_dit = exporter.build_loc_dit_module(use_random_weights=True)
        vae_dec = exporter.build_audio_vae_decoder_module(
            use_random_weights=True
        )

      actual_main_shapes = {
          f'base_lm.{k}': tuple(v.shape)
          for k, v in text_emb.state_dict().items()
      }
      for mod in (tslm, ralm, loc_enc):
        actual_main_shapes.update(
            {k: tuple(v.shape) for k, v in mod.state_dict().items()}
        )
      actual_main_shapes.update({
          f'feat_decoder.estimator.{k}': tuple(v.shape)
          for k, v in loc_dit.state_dict().items()
      })
      expected_main_shapes = test_fixtures.build_expected_main_schema(
          vocab_size=73448,
          hidden_size=1024,
          intermediate_size=4096,
          num_kv_heads=2,
          head_dim=64,
          base_layers=24,
          ralm_layers=8,
          enc_layers=8,
          dit_layers=8,
          feat_dim=64,
          fsq_latent_dim=256,
      )
      self.assertLen(actual_main_shapes, 467)
      self.assertEqual(actual_main_shapes, expected_main_shapes)

      raw_vae_schema = test_fixtures.build_expected_audiovae_schema(
          encoder_dim=64,
          encoder_rates=(2, 3, 6, 7, 7),
          latent_dim=64,
          decoder_dim=2048,
          decoder_rates=(7, 7, 6, 3, 2),
      )
      self.assertLen(raw_vae_schema, 299)
      self.assertLen(
          [k for k in raw_vae_schema if k.startswith('decoder.')], 150
      )
      self.assertLen(
          [k for k in raw_vae_schema if k.startswith('encoder.')], 149
      )

      expected_fused_dec_shapes = {
          (
              k[: -len('.weight_v')] + '.weight'
              if k.endswith('.weight_v')
              else k
          ): shape
          for k, shape in raw_vae_schema.items()
          if k.startswith('decoder.') and not k.endswith('.weight_g')
      }
      self.assertEqual(
          {k: tuple(v.shape) for k, v in vae_dec.state_dict().items()},
          expected_fused_dec_shapes,
      )

  def test_verify_checkpoint_keys_single_and_split_layouts_and_rejections(self):
    """Checks all checkpoint layouts plus extra-key and missing-key errors."""
    with tempfile.TemporaryDirectory() as tmpdir:
      dirs = {
          name: os.path.join(tmpdir, name)
          for name in (
              'single_pth',
              'single_safetensors',
              'split_pth',
              'split_safetensors',
              'sharded_main',
              'external_vae',
          )
      }
      for layout in (
          'single_pth',
          'single_safetensors',
          'split_pth',
          'split_safetensors',
      ):
        test_fixtures.write_tiny_voxcpm_checkpoint(
            dirs[layout], vae_layout=layout
        )
      test_fixtures.write_tiny_voxcpm_checkpoint(
          dirs['sharded_main'], vae_layout='none', sharded_main=True
      )
      os.makedirs(dirs['external_vae'], exist_ok=True)
      ext_vae_file = os.path.join(dirs['external_vae'], 'audiovae.pth')
      shutil.copyfile(
          os.path.join(dirs['single_pth'], 'audiovae.pth'), ext_vae_file
      )

      exps = {
          k: voxcpm.VoxCpm(dirs[k])
          for k in (
              'single_pth',
              'single_safetensors',
              'split_pth',
              'split_safetensors',
              'sharded_main',
          )
      }
      for k in (
          'single_pth',
          'single_safetensors',
          'split_pth',
          'split_safetensors',
      ):
        exps[k].verify_checkpoint_keys()
      for vae_arg in (ext_vae_file, dirs['external_vae']):
        exps['sharded_main'].verify_checkpoint_keys(
            exportable_module_config.ExportableModuleConfig(
                model=dirs['sharded_main'],
                extra_kwargs={'audiovae_path': vae_arg},
            )
        )

      latents = torch.randn((1, 8, 6), dtype=torch.float32)
      with torch.no_grad():
        ref_wav = (
            exps['single_pth']
            .build_audio_vae_decoder_module()(latents)['waveform']
            .numpy()
        )
        for k in ('single_safetensors', 'split_pth', 'split_safetensors'):
          np.testing.assert_allclose(
              exps[k]
              .build_audio_vae_decoder_module()(latents)['waveform']
              .numpy(),
              ref_wav,
              rtol=0.0,
              atol=0.0,
          )
        for vae_arg in (ext_vae_file, dirs['external_vae']):
          np.testing.assert_allclose(
              exps['sharded_main']
              .build_audio_vae_decoder_module(audiovae_path=vae_arg)(latents)[
                  'waveform'
              ]
              .numpy(),
              ref_wav,
              rtol=0.0,
              atol=0.0,
          )

        tok = torch.tensor([[3]], dtype=torch.int32)
        np.testing.assert_allclose(
            exps['sharded_main']
            .build_text_embedder_module()(tok)['embeddings']
            .numpy(),
            exps['single_pth']
            .build_text_embedder_module()(tok)['embeddings']
            .numpy(),
            rtol=0.0,
            atol=0.0,
        )

      main_path = os.path.join(dirs['single_pth'], 'model.safetensors')
      orig_main = safetensors.torch.load_file(main_path)
      safetensors.torch.save_file(
          dict(orig_main, **{'unexpected_extra.weight': torch.zeros((4, 4))}),
          main_path,
      )
      with self.assertRaisesRegex(
          ValueError, 'Unconsumed checkpoint keys.*unexpected_extra'
      ):
        exps['single_pth'].verify_checkpoint_keys()

      missing_main = dict(orig_main)
      del missing_main['base_lm.norm.weight']
      safetensors.torch.save_file(missing_main, main_path)
      with self.assertRaisesRegex(
          ValueError, 'Missing checkpoint keys.*base_lm.norm.weight'
      ):
        exps['single_pth'].verify_checkpoint_keys()

      split_vae_path = os.path.join(
          dirs['split_pth'], 'audiovae', 'audiovae.pth'
      )
      orig_vae = torch.load(
          split_vae_path, map_location='cpu', weights_only=True
      )['state_dict']
      torch.save(
          {
              'state_dict': dict(
                  orig_vae,
                  **{'decoder.unexpected_layer.weight': torch.zeros((4,))},
              )
          },
          split_vae_path,
      )
      with self.assertRaisesRegex(
          ValueError, 'Unconsumed AudioVAE checkpoint keys.*unexpected_layer'
      ):
        exps['split_pth'].verify_checkpoint_keys()

      missing_vae = dict(orig_vae)
      del missing_vae['decoder.model.0.weight_g']
      del missing_vae['decoder.model.0.weight_v']
      torch.save({'state_dict': missing_vae}, split_vae_path)
      with self.assertRaisesRegex(
          ValueError, 'Missing AudioVAE decoder keys.*decoder.model.0.weight'
      ):
        exps['split_pth'].verify_checkpoint_keys()

  def test_config_validation_and_unsupported_variants(self):
    """Validates upstream defaults, LongRoPE checks, and variant guards."""
    cfg_default = modules.MiniCpm4Config.from_dict({
        'hidden_size': 32,
        'num_attention_heads': 4,
        'rope_scaling': {
            'type': 'longrope',
            'short_factor': [1.0, 1.1, 1.2, 1.3],
            'long_factor': [1.0, 1.1, 1.2, 1.3],
        },
    })
    self.assertTrue(cfg_default.use_mup)

    with self.assertRaisesRegex(ValueError, 'Missing required `rope_scaling`'):
      modules.RopeScalingConfig.from_dict(None, half_head_dim=4)
    with self.assertRaisesRegex(ValueError, 'LongRoPE factor lengths'):
      modules.RopeScalingConfig.from_dict(
          {'short_factor': [1.0, 1.0], 'long_factor': [1.0, 1.0]},
          half_head_dim=4,
      )

    self.assertFalse(
        voxcpm_ext.VoxCpmExtension.match_checkpoint(
            'openbmb/VoxCPM2', config_dict={'architecture': 'voxcpm2'}
        )
    )
    self.assertFalse(
        voxcpm_ext.VoxCpmExtension.match_checkpoint('openbmb/VoxCPM2')
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      base_cfg = test_fixtures.write_tiny_voxcpm_checkpoint(
          os.path.join(tmpdir, 'base')
      )

      def _write_cfg(name: str, cfg_obj: dict[str, Any]) -> str:
        d = os.path.join(tmpdir, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'config.json'), 'w', encoding='utf-8') as f:
          json.dump(cfg_obj, f)
        return d

      for name, cfg_obj, err_re in (
          (
              'v2',
              dict(base_cfg, architecture='voxcpm2'),
              'Unsupported VoxCPM architecture',
          ),
          (
              'mean_mode',
              dict(base_cfg, dit_mean_mode=True),
              'dit_mean_mode=True',
          ),
          (
              'no_vae',
              {k: v for k, v in base_cfg.items() if k != 'audio_vae_config'},
              'Missing `audio_vae_config`',
          ),
          (
              'bad_dit_dim',
              dict(
                  base_cfg,
                  dit_config=dict(
                      base_cfg['dit_config'], hidden_dim=64, num_heads=8
                  ),
              ),
              'dit_config.hidden_dim',
          ),
          (
              'bad_enc_rope',
              dict(
                  base_cfg,
                  encoder_config=dict(base_cfg['encoder_config'], num_heads=2),
              ),
              'inherited LongRoPE factor',
          ),
      ):
        with self.assertRaisesRegex(ValueError, err_re):
          voxcpm.VoxCpm(_write_cfg(name, cfg_obj))

  def test_independent_pytorch_sdpa_and_mup_reference_parity(self):
    """Checks MiniCPM-4 & LocDiT math against independent PyTorch reference."""
    with tempfile.TemporaryDirectory() as tmpdir:
      mup_off_dir = os.path.join(tmpdir, 'mup_off')
      mup_on_dir = os.path.join(tmpdir, 'mup_on')
      test_fixtures.write_tiny_voxcpm_checkpoint(mup_off_dir, use_mup=False)
      test_fixtures.write_tiny_voxcpm_checkpoint(mup_on_dir, use_mup=True)

      torch.manual_seed(123)
      seq_embeds = torch.randn((1, 6, 32), dtype=torch.float32)
      pos_ids = torch.arange(6, dtype=torch.int32).unsqueeze(0)
      kv_shape = (1, 4, 16, 8)

      outputs_by_mup: dict[bool, np.ndarray] = {}
      for use_mup, ckpt_dir in ((False, mup_off_dir), (True, mup_on_dir)):
        backbone = (
            voxcpm.VoxCpm(ckpt_dir)
            .build_tslm_module(max_cache_length=16)
            .base_lm
        )
        with torch.no_grad():
          ref_bidir = _run_reference_minicpm4_backbone(
              backbone, seq_embeds, pos_ids, is_causal=False
          )
          np.testing.assert_allclose(
              backbone.forward_bidirectional(seq_embeds).numpy(),
              ref_bidir.numpy(),
              rtol=1e-5,
              atol=1e-5,
          )

          ref_causal = _run_reference_minicpm4_backbone(
              backbone, seq_embeds, pos_ids, is_causal=True
          )
          pf_hidden, _, _ = backbone.forward_cached_prefill(
              seq_embeds,
              pos_ids,
              torch.zeros(kv_shape, dtype=torch.float32),
              torch.zeros(kv_shape, dtype=torch.float32),
          )
          np.testing.assert_allclose(
              pf_hidden.numpy(), ref_causal.numpy(), rtol=1e-5, atol=1e-5
          )
          outputs_by_mup[use_mup] = pf_hidden.numpy()

          k_step = torch.zeros(kv_shape, dtype=torch.float32)
          v_step = torch.zeros(kv_shape, dtype=torch.float32)
          dec_steps = []
          for p in range(6):
            step_h, k_step, v_step = backbone.forward_cached_decode(
                seq_embeds[:, p : p + 1, :],
                torch.tensor([p], dtype=torch.int32),
                k_step,
                v_step,
            )
            dec_steps.append(step_h)
          np.testing.assert_allclose(
              torch.cat(dec_steps, dim=1).numpy(),
              ref_causal.numpy(),
              rtol=1e-5,
              atol=1e-5,
          )

      self.assertGreater(
          float(np.max(np.abs(outputs_by_mup[True] - outputs_by_mup[False]))),
          1e-3,
      )

      # Verify reused `modeling_flux2.Timesteps` matches upstream sin-then-cos.
      # `Timesteps` computes `(t * f) * 1000` with `(-log(10000) * i) / (h - 1)`
      # while upstream uses `1000 * t * exp(i * (-log(10000) / (h - 1)))`;
      # at `750 rad` this benign FP32 rounding order differs by ~2e-5.
      dim = 32
      t_vals = torch.tensor([0.25, 0.75], dtype=torch.float32)
      half = dim // 2
      freqs = torch.exp(
          torch.arange(half, dtype=torch.float64)
          * (-math.log(10000.0) / (half - 1))
      )
      angles = (
          1000.0 * t_vals.to(torch.float64).unsqueeze(1) * freqs.unsqueeze(0)
      )
      expected_sin_cos = torch.cat((angles.sin(), angles.cos()), dim=-1).to(
          torch.float32
      )
      loc_dit = voxcpm.VoxCpm(mup_off_dir).build_loc_dit_module(
          use_random_weights=True
      )
      self.assertIsInstance(loc_dit.time_embeddings, modeling_flux2.Timesteps)
      np.testing.assert_allclose(
          loc_dit.time_embeddings(t_vals).numpy(),
          expected_sin_cos.numpy(),
          rtol=3e-5,
          atol=3e-5,
      )

  def test_weight_norm_fusion_matches_pytorch_conv1d_and_conv_transpose1d(self):
    """Verifies load-time weight_norm fusion matches PyTorch weight_norm."""
    torch.manual_seed(7)
    x = torch.randn((1, 8, 12), dtype=torch.float32)
    for wn_mod, plain_mod in (
        (
            weight_norm(modules.CausalConv1d(8, 16, 7, padding=3)).eval(),
            modules.CausalConv1d(8, 16, 7, padding=3).eval(),
        ),
        (
            weight_norm(
                modules.CausalConv1d(8, 8, 7, padding=3, groups=8)
            ).eval(),
            modules.CausalConv1d(8, 8, 7, padding=3, groups=8).eval(),
        ),
        (
            weight_norm(
                modules.CausalTransposeConv1d(
                    8, 4, 14, stride=7, padding=4, output_padding=1
                )
            ).eval(),
            modules.CausalTransposeConv1d(
                8, 4, 14, stride=7, padding=4, output_padding=1
            ).eval(),
        ),
    ):
      raw_sd = {
          k: v.detach().clone()
          for k, v in wn_mod.state_dict().items()
          if k != 'weight'
      }
      plain_mod.load_state_dict(
          modules.fuse_weight_norm_state_dict(raw_sd), strict=True
      )
      with torch.no_grad():
        np.testing.assert_allclose(
            plain_mod(x).numpy(), wn_mod(x).numpy(), rtol=1e-6, atol=1e-6
        )

    with self.assertRaisesRegex(ValueError, 'Mismatched weight_norm tensors'):
      modules.fuse_weight_norm_state_dict(
          {'decoder.model.0.weight_g': torch.ones((4, 1, 1))}
      )

  def test_mup_scaling_and_prefill_vs_decode_causal_equivalence(self):
    """Checks muP scaling and causal prefill-vs-step-decode equivalence."""
    with tempfile.TemporaryDirectory() as tmpdir:
      mup_off_dir = os.path.join(tmpdir, 'mup_off')
      mup_on_dir = os.path.join(tmpdir, 'mup_on')
      test_fixtures.write_tiny_voxcpm_checkpoint(mup_off_dir, use_mup=False)
      test_fixtures.write_tiny_voxcpm_checkpoint(mup_on_dir, use_mup=True)
      exp_off, exp_on = voxcpm.VoxCpm(mup_off_dir), voxcpm.VoxCpm(mup_on_dir)

      tok = torch.tensor([[3]], dtype=torch.int32)
      with torch.no_grad():
        emb_off = exp_off.build_text_embedder_module()(tok)['embeddings']
        emb_on = exp_on.build_text_embedder_module()(tok)['embeddings']
      np.testing.assert_allclose(
          emb_on.numpy(), emb_off.numpy() * 12.0, rtol=1e-5, atol=1e-5
      )

      tslm = exp_off.build_tslm_module(max_cache_length=16)
      torch.manual_seed(99)
      seq_embeds = torch.randn((1, 6, 32), dtype=torch.float32)
      kv_shape = (1, 4, 16, 8)
      k_step = torch.zeros(kv_shape, dtype=torch.float32)
      v_step = torch.zeros(kv_shape, dtype=torch.float32)
      step_hiddens = []
      with torch.no_grad():
        for pos in range(6):
          out = tslm.forward_decode(
              inputs_embeds=seq_embeds[:, pos : pos + 1, :],
              position=torch.tensor([pos], dtype=torch.int32),
              apply_fsq=torch.tensor(
                  [0.0 if pos < 4 else 1.0], dtype=torch.float32
              ),
              k_cache=k_step,
              v_cache=v_step,
          )
          step_hiddens.append(out['lm_hidden'])
          k_step, v_step = out['k_cache_out'], out['v_cache_out']

        prefill_out = tslm.forward_prefill(
            inputs_embeds=seq_embeds[:, :4, :],
            positions=torch.arange(4, dtype=torch.int32).unsqueeze(0),
            apply_fsq=torch.zeros((1, 4), dtype=torch.float32),
            k_cache=torch.zeros(kv_shape, dtype=torch.float32),
            v_cache=torch.zeros(kv_shape, dtype=torch.float32),
        )
        np.testing.assert_allclose(
            prefill_out['lm_hidden'].numpy(),
            torch.cat(step_hiddens[:4], dim=1).numpy(),
            rtol=1e-5,
            atol=1e-5,
        )
        k_pf, v_pf = prefill_out['k_cache_out'], prefill_out['v_cache_out']
        for pos in (4, 5):
          out = tslm.forward_decode(
              inputs_embeds=seq_embeds[:, pos : pos + 1, :],
              position=torch.tensor([pos], dtype=torch.int32),
              apply_fsq=torch.tensor([1.0], dtype=torch.float32),
              k_cache=k_pf,
              v_cache=v_pf,
          )
          k_pf, v_pf = out['k_cache_out'], out['v_cache_out']
          np.testing.assert_allclose(
              out['lm_hidden'].numpy(),
              step_hiddens[pos].numpy(),
              rtol=1e-5,
              atol=1e-5,
          )

  def test_all_six_submodels_export_tensor_names_and_litert_parity(self):
    """Exports all 6 subgraphs and verifies exact names and LiteRT parity."""
    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt_dir = os.path.join(tmpdir, 'ckpt')
      out_dir = os.path.join(tmpdir, 'out')
      test_fixtures.write_tiny_voxcpm_checkpoint(ckpt_dir, fsq_latent_dim=32)

      export_cfg = exportable_module_config.ExportableModuleConfig(
          model=ckpt_dir,
          output_dir=out_dir,
          work_dir=out_dir,
          task=exportable_module_config.ExportTask.TEXT_TO_SPEECH,
          quantization_recipe='none',
          bundle_litert_lm=False,
          use_random_weights=False,
          extra_kwargs={
              'max_cache_length': 16,
              'prefill_chunk_size': 4,
              'pack_litertlm': False,
              'vae_overlap_frames': 21,
              'vae_chunk_frames': 32,
              'vae_short_chunk_frames': 12,
              'vae_quantization_recipe': 'none',
          },
      )
      exporter = voxcpm.VoxCpm(ckpt_dir, export_config=export_cfg)
      artifacts = exporter.export(export_cfg)
      self.assertEqual(
          set(artifacts.keys()),
          {
              'text_embedder',
              'tslm',
              'ralm',
              'loc_enc',
              'loc_dit',
              'audio_vae_decoder',
          },
      )
      for path in artifacts.values():
        _assert_voxcpm_gpu_compatible(path)
      rng = np.random.RandomState(42)

      # 1. text_embedder
      text_cm = CompiledModel.from_file(artifacts['text_embedder'])
      text_sig = list(text_cm.get_signature_list().keys())[0]
      self.assertEqual(
          text_cm.get_signature_list()[text_sig]['inputs'], ['token_ids']
      )
      self.assertEqual(
          text_cm.get_signature_list()[text_sig]['outputs'], ['embeddings']
      )
      omni_testing.assert_tflite_parity(
          artifacts['text_embedder'],
          exporter.build_text_embedder_module(),
          {'token_ids': np.array([[5]], dtype=np.int32)},
          signature_name=text_sig,
      )

      # 2. tslm (decode + prefill; apply_fsq = 0 and 1)
      tslm_cm = CompiledModel.from_file(artifacts['tslm'])
      tslm_sigs = tslm_cm.get_signature_list()
      self.assertEqual(set(tslm_sigs.keys()), {'decode', 'prefill'})
      tslm_outs = {
          'lm_hidden',
          'dit_cond',
          'stop_logits',
          'k_cache_out',
          'v_cache_out',
      }
      self.assertEqual(
          set(tslm_sigs['decode']['inputs']),
          {'inputs_embeds', 'position', 'apply_fsq', 'k_cache', 'v_cache'},
      )
      self.assertEqual(set(tslm_sigs['decode']['outputs']), tslm_outs)
      self.assertEqual(
          set(tslm_sigs['prefill']['inputs']),
          {'inputs_embeds', 'positions', 'apply_fsq', 'k_cache', 'v_cache'},
      )
      self.assertEqual(set(tslm_sigs['prefill']['outputs']), tslm_outs)

      py_tslm = exporter.build_tslm_module(max_cache_length=16)
      prefill_embeds = rng.randn(1, 4, 32).astype(np.float32)
      prefill_pos = np.array([[0, 1, 2, 3]], dtype=np.int32)
      prefill_fsq = np.zeros((1, 4), dtype=np.float32)
      k_zero = np.zeros((1, 4, 16, 8), dtype=np.float32)
      v_zero = np.zeros((1, 4, 16, 8), dtype=np.float32)
      tslm_pf_lrt = omni_testing.run_tflite_signature(
          tslm_cm,
          {
              'inputs_embeds': prefill_embeds,
              'positions': prefill_pos,
              'apply_fsq': prefill_fsq,
              'k_cache': k_zero,
              'v_cache': v_zero,
          },
          signature_name='prefill',
      )
      with torch.no_grad():
        tslm_pf_ref = py_tslm.forward_prefill(
            torch.from_numpy(prefill_embeds),
            torch.from_numpy(prefill_pos),
            torch.from_numpy(prefill_fsq),
            torch.from_numpy(k_zero),
            torch.from_numpy(v_zero),
        )
      for key in tslm_outs:
        np.testing.assert_allclose(
            tslm_pf_lrt[key], tslm_pf_ref[key].numpy(), rtol=1e-4, atol=1e-4
        )

      dec_embed = rng.randn(1, 1, 32).astype(np.float32)
      dec_pos = np.array([4], dtype=np.int32)
      dec_lrt_by_fsq = {}
      for fsq_val in (0.0, 1.0):
        dec_lrt = omni_testing.run_tflite_signature(
            tslm_cm,
            {
                'inputs_embeds': dec_embed,
                'position': dec_pos,
                'apply_fsq': np.array([fsq_val], dtype=np.float32),
                'k_cache': tslm_pf_lrt['k_cache_out'],
                'v_cache': tslm_pf_lrt['v_cache_out'],
            },
            signature_name='decode',
        )
        dec_lrt_by_fsq[fsq_val] = dec_lrt
        with torch.no_grad():
          ref_dec = py_tslm.forward_decode(
              torch.from_numpy(dec_embed),
              torch.from_numpy(dec_pos),
              torch.tensor([fsq_val], dtype=torch.float32),
              tslm_pf_ref['k_cache_out'],
              tslm_pf_ref['v_cache_out'],
          )
        for key in tslm_outs:
          np.testing.assert_allclose(
              dec_lrt[key], ref_dec[key].numpy(), rtol=1e-4, atol=1e-4
          )
      self.assertGreater(
          float(
              np.max(
                  np.abs(
                      dec_lrt_by_fsq[1.0]['lm_hidden']
                      - dec_lrt_by_fsq[0.0]['lm_hidden']
                  )
              )
          ),
          1e-3,
      )

      # 3. ralm (decode + prefill)
      ralm_cm = CompiledModel.from_file(artifacts['ralm'])
      ralm_sigs = ralm_cm.get_signature_list()
      self.assertEqual(set(ralm_sigs.keys()), {'decode', 'prefill'})
      ralm_outs = {'dit_cond', 'k_cache_out', 'v_cache_out'}
      self.assertEqual(
          set(ralm_sigs['decode']['inputs']),
          {'inputs_embeds', 'position', 'k_cache', 'v_cache'},
      )
      self.assertEqual(set(ralm_sigs['decode']['outputs']), ralm_outs)
      self.assertEqual(
          set(ralm_sigs['prefill']['inputs']),
          {'inputs_embeds', 'positions', 'k_cache', 'v_cache'},
      )
      self.assertEqual(set(ralm_sigs['prefill']['outputs']), ralm_outs)

      py_ralm = exporter.build_ralm_module(max_cache_length=16)
      rk_zero = np.zeros((1, 2, 16, 8), dtype=np.float32)
      rv_zero = np.zeros((1, 2, 16, 8), dtype=np.float32)
      ralm_pf_lrt = omni_testing.run_tflite_signature(
          ralm_cm,
          {
              'inputs_embeds': prefill_embeds,
              'positions': prefill_pos,
              'k_cache': rk_zero,
              'v_cache': rv_zero,
          },
          signature_name='prefill',
      )
      ralm_dec_lrt = omni_testing.run_tflite_signature(
          ralm_cm,
          {
              'inputs_embeds': dec_embed,
              'position': dec_pos,
              'k_cache': ralm_pf_lrt['k_cache_out'],
              'v_cache': ralm_pf_lrt['v_cache_out'],
          },
          signature_name='decode',
      )
      with torch.no_grad():
        ralm_pf_ref = py_ralm.forward_prefill(
            torch.from_numpy(prefill_embeds),
            torch.from_numpy(prefill_pos),
            torch.from_numpy(rk_zero),
            torch.from_numpy(rv_zero),
        )
        ralm_dec_ref = py_ralm.forward_decode(
            torch.from_numpy(dec_embed),
            torch.from_numpy(dec_pos),
            ralm_pf_ref['k_cache_out'],
            ralm_pf_ref['v_cache_out'],
        )
      for key in ralm_outs:
        np.testing.assert_allclose(
            ralm_pf_lrt[key], ralm_pf_ref[key].numpy(), rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            ralm_dec_lrt[key], ralm_dec_ref[key].numpy(), rtol=1e-4, atol=1e-4
        )

      # 4. loc_enc
      enc_cm = CompiledModel.from_file(artifacts['loc_enc'])
      enc_sig = list(enc_cm.get_signature_list().keys())[0]
      self.assertEqual(enc_cm.get_signature_list()[enc_sig]['inputs'], ['feat'])
      self.assertEqual(
          enc_cm.get_signature_list()[enc_sig]['outputs'], ['curr_embed']
      )
      omni_testing.assert_tflite_parity(
          artifacts['loc_enc'],
          exporter.build_loc_enc_module(),
          {'feat': rng.randn(1, 2, 8).astype(np.float32)},
          signature_name=enc_sig,
      )

      # 5. loc_dit (batched CFG B = 2)
      dit_cm = CompiledModel.from_file(artifacts['loc_dit'])
      dit_sig = list(dit_cm.get_signature_list().keys())[0]
      self.assertEqual(
          set(dit_cm.get_signature_list()[dit_sig]['inputs']),
          {'x', 'mu', 't', 'cond'},
      )
      self.assertEqual(
          dit_cm.get_signature_list()[dit_sig]['outputs'], ['velocity']
      )
      dit_mu = np.zeros((2, 32), dtype=np.float32)
      dit_mu[0] = rng.randn(32).astype(np.float32)
      omni_testing.assert_tflite_parity(
          artifacts['loc_dit'],
          exporter.build_loc_dit_module(),
          {
              'x': rng.randn(2, 8, 2).astype(np.float32),
              'mu': dit_mu,
              't': np.array([0.75, 0.75], dtype=np.float32),
              'cond': rng.randn(2, 8, 2).astype(np.float32),
          },
          signature_name=dit_sig,
      )

      # 6. audio_vae_decoder + 21-frame rolling overlap equivalence
      vae_cm = CompiledModel.from_file(artifacts['audio_vae_decoder'])
      vae_sigs = vae_cm.get_signature_list()
      self.assertEqual(set(vae_sigs.keys()), {'decode_chunk', 'decode_short'})
      for sig in ('decode_chunk', 'decode_short'):
        self.assertEqual(vae_sigs[sig]['inputs'], ['latents'])
        self.assertEqual(vae_sigs[sig]['outputs'], ['waveform'])

      hop = exporter.audio_vae_config.hop_length
      full_latents = rng.randn(1, 8, 36).astype(np.float32)
      with torch.no_grad():
        full_ref_wav = exporter.build_audio_vae_decoder_module()(
            torch.from_numpy(full_latents)
        )['waveform'].numpy()

      for sig, frames in (('decode_short', 12), ('decode_chunk', 32)):
        np.testing.assert_allclose(
            omni_testing.run_tflite_signature(
                vae_cm,
                {'latents': full_latents[:, :, :frames]},
                signature_name=sig,
            )['waveform'],
            full_ref_wav[:, :, : frames * hop],
            rtol=1e-4,
            atol=1e-4,
        )

      overlap, step = 21, 11
      streamed_chunks: list[np.ndarray] = []
      cursor = 0
      while cursor < 36:
        new_frames = min(step, 36 - cursor)
        ctx_start = max(0, cursor - overlap)
        ctx_frames = cursor - ctx_start
        total = ctx_frames + new_frames
        sig = 'decode_short' if total <= 12 else 'decode_chunk'
        win = np.zeros(
            (1, 8, 12 if sig == 'decode_short' else 32), dtype=np.float32
        )
        win[:, :, :total] = full_latents[:, :, ctx_start : cursor + new_frames]
        dec_wav = omni_testing.run_tflite_signature(
            vae_cm, {'latents': win}, signature_name=sig
        )['waveform']
        streamed_chunks.append(dec_wav[:, :, ctx_frames * hop : total * hop])
        cursor += new_frames
      np.testing.assert_allclose(
          np.concatenate(streamed_chunks, axis=-1),
          full_ref_wav,
          rtol=1e-4,
          atol=1e-4,
      )

  def test_end_to_end_export_bundles_litertlm_and_supports_quantization(self):
    """Exports quantized bundle and inspects sections with `litertlm_peek`."""
    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt_dir = os.path.join(tmpdir, 'ckpt')
      out_dir = os.path.join(tmpdir, 'out')
      test_fixtures.write_tiny_voxcpm_checkpoint(ckpt_dir, fsq_latent_dim=32)

      plan = export_script.export(
          model=ckpt_dir,
          output_dir=out_dir,
          task='auto',
          quantization_recipe='dynamic_wi8_afp32',
          tslm_quantization_recipe='dynamic_wi4b32_afp32',
          vae_quantization_recipe='none',
          bundle_litert_lm=True,
          use_random_weights=False,
          max_cache_length=32,
          prefill_chunk_size=8,
          audio_start_token_id=15,
          vae_overlap_frames=21,
          vae_chunk_frames=32,
          vae_short_chunk_frames=12,
      )
      self.assertEqual(plan.model_type, 'voxcpm')
      self.assertEqual(plan.task, 'text_to_speech')

      litertlm_path = os.path.join(out_dir, 'voxcpm-1.5.litertlm')
      self.assertTrue(os.path.isfile(litertlm_path))

      dump_dir = os.path.join(tmpdir, 'unpacked')
      os.makedirs(dump_dir, exist_ok=True)
      peek_text = omni_testing.inspect_litertlm_bundle(
          litertlm_path, dump_files_dir=dump_dir
      )

      for needle in (
          'Data Type:    Text2SpeechMetadataProto',
          'Data Type:    HF_Tokenizer_Zlib',
          'type.googleapis.com/litert.lm.proto.VoxCpm',
          'Key: model_type, Value (String): tf_lite_text_embedding',
          'Key: model_type, Value (String): tf_lite_talker',
          'Key: model_type, Value (String): tf_lite_mtp_drafter',
          'Key: model_type, Value (String): tf_lite_codec_embedding',
          'Key: model_type, Value (String): tf_lite_acoustic',
          'Key: model_type, Value (String): tf_lite_vocoder',
      ):
        self.assertIn(needle, peek_text)

      pbtext_path = os.path.join(dump_dir, 'Text2SpeechMetadataProto.pbtext')
      with open(pbtext_path, 'r', encoding='utf-8') as f:
        parsed_meta = text_format.Parse(
            f.read(), text2speech_metadata_pb2.Text2SpeechMetadata()
        )
      self.assertEqual(parsed_meta.output_sample_rate, 44100)
      self.assertEqual(
          list(parsed_meta.supported_languages), ['en-US', 'zh-CN']
      )
      unpacked = voxcpm_pb2.VoxCpm()
      self.assertTrue(parsed_meta.tts_model_type.custom_model.Unpack(unpacked))
      self.assertEqual(unpacked.hidden_size, 32)
      self.assertEqual(unpacked.feat_dim, 8)
      self.assertEqual(unpacked.patch_size, 2)
      self.assertEqual(unpacked.audio_start_token_id, 15)
      self.assertEqual(unpacked.max_cache_length, 32)
      self.assertEqual(unpacked.prefill_chunk_size, 8)
      self.assertEqual(unpacked.vae_hop_length, 49)
      self.assertEqual(unpacked.vae_overlap_frames, 21)
      self.assertEqual(unpacked.vae_chunk_frames, 32)
      self.assertEqual(unpacked.vae_short_chunk_frames, 12)
      self.assertEqual(unpacked.sample_rate_hz, 44100)

      ref_rope = (
          voxcpm.VoxCpm(ckpt_dir)
          .build_tslm_module(max_cache_length=32)
          .base_lm.rope_emb
      )
      assert ref_rope is not None
      expected_inv_freq = ref_rope.scaled_inv_freq.numpy()

      dumped_files = os.listdir(dump_dir)
      dumped_tflites = sorted(f for f in dumped_files if f.endswith('.tflite'))
      self.assertLen(dumped_tflites, 6)
      for fname in dumped_tflites:
        _assert_voxcpm_gpu_compatible(os.path.join(dump_dir, fname))
      for suffix, expected_dtype in (
          ('_tf_lite_talker.tflite', schema_fb.TensorType.INT4),
          ('_tf_lite_mtp_drafter.tflite', schema_fb.TensorType.INT8),
      ):
        matches = [f for f in dumped_files if f.endswith(suffix)]
        self.assertLen(matches, 1)
        emb_ops, fc_types, fp32_inv_freq = _inspect_tflite_rope_and_fc_types(
            os.path.join(dump_dir, matches[0]), expected_inv_freq
        )
        self.assertEqual(emb_ops, 0)
        self.assertTrue(fp32_inv_freq)
        self.assertIn(expected_dtype, fc_types)


if __name__ == '__main__':
  absltest.main()
