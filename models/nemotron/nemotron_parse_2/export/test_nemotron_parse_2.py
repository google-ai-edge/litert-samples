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
"""Unit, reference-parity, and `.litertlm` tests for Nemotron-Parse-2.0."""

from __future__ import annotations

import json
import math
import os

from absl.testing import absltest
from litert_torch.generative.export_hf import export as export_api
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import omni_testing
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import transformers
from transformers.models.mbart import modeling_mbart

from models.nemotron.nemotron_parse_2.export import extension as nemotron_ext
from models.nemotron.nemotron_parse_2.export import modules
from models.nemotron.nemotron_parse_2.export import nemotron_parse_2 as nemotron_lib
from models.nemotron.nemotron_parse_2.export import test_fixtures
from models.nemotron.nemotron_parse_2.runner import nemotron_parse_2_pb2
from ai_edge_litert import compiled_model
from ai_edge_litert import schema_py_generated as schema_fb

_BINARY_ELEMENTWISE_OPS = frozenset({
    schema_fb.BuiltinOperator.ADD,
    schema_fb.BuiltinOperator.SUB,
    schema_fb.BuiltinOperator.MUL,
    schema_fb.BuiltinOperator.DIV,
})


def _assert_no_binary_const_rank_mismatch(tflite_path: str) -> None:
  """Asserts no binary op with 1 const input has rank mismatch or 2D const."""
  with open(tflite_path, 'rb') as f:
    model = schema_fb.Model.GetRootAsModel(f.read(), 0)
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
      code = opcodes[op.OpcodeIndex()]
      if code not in _BINARY_ELEMENTWISE_OPS or op.InputsLength() != 2:
        continue
      in0_idx, in1_idx = op.Inputs(0), op.Inputs(1)
      if in0_idx < 0 or in1_idx < 0 or op.OutputsLength() < 1:
        continue
      t0, t1 = sg.Tensors(in0_idx), sg.Tensors(in1_idx)
      out_t = sg.Tensors(op.Outputs(0))

      def _is_const(t) -> bool:
        b = t.Buffer()
        return (
            0 < b < model.BuffersLength() and model.Buffers(b).DataLength() > 0
        )

      c0, c1 = _is_const(t0), _is_const(t1)
      if c0 == c1:
        continue
      const_t, rt_t = (t0, t1) if c0 else (t1, t0)
      rt_shape = [rt_t.Shape(k) for k in range(rt_t.ShapeLength())]
      const_shape = [const_t.Shape(k) for k in range(const_t.ShapeLength())]
      out_shape = [out_t.Shape(k) for k in range(out_t.ShapeLength())]
      if len(rt_shape) != len(out_shape):
        raise AssertionError(
            f'Binary op code={code} in subgraph[{sg_idx}] op[{op_idx}] of'
            f' {tflite_path} has runtime input shape {rt_shape} != output'
            f' rank {out_shape} with constant input {const_shape}.'
        )
      if len(const_shape) == 2 and const_shape[0] > 1:
        raise AssertionError(
            f'Binary op code={code} in subgraph[{sg_idx}] op[{op_idx}] of'
            f' {tflite_path} has 2D non-unit constant shape {const_shape}'
            f' with runtime input {rt_shape}.'
        )


def _run_independent_reference_vision(
    pixel_values: torch.Tensor,
    tensors: dict[str, torch.Tensor],
    arch: modules.NemotronParse2ArchConfig,
) -> torch.Tensor:
  """Independent reference `RadioWithNeck` using `nn.Conv1d` + `nn.Conv2d`."""
  p = arch.patch_size
  gh, gw = arch.grid_height, arch.grid_width
  pg = 'encoder.model_encoder.radio_model.model.patch_generator'

  # Patch embedding via Conv2d (mathematically equal to Im2Patches + Linear).
  emb_w = tensors[f'{pg}.embedder.weight'].reshape(
      arch.vision_embed_dim, 3, p, p
  )
  patches = F.conv2d(pixel_values, emb_w, stride=p)
  patches = patches.flatten(2).transpose(1, 2)

  # Upstream CPE pos_embed: square bilinear interpolate then top-left crop.
  pe = (
      tensors[f'{pg}.pos_embed']
      .reshape(1, arch.vision_pos_embed_size, arch.vision_pos_embed_size, -1)
      .permute(0, 3, 1, 2)
  )
  max_dim = max(gh, gw)
  pe = F.interpolate(
      pe, size=(max_dim, max_dim), mode='bilinear', align_corners=True
  )
  pe = pe[..., :gh, :gw].flatten(2).transpose(1, 2)
  x = torch.cat(
      [tensors[f'{pg}.cls_token.token'].unsqueeze(0), patches + pe], dim=1
  )

  # Unchunked global SDPA ViT blocks.
  vp = 'encoder.model_encoder.radio_model.model.blocks'
  for i in range(arch.vision_num_layers):
    h = F.layer_norm(
        x,
        (arch.vision_embed_dim,),
        tensors[f'{vp}.{i}.norm1.weight'],
        tensors[f'{vp}.{i}.norm1.bias'],
        eps=1e-6,
    )
    qkv = F.linear(
        h,
        tensors[f'{vp}.{i}.attn.qkv.weight'],
        tensors[f'{vp}.{i}.attn.qkv.bias'],
    )
    q, k, v = qkv.reshape(1, x.shape[1], 3, arch.vision_num_heads, -1).permute(
        2, 0, 3, 1, 4
    )
    attn = F.scaled_dot_product_attention(q, k, v)
    attn = attn.transpose(1, 2).reshape(1, x.shape[1], arch.vision_embed_dim)
    x = x + F.linear(
        attn,
        tensors[f'{vp}.{i}.attn.proj.weight'],
        tensors[f'{vp}.{i}.attn.proj.bias'],
    )
    h = F.layer_norm(
        x,
        (arch.vision_embed_dim,),
        tensors[f'{vp}.{i}.norm2.weight'],
        tensors[f'{vp}.{i}.norm2.bias'],
        eps=1e-6,
    )
    mlp = F.gelu(
        F.linear(
            h,
            tensors[f'{vp}.{i}.mlp.fc1.weight'],
            tensors[f'{vp}.{i}.mlp.fc1.bias'],
        ),
        approximate='none',
    )
    x = x + F.linear(
        mlp,
        tensors[f'{vp}.{i}.mlp.fc2.weight'],
        tensors[f'{vp}.{i}.mlp.fc2.bias'],
    )

  # Upstream RadioWithNeck using actual Conv1d and Conv2d.
  summary_idxs = tensors['encoder.model_encoder.radio_model.summary_idxs']
  summary = x[:, summary_idxs, :].flatten(1)
  feat = x[:, arch.num_skip_tokens :, :]
  out = F.conv1d(
      feat.permute(0, 2, 1),
      tensors['encoder.conv1.weight'],
      tensors['encoder.conv1.bias'],
  ).permute(0, 2, 1)
  out = F.layer_norm(
      out,
      (arch.hidden_size,),
      tensors['encoder.layer_norm1.weight'],
      tensors['encoder.layer_norm1.bias'],
      eps=1e-6,
  )
  out = out.reshape(1, gh, gw, arch.hidden_size).permute(0, 3, 1, 2)
  out = F.conv2d(out, tensors['encoder.conv2.weight'], stride=(1, 4))
  out = out.permute(0, 2, 3, 1).reshape(1, gh * (gw // 4), arch.hidden_size)
  out = F.layer_norm(
      out,
      (arch.hidden_size,),
      tensors['encoder.layer_norm2.weight'],
      tensors['encoder.layer_norm2.bias'],
      eps=1e-6,
  )
  summary_out = F.layer_norm(
      F.linear(
          summary,
          tensors['encoder.sum_proj.weight'],
          tensors['encoder.sum_proj.bias'],
      ),
      (arch.hidden_size,),
      tensors['encoder.layer_norm3.weight'],
      tensors['encoder.layer_norm3.bias'],
      eps=1e-6,
  )
  return torch.cat([out, summary_out.unsqueeze(1)], dim=1)


def _run_independent_reference_mbart_decoder(
    token_ids: list[int],
    encoder_hidden_states: torch.Tensor,
    tensors: dict[str, torch.Tensor],
    arch: modules.NemotronParse2ArchConfig,
) -> torch.Tensor:
  """Independent reference decoder using `transformers.MBartDecoderLayer`."""
  mbart_cfg = transformers.MBartConfig(
      vocab_size=arch.vocab_size,
      d_model=arch.hidden_size,
      decoder_layers=arch.decoder_num_layers,
      decoder_attention_heads=arch.decoder_num_heads,
      decoder_ffn_dim=arch.decoder_ffn_dim,
      activation_function='gelu',
      dropout=0.0,
      attention_dropout=0.0,
      activation_dropout=0.0,
      scale_embedding=arch.scale_embedding,
      pad_token_id=arch.pad_token_id,
      bos_token_id=arch.bos_token_id,
      eos_token_id=arch.eos_token_id,
      attn_implementation='eager',
  )
  layers = nn.ModuleList([
      modeling_mbart.MBartDecoderLayer(mbart_cfg, layer_idx=i).eval()
      for i in range(arch.decoder_num_layers)
  ])
  for i, layer in enumerate(layers):
    sd = {
        k[len(f'decoder.layers.{i}.') :]: v
        for k, v in tensors.items()
        if k.startswith(f'decoder.layers.{i}.')
    }
    layer.load_state_dict(sd, strict=True)

  ids = torch.tensor([token_ids], dtype=torch.long)
  scale = math.sqrt(arch.hidden_size) if arch.scale_embedding else 1.0
  h = F.embedding(ids, tensors['decoder.embed_tokens.weight']) * scale
  h = F.layer_norm(
      h,
      (arch.hidden_size,),
      tensors['decoder.layernorm_embedding.weight'],
      tensors['decoder.layernorm_embedding.bias'],
      eps=1e-5,
  )
  seq_len = len(token_ids)
  causal = torch.triu(
      torch.full((1, 1, seq_len, seq_len), float('-inf')), diagonal=1
  )
  for layer in layers:
    out = layer(
        h,
        attention_mask=causal,
        encoder_hidden_states=encoder_hidden_states,
        use_cache=False,
    )
    h = out if isinstance(out, torch.Tensor) else out[0]
  h = F.layer_norm(
      h,
      (arch.hidden_size,),
      tensors['decoder.layer_norm.weight'],
      tensors['decoder.layer_norm.bias'],
      eps=1e-5,
  )
  return F.linear(h, tensors['decoder.embed_tokens.weight'])


class NemotronParse2ExportTest(absltest.TestCase):
  """Tests architecture parity, key verification, export, and `.litertlm`."""

  def test_extension_registration_match_and_defaults(self):
    """Verifies extension registry lookup, checkpoint matching, and defaults."""
    ext = extension_lib.resolve_model_extension('nemotron_parse')
    self.assertIsInstance(ext, nemotron_ext.NemotronParse2Extension)
    self.assertTrue(
        nemotron_ext.NemotronParse2Extension.match_checkpoint(
            'nvidia/NVIDIA-Nemotron-Parse-2.0',
            task='auto',
            config_dict={
                'architectures': ['NemotronParseForConditionalGeneration']
            },
        )
    )
    self.assertFalse(
        nemotron_ext.NemotronParse2Extension.match_checkpoint(
            'nvidia/NVIDIA-Nemotron-Parse-2.0',
            task='text_to_speech',
            config_dict={'model_type': 'nemotron_parse'},
        )
    )
    defaults = ext.get_export_defaults({})
    self.assertEqual(defaults.task, extension_lib.ExportTask.ANY_TO_ANY)
    self.assertEqual(
        defaults.export_kwargs['quantization_recipe'], 'dynamic_wi8_afp32'
    )

  def test_pytorch_modules_match_independent_reference_vision_and_mbart(self):
    """Verifies PyTorch modules match Conv1d/Conv2d vision and HF mBART."""
    arch = test_fixtures.make_tiny_arch(vision_query_block_size=4)
    tensors = test_fixtures.build_synthetic_tensors(arch, seed=99)

    shard0 = modules.NemotronParse2VisionShard0(arch).eval()
    shard1 = modules.NemotronParse2VisionShard1(arch).eval()
    proj = modules.NemotronParse2CrossKvProjector(arch).eval()
    decoder = modules.NemotronParse2DecoderStep(arch).eval()

    modules.load_vision_shard0_weights(shard0, tensors.__getitem__)
    modules.load_vision_shard1_weights(shard1, tensors.__getitem__)
    modules.load_cross_kv_projector_weights(proj, tensors.__getitem__)
    modules.load_decoder_step_weights(decoder, tensors.__getitem__)

    torch.manual_seed(5)
    pixel_values = torch.randn(
        1, 3, arch.image_height, arch.image_width, dtype=torch.float32
    )
    with torch.no_grad():
      ref_enc = _run_independent_reference_vision(pixel_values, tensors, arch)
      vit_h = shard0(pixel_values)['vit_hidden_states']
      got_enc = shard1(vit_h)['encoder_hidden_states']
    np.testing.assert_allclose(
        got_enc.numpy(), ref_enc.numpy(), atol=1e-4, rtol=1e-4
    )

    # Verify multi-step stateful decoder rollout against HuggingFace mBART.
    prompt_ids = [2, 0, 5, 12]
    with torch.no_grad():
      ref_logits = _run_independent_reference_mbart_decoder(
          prompt_ids, ref_enc, tensors, arch
      )
      cross_kv = proj(got_enc)
      state: dict[str, torch.Tensor] = {
          'step': torch.zeros((1,), dtype=torch.int32)
      }
      for l in range(arch.decoder_num_layers):
        kv_shape = (
            1,
            arch.decoder_num_heads,
            arch.max_cache_length,
            arch.decoder_head_dim,
        )
        state[f'self_k_{l}'] = torch.zeros(kv_shape, dtype=torch.float32)
        state[f'self_v_{l}'] = torch.zeros(kv_shape, dtype=torch.float32)

      step_logits = []
      for tok in prompt_ids:
        out = decoder(
            input_ids=torch.tensor([[tok]], dtype=torch.int32),
            **cross_kv,
            **state,
        )
        step_logits.append(out['logits'])
        state['step'] = out['next_step']
        for l in range(arch.decoder_num_layers):
          state[f'self_k_{l}'] = out[f'next_self_k_{l}']
          state[f'self_v_{l}'] = out[f'next_self_v_{l}']
      got_logits = torch.cat(step_logits, dim=1)
    np.testing.assert_allclose(
        got_logits.numpy(), ref_logits.numpy(), atol=1e-4, rtol=1e-4
    )

  def test_rank4_qkv_chunk_and_patchify_bit_exact(self):
    """Verifies rank-<=4 QKV split and patchify match 5D/6D expressions."""
    torch.manual_seed(23)
    n_tokens, num_heads, head_dim = 17, 4, 8
    qkv_flat = torch.randn(1, n_tokens, 3 * num_heads * head_dim)
    q_ref, k_ref, v_ref = (
        qkv_flat.reshape(1, n_tokens, 3, num_heads, head_dim)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    q_got, k_got, v_got = qkv_flat.chunk(3, dim=-1)
    q_got = q_got.reshape(1, n_tokens, num_heads, head_dim).transpose(1, 2)
    k_got = k_got.reshape(1, n_tokens, num_heads, head_dim).transpose(1, 2)
    v_got = v_got.reshape(1, n_tokens, num_heads, head_dim).transpose(1, 2)
    self.assertTrue(torch.equal(q_got, q_ref))
    self.assertTrue(torch.equal(k_got, k_ref))
    self.assertTrue(torch.equal(v_got, v_ref))

    gh, gw, p = 5, 8, 4
    pixel_values = torch.randn(1, 3, gh * p, gw * p)
    patches_ref = (
        pixel_values.reshape(1, 3, gh, p, gw, p)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(1, gh * gw, 3 * p * p)
    )
    patches_got = (
        pixel_values.reshape(3, gh, p, gw * p)
        .permute(1, 0, 2, 3)
        .reshape(gh, 3 * p, gw, p)
        .permute(0, 2, 1, 3)
        .reshape(1, gh * gw, 3 * p * p)
    )
    self.assertTrue(torch.equal(patches_got, patches_ref))

  def test_verify_checkpoint_keys_single_sharded_and_errors(self):
    """Checks single-file, sharded, missing-key, and extra-key verification."""
    arch = test_fixtures.make_tiny_arch()
    tmpdir = self.create_tempdir().full_path

    single_dir = os.path.join(tmpdir, 'single')
    test_fixtures.write_synthetic_checkpoint(single_dir, arch, sharded=False)
    self.assertNotEmpty(
        nemotron_lib.NemotronParse2(single_dir).verify_checkpoint_keys()
    )

    sharded_dir = os.path.join(tmpdir, 'sharded')
    test_fixtures.write_synthetic_checkpoint(sharded_dir, arch, sharded=True)
    self.assertNotEmpty(
        nemotron_lib.NemotronParse2(sharded_dir).verify_checkpoint_keys()
    )

    missing_dir = os.path.join(tmpdir, 'missing')
    test_fixtures.write_synthetic_checkpoint(
        missing_dir, arch, omit_keys={'encoder.conv2.weight'}
    )
    with self.assertRaises(KeyError):
      nemotron_lib.NemotronParse2(missing_dir).verify_checkpoint_keys()

    extra_dir = os.path.join(tmpdir, 'extra')
    test_fixtures.write_synthetic_checkpoint(
        extra_dir, arch, extra_keys={'unexpected.weight': torch.zeros(2)}
    )
    with self.assertRaises(ValueError):
      nemotron_lib.NemotronParse2(extra_dir).verify_checkpoint_keys()

  def test_sanitize_tokenizer_json_strips_fixed_padding(self):
    """Verifies Fixed:9000 padding is removed and spatial tokens stay intact."""
    arch = test_fixtures.make_tiny_arch()
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    test_fixtures.write_synthetic_checkpoint(
        ckpt_dir, arch, fixed_padding_len=9000
    )

    sanitized_path = nemotron_lib.sanitize_tokenizer_json(
        os.path.join(ckpt_dir, 'tokenizer.json'), tmpdir
    )
    self.assertIsNotNone(sanitized_path)
    with open(sanitized_path, 'r', encoding='utf-8') as f:
      data = json.load(f)
    self.assertIsNone(data['padding'])
    spatial = [t for t in data['added_tokens'] if t['content'] == '<x_0.10>']
    self.assertLen(spatial, 1)
    self.assertFalse(spatial[0]['special'])

  def test_export_compiled_model_parity_and_litertlm_bundle(self):
    """Verifies export, litertlm_peek sections, and CompiledModel parity."""
    arch = test_fixtures.make_tiny_arch()
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    out_dir = os.path.join(tmpdir, 'out')
    work_dir = os.path.join(tmpdir, 'work')
    tensors = test_fixtures.write_synthetic_checkpoint(
        ckpt_dir, arch, fixed_padding_len=9000
    )

    # 1. Dry-run resolution through public `export_api.export`.
    plan = export_api.export(model=ckpt_dir, dry_run=True)
    self.assertEqual(plan.task, 'any_to_any')
    self.assertEqual(plan.model_type, 'nemotron_parse')

    # 2. Full FP32 export with `.litertlm` bundling.
    export_api.export(
        model=ckpt_dir,
        output_dir=out_dir,
        task='auto',
        quantization_recipe='none',
        cache_length=arch.max_cache_length,
        image_height=arch.image_height,
        image_width=arch.image_width,
        vision_query_block_size=arch.vision_query_block_size,
        bundle_litert_lm=True,
    )
    bundle_path = os.path.join(out_dir, 'model.litertlm')
    self.assertTrue(os.path.exists(bundle_path))

    # 3. Inspect `.litertlm` sections with `litertlm_peek`.
    peek_text = omni_testing.inspect_litertlm_bundle(bundle_path)
    for section in (
        'Any2AnyMetadataProto',
        'HF_Tokenizer_Zlib',
        'tf_lite_vision_encoder',
        'vision_encoder_stage1',
        'cross_kv_projector',
        'tf_lite_llm_backbone',
    ):
      self.assertIn(section, peek_text)

    # Verify unpacked custom_model protobuf fields and unbundled subgraph files.
    sub_cfg = exportable_module_config.ExportableModuleConfig(
        model=ckpt_dir,
        output_dir=work_dir,
        task=exportable_module_config.ExportTask.ANY_TO_ANY,
        quantization_recipe='none',
        cache_length=arch.max_cache_length,
        bundle_litert_lm=False,
        extra_kwargs={
            'image_height': arch.image_height,
            'image_width': arch.image_width,
            'vision_query_block_size': arch.vision_query_block_size,
        },
    )
    exporter = nemotron_lib.NemotronParse2(ckpt_dir, export_config=sub_cfg)
    artifacts = exporter.export(sub_cfg)
    self.assertCountEqual(
        artifacts.keys(),
        [
            'vision_encoder',
            'vision_encoder_stage1',
            'cross_kv_projector',
            'llm_backbone',
        ],
    )
    for path in artifacts.values():
      omni_testing.assert_gpu_compatible_tflite(path, max_rank=4)
      _assert_no_binary_const_rank_mismatch(path)
    meta = exporter.get_any2any_metadata(sub_cfg)
    unpacked = nemotron_parse_2_pb2.NemotronParse2()
    self.assertTrue(meta.any2any_model_type.custom_model.Unpack(unpacked))
    self.assertEqual(unpacked.image_height, arch.image_height)
    self.assertEqual(unpacked.image_width, arch.image_width)
    self.assertEqual(unpacked.num_encoder_tokens, arch.num_encoder_tokens)
    self.assertEqual(unpacked.decoder_num_layers, arch.decoder_num_layers)

    # 4. LiteRT `CompiledModel` numerical parity across all 4 subgraphs.
    torch.manual_seed(11)
    pixel_values = torch.randn(
        1, 3, arch.image_height, arch.image_width, dtype=torch.float32
    )
    with torch.no_grad():
      ref_enc = _run_independent_reference_vision(pixel_values, tensors, arch)
      ref_logits = _run_independent_reference_mbart_decoder(
          [2, 0], ref_enc, tensors, arch
      )

    v0_out = omni_testing.run_tflite_signature(
        artifacts['vision_encoder'], {'pixel_values': pixel_values.numpy()}
    )
    v1_out = omni_testing.run_tflite_signature(
        artifacts['vision_encoder_stage1'],
        {'vit_hidden_states': v0_out['vit_hidden_states']},
    )
    np.testing.assert_allclose(
        v1_out['encoder_hidden_states'], ref_enc.numpy(), atol=1e-3, rtol=1e-3
    )

    proj_out = omni_testing.run_tflite_signature(
        artifacts['cross_kv_projector'],
        {'encoder_hidden_states': v1_out['encoder_hidden_states']},
    )
    self.assertLen(proj_out, 2 * arch.decoder_num_layers)

    cm_dec = compiled_model.CompiledModel.from_file(artifacts['llm_backbone'])
    dec_sig = cm_dec.get_signature_by_index(0)
    self.assertEqual(dec_sig['outputs'][0], 'logits')
    state_in = dec_sig['inputs'][1 + 2 * arch.decoder_num_layers :]
    state_out = dec_sig['outputs'][1:]
    self.assertEqual(state_out, [f'next_{name}' for name in state_in])

    dec_state: dict[str, np.ndarray] = {'step': np.array([0], dtype=np.int32)}
    kv_shape = (
        1,
        arch.decoder_num_heads,
        arch.max_cache_length,
        arch.decoder_head_dim,
    )
    for l in range(arch.decoder_num_layers):
      dec_state[f'self_k_{l}'] = np.zeros(kv_shape, dtype=np.float32)
      dec_state[f'self_v_{l}'] = np.zeros(kv_shape, dtype=np.float32)

    tfl_logits = []
    for tok in (2, 0):
      dec_out = omni_testing.run_tflite_signature(
          cm_dec,
          {
              'input_ids': np.array([[tok]], dtype=np.int32),
              **proj_out,
              **dec_state,
          },
      )
      tfl_logits.append(dec_out['logits'])
      dec_state['step'] = dec_out['next_step']
      for l in range(arch.decoder_num_layers):
        dec_state[f'self_k_{l}'] = dec_out[f'next_self_k_{l}']
        dec_state[f'self_v_{l}'] = dec_out[f'next_self_v_{l}']
    np.testing.assert_allclose(
        np.concatenate(tfl_logits, axis=1),
        ref_logits.numpy(),
        atol=1e-3,
        rtol=1e-3,
    )

    # 5. Verify quantized `.bin` cleanup leaves no stale FP32/TFLite copies.
    quant_dir = os.path.join(tmpdir, 'quant_work')
    quant_cfg = exportable_module_config.ExportableModuleConfig(
        model=ckpt_dir,
        output_dir=quant_dir,
        work_dir=quant_dir,
        bundle_litert_lm=False,
        quantization_recipe='dynamic_wi8_afp32',
        cache_length=arch.max_cache_length,
        extra_kwargs={
            'image_height': arch.image_height,
            'image_width': arch.image_width,
            'vision_query_block_size': arch.vision_query_block_size,
            'targets': 'cross_kv_projector',
        },
    )
    quant_artifacts = nemotron_lib.NemotronParse2(ckpt_dir).export(quant_cfg)
    self.assertTrue(quant_artifacts['cross_kv_projector'].endswith('.bin'))
    self.assertTrue(os.path.exists(quant_artifacts['cross_kv_projector']))
    remaining = sorted(os.listdir(quant_dir))
    self.assertFalse(
        any(name.endswith('.tflite') for name in remaining),
        msg=(
            f'Unexpected leftover .tflite files after quantization: {remaining}'
        ),
    )

  def test_single_shard_vision_flag_parsing_and_parity(self):
    """Verifies string boolean parsing and single-shard vision parity."""
    arch = test_fixtures.make_tiny_arch()
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    tensors = test_fixtures.write_synthetic_checkpoint(ckpt_dir, arch)
    exporter = nemotron_lib.NemotronParse2(ckpt_dir)

    for false_val in ('false', 'FALSE', '0', 'no', False):
      cfg = exportable_module_config.ExportableModuleConfig(
          model=ckpt_dir,
          output_dir=tmpdir,
          extra_kwargs={
              'image_height': arch.image_height,
              'image_width': arch.image_width,
              'split_vision_encoder': false_val,
          },
      )
      resolved = exporter.resolve_arch_config(cfg)
      self.assertFalse(resolved.is_two_shard_vision)
      self.assertEqual(resolved.vision_split_layer, resolved.vision_num_layers)

    for true_val in ('true', '1', 'yes', True):
      cfg = exportable_module_config.ExportableModuleConfig(
          model=ckpt_dir,
          output_dir=tmpdir,
          extra_kwargs={
              'image_height': arch.image_height,
              'image_width': arch.image_width,
              'split_vision_encoder': true_val,
          },
      )
      self.assertTrue(exporter.resolve_arch_config(cfg).is_two_shard_vision)

    bad_cfg = exportable_module_config.ExportableModuleConfig(
        model=ckpt_dir,
        output_dir=tmpdir,
        extra_kwargs={'split_vision_encoder': 'maybe'},
    )
    with self.assertRaises(ValueError):
      exporter.resolve_arch_config(bad_cfg)

    single_cfg = exportable_module_config.ExportableModuleConfig(
        model=ckpt_dir,
        output_dir=tmpdir,
        extra_kwargs={
            'image_height': arch.image_height,
            'image_width': arch.image_width,
            'vision_query_block_size': arch.vision_query_block_size,
            'split_vision_encoder': 'false',
        },
    )
    single_arch = exporter.resolve_arch_config(single_cfg)
    shard0 = modules.NemotronParse2VisionShard0(single_arch).eval()
    modules.load_vision_shard0_weights(shard0, tensors.__getitem__)

    torch.manual_seed(17)
    pixels = torch.randn(
        1, 3, single_arch.image_height, single_arch.image_width
    )
    with torch.no_grad():
      got = shard0(pixels)['encoder_hidden_states']
      ref = _run_independent_reference_vision(pixels, tensors, single_arch)
    np.testing.assert_allclose(got.numpy(), ref.numpy(), atol=1e-4, rtol=1e-4)


if __name__ == '__main__':
  absltest.main()
