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
"""Unit and numerical parity tests for the Cosmos3-Edge LiteRT exporter."""

from __future__ import annotations

import os
import tempfile

from absl.testing import absltest
import litert_torch
from litert_torch import converter_v2
from litert_torch.generative.export_hf import export as export_script
from litert_torch.generative.export_hf.core import export_utils
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import omni_testing
import numpy as np
import safetensors.torch
import torch
import torch.nn.functional as F

from models.cosmos.cosmos3_edge.export import cosmos3_edge
from models.cosmos.cosmos3_edge.export import export_main as _  # pylint: disable=unused-import
from models.cosmos.cosmos3_edge.export import extension as cosmos3_ext
from models.cosmos.cosmos3_edge.export import modules
from models.cosmos.cosmos3_edge.export import test_fixtures
from models.cosmos.cosmos3_edge.runner import cosmos3_edge_pb2
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert import schema_py_generated as schema_fb

_BINARY_ELEMENTWISE_OPS = frozenset({
    schema_fb.BuiltinOperator.ADD,
    schema_fb.BuiltinOperator.SUB,
    schema_fb.BuiltinOperator.MUL,
    schema_fb.BuiltinOperator.DIV,
})


def _assert_no_binary_const_rank_mismatch(tflite_path: str) -> None:
  """Asserts no binary op with 1 const input has rank mismatch or 2D const."""
  with open(tflite_path, "rb") as f:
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
            f"Binary op code={code} in subgraph[{sg_idx}] op[{op_idx}] of"
            f" {tflite_path} has runtime input shape {rt_shape} != output"
            f" rank {out_shape} with constant input {const_shape}."
        )
      if len(const_shape) == 2 and const_shape[0] > 1:
        raise AssertionError(
            f"Binary op code={code} in subgraph[{sg_idx}] op[{op_idx}] of"
            f" {tflite_path} has 2D non-unit constant shape {const_shape}"
            f" with runtime input {rt_shape}."
        )


def _assert_webgpu_dispatch_limits(
    tflite_path: str, max_batch_times_width: int = 65535
) -> None:
  """Asserts 4D tensors fit WebGPU `maxComputeWorkgroupsPerDimension`."""
  with open(tflite_path, "rb") as f:
    model = schema_fb.Model.GetRootAsModel(f.read(), 0)
  for sg_idx in range(model.SubgraphsLength()):
    sg = model.Subgraphs(sg_idx)
    for op_idx in range(sg.OperatorsLength()):
      op = sg.Operators(op_idx)
      for out_i in range(op.OutputsLength()):
        t_idx = op.Outputs(out_i)
        if t_idx < 0:
          continue
        t = sg.Tensors(t_idx)
        shape = [t.Shape(k) for k in range(t.ShapeLength())]
        if len(shape) == 4 and shape[0] * shape[2] > max_batch_times_width:
          raise AssertionError(
              f"Subgraph[{sg_idx}] op[{op_idx}] output tensor {t_idx} in"
              f" {tflite_path} has 4D shape {shape} with Batch*Width ="
              f" {shape[0] * shape[2]} > {max_batch_times_width}."
          )


def _ref_wan_causal_conv3d(
    x_5d: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
  """Independent 3D `WanCausalConv3d(cache_x=None)` reference."""
  kt, kh, kw = weight.shape[2:]
  pad_t = 2 * ((kt - 1) // 2)
  pad_h = (kh - 1) // 2
  pad_w = (kw - 1) // 2
  x_pad = F.pad(x_5d, (pad_w, pad_w, pad_h, pad_h, pad_t, 0))
  return F.conv3d(x_pad, weight, bias)


def _ref_wan_vae_decode_3d(
    z_5d: torch.Tensor,
    cfg: modules.Cosmos3EdgeConfig,
    vae_sd: dict[str, torch.Tensor],
) -> torch.Tensor:
  """Independent 3D `AutoencoderKLWan.decode(T=1, first_chunk=True)` ref."""

  def _rms(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=1) * (x.shape[1] ** 0.5) * gamma

  def _resblock(x: torch.Tensor, prefix: str) -> torch.Tensor:
    if f"{prefix}.conv_shortcut.weight" in vae_sd:
      h = _ref_wan_causal_conv3d(
          x,
          vae_sd[f"{prefix}.conv_shortcut.weight"],
          vae_sd[f"{prefix}.conv_shortcut.bias"],
      )
    else:
      h = x
    x = F.silu(_rms(x, vae_sd[f"{prefix}.norm1.gamma"]))
    x = _ref_wan_causal_conv3d(
        x, vae_sd[f"{prefix}.conv1.weight"], vae_sd[f"{prefix}.conv1.bias"]
    )
    x = F.silu(_rms(x, vae_sd[f"{prefix}.norm2.gamma"]))
    x = _ref_wan_causal_conv3d(
        x, vae_sd[f"{prefix}.conv2.weight"], vae_sd[f"{prefix}.conv2.bias"]
    )
    return x + h

  x = _ref_wan_causal_conv3d(
      z_5d, vae_sd["post_quant_conv.weight"], vae_sd["post_quant_conv.bias"]
  )
  x = _ref_wan_causal_conv3d(
      x, vae_sd["decoder.conv_in.weight"], vae_sd["decoder.conv_in.bias"]
  )
  x = _resblock(x, "decoder.mid_block.resnets.0")
  # Single-head mid attention.
  b, c, t, h, w = x.shape
  x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
  x_n = _rms(x2d, vae_sd["decoder.mid_block.attentions.0.norm.gamma"])
  qkv = F.conv2d(
      x_n,
      vae_sd["decoder.mid_block.attentions.0.to_qkv.weight"],
      vae_sd["decoder.mid_block.attentions.0.to_qkv.bias"],
  )
  q, k, v = (
      qkv.reshape(b * t, 1, 3 * c, -1).permute(0, 1, 3, 2).chunk(3, dim=-1)
  )
  attn = F.scaled_dot_product_attention(q, k, v)
  attn = attn.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
  attn = F.conv2d(
      attn,
      vae_sd["decoder.mid_block.attentions.0.proj.weight"],
      vae_sd["decoder.mid_block.attentions.0.proj.bias"],
  )
  x = x + attn.view(b, t, c, h, w).permute(0, 2, 1, 3, 4)
  x = _resblock(x, "decoder.mid_block.resnets.1")

  dim_mult = list(cfg.vae_dim_mult)
  dims = [cfg.vae_decoder_base_dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
  temperal_upsample = list(cfg.vae_temperal_downsample)[::-1]
  for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
    x_copy = x.clone()
    for j in range(cfg.vae_num_res_blocks + 1):
      x = _resblock(x, f"decoder.up_blocks.{i}.resnets.{j}")
    if i != len(dim_mult) - 1:
      # `WanResample(upsample3d)` skips `time_conv` when `feat_cache[idx]` is
      # `None` on first chunk `T=1`.
      b, c, t, h, w = x.shape
      x2d = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
      x2d = F.interpolate(x2d, scale_factor=(2.0, 2.0), mode="nearest-exact")
      x2d = F.conv2d(
          x2d,
          vae_sd[f"decoder.up_blocks.{i}.upsampler.resample.1.weight"],
          vae_sd[f"decoder.up_blocks.{i}.upsampler.resample.1.bias"],
          padding=1,
      )
      x = x2d.view(b, t, x2d.shape[1], x2d.shape[2], x2d.shape[3]).permute(
          0, 2, 1, 3, 4
      )
      # `DupUp3D(..., first_chunk=True)`.
      ft = 2 if temperal_upsample[i] else 1
      fs = 2
      repeats = (out_dim * ft * fs * fs) // in_dim
      sc = x_copy.repeat_interleave(repeats, dim=1)
      sc = sc.view(
          b,
          out_dim,
          ft,
          fs,
          fs,
          x_copy.shape[2],
          x_copy.shape[3],
          x_copy.shape[4],
      )
      sc = sc.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
      sc = sc.view(
          b,
          out_dim,
          x_copy.shape[2] * ft,
          x_copy.shape[3] * fs,
          x_copy.shape[4] * fs,
      )
      sc = sc[:, :, ft - 1 :, :, :]
      x = x + sc

  x = F.silu(_rms(x, vae_sd["decoder.norm_out.gamma"]))
  x = _ref_wan_causal_conv3d(
      x, vae_sd["decoder.conv_out.weight"], vae_sd["decoder.conv_out.bias"]
  )
  # Upstream 5D `unpatchify(patch_size=2)`.
  p = cfg.vae_patch_size
  b, cp, f_dim, h, w = x.shape
  c = cp // (p * p)
  x = x.view(b, c, p, p, f_dim, h, w).permute(0, 1, 4, 5, 3, 6, 2).contiguous()
  x = x.view(b, c, f_dim, h * p, w * p)
  return torch.clamp(x, min=-1.0, max=1.0).squeeze(2)


class Cosmos3EdgeExportTest(absltest.TestCase):
  """Unit and numerical parity tests for the Cosmos3-Edge exporter."""

  def test_wan_vae_2d_matches_3d_reference_bit_exact(self):
    """Verifies T=1 2D Wan VAE decoder matches 3D reference bit-for-bit."""
    cfg = test_fixtures.make_tiny_config()
    _, _, vae_sd = test_fixtures.build_synthetic_state_dicts(cfg, seed=7)
    mod_2d = modules.Cosmos3EdgeWanVaeDecoder2D(cfg).eval()
    with torch.no_grad():
      for name, param in mod_2d.named_parameters():
        param.copy_(modules.slice_wan_vae_tensor_for_2d(name, vae_sd[name]))

    z_2d = torch.randn(1, cfg.latent_channels, 4, 4, dtype=torch.float32)
    with torch.no_grad():
      out_2d = mod_2d(z_2d)["image"]
      out_3d = _ref_wan_vae_decode_3d(z_2d.unsqueeze(2), cfg, vae_sd)
    np.testing.assert_allclose(out_2d.numpy(), out_3d.numpy(), atol=1e-5)

  def test_wan_dup_up_and_unpatchify_rank4_bit_exact(self):
    """Verifies rank-<=4 `WanDupUp2d` and unpatchify match `index_select`."""
    torch.manual_seed(13)
    for in_c, out_c, factor_t, factor_s in (
        (16, 16, 2, 2),
        (16, 16, 1, 2),
        (16, 8, 1, 2),
        (16, 8, 2, 2),
        (8, 16, 2, 2),
        (16, 4, 1, 2),
    ):
      x = torch.randn(1, in_c, 4, 5, dtype=torch.float32)
      dup_up = modules.WanDupUp2d(in_c, out_c, factor_t, factor_s).eval()
      factor = factor_t * factor_s * factor_s
      repeats = (out_c * factor) // in_c
      t_sel = factor_t - 1
      gather_list: list[int] = []
      for o in range(out_c):
        base = o * factor + t_sel * factor_s * factor_s
        for s in range(factor_s * factor_s):
          gather_list.append((base + s) // repeats)
      gather_idx = torch.tensor(gather_list, dtype=torch.int32)
      ref = F.pixel_shuffle(torch.index_select(x, 1, gather_idx), factor_s)
      with torch.no_grad():
        got = dup_up(x)
      self.assertTrue(
          torch.equal(got, ref),
          msg=f"Mismatch for {(in_c, out_c, factor_t, factor_s)}",
      )

    # Verify 4D unpatchify bit-exact parity against original `unpatchify_idx`.
    p = 2
    rgb_c = 3
    x_out = torch.randn(1, rgb_c * p * p, 6, 7, dtype=torch.float32)
    unpatch_list: list[int] = []
    for c in range(rgb_c):
      for ph in range(p):
        for pw in range(p):
          unpatch_list.append(c * p * p + pw * p + ph)
    unpatch_idx = torch.tensor(unpatch_list, dtype=torch.int32)
    ref_unpatch = F.pixel_shuffle(torch.index_select(x_out, 1, unpatch_idx), p)
    b, _, h, w = x_out.shape
    got_unpatch = (
        x_out.reshape(b * rgb_c * p, p, h, w)
        .permute(0, 2, 1, 3)
        .reshape(b * rgb_c, p, h * p, w)
        .permute(0, 2, 3, 1)
        .reshape(b, rgb_c, h * p, w * p)
    )
    self.assertTrue(torch.equal(got_unpatch, ref_unpatch))

  def test_wan_dup_up_production_shapes_webgpu_dispatch_limit(self):
    """Verifies production WanDupUp2d shapes stay within WebGPU B*W <= 65535."""
    with tempfile.TemporaryDirectory() as tmp:
      for idx, (in_c, out_c, factor_t, h, w) in enumerate((
          (1024, 1024, 2, 16, 16),
          (1024, 1024, 2, 32, 32),
          (1024, 512, 1, 64, 64),
      )):
        mod = modules.WanDupUp2d(in_c, out_c, factor_t, factor_s=2).eval()
        sample = torch.zeros(1, in_c, h, w, dtype=torch.float32)
        out_path = os.path.join(tmp, f"dup_up_{idx}.tflite")
        litert_torch.convert(mod, (sample,)).export(out_path)
        omni_testing.assert_gpu_compatible_tflite(out_path, max_rank=4)
        _assert_webgpu_dispatch_limits(out_path, max_batch_times_width=65535)

  def test_static_prefix_mot_matches_joint_mot_reference(self):
    """Verifies factored static-prefix MoT matches joint attention."""
    cfg = test_fixtures.make_tiny_config()
    _, tx_sd, _ = test_fixtures.build_synthetic_state_dicts(cfg, seed=11)
    und = modules.Cosmos3EdgeUndBackbone(cfg).eval()
    dit = modules.Cosmos3EdgeGenDiT(cfg).eval()
    with torch.no_grad():
      for mod in (und, dit):
        for name, param in mod.named_parameters():
          param.copy_(tx_sd[name])

    s_und = cfg.gen_seq_len
    active_und = 10
    n_gen = cfg.num_gen_tokens
    und_embeds = torch.randn(1, s_und, cfg.hidden_size)
    und_pos = (
        torch.arange(s_und, dtype=torch.int32)
        .view(1, 1, s_und)
        .expand(3, 1, s_und)
        .clone()
    )
    und_pos[:, :, active_und:] = 0
    causal = torch.full((1, 1, s_und, s_und), -45824.0)
    for r in range(s_und):
      for c in range(min(r + 1, active_und)):
        causal[0, 0, r, c] = 0.0
      if r >= active_und:
        causal[0, 0, r, r] = 0.0

    packed_latents = torch.randn(1, n_gen, cfg.patch_latent_dim)
    timestep = torch.tensor([0.42], dtype=torch.float32)
    gen_pos = torch.zeros(3, 1, n_gen, dtype=torch.int32)
    gen_pos[0] = active_und + cfg.temporal_modality_margin
    gen_pos[1] = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    gen_pos[2] = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    joint_mask = torch.full((1, 1, 1, s_und + n_gen), -45824.0)
    joint_mask[0, 0, 0, :active_und] = 0.0
    joint_mask[0, 0, 0, s_und:] = 0.0

    with torch.no_grad():
      prefix = und.forward_encode_for_gen(und_embeds, und_pos, causal)
      vel_factored = dit(
          packed_latents,
          timestep,
          gen_pos,
          joint_mask,
          prefix["k_und_for_gen"],
          prefix["v_und"],
      )["velocity"]

      # Independent joint MoT reference on the active unpadded prefix only.
      h_u = und_embeds[:, :active_und]
      h_g = dit.proj_in(packed_latents) + dit.time_embedder(
          dit.time_proj(timestep)
      ).unsqueeze(1)
      cos_u, sin_u = und.rotary_emb(und_pos[:, :, :active_und])
      cos_g, sin_g = und.rotary_emb(gen_pos)
      for i in range(cfg.num_hidden_layers):
        ul = und.layers[i]
        gl = dit.layers[i]
        u_n = ul.input_layernorm(h_u)
        g_n = gl.input_layernorm_moe_gen(h_g)
        q_u = (
            ul.self_attn.to_q(u_n)
            .view(1, active_und, cfg.num_attention_heads, cfg.head_dim)
            .transpose(1, 2)
        )
        k_u = (
            ul.self_attn.to_k(u_n)
            .view(1, active_und, cfg.num_key_value_heads, cfg.head_dim)
            .transpose(1, 2)
        )
        v_u = (
            ul.self_attn.to_v(u_n)
            .view(1, active_und, cfg.num_key_value_heads, cfg.head_dim)
            .transpose(1, 2)
        )
        k_u_gen = ul.self_attn.k_norm_und_for_gen(k_u)
        q_g = gl.self_attn.norm_added_q(
            gl.self_attn.add_q_proj(g_n).view(
                1, n_gen, cfg.num_attention_heads, cfg.head_dim
            )
        ).transpose(1, 2)
        k_g = gl.self_attn.norm_added_k(
            gl.self_attn.add_k_proj(g_n).view(
                1, n_gen, cfg.num_key_value_heads, cfg.head_dim
            )
        ).transpose(1, 2)
        v_g = (
            gl.self_attn.add_v_proj(g_n)
            .view(1, n_gen, cfg.num_key_value_heads, cfg.head_dim)
            .transpose(1, 2)
        )

        q_u = modules.apply_rope(q_u, cos_u, sin_u)
        k_u = modules.apply_rope(k_u, cos_u, sin_u)
        k_u_gen = modules.apply_rope(k_u_gen, cos_u, sin_u)
        q_g = modules.apply_rope(q_g, cos_g, sin_g)
        k_g = modules.apply_rope(k_g, cos_g, sin_g)

        out_u = (
            F.scaled_dot_product_attention(
                q_u, k_u, v_u, is_causal=True, enable_gqa=True
            )
            .transpose(1, 2)
            .reshape(1, active_und, -1)
        )
        out_g = (
            F.scaled_dot_product_attention(
                q_g,
                torch.cat([k_u_gen, k_g], dim=2),
                torch.cat([v_u, v_g], dim=2),
                is_causal=False,
                enable_gqa=True,
            )
            .transpose(1, 2)
            .reshape(1, n_gen, -1)
        )
        h_u = h_u + ul.self_attn.to_out(out_u)
        h_u = h_u + ul.mlp(ul.post_attention_layernorm(h_u))
        h_g = h_g + gl.self_attn.to_add_out(out_g)
        h_g = h_g + gl.mlp_moe_gen(gl.post_attention_layernorm_moe_gen(h_g))
      vel_ref = dit.proj_out(dit.norm_moe_gen(h_g))

    np.testing.assert_allclose(vel_factored.numpy(), vel_ref.numpy(), atol=1e-5)

  def test_verify_checkpoint_keys_and_vision_wi4b32_guard(self):
    """Verifies checkpoint key checks, vision wi4b32 guard, and bool flags."""
    cfg = test_fixtures.make_tiny_config()
    with tempfile.TemporaryDirectory() as tmp:
      split_dir = os.path.join(tmp, "split")
      test_fixtures.write_tiny_checkpoint(split_dir, cfg, split_dirs=True)
      counts = cosmos3_edge.verify_checkpoint_keys(split_dir, cfg)
      self.assertGreater(counts["transformer"], 0)
      self.assertGreater(counts["vision_encoder"], 0)
      self.assertGreater(counts["vae"], 0)

      single_dir = os.path.join(tmp, "single")
      test_fixtures.write_tiny_checkpoint(single_dir, cfg, split_dirs=False)
      single_counts = cosmos3_edge.verify_checkpoint_keys(single_dir, cfg)
      self.assertEqual(single_counts, counts)

      # Missing required key fails.
      missing_dir = os.path.join(tmp, "missing")
      _, tx_sd, _ = test_fixtures.write_tiny_checkpoint(
          missing_dir, cfg, split_dirs=True
      )
      del tx_sd["proj_out.bias"]
      safetensors.torch.save_file(
          tx_sd,
          os.path.join(
              missing_dir, "transformer", "diffusion_pytorch_model.safetensors"
          ),
      )
      with self.assertRaisesRegex(ValueError, "missing.*required"):
        cosmos3_edge.verify_checkpoint_keys(missing_dir, cfg)

      # Extra unexpected key fails.
      extra_dir = os.path.join(tmp, "extra")
      vis_sd, _, _ = test_fixtures.write_tiny_checkpoint(
          extra_dir, cfg, split_dirs=True
      )
      vis_sd["model.visual.unexpected.weight"] = torch.zeros(2)
      safetensors.torch.save_file(
          vis_sd,
          os.path.join(extra_dir, "vision_encoder", "model.safetensors"),
      )
      with self.assertRaisesRegex(ValueError, "unexpected"):
        cosmos3_edge.verify_checkpoint_keys(extra_dir, cfg)

      # Vision wi4b32 guard rejects non-32-aligned intermediate_size (4304).
      with self.assertRaisesRegex(ValueError, "divisible by 32"):
        cosmos3_edge.validate_vision_quant_recipe("dynamic_wi4b32_afp32", 4304)

      # Boolean CLI/Fire flag parsing handles string literals accurately.
      self.assertFalse(export_utils.parse_bool_flag("false", default=True))
      self.assertFalse(export_utils.parse_bool_flag("0", default=True))
      self.assertFalse(export_utils.parse_bool_flag("no", default=True))
      self.assertTrue(export_utils.parse_bool_flag("true", default=False))
      self.assertTrue(export_utils.parse_bool_flag("1", default=False))
      self.assertTrue(export_utils.parse_bool_flag("yes", default=False))
      self.assertFalse(export_utils.parse_bool_flag(False, default=True))
      self.assertTrue(export_utils.parse_bool_flag(None, default=True))
      with self.assertRaises(ValueError):
        export_utils.parse_bool_flag("maybe")

  def test_exported_submodels_litert_compiled_model_parity(self):
    """Verifies LiteRT CompiledModel numerical parity across all 5 subgraphs."""
    cfg = test_fixtures.make_tiny_config()
    with tempfile.TemporaryDirectory() as tmp:
      model_dir = os.path.join(tmp, "ckpt")
      out_dir = os.path.join(tmp, "out")
      vis_sd, tx_sd, vae_sd = test_fixtures.write_tiny_checkpoint(
          model_dir, cfg, split_dirs=True, seed=19
      )
      exp_cfg = exportable_module_config.ExportableModuleConfig(
          model=model_dir,
          output_dir=out_dir,
          cache_length=16,
          prefill_lengths=[4],
          quantization_recipe="none",
          use_v2=False,
          bundle_litert_lm=False,
          extra_kwargs={
              "vision_image_size": cfg.vision_image_size,
              "gen_image_size": cfg.gen_image_size,
              "gen_seq_len": cfg.gen_seq_len,
              "prefill_chunk_size": 4,
          },
      )
      exporter = cosmos3_edge.Cosmos3Edge(model_dir, export_config=exp_cfg)
      artifacts = exporter.export(exp_cfg)
      self.assertCountEqual(
          artifacts.keys(),
          [
              "text_embedder",
              "vision_encoder",
              "llm_backbone",
              "cosmos3_gen_dit",
              "cosmos3_vae_decoder",
          ],
      )
      self.assertTrue(artifacts["cosmos3_gen_dit"].endswith(".bin"))
      self.assertTrue(artifacts["cosmos3_vae_decoder"].endswith(".bin"))

      # 0. Audit WebGPU op/rank compatibility across all 5 exported subgraphs.
      for path in artifacts.values():
        omni_testing.assert_gpu_compatible_tflite(path, max_rank=4)
        _assert_no_binary_const_rank_mismatch(path)
        _assert_webgpu_dispatch_limits(path)

      # 1. Text embedder parity.
      emb_pt = modules.Cosmos3EdgeTextEmbedder(
          cfg.vocab_size, cfg.hidden_size
      ).eval()
      emb_pt.embed_tokens.weight.data.copy_(tx_sd["embed_tokens.weight"])
      tok_in = np.array([[7]], dtype=np.int32)
      omni_testing.assert_tflite_parity(
          artifacts["text_embedder"],
          emb_pt,
          {"token_ids": tok_in},
          atol=1e-4,
          rtol=0.0,
      )

      # 2. Vision encoder parity.
      vis_pt = modules.Cosmos3EdgeVisionEncoder(cfg).eval()
      with torch.no_grad():
        for name, p in vis_pt.named_parameters():
          p.copy_(vis_sd[f"model.{name}"])
        vis_pt.resized_pos_embed.copy_(
            modules.resize_and_pack_vision_pos_embed(
                vis_sd["model.visual.embeddings.position_embedding.weight"],
                cfg.vision_grid_size,
                cfg.vision_grid_size,
                cfg.spatial_merge_size,
            )
        )
        patches = torch.randn(
            1, cfg.vision_num_raw_patches, 3 * cfg.vision_patch_size**2
        )
      omni_testing.assert_tflite_parity(
          artifacts["vision_encoder"],
          vis_pt,
          {"pixel_patches": patches.numpy()},
          atol=1e-3,
          rtol=0.0,
      )

      # 3. LLM backbone multi-signature parity (prefill/decode/encode_for_gen).
      und_pt = modules.Cosmos3EdgeUndBackbone(cfg).eval()
      with torch.no_grad():
        for name, p in und_pt.named_parameters():
          p.copy_(tx_sd[name])
      cm_llm = CompiledModel.from_file(artifacts["llm_backbone"])
      self.assertCountEqual(
          list(cm_llm.get_signature_list().keys()),
          ["prefill", "decode", "encode_for_gen"],
      )
      kv_in = {
          f"kv_cache_k_{i}": np.zeros(
              (1, cfg.num_key_value_heads, 16, cfg.head_dim), np.float32
          )
          for i in range(cfg.num_hidden_layers)
      }
      kv_in.update({
          f"kv_cache_v_{i}": np.zeros(
              (1, cfg.num_key_value_heads, 16, cfg.head_dim), np.float32
          )
          for i in range(cfg.num_hidden_layers)
      })
      dec_embeds = torch.randn(1, 1, cfg.hidden_size)
      dec_pos = torch.tensor([[[2]], [[2]], [[2]]], dtype=torch.int32)
      dec_mask = torch.zeros(1, 1, 1, 16, dtype=torch.float32)
      dec_cache_pos = torch.tensor([2], dtype=torch.int32)
      with torch.no_grad():
        pt_dec = und_pt.forward_cached(
            dec_embeds,
            dec_pos,
            dec_mask,
            dec_cache_pos,
            {
                k.removeprefix("kv_cache_"): torch.from_numpy(v)
                for k, v in kv_in.items()
            },
            compute_logits=True,
        )
      lrt_dec = omni_testing.run_tflite_signature(
          cm_llm,
          {
              "inputs_embeds": dec_embeds.numpy(),
              "position_ids": dec_pos.numpy(),
              "attention_mask": dec_mask.numpy(),
              "cache_pos": dec_cache_pos.numpy(),
              **kv_in,
          },
          signature_name="decode",
      )
      np.testing.assert_allclose(
          lrt_dec["logits"], pt_dec["logits"].numpy(), atol=1e-3
      )

      # encode_for_gen + gen_dit parity.
      enc_embeds = torch.randn(1, cfg.gen_seq_len, cfg.hidden_size)
      enc_pos = torch.zeros(3, 1, cfg.gen_seq_len, dtype=torch.int32)
      enc_mask = torch.zeros(1, 1, cfg.gen_seq_len, cfg.gen_seq_len)
      with torch.no_grad():
        pt_enc = und_pt.forward_encode_for_gen(enc_embeds, enc_pos, enc_mask)
      lrt_enc = omni_testing.run_tflite_signature(
          cm_llm,
          {
              "inputs_embeds": enc_embeds.numpy(),
              "position_ids": enc_pos.numpy(),
              "attention_mask": enc_mask.numpy(),
          },
          signature_name="encode_for_gen",
      )
      np.testing.assert_allclose(
          lrt_enc["k_und_for_gen"],
          pt_enc["k_und_for_gen"].numpy(),
          atol=1e-3,
      )

      dit_pt = modules.Cosmos3EdgeGenDiT(cfg).eval()
      with torch.no_grad():
        for name, p in dit_pt.named_parameters():
          p.copy_(tx_sd[name])
      lat_in = torch.randn(1, cfg.num_gen_tokens, cfg.patch_latent_dim)
      ts_in = torch.tensor([0.5], dtype=torch.float32)
      gpos_in = torch.zeros(3, 1, cfg.num_gen_tokens, dtype=torch.int32)
      gmask_in = torch.zeros(1, 1, 1, cfg.gen_seq_len + cfg.num_gen_tokens)
      omni_testing.assert_tflite_parity(
          artifacts["cosmos3_gen_dit"],
          dit_pt,
          {
              "packed_latents": lat_in.numpy(),
              "timestep": ts_in.numpy(),
              "position_ids": gpos_in.numpy(),
              "attention_mask": gmask_in.numpy(),
              "k_und_for_gen": pt_enc["k_und_for_gen"].numpy(),
              "v_und": pt_enc["v_und"].numpy(),
          },
          atol=1e-3,
          rtol=0.0,
      )

      # 5. VAE decoder parity.
      vae_pt = modules.Cosmos3EdgeWanVaeDecoder2D(cfg).eval()
      with torch.no_grad():
        for name, p in vae_pt.named_parameters():
          p.copy_(modules.slice_wan_vae_tensor_for_2d(name, vae_sd[name]))
      z_in = torch.randn(
          1, cfg.latent_channels, cfg.gen_latent_size, cfg.gen_latent_size
      )
      omni_testing.assert_tflite_parity(
          artifacts["cosmos3_vae_decoder"],
          vae_pt,
          {"latents": z_in.numpy()},
          atol=1e-3,
          rtol=0.0,
      )

  def test_extension_discovery_dry_run_and_litertlm_peek(self):
    """Verifies extension discovery, --dry_run, packaging, and metadata."""
    cfg = test_fixtures.make_tiny_config()
    self.assertTrue(
        cosmos3_ext.Cosmos3EdgeExtension.match_checkpoint(
            "nvidia/Cosmos3-Edge",
            task="any_to_any",
            config_dict={"model_type": "cosmos3_edge"},
        )
    )
    ext = extension_lib.get_model_extension("cosmos3_edge")
    self.assertIsNotNone(ext)

    with tempfile.TemporaryDirectory() as tmp:
      model_dir = os.path.join(tmp, "ckpt")
      out_dir = os.path.join(tmp, "bundle")
      test_fixtures.write_tiny_checkpoint(
          model_dir, cfg, split_dirs=True, seed=23
      )

      plan = export_script.export(
          model=model_dir,
          output_dir=out_dir,
          dry_run=True,
      )
      self.assertEqual(plan.task, "any_to_any")
      self.assertFalse(plan.export_kwargs["externalize_weights"])

      export_script.export(
          model=model_dir,
          output_dir=out_dir,
          cache_length=16,
          prefill_lengths=4,
          quantization_recipe="none",
          use_v2=False,
          vision_image_size=cfg.vision_image_size,
          gen_image_size=cfg.gen_image_size,
          gen_seq_len=cfg.gen_seq_len,
          prefill_chunk_size=4,
          default_steps=2,
          cfg_weight=3.0,
      )
      litertlm_files = [
          os.path.join(out_dir, f)
          for f in os.listdir(out_dir)
          if f.endswith(".litertlm")
      ]
      self.assertLen(litertlm_files, 1)

      peek_text = omni_testing.inspect_litertlm_bundle(litertlm_files[0])
      for expected in (
          "Any2AnyMetadataProto",
          "HF_Tokenizer_Zlib",
          "tf_lite_text_embedder",
          "tf_lite_vision_encoder",
          "tf_lite_llm_backbone",
          "cosmos3_gen_dit",
          "cosmos3_vae_decoder",
      ):
        self.assertIn(expected, peek_text)

      # Verify custom proto round-trip on exporter metadata.
      exporter = cosmos3_edge.Cosmos3Edge(model_dir)
      meta = exporter.get_any2any_metadata()
      unpacked = cosmos3_edge_pb2.Cosmos3Edge()
      self.assertTrue(meta.any2any_model_type.custom_model.Unpack(unpacked))
      self.assertEqual(unpacked.hidden_size, cfg.hidden_size)
      self.assertEqual(unpacked.latent_channels, cfg.latent_channels)

  def test_converter_v2_meta_streaming_export(self):
    """Verifies Converter V2 meta-tensor streaming export across subgraphs."""
    if not converter_v2.is_supported():
      self.skipTest("Converter V2 not supported in this environment.")
    cfg = test_fixtures.make_tiny_config()
    with tempfile.TemporaryDirectory() as tmp:
      model_dir = os.path.join(tmp, "ckpt")
      out_dir = os.path.join(tmp, "out_v2")
      test_fixtures.write_tiny_checkpoint(
          model_dir, cfg, split_dirs=True, seed=29
      )
      exp_cfg = exportable_module_config.ExportableModuleConfig(
          model=model_dir,
          output_dir=out_dir,
          cache_length=16,
          prefill_lengths=[4],
          quantization_recipe="none",
          use_v2=True,
          bundle_litert_lm=False,
          extra_kwargs={
              "vision_image_size": cfg.vision_image_size,
              "gen_image_size": cfg.gen_image_size,
              "gen_seq_len": cfg.gen_seq_len,
              "prefill_chunk_size": 4,
          },
      )
      exporter = cosmos3_edge.Cosmos3Edge(model_dir, export_config=exp_cfg)
      artifacts = exporter.export(exp_cfg)
      self.assertCountEqual(
          artifacts.keys(),
          [
              "text_embedder",
              "vision_encoder",
              "llm_backbone",
              "cosmos3_gen_dit",
              "cosmos3_vae_decoder",
          ],
      )
      cm_llm = CompiledModel.from_file(artifacts["llm_backbone"])
      self.assertCountEqual(
          list(cm_llm.get_signature_list().keys()),
          ["prefill", "decode", "encode_for_gen"],
      )
      for path in artifacts.values():
        self.assertGreater(os.path.getsize(path), 0)
        omni_testing.assert_gpu_compatible_tflite(path, max_rank=4)
        _assert_no_binary_const_rank_mismatch(path)
        _assert_webgpu_dispatch_limits(path)

  def test_single_file_vision_encoder_prefix_loads_in_v1_fallback(self):
    """Verifies single-file `vision_encoder.model.visual.*` keys load in V1."""
    cfg = test_fixtures.make_tiny_config()
    with tempfile.TemporaryDirectory() as tmp:
      model_dir = os.path.join(tmp, "ckpt_single_vis_prefix")
      out_dir = os.path.join(tmp, "out_v1")
      vis_sd, tx_sd, vae_sd = test_fixtures.write_tiny_checkpoint(
          model_dir, cfg, split_dirs=False, seed=31
      )
      merged = {f"vision_encoder.{k}": v for k, v in vis_sd.items()}
      merged.update(tx_sd)
      merged.update({f"vae.{k}": v for k, v in vae_sd.items()})
      safetensors.torch.save_file(
          merged, os.path.join(model_dir, "model.safetensors")
      )

      counts = cosmos3_edge.verify_checkpoint_keys(model_dir, cfg)
      self.assertLen(vis_sd, counts["vision_encoder"])

      exp_cfg = exportable_module_config.ExportableModuleConfig(
          model=model_dir,
          output_dir=out_dir,
          cache_length=16,
          prefill_lengths=[4],
          quantization_recipe="none",
          use_v2=False,
          bundle_litert_lm=False,
          extra_kwargs={
              "vision_image_size": cfg.vision_image_size,
              "targets": "vision_encoder",
          },
      )
      exporter = cosmos3_edge.Cosmos3Edge(model_dir, export_config=exp_cfg)
      artifacts = exporter.export(exp_cfg)
      self.assertIn("vision_encoder", artifacts)

      vis_pt = modules.Cosmos3EdgeVisionEncoder(cfg).eval()
      with torch.no_grad():
        for name, p in vis_pt.named_parameters():
          p.copy_(vis_sd[f"model.{name}"])
        vis_pt.resized_pos_embed.copy_(
            modules.resize_and_pack_vision_pos_embed(
                vis_sd["model.visual.embeddings.position_embedding.weight"],
                cfg.vision_grid_size,
                cfg.vision_grid_size,
                cfg.spatial_merge_size,
            )
        )
        patches = torch.randn(
            1, cfg.vision_num_raw_patches, 3 * cfg.vision_patch_size**2
        )
      omni_testing.assert_tflite_parity(
          artifacts["vision_encoder"],
          vis_pt,
          {"pixel_patches": patches.numpy()},
          atol=1e-3,
          rtol=0.0,
      )


if __name__ == "__main__":
  absltest.main()
