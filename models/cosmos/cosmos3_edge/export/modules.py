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
"""Exportable PyTorch modules for NVIDIA Cosmos3-Edge (`nvidia/Cosmos3-Edge`).

Implements the five strictly rank-<=4 subgraphs matching the C++ LiteRT Omni
runtime under `cosmos/cosmos3_edge/runner/`:
  1. `Cosmos3EdgeTextEmbedder` (`tf_lite_text_embedder`)
  2. `Cosmos3EdgeVisionEncoder` (`tf_lite_vision_encoder`)
  3. `Cosmos3EdgeUndBackbone` + signature wrappers (`tf_lite_llm_backbone`:
     `prefill`, `decode`, `encode_for_gen`)
  4. `Cosmos3EdgeGenDiT` (`cosmos3_gen_dit` `GenericBinaryData`)
  5. `Cosmos3EdgeWanVaeDecoder2D` (`cosmos3_vae_decoder` `GenericBinaryData`,
     mathematically exact single-frame `T=1` 2D collapse of `AutoencoderKLWan`)
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping

from litert_torch.generative.custom_ops import dynamic_update_slice as tfl_dus
from litert_torch.generative.export_hf.core import layers
from litert_torch.generative.export_hf.model_ext.bonsai_flux2 import modeling_flux2
from litert_torch.generative.layers import normalization as lrt_norm
import torch
from torch import nn
import torch.nn.functional as F

Timesteps = modeling_flux2.Timesteps
TimestepEmbedding = modeling_flux2.TimestepEmbedding

DEFAULT_WAN22_LATENTS_MEAN: tuple[float, ...] = (
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.157,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.123,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.052,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
)

DEFAULT_WAN22_LATENTS_STD: tuple[float, ...] = (
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.499,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.06,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
)


@dataclasses.dataclass
class Cosmos3EdgeConfig:
  """Unified architecture configuration for `nvidia/Cosmos3-Edge`.

  Attributes:
    hidden_size: Understanding and generation Transformer hidden dimension.
    intermediate_size: MoT FFN intermediate width (`relu2` MLP).
    num_hidden_layers: Number of MoT Transformer layers.
    num_attention_heads: Number of query attention heads.
    num_key_value_heads: Number of GQA key/value heads.
    head_dim: Per-head attention dimension.
    vocab_size: Text vocabulary size.
    rms_norm_eps: Epsilon for Nemotron RMSNorm layers.
    rope_theta: Base frequency for 3D interleaved M-RoPE.
    mrope_section: `(T, H, W)` rotary frequency allocation summing to `head_dim
      // 2`.
    temporal_modality_margin: Temporal offset separating understanding and
      generation M-RoPE IDs.
    use_und_k_norm_for_gen: Whether to apply `k_norm_und_for_gen` before RoPE.
    vision_hidden_size: SigLIP2 ViT hidden dimension.
    vision_intermediate_size: SigLIP2 ViT MLP width.
    vision_num_layers: Number of ViT encoder layers.
    vision_num_heads: Number of ViT attention heads.
    vision_patch_size: ViT patch size in pixels.
    vision_num_patches: Reference learned `position_embedding` patch count.
    vision_layer_norm_eps: ViT LayerNorm epsilon.
    spatial_merge_size: Projector 2D spatial merge factor.
    projector_hidden_size: Projector MLP intermediate width.
    vision_image_size: Exported square vision input resolution in pixels.
    gen_image_size: Exported square generated image resolution in pixels.
    gen_seq_len: Static understanding prompt sequence length for Mode B.
    latent_channels: Wan2.2 VAE latent channel count (`z_dim`).
    latent_patch_size: DiT spatial latent patch size.
    vae_scale_factor_spatial: Total spatial compression factor of the VAE.
    vae_decoder_base_dim: Base channel width of the Wan2.2 VAE decoder.
    vae_dim_mult: Channel multipliers for VAE decoder stages.
    vae_num_res_blocks: Residual block count per VAE stage (`+ 1` in decoder).
    vae_temperal_downsample: Encoder temporal downsample flags (reversed for
      decoder).
    vae_patch_size: Wan2.2 VAE spatial pixel patchify factor (`2`).
    vae_out_channels: Raw decoder output channels before `unpatchify` (`12`).
    vae_is_residual: Whether to use `WanResidualUpBlock` with `DupUp3D`.
    vae_latents_mean: Per-channel latent mean for denormalization.
    vae_latents_std: Per-channel latent std for denormalization.
    default_steps: Default UniPC-2 inference steps.
    cfg_weight: Default classifier-free guidance scale.
    use_karras_sigmas: Whether to use Karras sigma schedule.
    flow_shift: Native flow-matching sigma shift.
    sigma_min: Karras minimum sigma.
    sigma_max: Karras maximum sigma.
    num_train_timesteps: Scheduler discrete timestep grid size.
    timestep_scale: Multiplier applied to discrete timesteps before `time_proj`.
    time_embed_channels: Sinusoidal `Timesteps` projection width (`256`).
    action_gen: Whether the checkpoint contains action-head keys.
    has_vision: Whether the checkpoint contains vision encoder weights.
    has_vae: Whether the checkpoint contains VAE weights.
  """

  # Understanding / MoT text expert.
  hidden_size: int = 2048
  intermediate_size: int = 9216
  num_hidden_layers: int = 28
  num_attention_heads: int = 16
  num_key_value_heads: int = 8
  head_dim: int = 128
  vocab_size: int = 131072
  rms_norm_eps: float = 1e-5
  rope_theta: float = 1e8
  mrope_section: tuple[int, int, int] = (24, 20, 20)
  temporal_modality_margin: int = 15000
  use_und_k_norm_for_gen: bool = True

  # Vision encoder (27-layer SigLIP2 ViT + 2x2 patch merger).
  vision_hidden_size: int = 1152
  vision_intermediate_size: int = 4304
  vision_num_layers: int = 27
  vision_num_heads: int = 16
  vision_patch_size: int = 16
  vision_num_patches: int = 256
  vision_layer_norm_eps: float = 1e-6
  spatial_merge_size: int = 2
  projector_hidden_size: int = 11520
  vision_image_size: int = 256

  # Generation expert (28-layer DiT) + Wan2.2 VAE.
  gen_image_size: int = 256
  gen_seq_len: int = 128
  latent_channels: int = 48
  latent_patch_size: int = 2
  vae_scale_factor_spatial: int = 16
  vae_decoder_base_dim: int = 256
  vae_dim_mult: tuple[int, ...] = (1, 2, 4, 4)
  vae_num_res_blocks: int = 2
  vae_temperal_downsample: tuple[bool, ...] = (False, True, True)
  vae_patch_size: int = 2
  vae_out_channels: int = 12
  vae_is_residual: bool = True
  vae_latents_mean: tuple[float, ...] = DEFAULT_WAN22_LATENTS_MEAN
  vae_latents_std: tuple[float, ...] = DEFAULT_WAN22_LATENTS_STD

  # UniPC-2 scheduler defaults.
  default_steps: int = 20
  cfg_weight: float = 6.0
  use_karras_sigmas: bool = True
  flow_shift: float = 1.0
  sigma_min: float = 0.147
  sigma_max: float = 200.0
  num_train_timesteps: int = 1000
  timestep_scale: float = 0.001
  time_embed_channels: int = 256

  action_gen: bool = True
  has_vision: bool = True
  has_vae: bool = True

  @property
  def patch_latent_dim(self) -> int:
    """Returns flattened DiT latent patch dimension (`C * p^2`)."""
    return (
        self.latent_channels * self.latent_patch_size * self.latent_patch_size
    )

  @property
  def vision_grid_size(self) -> int:
    """Returns raw ViT patch grid side length."""
    return self.vision_image_size // self.vision_patch_size

  @property
  def vision_num_raw_patches(self) -> int:
    """Returns total number of raw ViT input patches."""
    g = self.vision_grid_size
    return g * g

  @property
  def vision_num_merged_tokens(self) -> int:
    """Returns number of merged vision tokens after 2x2 patch merging."""
    g = self.vision_grid_size // self.spatial_merge_size
    return g * g

  @property
  def gen_latent_size(self) -> int:
    """Returns spatial side length of the VAE latent grid."""
    return self.gen_image_size // self.vae_scale_factor_spatial

  @property
  def gen_patch_grid_size(self) -> int:
    """Returns spatial side length of the DiT patchified latent grid."""
    return self.gen_latent_size // self.latent_patch_size

  @property
  def num_gen_tokens(self) -> int:
    """Returns total number of DiT generation tokens."""
    g = self.gen_patch_grid_size
    return g * g

  @classmethod
  def from_dicts(
      cls,
      root_cfg: Mapping[str, Any] | None = None,
      tx_cfg: Mapping[str, Any] | None = None,
      vae_cfg: Mapping[str, Any] | None = None,
      sched_cfg: Mapping[str, Any] | None = None,
  ) -> Cosmos3EdgeConfig:
    """Builds a `Cosmos3EdgeConfig` from HF/Diffusers JSON dictionaries."""
    root = root_cfg or {}
    text = root.get("text_config") or {}
    vis = root.get("vision_config") or {}
    proj = root.get("projector_config") or {}
    tx = tx_cfg or {}
    vae = vae_cfg or {}
    sched = sched_cfg or {}

    def _pick(key: str, default: Any, *sources: Mapping[str, Any]) -> Any:
      for src in sources:
        if key in src and src[key] is not None:
          return src[key]
      return default

    rope_params = text.get("rope_parameters") or {}
    rope_scaling = tx.get("rope_scaling") or {}
    raw_section = (
        tx.get("rope_axes_dim")
        or rope_params.get("mrope_section")
        or rope_scaling.get("mrope_section")
        or (24, 20, 20)
    )
    mrope_section = (
        int(raw_section[0]),
        int(raw_section[1]),
        int(raw_section[2]),
    )
    latent_channels = int(_pick("latent_channel", 48, tx))
    if "z_dim" in vae and vae["z_dim"] is not None:
      latent_channels = int(vae["z_dim"])

    default_mean = (
        DEFAULT_WAN22_LATENTS_MEAN
        if latent_channels == 48
        else tuple(0.0 for _ in range(latent_channels))
    )
    default_std = (
        DEFAULT_WAN22_LATENTS_STD
        if latent_channels == 48
        else tuple(1.0 for _ in range(latent_channels))
    )
    latents_mean = tuple(
        float(x) for x in vae.get("latents_mean", default_mean)
    )
    latents_std = tuple(float(x) for x in vae.get("latents_std", default_std))
    vae_base_dim = int(
        _pick("decoder_base_dim", _pick("base_dim", 256, vae), vae)
    )

    return cls(
        hidden_size=int(_pick("hidden_size", 2048, tx, text)),
        intermediate_size=int(_pick("intermediate_size", 9216, tx, text)),
        num_hidden_layers=int(_pick("num_hidden_layers", 28, tx, text)),
        num_attention_heads=int(_pick("num_attention_heads", 16, tx, text)),
        num_key_value_heads=int(_pick("num_key_value_heads", 8, tx, text)),
        head_dim=int(_pick("head_dim", 128, tx, text)),
        vocab_size=int(_pick("vocab_size", 131072, tx, text)),
        rms_norm_eps=float(_pick("rms_norm_eps", 1e-5, tx, text)),
        rope_theta=float(_pick("rope_theta", 1e8, tx, rope_params, text)),
        mrope_section=mrope_section,
        temporal_modality_margin=int(
            _pick("unified_3d_mrope_temporal_modality_margin", 15000, tx)
        ),
        use_und_k_norm_for_gen=bool(_pick("use_und_k_norm_for_gen", True, tx)),
        vision_hidden_size=int(_pick("hidden_size", 1152, vis)),
        vision_intermediate_size=int(_pick("intermediate_size", 4304, vis)),
        vision_num_layers=int(_pick("num_hidden_layers", 27, vis)),
        vision_num_heads=int(_pick("num_attention_heads", 16, vis)),
        vision_patch_size=int(_pick("patch_size", 16, vis)),
        vision_num_patches=int(_pick("num_patches", 256, vis)),
        vision_layer_norm_eps=float(_pick("layer_norm_eps", 1e-6, vis)),
        spatial_merge_size=int(_pick("spatial_merge_size", 2, vis, proj)),
        projector_hidden_size=int(
            _pick(
                "merger_intermediate_size",
                _pick("projector_hidden_size", 11520, root),
                proj,
            )
        ),
        latent_channels=latent_channels,
        latent_patch_size=int(_pick("latent_patch_size", 2, tx)),
        vae_scale_factor_spatial=int(_pick("scale_factor_spatial", 16, vae)),
        vae_decoder_base_dim=vae_base_dim,
        vae_dim_mult=tuple(int(x) for x in vae.get("dim_mult", (1, 2, 4, 4))),
        vae_num_res_blocks=int(_pick("num_res_blocks", 2, vae)),
        vae_temperal_downsample=tuple(
            bool(x) for x in vae.get("temperal_downsample", (False, True, True))
        ),
        vae_patch_size=int(_pick("patch_size", 2, vae)),
        vae_out_channels=int(_pick("out_channels", 12, vae)),
        vae_is_residual=bool(_pick("is_residual", True, vae)),
        vae_latents_mean=latents_mean,
        vae_latents_std=latents_std,
        use_karras_sigmas=bool(_pick("use_karras_sigmas", True, sched)),
        flow_shift=float(_pick("flow_shift", 1.0, sched)),
        sigma_min=float(_pick("sigma_min", 0.147, sched)),
        sigma_max=float(_pick("sigma_max", 200.0, sched)),
        num_train_timesteps=int(_pick("num_train_timesteps", 1000, sched)),
        timestep_scale=float(_pick("timestep_scale", 0.001, tx)),
        action_gen=bool(_pick("action_gen", True, tx)),
    )


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
  """Applies `(cos, sin)` (`[1, S, D]`) to `x` (`[1, H, S, D]`)."""
  cos_u = cos.unsqueeze(1)
  sin_u = sin.unsqueeze(1)
  return x * cos_u + layers.rotate_half(x) * sin_u


def resize_and_pack_vision_pos_embed(
    pos_weight: torch.Tensor,
    grid_h: int,
    grid_w: int,
    spatial_merge_size: int,
) -> torch.Tensor:
  """Resizes `[ref_h * ref_w, D]` row-major pos embeds into block-major order.

  Matches `Cosmos3EdgeVisionEmbeddings.resize_positional_embeddings` so the
  result `[1, grid_h * grid_w, D]` aligns 1:1 with 2x2 block-major input
  patches.

  Args:
    pos_weight: Checkpoint `position_embedding.weight` `[num_patches, D]`.
    grid_h: Target patch grid height.
    grid_w: Target patch grid width.
    spatial_merge_size: Spatial merge factor (`2`).

  Returns:
    Float32 tensor of shape `[1, grid_h * grid_w, D]`.
  """
  num_patches, dim = pos_weight.shape
  ref_size = int(math.isqrt(num_patches))
  if ref_size * ref_size != num_patches:
    raise ValueError(
        f"position_embedding num_patches ({num_patches}) must be a square."
    )
  pos_2d = pos_weight.float().reshape(ref_size, ref_size, dim)
  if grid_h != ref_size or grid_w != ref_size:
    pos_nchw = pos_2d.permute(2, 0, 1).unsqueeze(0)
    pos_2d = (
        F.interpolate(
            pos_nchw,
            size=(grid_h, grid_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        .squeeze(0)
        .permute(1, 2, 0)
    )
  m = spatial_merge_size
  packed = (
      pos_2d.reshape(grid_h // m, m, grid_w // m, m, dim)
      .transpose(1, 2)
      .reshape(1, grid_h * grid_w, dim)
  )
  return packed.contiguous()


class Cosmos3EdgeRotaryEmbedding(nn.Module):
  """3D interleaved M-RoPE matching `Cosmos3VLTextRotaryEmbedding`."""

  inv_freq: torch.Tensor
  weight_t: torch.Tensor
  weight_h: torch.Tensor
  weight_w: torch.Tensor

  def __init__(
      self,
      head_dim: int,
      rope_theta: float,
      mrope_section: tuple[int, int, int],
  ):
    super().__init__()
    half_dim = head_dim // 2
    if sum(mrope_section) != half_dim:
      raise ValueError(
          f"mrope_section {mrope_section} must sum to head_dim // 2"
          f" ({half_dim})."
      )
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    weight_h = torch.zeros(half_dim, dtype=torch.float32)
    weight_w = torch.zeros(half_dim, dtype=torch.float32)
    weight_h[slice(1, mrope_section[1] * 3, 3)] = 1.0
    weight_w[slice(2, mrope_section[2] * 3, 3)] = 1.0
    weight_t = torch.ones(half_dim, dtype=torch.float32) - weight_h - weight_w
    self.register_buffer("inv_freq", inv_freq, persistent=False)
    self.register_buffer(
        "weight_t", weight_t.view(1, 1, half_dim), persistent=False
    )
    self.register_buffer(
        "weight_h", weight_h.view(1, 1, half_dim), persistent=False
    )
    self.register_buffer(
        "weight_w", weight_w.view(1, 1, half_dim), persistent=False
    )

  def forward(
      self, position_ids: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes `(cos, sin)` of shape `[1, S, head_dim]` from `[3, 1, S]`."""
    pos_f = position_ids.to(torch.float32)
    freqs_t = pos_f[0].unsqueeze(-1) * self.inv_freq
    freqs_h = pos_f[1].unsqueeze(-1) * self.inv_freq
    freqs_w = pos_f[2].unsqueeze(-1) * self.inv_freq
    freqs = (
        freqs_t * self.weight_t
        + freqs_h * self.weight_h
        + freqs_w * self.weight_w
    )
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


class Cosmos3EdgeMLP(nn.Module):
  """Two-projection `ReLU^2` MLP matching `Cosmos3VLTextMLP`."""

  def __init__(self, hidden_size: int, intermediate_size: int):
    super().__init__()
    self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
    self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.down_proj(torch.relu(self.up_proj(x)).square())


Cosmos3EdgeTextEmbedder = layers.TokenEmbedderWrapper


class _VisionSelfAttn(nn.Module):
  """SigLIP2 multi-head self-attention projections."""

  def __init__(self, hidden_size: int):
    super().__init__()
    self.q_proj = nn.Linear(hidden_size, hidden_size, bias=True)
    self.k_proj = nn.Linear(hidden_size, hidden_size, bias=True)
    self.v_proj = nn.Linear(hidden_size, hidden_size, bias=True)
    self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True)


class _VisionMlp(nn.Module):
  """SigLIP2 ViT MLP projections."""

  def __init__(self, hidden_size: int, intermediate_size: int):
    super().__init__()
    self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
    self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)


class Cosmos3EdgeVisionEncoderLayer(nn.Module):
  """Single SigLIP2 ViT encoder block with `gelu_pytorch_tanh` MLP."""

  def __init__(
      self,
      hidden_size: int,
      intermediate_size: int,
      num_heads: int,
      layer_norm_eps: float,
  ):
    super().__init__()
    self.num_heads = num_heads
    self.head_dim = hidden_size // num_heads
    self.layer_norm1 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
    self.self_attn = _VisionSelfAttn(hidden_size)
    self.layer_norm2 = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
    self.mlp = _VisionMlp(hidden_size, intermediate_size)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    b, seq_len, dim = x.shape
    h = self.layer_norm1(x)
    q = (
        self.self_attn.q_proj(h)
        .reshape(b, seq_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    k = (
        self.self_attn.k_proj(h)
        .reshape(b, seq_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    v = (
        self.self_attn.v_proj(h)
        .reshape(b, seq_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    attn_out = layers.sdpa_rank4(q, k, v)
    attn_out = attn_out.transpose(1, 2).reshape(b, seq_len, dim)
    x = x + self.self_attn.out_proj(attn_out)

    h2 = self.layer_norm2(x)
    mlp_out = self.mlp.fc2(F.gelu(self.mlp.fc1(h2), approximate="none"))
    return x + mlp_out


class _VisionEmbeddings(nn.Module):
  """SigLIP2 patch projection container matching checkpoint FQNs."""

  def __init__(self, patch_dim: int, hidden_size: int):
    super().__init__()
    self.patch_embedding = nn.Linear(patch_dim, hidden_size, bias=True)


class _VisionEncoderStack(nn.Module):
  """SigLIP2 encoder layer list container matching checkpoint FQNs."""

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    self.layers = nn.ModuleList([
        Cosmos3EdgeVisionEncoderLayer(
            hidden_size=config.vision_hidden_size,
            intermediate_size=config.vision_intermediate_size,
            num_heads=config.vision_num_heads,
            layer_norm_eps=config.vision_layer_norm_eps,
        )
        for _ in range(config.vision_num_layers)
    ])


class _VisionTower(nn.Module):
  """SigLIP2 visual backbone matching `model.visual.*` checkpoint FQNs."""

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    patch_dim = 3 * config.vision_patch_size * config.vision_patch_size
    self.embeddings = _VisionEmbeddings(patch_dim, config.vision_hidden_size)
    self.encoder = _VisionEncoderStack(config)
    self.post_layernorm = nn.LayerNorm(
        config.vision_hidden_size, eps=config.vision_layer_norm_eps
    )


class _VisionProjector(nn.Module):
  """2x2 patch merger projector matching `model.projector.*` checkpoint FQNs."""

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    v_dim = config.vision_hidden_size
    m = config.spatial_merge_size
    self.norm = nn.LayerNorm(v_dim, eps=1e-6)
    self.linear_fc1 = nn.Linear(
        v_dim * m * m, config.projector_hidden_size, bias=True
    )
    self.linear_fc2 = nn.Linear(
        config.projector_hidden_size, config.hidden_size, bias=True
    )


class Cosmos3EdgeVisionEncoder(nn.Module):
  """27-layer SigLIP2 ViT + 2x2 patch merger (`tf_lite_vision_encoder`)."""

  resized_pos_embed: torch.Tensor

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    self.config = config
    self.visual = _VisionTower(config)
    self.register_buffer(
        "resized_pos_embed",
        torch.zeros(
            1,
            config.vision_num_raw_patches,
            config.vision_hidden_size,
            dtype=torch.float32,
        ),
        persistent=False,
    )
    self.projector = _VisionProjector(config)

  def forward(self, pixel_patches: torch.Tensor) -> dict[str, torch.Tensor]:
    g = self.config.vision_grid_size
    d = self.config.vision_hidden_size
    # Keep both operands 4D `[1, g, g, d]` around the positional-embedding add
    # so TFLite's `FULLY_CONNECTED(keep_num_dims=false)` cannot collapse the
    # runtime input to 2D `[g*g, d]` against a 3D constant `[1, g*g, d]`.
    x = self.visual.embeddings.patch_embedding(pixel_patches).reshape(
        1, g, g, d
    )
    x = x + self.resized_pos_embed.reshape(1, g, g, d)
    x = x.reshape(1, g * g, d)
    for layer in self.visual.encoder.layers:
      x = layer(x)
    x = self.visual.post_layernorm(x)

    # `use_postshuffle_norm=False`: LayerNorm per patch before 2x2 concat.
    m = self.config.spatial_merge_size
    num_merged = self.config.vision_num_merged_tokens
    x = self.projector.norm(x)
    x = x.reshape(1, num_merged, self.config.vision_hidden_size * m * m)
    x = self.projector.linear_fc2(F.gelu(self.projector.linear_fc1(x)))
    return {"image_embeds": x}


class Cosmos3EdgeUndAttention(nn.Module):
  """Understanding pathway GQA attention with `k_norm_und_for_gen`."""

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    self.num_heads = config.num_attention_heads
    self.num_kv_heads = config.num_key_value_heads
    self.num_kv_groups = self.num_heads // self.num_kv_heads
    self.head_dim = config.head_dim

    self.to_q = nn.Linear(
        config.hidden_size, self.num_heads * self.head_dim, bias=False
    )
    self.to_k = nn.Linear(
        config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
    )
    self.to_v = nn.Linear(
        config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
    )
    self.to_out = nn.Linear(
        self.num_heads * self.head_dim, config.hidden_size, bias=False
    )
    self.k_norm_und_for_gen = (
        lrt_norm.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if config.use_und_k_norm_for_gen
        else None
    )

  def forward_cached(
      self,
      hidden_states: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      attention_mask: torch.Tensor,
      cache_pos: torch.Tensor,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs cached Mode A VLM attention and updates ping-pong KV buffers."""
    _, seq_len, _ = hidden_states.shape
    q = (
        self.to_q(hidden_states)
        .reshape(1, seq_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    k = (
        self.to_k(hidden_states)
        .reshape(1, seq_len, self.num_kv_heads, self.head_dim)
        .transpose(1, 2)
    )
    v = (
        self.to_v(hidden_states)
        .reshape(1, seq_len, self.num_kv_heads, self.head_dim)
        .transpose(1, 2)
    )
    q, k = layers.apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

    zero = torch.zeros((), dtype=torch.int32, device=cache_pos.device)
    start_indices = [zero, zero, cache_pos.reshape(()), zero]
    k_updated = tfl_dus.dynamic_update_slice(k_cache, k, start_indices)
    v_updated = tfl_dus.dynamic_update_slice(v_cache, v, start_indices)

    attn_out = layers.sdpa_rank4(
        q,
        k_updated,
        v_updated,
        attention_mask=attention_mask,
        num_kv_groups=self.num_kv_groups,
    )
    attn_out = attn_out.transpose(1, 2).reshape(
        1, seq_len, self.num_heads * self.head_dim
    )
    return self.to_out(attn_out), k_updated, v_updated

  def forward_for_gen(
      self,
      hidden_states: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      attention_mask: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs Mode B static-prefix attention for `(k_und_for_gen, v_und)`."""
    _, seq_len, _ = hidden_states.shape
    q = (
        self.to_q(hidden_states)
        .reshape(1, seq_len, self.num_heads, self.head_dim)
        .transpose(1, 2)
    )
    k = (
        self.to_k(hidden_states)
        .reshape(1, seq_len, self.num_kv_heads, self.head_dim)
        .transpose(1, 2)
    )
    v = (
        self.to_v(hidden_states)
        .reshape(1, seq_len, self.num_kv_heads, self.head_dim)
        .transpose(1, 2)
    )
    # Upstream Cosmos3AttnProcessor applies `k_norm_und_for_gen` BEFORE RoPE.
    k_gen = (
        self.k_norm_und_for_gen(k) if self.k_norm_und_for_gen is not None else k
    )
    q, k = layers.apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
    k_gen = apply_rope(k_gen, cos, sin)

    attn_out = layers.sdpa_rank4(
        q,
        k,
        v,
        attention_mask=attention_mask,
        num_kv_groups=self.num_kv_groups,
    )
    attn_out = attn_out.transpose(1, 2).reshape(
        1, seq_len, self.num_heads * self.head_dim
    )
    return self.to_out(attn_out), k_gen.squeeze(0), v.squeeze(0)


class Cosmos3EdgeUndDecoderLayer(nn.Module):
  """Single understanding-pathway MoT decoder layer."""

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    self.input_layernorm = lrt_norm.RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.self_attn = Cosmos3EdgeUndAttention(config)
    self.post_attention_layernorm = lrt_norm.RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.mlp = Cosmos3EdgeMLP(config.hidden_size, config.intermediate_size)

  def forward_cached(
      self,
      x: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      attention_mask: torch.Tensor,
      cache_pos: torch.Tensor,
      k_cache: torch.Tensor,
      v_cache: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    attn_out, k_out, v_out = self.self_attn.forward_cached(
        self.input_layernorm(x),
        cos,
        sin,
        attention_mask,
        cache_pos,
        k_cache,
        v_cache,
    )
    x = x + attn_out
    x = x + self.mlp(self.post_attention_layernorm(x))
    return x, k_out, v_out

  def forward_for_gen(
      self,
      x: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      attention_mask: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    attn_out, k_gen, v_und = self.self_attn.forward_for_gen(
        self.input_layernorm(x), cos, sin, attention_mask
    )
    x = x + attn_out
    x = x + self.mlp(self.post_attention_layernorm(x))
    return x, k_gen, v_und


class Cosmos3EdgeUndBackbone(nn.Module):
  """Shared 28L understanding backbone (`prefill`/`decode`/`encode_for_gen`)."""

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    self.config = config
    self.rotary_emb = Cosmos3EdgeRotaryEmbedding(
        config.head_dim, config.rope_theta, config.mrope_section
    )
    self.layers = nn.ModuleList([
        Cosmos3EdgeUndDecoderLayer(config)
        for _ in range(config.num_hidden_layers)
    ])
    self.norm = lrt_norm.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

  def forward_cached(
      self,
      inputs_embeds: torch.Tensor,
      position_ids: torch.Tensor,
      attention_mask: torch.Tensor,
      cache_pos: torch.Tensor,
      kv_cache: dict[str, torch.Tensor],
      compute_logits: bool,
  ) -> dict[str, torch.Tensor]:
    """Runs VLM `prefill` (`compute_logits=False`) or `decode` (`True`)."""
    cos, sin = self.rotary_emb(position_ids)
    x = inputs_embeds
    outputs: dict[str, torch.Tensor] = {}
    for idx, layer in enumerate(self.layers):
      x, k_out, v_out = layer.forward_cached(
          x,
          cos,
          sin,
          attention_mask,
          cache_pos,
          kv_cache[f"k_{idx}"],
          kv_cache[f"v_{idx}"],
      )
      outputs[f"kv_cache_k_{idx}"] = k_out
      outputs[f"kv_cache_v_{idx}"] = v_out
    if compute_logits:
      outputs["logits"] = self.lm_head(self.norm(x))
    return outputs

  def forward_encode_for_gen(
      self,
      inputs_embeds: torch.Tensor,
      position_ids: torch.Tensor,
      attention_mask: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    """Runs Mode B static-prefix pass once per CFG branch."""
    cos, sin = self.rotary_emb(position_ids)
    x = inputs_embeds
    k_list: list[torch.Tensor] = []
    v_list: list[torch.Tensor] = []
    for layer in self.layers:
      x, k_gen, v_und = layer.forward_for_gen(x, cos, sin, attention_mask)
      k_list.append(k_gen)
      v_list.append(v_und)
    return {
        "k_und_for_gen": torch.stack(k_list, dim=0),
        "v_und": torch.stack(v_list, dim=0),
    }

  def forward_prefill(
      self,
      inputs_embeds: torch.Tensor,
      position_ids: torch.Tensor,
      attention_mask: torch.Tensor,
      cache_pos: torch.Tensor,
      kv_cache: dict[str, torch.Tensor],
  ) -> dict[str, torch.Tensor]:
    """`prefill` signature forward pass (omits logits)."""
    return self.forward_cached(
        inputs_embeds,
        position_ids,
        attention_mask,
        cache_pos,
        kv_cache,
        compute_logits=False,
    )

  def forward_decode(
      self,
      inputs_embeds: torch.Tensor,
      position_ids: torch.Tensor,
      attention_mask: torch.Tensor,
      cache_pos: torch.Tensor,
      kv_cache: dict[str, torch.Tensor],
  ) -> dict[str, torch.Tensor]:
    """`decode` signature forward pass (computes logits)."""
    return self.forward_cached(
        inputs_embeds,
        position_ids,
        attention_mask,
        cache_pos,
        kv_cache,
        compute_logits=True,
    )


class Cosmos3EdgeGenAttention(nn.Module):
  """Generation-pathway MoT attention over frozen `(k_und, v_und)` + gen."""

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    self.num_heads = config.num_attention_heads
    self.num_kv_heads = config.num_key_value_heads
    self.num_kv_groups = self.num_heads // self.num_kv_heads
    self.head_dim = config.head_dim

    self.add_q_proj = nn.Linear(
        config.hidden_size, self.num_heads * self.head_dim, bias=False
    )
    self.add_k_proj = nn.Linear(
        config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
    )
    self.add_v_proj = nn.Linear(
        config.hidden_size, self.num_kv_heads * self.head_dim, bias=False
    )
    self.to_add_out = nn.Linear(
        self.num_heads * self.head_dim, config.hidden_size, bias=False
    )
    self.norm_added_q = lrt_norm.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
    self.norm_added_k = lrt_norm.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

  def forward(
      self,
      hidden_states: torch.Tensor,
      cos_gen: torch.Tensor,
      sin_gen: torch.Tensor,
      attention_mask: torch.Tensor,
      k_und_layer: torch.Tensor,
      v_und_layer: torch.Tensor,
  ) -> torch.Tensor:
    _, num_gen, _ = hidden_states.shape
    q = self.norm_added_q(
        self.add_q_proj(hidden_states).reshape(
            1, num_gen, self.num_heads, self.head_dim
        )
    ).transpose(1, 2)
    k = self.norm_added_k(
        self.add_k_proj(hidden_states).reshape(
            1, num_gen, self.num_kv_heads, self.head_dim
        )
    ).transpose(1, 2)
    v = (
        self.add_v_proj(hidden_states)
        .reshape(1, num_gen, self.num_kv_heads, self.head_dim)
        .transpose(1, 2)
    )
    q, k = layers.apply_rotary_pos_emb(q, k, cos_gen, sin_gen, unsqueeze_dim=1)

    all_k = torch.cat((k_und_layer, k), dim=2)
    all_v = torch.cat((v_und_layer, v), dim=2)
    attn_out = layers.sdpa_rank4(
        q,
        all_k,
        all_v,
        attention_mask=attention_mask,
        num_kv_groups=self.num_kv_groups,
    )
    attn_out = attn_out.transpose(1, 2).reshape(
        1, num_gen, self.num_heads * self.head_dim
    )
    return self.to_add_out(attn_out)


class Cosmos3EdgeGenLayer(nn.Module):
  """Single generation-pathway MoT DiT block (`_moe_gen`)."""

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    self.input_layernorm_moe_gen = lrt_norm.RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.self_attn = Cosmos3EdgeGenAttention(config)
    self.post_attention_layernorm_moe_gen = lrt_norm.RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.mlp_moe_gen = Cosmos3EdgeMLP(
        config.hidden_size, config.intermediate_size
    )

  def forward(
      self,
      x: torch.Tensor,
      cos_gen: torch.Tensor,
      sin_gen: torch.Tensor,
      attention_mask: torch.Tensor,
      k_und_layer: torch.Tensor,
      v_und_layer: torch.Tensor,
  ) -> torch.Tensor:
    attn_out = self.self_attn(
        self.input_layernorm_moe_gen(x),
        cos_gen,
        sin_gen,
        attention_mask,
        k_und_layer,
        v_und_layer,
    )
    x = x + attn_out
    x = x + self.mlp_moe_gen(self.post_attention_layernorm_moe_gen(x))
    return x


class Cosmos3EdgeGenDiT(nn.Module):
  """28-layer Cosmos3-Edge generation DiT (`cosmos3_gen_dit` section)."""

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    self.config = config
    self.proj_in = nn.Linear(
        config.patch_latent_dim, config.hidden_size, bias=True
    )
    self.time_proj = Timesteps(
        num_channels=config.time_embed_channels,
        flip_sin_to_cos=True,
        downscale_freq_shift=0,
    )
    self.time_embedder = TimestepEmbedding(
        in_channels=config.time_embed_channels,
        time_embed_dim=config.hidden_size,
    )
    self.rotary_emb = Cosmos3EdgeRotaryEmbedding(
        config.head_dim, config.rope_theta, config.mrope_section
    )
    self.layers = nn.ModuleList(
        [Cosmos3EdgeGenLayer(config) for _ in range(config.num_hidden_layers)]
    )
    self.norm_moe_gen = lrt_norm.RMSNorm(
        config.hidden_size, eps=config.rms_norm_eps
    )
    self.proj_out = nn.Linear(
        config.hidden_size, config.patch_latent_dim, bias=True
    )

  def forward(
      self,
      packed_latents: torch.Tensor,
      timestep: torch.Tensor,
      position_ids: torch.Tensor,
      attention_mask: torch.Tensor,
      k_und_for_gen: torch.Tensor,
      v_und: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    """Predicts flow-matching velocity `[1, num_gen, patch_latent_dim]`."""
    h = self.proj_in(packed_latents)
    t_emb = self.time_embedder(self.time_proj(timestep))
    h = h + t_emb.unsqueeze(1)
    cos_gen, sin_gen = self.rotary_emb(position_ids)
    for idx, layer in enumerate(self.layers):
      h = layer(
          h,
          cos_gen,
          sin_gen,
          attention_mask,
          k_und_for_gen[idx : idx + 1],
          v_und[idx : idx + 1],
      )
    return {"velocity": self.proj_out(self.norm_moe_gen(h))}


class WanRmsNorm2d(nn.Module):
  """2D specialization of `WanRMS_norm` (`F.normalize * sqrt(C) * gamma`)."""

  def __init__(self, channels: int):
    super().__init__()
    self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (
        x
        * torch.rsqrt(torch.clamp(x.pow(2).mean(dim=1, keepdim=True), min=1e-5))
        * self.gamma
    )


def _repeat_channels(x: torch.Tensor, repeats: int) -> torch.Tensor:
  if repeats == 1:
    return x
  b, c, h, w = x.shape
  x_4d = x.reshape(b * c, 1, h, w)
  return torch.cat([x_4d] * repeats, dim=1).reshape(b, c * repeats, h, w)


def _pixel_shuffle_4d(y: torch.Tensor, factor_s: int) -> torch.Tensor:
  """Rank-<=4 pixel shuffle avoiding `H * W` flattening in transpose dims."""
  b, c_all, h, w = y.shape
  out_c = c_all // (factor_s * factor_s)
  return (
      y.reshape(b * out_c * factor_s, factor_s, h, w)
      .permute(0, 2, 3, 1)
      .reshape(b * out_c, factor_s, h, w * factor_s)
      .permute(0, 2, 1, 3)
      .reshape(b, out_c, h * factor_s, w * factor_s)
  )


class WanDupUp2d(nn.Module):
  """Bit-exact `T=1, first_chunk=True` 2D reduction of `DupUp3D`."""

  def __init__(
      self,
      in_channels: int,
      out_channels: int,
      factor_t: int,
      factor_s: int = 2,
  ):
    super().__init__()
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.factor_t = factor_t
    self.factor_s = factor_s
    factor = factor_t * factor_s * factor_s
    if (out_channels * factor) % in_channels != 0:
      raise ValueError(
          f"out_channels * factor ({out_channels * factor}) must be divisible"
          f" by in_channels ({in_channels})."
      )
    self.repeats = (out_channels * factor) // in_channels

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    fs2 = self.factor_s * self.factor_s
    if self.in_channels == self.out_channels:
      # `repeats == factor_t * fs2`, so selecting `t = factor_t - 1` repeats
      # every channel `fs2` times across `(factor_s, factor_s)`, which is
      # bit-exact identical to nearest-neighbor spatial upsampling and avoids
      # large `Batch * Width` transpose dispatches on WebGPU.
      return F.interpolate(x, scale_factor=float(self.factor_s), mode="nearest")
    if self.factor_t == 1 and self.repeats == self.factor_s:
      # Each group of `factor_s` input channels alternates vertically across
      # `factor_s` rows while sharing `factor_s` horizontal repetition.
      x_w = F.interpolate(
          x, scale_factor=(1.0, float(self.factor_s)), mode="nearest"
      )
      return (
          x_w.reshape(
              b * self.out_channels, self.factor_s, h, w * self.factor_s
          )
          .permute(0, 2, 1, 3)
          .reshape(b, self.out_channels, h * self.factor_s, w * self.factor_s)
      )
    if self.factor_t == 1:
      y = _repeat_channels(x, self.repeats)
    else:
      x_rep = _repeat_channels(x, self.repeats)
      y = x_rep.reshape(b * self.out_channels, self.factor_t, fs2, h * w)[
          :, self.factor_t - 1, :, :
      ].reshape(b, self.out_channels * fs2, h, w)
    return _pixel_shuffle_4d(y, self.factor_s)


class WanResidualBlock2d(nn.Module):
  """Exact `T=1` 2D collapse of `WanResidualBlock` (`kt=2` of 3D convs)."""

  def __init__(self, in_dim: int, out_dim: int):
    super().__init__()
    self.norm1 = WanRmsNorm2d(in_dim)
    self.conv1 = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1)
    self.norm2 = WanRmsNorm2d(out_dim)
    self.conv2 = nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1)
    self.conv_shortcut = (
        nn.Conv2d(in_dim, out_dim, kernel_size=1)
        if in_dim != out_dim
        else nn.Identity()
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = self.conv_shortcut(x)
    x = self.conv1(F.silu(self.norm1(x)))
    x = self.conv2(F.silu(self.norm2(x)))
    return x + h


class WanAttentionBlock2d(nn.Module):
  """Exact `T=1` 2D single-head attention matching `WanAttentionBlock`."""

  def __init__(self, dim: int):
    super().__init__()
    self.dim = dim
    self.norm = WanRmsNorm2d(dim)
    self.to_qkv = nn.Conv2d(dim, dim * 3, kernel_size=1)
    self.proj = nn.Conv2d(dim, dim, kernel_size=1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    identity = x
    b, c, h, w = x.shape
    qkv = self.to_qkv(self.norm(x)).reshape(b, 3 * c, h * w).transpose(1, 2)
    q, k, v = qkv.chunk(3, dim=-1)
    half_scale = float(c) ** -0.25
    q = q * half_scale
    k = k * half_scale
    attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)), dim=-1)
    out = torch.matmul(attn, v).transpose(1, 2).reshape(b, c, h, w)
    return self.proj(out) + identity


class WanResample2d(nn.Module):
  """Exact `T=1` 2D upsampler (`upsample3d` skips `time_conv` at frame 0)."""

  def __init__(self, dim: int, out_dim: int):
    super().__init__()
    self.resample = nn.Sequential(
        nn.Upsample(scale_factor=(2.0, 2.0), mode="nearest"),
        nn.Conv2d(dim, out_dim, kernel_size=3, padding=1),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.resample(x)


class WanResidualUpBlock2d(nn.Module):
  """Exact `T=1` 2D collapse of `WanResidualUpBlock`."""

  def __init__(
      self,
      in_dim: int,
      out_dim: int,
      num_res_blocks: int,
      temperal_upsample: bool,
      up_flag: bool,
      is_residual: bool,
  ):
    super().__init__()
    if up_flag and is_residual:
      factor_t = 2 if temperal_upsample else 1
      self.avg_shortcut: nn.Module | None = WanDupUp2d(
          in_dim, out_dim, factor_t=factor_t, factor_s=2
      )
    else:
      self.avg_shortcut = None
    resnets: list[nn.Module] = []
    cur_dim = in_dim
    for _ in range(num_res_blocks + 1):
      resnets.append(WanResidualBlock2d(cur_dim, out_dim))
      cur_dim = out_dim
    self.resnets = nn.ModuleList(resnets)
    self.upsampler = (
        WanResample2d(out_dim, out_dim if is_residual else out_dim // 2)
        if up_flag
        else None
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x_copy = x
    for resnet in self.resnets:
      x = resnet(x)
    if self.upsampler is not None:
      x = self.upsampler(x)
    if self.avg_shortcut is not None:
      x = x + self.avg_shortcut(x_copy)
    return x


class _WanMidBlock2d(nn.Module):
  """Wan2.2 VAE 2D mid-block matching `decoder.mid_block.*` checkpoint FQNs."""

  def __init__(self, dim: int):
    super().__init__()
    self.resnets = nn.ModuleList([
        WanResidualBlock2d(dim, dim),
        WanResidualBlock2d(dim, dim),
    ])
    self.attentions = nn.ModuleList([WanAttentionBlock2d(dim)])


class _WanDecoderBody2d(nn.Module):
  """Wan2.2 VAE 2D decoder body matching `decoder.*` checkpoint FQNs."""

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    dim_mult = list(config.vae_dim_mult)
    dims = [
        config.vae_decoder_base_dim * u for u in [dim_mult[-1]] + dim_mult[::-1]
    ]
    temperal_upsample = list(config.vae_temperal_downsample)[::-1]
    self.conv_in = nn.Conv2d(
        config.latent_channels, dims[0], kernel_size=3, padding=1
    )
    self.mid_block = _WanMidBlock2d(dims[0])
    up_blocks: list[nn.Module] = []
    for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
      if i > 0 and not config.vae_is_residual:
        in_dim = in_dim // 2
      up_flag = i != len(dim_mult) - 1
      up_blocks.append(
          WanResidualUpBlock2d(
              in_dim=in_dim,
              out_dim=out_dim,
              num_res_blocks=config.vae_num_res_blocks,
              temperal_upsample=temperal_upsample[i] if up_flag else False,
              up_flag=up_flag,
              is_residual=config.vae_is_residual,
          )
      )
    self.up_blocks = nn.ModuleList(up_blocks)
    self.norm_out = WanRmsNorm2d(dims[-1])
    self.conv_out = nn.Conv2d(
        dims[-1], config.vae_out_channels, kernel_size=3, padding=1
    )


class Cosmos3EdgeWanVaeDecoder2D(nn.Module):
  """Mathematically exact `T=1` 2D-collapsed `AutoencoderKLWan` decoder."""

  def __init__(self, config: Cosmos3EdgeConfig):
    super().__init__()
    self.config = config
    self.post_quant_conv = nn.Conv2d(
        config.latent_channels, config.latent_channels, kernel_size=1
    )
    self.decoder = _WanDecoderBody2d(config)

  def forward(self, latents: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decodes denormalized `[1, 48, H/16, W/16]` -> RGB `[1, 3, H, W]`."""
    x = self.post_quant_conv(latents)
    x = self.decoder.conv_in(x)
    x = self.decoder.mid_block.resnets[0](x)
    x = self.decoder.mid_block.attentions[0](x)
    x = self.decoder.mid_block.resnets[1](x)
    for up_block in self.decoder.up_blocks:
      x = up_block(x)
    x = self.decoder.conv_out(F.silu(self.decoder.norm_out(x)))
    p = self.config.vae_patch_size
    if p > 1:
      # Exact rank-<=4 `unpatchify(patch_size)` without `H * W` flattening:
      # Upstream permutes `[B, C, p_w, p_h, H, W] -> [B, C, H, p_h, W, p_w]`.
      b, c_all, h, w = x.shape
      rgb_c = c_all // (p * p)
      x = (
          x.reshape(b * rgb_c * p, p, h, w)
          .permute(0, 2, 1, 3)
          .reshape(b * rgb_c, p, h * p, w)
          .permute(0, 2, 3, 1)
          .reshape(b, rgb_c, h * p, w * p)
      )
    return {"image": torch.clamp(x, min=-1.0, max=1.0)}


def slice_wan_vae_tensor_for_2d(
    param_name: str, tensor: torch.Tensor
) -> torch.Tensor:
  """Converts a 3D `AutoencoderKLWan` checkpoint tensor for `T=1` 2D execution.

  - `WanCausalConv3d(k=3)` `[O, I, 3, H, W]` left-pads 2 zeros on `T=1`, so only
    temporal slice `kt = 2` contributes: `tensor[:, :, 2, :, :]`.
  - `WanCausalConv3d(k=1)` `[O, I, 1, 1, 1]` reduces to `tensor[:, :, 0, :, :]`.
  - `WanRMS_norm` `gamma` `[C, 1, 1, 1]` or `[C, 1, 1]` reshapes to
    `[1, C, 1, 1]`.

  Args:
    param_name: Checkpoint key or parameter name.
    tensor: Source checkpoint tensor.

  Returns:
    Float32 tensor shaped for `Cosmos3EdgeWanVaeDecoder2D`.
  """
  t = tensor.float()
  if param_name.endswith(".gamma"):
    return t.reshape(1, t.shape[0], 1, 1).contiguous()
  if t.ndim == 5:
    t_idx = t.shape[2] - 1
    return t[:, :, t_idx, :, :].contiguous()
  return t.contiguous()
