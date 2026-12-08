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
"""LiteRT Omni Any2Any exporter for NVIDIA Cosmos3-Edge."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
import gc
import os
from typing import Any

from absl import logging
from litert_torch import converter_v2
from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.core import export_utils
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import quantization
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.model_ext import extension_utils
import torch

from models.cosmos.cosmos3_edge.export import modules
from models.cosmos.cosmos3_edge.runner import cosmos3_edge_pb2
from litert_lm_builder.runtime.proto import any2any_metadata_pb2

_DEFAULT_CACHE_LENGTH = 512
_DEFAULT_PREFILL_CHUNK_SIZE = 128
_DEFAULT_MAX_NEW_TOKENS = 256
_DEFAULT_TEXT_EMBEDDER_QUANT = "dynamic_wi8_afp32"
_DEFAULT_VISION_QUANT = "dynamic_wi8_afp32"

COSMOS3_EDGE_EXTRA_KWARGS: tuple[str, ...] = (
    "add_resolution_template",
    "cfg_weight",
    "default_steps",
    "enable_thinking",
    "gen_dit_quantization_recipe",
    "gen_image_size",
    "gen_seq_len",
    "generate_image",
    "max_new_tokens",
    "negative_prompt",
    "prefill_chunk_size",
    "targets",
    "text_embedder_quantization_recipe",
    "vae_quantization_recipe",
    "vision_image_size",
    "vision_quantization_recipe",
)
exportable_module_config.register_extra_kwargs_keys(COSMOS3_EDGE_EXTRA_KWARGS)

_ACTION_UNUSED_KEYS: frozenset[str] = frozenset({
    "action_modality_embed",
    "action_proj_in.bias.weight",
    "action_proj_in.fc.weight",
    "action_proj_out.bias.weight",
    "action_proj_out.fc.weight",
})


def _has_split_subdirs(model_dir: str) -> bool:
  return any(
      os.path.isdir(os.path.join(model_dir, sub))
      and any(
          name.endswith(".safetensors")
          for name in os.listdir(os.path.join(model_dir, sub))
      )
      for sub in ("transformer", "vision_encoder", "vae")
  )


def _expected_vision_keys(cfg: modules.Cosmos3EdgeConfig) -> set[str]:
  """Returns all expected SigLIP2 ViT + projector safetensors keys."""
  keys = {
      "model.visual.embeddings.patch_embedding.weight",
      "model.visual.embeddings.patch_embedding.bias",
      "model.visual.embeddings.position_embedding.weight",
      "model.visual.post_layernorm.weight",
      "model.visual.post_layernorm.bias",
      "model.projector.norm.weight",
      "model.projector.norm.bias",
      "model.projector.linear_fc1.weight",
      "model.projector.linear_fc1.bias",
      "model.projector.linear_fc2.weight",
      "model.projector.linear_fc2.bias",
  }
  for i in range(cfg.vision_num_layers):
    p = f"model.visual.encoder.layers.{i}"
    for sub in (
        "layer_norm1",
        "layer_norm2",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.out_proj",
        "mlp.fc1",
        "mlp.fc2",
    ):
      keys.add(f"{p}.{sub}.weight")
      keys.add(f"{p}.{sub}.bias")
  return keys


def _expected_transformer_keys(
    cfg: modules.Cosmos3EdgeConfig,
) -> tuple[set[str], set[str]]:
  """Returns `(required_keys, allowed_unused_keys)` for the MoT transformer."""
  required = {
      "embed_tokens.weight",
      "norm.weight",
      "lm_head.weight",
      "norm_moe_gen.weight",
      "proj_in.weight",
      "proj_in.bias",
      "proj_out.weight",
      "proj_out.bias",
      "time_embedder.linear_1.weight",
      "time_embedder.linear_1.bias",
      "time_embedder.linear_2.weight",
      "time_embedder.linear_2.bias",
  }
  for i in range(cfg.num_hidden_layers):
    p = f"layers.{i}"
    required.update({
        f"{p}.input_layernorm.weight",
        f"{p}.post_attention_layernorm.weight",
        f"{p}.mlp.up_proj.weight",
        f"{p}.mlp.down_proj.weight",
        f"{p}.self_attn.to_q.weight",
        f"{p}.self_attn.to_k.weight",
        f"{p}.self_attn.to_v.weight",
        f"{p}.self_attn.to_out.weight",
        f"{p}.input_layernorm_moe_gen.weight",
        f"{p}.post_attention_layernorm_moe_gen.weight",
        f"{p}.mlp_moe_gen.up_proj.weight",
        f"{p}.mlp_moe_gen.down_proj.weight",
        f"{p}.self_attn.add_q_proj.weight",
        f"{p}.self_attn.add_k_proj.weight",
        f"{p}.self_attn.add_v_proj.weight",
        f"{p}.self_attn.to_add_out.weight",
        f"{p}.self_attn.norm_added_q.weight",
        f"{p}.self_attn.norm_added_k.weight",
    })
    if cfg.use_und_k_norm_for_gen:
      required.add(f"{p}.self_attn.k_norm_und_for_gen.weight")
  allowed_unused = set(_ACTION_UNUSED_KEYS) if cfg.action_gen else set()
  return required, allowed_unused


def _expected_vae_decoder_keys(
    cfg: modules.Cosmos3EdgeConfig,
) -> tuple[set[str], set[str]]:
  """Returns `(required_decoder_keys, allowed_unused_t1_keys)` for Wan VAE."""
  dim_mult = list(cfg.vae_dim_mult)
  dims = [cfg.vae_decoder_base_dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
  temperal_upsample = list(cfg.vae_temperal_downsample)[::-1]

  required = {
      "post_quant_conv.weight",
      "post_quant_conv.bias",
      "decoder.conv_in.weight",
      "decoder.conv_in.bias",
      "decoder.norm_out.gamma",
      "decoder.conv_out.weight",
      "decoder.conv_out.bias",
      "decoder.mid_block.attentions.0.norm.gamma",
      "decoder.mid_block.attentions.0.to_qkv.weight",
      "decoder.mid_block.attentions.0.to_qkv.bias",
      "decoder.mid_block.attentions.0.proj.weight",
      "decoder.mid_block.attentions.0.proj.bias",
  }
  for j in (0, 1):
    p = f"decoder.mid_block.resnets.{j}"
    required.update({
        f"{p}.norm1.gamma",
        f"{p}.norm2.gamma",
        f"{p}.conv1.weight",
        f"{p}.conv1.bias",
        f"{p}.conv2.weight",
        f"{p}.conv2.bias",
    })

  allowed_unused: set[str] = set()
  for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
    if i > 0 and not cfg.vae_is_residual:
      in_dim = in_dim // 2
    cur_dim = in_dim
    for j in range(cfg.vae_num_res_blocks + 1):
      p = f"decoder.up_blocks.{i}.resnets.{j}"
      required.update({
          f"{p}.norm1.gamma",
          f"{p}.norm2.gamma",
          f"{p}.conv1.weight",
          f"{p}.conv1.bias",
          f"{p}.conv2.weight",
          f"{p}.conv2.bias",
      })
      if cur_dim != out_dim:
        required.add(f"{p}.conv_shortcut.weight")
        required.add(f"{p}.conv_shortcut.bias")
      cur_dim = out_dim
    up_flag = i != len(dim_mult) - 1
    if up_flag:
      required.add(f"decoder.up_blocks.{i}.upsampler.resample.1.weight")
      required.add(f"decoder.up_blocks.{i}.upsampler.resample.1.bias")
      if temperal_upsample[i]:
        # Skipped on single-frame T=1 (`feat_cache[idx] is None`).
        allowed_unused.add(f"decoder.up_blocks.{i}.upsampler.time_conv.weight")
        allowed_unused.add(f"decoder.up_blocks.{i}.upsampler.time_conv.bias")
  return required, allowed_unused


def _normalize_single_file_key(key: str) -> tuple[str, str]:
  """Classifies a single-file key into `(component, canonical_key)`."""
  if key.startswith(("vision_encoder.", "model.visual.", "model.projector.")):
    return "vision_encoder", key.removeprefix("vision_encoder.")
  if key.startswith(
      ("vae.", "decoder.", "encoder.", "quant_conv.", "post_quant_conv.")
  ):
    return "vae", key.removeprefix("vae.")
  for prefix in ("transformer.", "model.language_model."):
    if key.startswith(prefix):
      return "transformer", key.removeprefix(prefix)
  return "transformer", key


def _check_component_keys(
    component: str,
    actual: set[str],
    required: set[str],
    allowed_unused: set[str],
    allow_prefixes: tuple[str, ...] = (),
) -> None:
  """Raises `ValueError` if any required key is missing or extra key appears."""
  missing = sorted(required - actual)
  if missing:
    raise ValueError(
        f"Cosmos3-Edge {component} checkpoint is missing {len(missing)}"
        f" required tensor(s), e.g.: {missing[:5]}"
    )
  extra = sorted(
      k
      for k in actual - required - allowed_unused
      if not k.startswith(allow_prefixes)
  )
  if extra:
    raise ValueError(
        f"Cosmos3-Edge {component} checkpoint has {len(extra)} unexpected"
        f" tensor(s), e.g.: {extra[:5]}"
    )


def verify_checkpoint_keys(
    model_dir: str, config: modules.Cosmos3EdgeConfig
) -> dict[str, int]:
  """Verifies all safetensors keys across split-dir or single-file layouts.

  Explicitly accounts for:
  - The 5 action-generation head tensors (`action_modality_embed`,
    `action_proj_{in,out}.{fc,bias}.weight`) unused in VLM + T2I.
  - Wan2.2 VAE `encoder.*`, `quant_conv.*`, and `upsampler.time_conv.*`
    tensors unused in single-frame (`T=1`) decoding (as well as causal temporal
    slices `kt = 0, 1` of 3D kernels, which are sliced at load time).

  Args:
    model_dir: Local checkpoint directory.
    config: Parsed `Cosmos3EdgeConfig`.

  Returns:
    Mapping of component name to total verified key count.

  Raises:
    ValueError: If required keys are missing or unexpected keys are present.
  """
  tx_req, tx_unused = _expected_transformer_keys(config)
  vis_req = _expected_vision_keys(config)
  vae_req, vae_unused = _expected_vae_decoder_keys(config)

  if _has_split_subdirs(model_dir):
    counts: dict[str, int] = {}
    tx_keys = checkpoint_utils.list_checkpoint_keys(
        os.path.join(model_dir, "transformer")
    )
    _check_component_keys("transformer", tx_keys, tx_req, tx_unused)
    counts["transformer"] = len(tx_keys)

    vis_dir = os.path.join(model_dir, "vision_encoder")
    if os.path.isdir(vis_dir):
      vis_keys = checkpoint_utils.list_checkpoint_keys(vis_dir)
      _check_component_keys("vision_encoder", vis_keys, vis_req, set())
      counts["vision_encoder"] = len(vis_keys)
    elif config.has_vision:
      raise ValueError(f"Missing vision_encoder/ directory in {model_dir}.")

    vae_dir = os.path.join(model_dir, "vae")
    if os.path.isdir(vae_dir):
      vae_keys = checkpoint_utils.list_checkpoint_keys(vae_dir)
      _check_component_keys(
          "vae",
          vae_keys,
          vae_req,
          vae_unused,
          allow_prefixes=("encoder.", "quant_conv."),
      )
      counts["vae"] = len(vae_keys)
    elif config.has_vae:
      raise ValueError(f"Missing vae/ directory in {model_dir}.")
    return counts

  # Single-file (or flat root-sharded) layout.
  root_keys = checkpoint_utils.list_checkpoint_keys(model_dir)
  if not root_keys:
    raise ValueError(f"No .safetensors files found in {model_dir}.")
  by_comp: dict[str, set[str]] = {
      "transformer": set(),
      "vision_encoder": set(),
      "vae": set(),
  }
  for raw_key in root_keys:
    comp, canonical = _normalize_single_file_key(raw_key)
    by_comp[comp].add(canonical)
  _check_component_keys(
      "transformer", by_comp["transformer"], tx_req, tx_unused
  )
  if config.has_vision or by_comp["vision_encoder"]:
    _check_component_keys(
        "vision_encoder", by_comp["vision_encoder"], vis_req, set()
    )
  if config.has_vae or by_comp["vae"]:
    _check_component_keys(
        "vae",
        by_comp["vae"],
        vae_req,
        vae_unused,
        allow_prefixes=("encoder.", "quant_conv."),
    )
  return {k: len(v) for k, v in by_comp.items() if v}


def validate_vision_quant_recipe(
    recipe: str | None, vision_intermediate_size: int
) -> None:
  """Guards against `wi4b32` on vision when `intermediate_size % 32 != 0`."""
  if (
      recipe
      and "wi4b32" in recipe.lower()
      and vision_intermediate_size % 32 != 0
  ):
    raise ValueError(
        f"Vision encoder intermediate_size ({vision_intermediate_size}) is not"
        " divisible by 32; blockwise-32 INT4 recipe"
        f" {recipe!r} is incompatible. Use 'dynamic_wi8_afp32' (default) or"
        " 'none'."
    )


class Cosmos3Edge:
  """Any2Any LiteRT exporter for `nvidia/Cosmos3-Edge`."""

  def __init__(
      self,
      model_dir: str,
      export_config: (
          exportable_module_config.ExportableModuleConfig | None
      ) = None,
  ):
    self.model_dir = model_dir
    self.export_config = export_config
    self.config = self._load_config()

  def _load_config(self) -> modules.Cosmos3EdgeConfig:
    """Loads Cosmos3-Edge config JSONs and applies CLI extra_kwargs."""
    root_cfg = checkpoint_utils.read_json_if_exists(
        os.path.join(self.model_dir, "config.json")
    )
    tx_cfg = checkpoint_utils.read_json_if_exists(
        os.path.join(self.model_dir, "transformer", "config.json")
    )
    vae_cfg = checkpoint_utils.read_json_if_exists(
        os.path.join(self.model_dir, "vae", "config.json")
    )
    sched_cfg = checkpoint_utils.read_json_if_exists(
        os.path.join(self.model_dir, "scheduler", "scheduler_config.json")
    )
    cfg = modules.Cosmos3EdgeConfig.from_dicts(
        root_cfg=root_cfg, tx_cfg=tx_cfg, vae_cfg=vae_cfg, sched_cfg=sched_cfg
    )
    if self.export_config is not None:
      extra = self.export_config.extra_kwargs
      if "vision_image_size" in extra:
        cfg.vision_image_size = int(extra["vision_image_size"])
      if "gen_image_size" in extra:
        cfg.gen_image_size = int(extra["gen_image_size"])
      if "gen_seq_len" in extra:
        cfg.gen_seq_len = int(extra["gen_seq_len"])
      if "default_steps" in extra:
        cfg.default_steps = int(extra["default_steps"])
      if "cfg_weight" in extra:
        cfg.cfg_weight = float(extra["cfg_weight"])
    return cfg

  @contextlib.contextmanager
  def _component_weights_loader(
      self,
      subdir: str,
      extra_prefixes: Sequence[str] = (),
      tensor_resolver: Callable[..., torch.Tensor | None] | None = None,
  ):
    """Opens a validated weights loader for a split subdir or root layout."""
    sub_path = os.path.join(self.model_dir, subdir)
    if os.path.isdir(sub_path) and any(
        name.endswith(".safetensors") for name in os.listdir(sub_path)
    ):
      target_dir = sub_path
    else:
      target_dir = self.model_dir
    with checkpoint_utils.open_filtered_hf_weights_loader(
        target_dir,
        tie_word_embeddings=False,
        extra_prefixes=extra_prefixes,
        tensor_resolver=tensor_resolver,
    ) as loader:
      yield loader

  def _resolve_submodel_quant(
      self,
      export_config: exportable_module_config.ExportableModuleConfig,
      extra_key: str,
      default_recipe: str | None,
  ) -> str | None:
    if extra_key in export_config.extra_kwargs:
      val = export_config.extra_kwargs[extra_key]
      return None if quantization.is_quant_disabled(val) else str(val)
    if quantization.is_quant_disabled(export_config.quantization_recipe):
      return None
    return default_recipe

  def _prefill_chunk_size(
      self, export_config: exportable_module_config.ExportableModuleConfig
  ) -> int:
    if "prefill_chunk_size" in export_config.extra_kwargs:
      return int(export_config.extra_kwargs["prefill_chunk_size"])
    if export_config.prefill_lengths:
      return int(export_config.prefill_lengths[0])
    return _DEFAULT_PREFILL_CHUNK_SIZE

  def _cache_length(
      self, export_config: exportable_module_config.ExportableModuleConfig
  ) -> int:
    return int(export_config.cache_length or _DEFAULT_CACHE_LENGTH)

  def _export_subgraph(
      self,
      *,
      name: str,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
      quant_recipe: str | None,
      build_fn: Callable[[torch.device], Any],
      subdir: str,
      extra_prefixes: Sequence[str] = (),
      tensor_resolver: Callable[..., torch.Tensor | None] | None = None,
      post_load_fn: (
          Callable[[Any, weights_loader_lib.WeightsLoader], None] | None
      ) = None,
      final_bin_name: str | None = None,
  ) -> str:
    """Exports a single- or multi-signature subgraph with V2 streaming or V1."""
    fp32_path = os.path.join(output_dir, f"{name}_fp32.tflite")
    final_output_path = (
        os.path.join(output_dir, final_bin_name)
        if final_bin_name is not None
        else None
    )
    use_v2 = (
        bool(export_config.use_v2)
        and not export_config.use_random_weights
        and converter_v2.is_supported()
    )
    device = torch.device("meta") if use_v2 else torch.device("cpu")

    if use_v2:
      with weights_loader_lib.init_params_on_meta():
        root_mod, signatures = build_fn(device)
      with self._component_weights_loader(
          subdir,
          extra_prefixes=extra_prefixes,
          tensor_resolver=tensor_resolver,
      ) as base_loader:
        if post_load_fn is not None:
          post_load_fn(root_mod, base_loader)
        result_path = export_utils.export_and_quantize_subgraph(
            signatures,
            fp32_path,
            quantization_recipe=quant_recipe,
            use_v2=True,
            weights_loader=checkpoint_utils.float32_weights_loader(base_loader),
            intermediates_dir=os.path.join(output_dir, f"_v2_{name}"),
            final_output_path=final_output_path,
        )
    else:
      root_mod, signatures = build_fn(device)
      if not export_config.use_random_weights:
        with self._component_weights_loader(
            subdir,
            extra_prefixes=extra_prefixes,
            tensor_resolver=tensor_resolver,
        ) as base_loader:
          checkpoint_utils.load_module_weights_on_cpu(
              root_mod, checkpoint_utils.float32_weights_loader(base_loader)
          )
          if post_load_fn is not None:
            post_load_fn(root_mod, base_loader)
      result_path = export_utils.export_and_quantize_subgraph(
          signatures,
          fp32_path,
          quantization_recipe=quant_recipe,
          use_v2=False,
          final_output_path=final_output_path,
      )

    del root_mod, signatures
    gc.collect()
    return result_path

  def export_text_embedder(
      self,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
  ) -> str:
    """Exports `text_embedder` (`tf_lite_text_embedder`)."""
    recipe = self._resolve_submodel_quant(
        export_config,
        "text_embedder_quantization_recipe",
        _DEFAULT_TEXT_EMBEDDER_QUANT,
    )

    def _build(device: torch.device):
      mod = modules.Cosmos3EdgeTextEmbedder(
          self.config.vocab_size, self.config.hidden_size
      ).eval()
      sample_kwargs = {
          "token_ids": torch.zeros(1, 1, dtype=torch.int32, device=device)
      }
      return mod, [("serving_default", mod, sample_kwargs)]

    return self._export_subgraph(
        name="text_embedder",
        output_dir=output_dir,
        export_config=export_config,
        quant_recipe=recipe,
        build_fn=_build,
        subdir="transformer",
        extra_prefixes=("transformer.", "model.language_model."),
    )

  def export_vision_encoder(
      self,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
  ) -> str:
    """Exports 27L SigLIP2 ViT + 2x2 merger (`tf_lite_vision_encoder`)."""
    recipe = self._resolve_submodel_quant(
        export_config, "vision_quantization_recipe", _DEFAULT_VISION_QUANT
    )
    validate_vision_quant_recipe(recipe, self.config.vision_intermediate_size)
    grid = self.config.vision_grid_size
    patch_dim = (
        3 * self.config.vision_patch_size * self.config.vision_patch_size
    )

    def _build(device: torch.device):
      mod = modules.Cosmos3EdgeVisionEncoder(self.config).eval()
      sample_kwargs = {
          "pixel_patches": torch.zeros(
              1,
              self.config.vision_num_raw_patches,
              patch_dim,
              dtype=torch.float32,
              device=device,
          )
      }
      return mod, [("serving_default", mod, sample_kwargs)]

    def _load_pos_embed(
        mod: modules.Cosmos3EdgeVisionEncoder,
        base_loader: weights_loader_lib.WeightsLoader,
    ) -> None:
      pos_w = base_loader("model.visual.embeddings.position_embedding.weight")
      mod.resized_pos_embed.copy_(
          modules.resize_and_pack_vision_pos_embed(
              pos_w, grid, grid, self.config.spatial_merge_size
          )
      )

    return self._export_subgraph(
        name="vision_encoder",
        output_dir=output_dir,
        export_config=export_config,
        quant_recipe=recipe,
        build_fn=_build,
        subdir="vision_encoder",
        extra_prefixes=("vision_encoder.", "vision_encoder.model.", "model."),
        post_load_fn=_load_pos_embed,
    )

  def _make_und_llm_sample_inputs(
      self,
      prefill_len: int,
      cache_len: int,
      gen_seq_len: int,
      device: torch.device,
  ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Builds sample input dicts for prefill, decode, and encode_for_gen."""
    cfg = self.config
    kv_shape = (1, cfg.num_key_value_heads, cache_len, cfg.head_dim)
    kv_prefill: dict[str, torch.Tensor] = {}
    kv_decode: dict[str, torch.Tensor] = {}
    for i in range(cfg.num_hidden_layers):
      kv_prefill[f"k_{i}"] = torch.zeros(
          kv_shape, dtype=torch.float32, device=device
      )
      kv_prefill[f"v_{i}"] = torch.zeros(
          kv_shape, dtype=torch.float32, device=device
      )
      kv_decode[f"k_{i}"] = torch.zeros(
          kv_shape, dtype=torch.float32, device=device
      )
      kv_decode[f"v_{i}"] = torch.zeros(
          kv_shape, dtype=torch.float32, device=device
      )
    prefill_in = {
        "inputs_embeds": torch.zeros(
            1, prefill_len, cfg.hidden_size, dtype=torch.float32, device=device
        ),
        "position_ids": torch.zeros(
            3, 1, prefill_len, dtype=torch.int32, device=device
        ),
        "attention_mask": torch.zeros(
            1, 1, prefill_len, cache_len, dtype=torch.float32, device=device
        ),
        "cache_pos": torch.zeros(1, dtype=torch.int32, device=device),
        "kv_cache": kv_prefill,
    }
    decode_in = {
        "inputs_embeds": torch.zeros(
            1, 1, cfg.hidden_size, dtype=torch.float32, device=device
        ),
        "position_ids": torch.zeros(3, 1, 1, dtype=torch.int32, device=device),
        "attention_mask": torch.zeros(
            1, 1, 1, cache_len, dtype=torch.float32, device=device
        ),
        "cache_pos": torch.zeros(1, dtype=torch.int32, device=device),
        "kv_cache": kv_decode,
    }
    encode_gen_in = {
        "inputs_embeds": torch.zeros(
            1, gen_seq_len, cfg.hidden_size, dtype=torch.float32, device=device
        ),
        "position_ids": torch.zeros(
            3, 1, gen_seq_len, dtype=torch.int32, device=device
        ),
        "attention_mask": torch.zeros(
            1, 1, gen_seq_len, gen_seq_len, dtype=torch.float32, device=device
        ),
    }
    return prefill_in, decode_in, encode_gen_in

  def export_llm_backbone(
      self,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
  ) -> str:
    """Exports multi-signature `tf_lite_llm_backbone` (3 signatures)."""
    recipe = export_config.quantization_recipe
    if quantization.is_quant_disabled(recipe):
      recipe = None
    prefill_len = self._prefill_chunk_size(export_config)
    cache_len = self._cache_length(export_config)
    gen_seq_len = self.config.gen_seq_len

    def _build(device: torch.device):
      backbone = modules.Cosmos3EdgeUndBackbone(self.config).eval()
      prefill_w = export_utils.MethodSignature(
          backbone, "forward_prefill"
      ).eval()
      decode_w = export_utils.MethodSignature(backbone, "forward_decode").eval()
      enc_w = export_utils.MethodSignature(
          backbone, "forward_encode_for_gen"
      ).eval()
      prefill_in, decode_in, enc_in = self._make_und_llm_sample_inputs(
          prefill_len, cache_len, gen_seq_len, device
      )
      return backbone, [
          ("prefill", prefill_w, prefill_in),
          ("decode", decode_w, decode_in),
          ("encode_for_gen", enc_w, enc_in),
      ]

    return self._export_subgraph(
        name="llm_backbone",
        output_dir=output_dir,
        export_config=export_config,
        quant_recipe=recipe,
        build_fn=_build,
        subdir="transformer",
        extra_prefixes=("transformer.", "model.language_model."),
    )

  def export_gen_dit(
      self,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
  ) -> str:
    """Exports 28L generation DiT (`cosmos3_gen_dit.bin`)."""
    recipe = self._resolve_submodel_quant(
        export_config,
        "gen_dit_quantization_recipe",
        export_config.quantization_recipe,
    )
    cfg = self.config
    num_gen = cfg.num_gen_tokens

    def _build(device: torch.device):
      mod = modules.Cosmos3EdgeGenDiT(cfg).eval()
      sample_kwargs = {
          "packed_latents": torch.zeros(
              1,
              num_gen,
              cfg.patch_latent_dim,
              dtype=torch.float32,
              device=device,
          ),
          "timestep": torch.zeros(1, dtype=torch.float32, device=device),
          "position_ids": torch.zeros(
              3, 1, num_gen, dtype=torch.int32, device=device
          ),
          "attention_mask": torch.zeros(
              1,
              1,
              1,
              cfg.gen_seq_len + num_gen,
              dtype=torch.float32,
              device=device,
          ),
          "k_und_for_gen": torch.zeros(
              cfg.num_hidden_layers,
              cfg.num_key_value_heads,
              cfg.gen_seq_len,
              cfg.head_dim,
              dtype=torch.float32,
              device=device,
          ),
          "v_und": torch.zeros(
              cfg.num_hidden_layers,
              cfg.num_key_value_heads,
              cfg.gen_seq_len,
              cfg.head_dim,
              dtype=torch.float32,
              device=device,
          ),
      }
      return mod, [("serving_default", mod, sample_kwargs)]

    return self._export_subgraph(
        name="gen_dit",
        output_dir=output_dir,
        export_config=export_config,
        quant_recipe=recipe,
        build_fn=_build,
        subdir="transformer",
        extra_prefixes=("transformer.", "model.language_model."),
        final_bin_name="cosmos3_gen_dit.bin",
    )

  def export_vae_decoder(
      self,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
  ) -> str:
    """Exports exact `T=1` 2D Wan2.2 VAE decoder (`cosmos3_vae_decoder.bin`)."""
    recipe = self._resolve_submodel_quant(
        export_config, "vae_quantization_recipe", None
    )
    cfg = self.config
    lat = cfg.gen_latent_size

    def _resolve_vae_tensor(
        param_name: str, try_load: Callable[[str], torch.Tensor | None]
    ) -> torch.Tensor | None:
      for candidate in (param_name, f"vae.{param_name}"):
        t = try_load(candidate)
        if t is not None:
          return modules.slice_wan_vae_tensor_for_2d(param_name, t)
      return None

    def _build(device: torch.device):
      mod = modules.Cosmos3EdgeWanVaeDecoder2D(cfg).eval()
      sample_kwargs = {
          "latents": torch.zeros(
              1,
              cfg.latent_channels,
              lat,
              lat,
              dtype=torch.float32,
              device=device,
          )
      }
      return mod, [("serving_default", mod, sample_kwargs)]

    return self._export_subgraph(
        name="vae_decoder",
        output_dir=output_dir,
        export_config=export_config,
        quant_recipe=recipe,
        build_fn=_build,
        subdir="vae",
        extra_prefixes=("vae.",),
        tensor_resolver=_resolve_vae_tensor,
        final_bin_name="cosmos3_vae_decoder.bin",
    )

  def export(
      self, export_config: exportable_module_config.ExportableModuleConfig
  ) -> dict[str, str]:
    """Exports all requested Cosmos3-Edge submodels."""
    self.export_config = export_config
    self.config = self._load_config()
    output_dir = (
        (
            export_config.work_dir
            if export_config.bundle_litert_lm
            else export_config.output_dir
        )
        or export_config.output_dir
        or export_config.work_dir
    )
    if not output_dir:
      raise ValueError("Either output_dir or work_dir must be specified.")
    os.makedirs(output_dir, exist_ok=True)

    if not export_config.use_random_weights:
      counts = verify_checkpoint_keys(self.model_dir, self.config)
      logging.info("Cosmos3-Edge verified checkpoint keys: %s", counts)

    targets = export_utils.resolve_targets(export_config)
    export_all = "all" in targets
    artifacts: dict[str, str] = {}

    if export_all or "text_embedder" in targets:
      artifacts["text_embedder"] = self.export_text_embedder(
          output_dir, export_config
      )
    if export_all or "vision_encoder" in targets:
      artifacts["vision_encoder"] = self.export_vision_encoder(
          output_dir, export_config
      )
    if export_all or "llm_backbone" in targets:
      artifacts["llm_backbone"] = self.export_llm_backbone(
          output_dir, export_config
      )
    if export_all or "cosmos3_gen_dit" in targets or "gen_dit" in targets:
      artifacts["cosmos3_gen_dit"] = self.export_gen_dit(
          output_dir, export_config
      )
    if (
        export_all
        or "cosmos3_vae_decoder" in targets
        or "vae_decoder" in targets
    ):
      artifacts["cosmos3_vae_decoder"] = self.export_vae_decoder(
          output_dir, export_config
      )
    return artifacts

  def export_submodels(
      self, export_config: exportable_module_config.ExportableModuleConfig
  ) -> dict[str, str]:
    """Alias for `export`."""
    return self.export(export_config)

  def get_any2any_metadata(
      self,
      export_config: (
          exportable_module_config.ExportableModuleConfig | None
      ) = None,
  ) -> any2any_metadata_pb2.Any2AnyMetadata:
    """Builds `Any2AnyMetadata` with `cosmos3_edge_pb2.Cosmos3Edge` packed."""
    cfg_exp = export_config if export_config is not None else self.export_config
    extra: Mapping[str, Any] = (
        cfg_exp.extra_kwargs if cfg_exp is not None else {}
    )
    c = self.config
    cache_len = (
        self._cache_length(cfg_exp)
        if cfg_exp is not None
        else _DEFAULT_CACHE_LENGTH
    )
    prefill_chunk = (
        self._prefill_chunk_size(cfg_exp)
        if cfg_exp is not None
        else _DEFAULT_PREFILL_CHUNK_SIZE
    )

    proto = cosmos3_edge_pb2.Cosmos3Edge(
        hidden_size=c.hidden_size,
        vocab_size=c.vocab_size,
        num_hidden_layers=c.num_hidden_layers,
        num_key_value_heads=c.num_key_value_heads,
        head_dim=c.head_dim,
        temporal_modality_margin=c.temporal_modality_margin,
        vision_image_size=c.vision_image_size,
        vision_patch_size=c.vision_patch_size,
        spatial_merge_size=c.spatial_merge_size,
        gen_image_size=c.gen_image_size,
        gen_seq_len=c.gen_seq_len,
        latent_channels=c.latent_channels,
        vae_scale_factor_spatial=c.vae_scale_factor_spatial,
        latent_patch_size=c.latent_patch_size,
        default_steps=int(extra.get("default_steps", c.default_steps)),
        cfg_weight=float(extra.get("cfg_weight", c.cfg_weight)),
        use_karras_sigmas=c.use_karras_sigmas,
        flow_shift=c.flow_shift,
        sigma_min=c.sigma_min,
        sigma_max=c.sigma_max,
        num_train_timesteps=c.num_train_timesteps,
        timestep_scale=c.timestep_scale,
        vae_latents_mean=list(c.vae_latents_mean),
        vae_latents_std=list(c.vae_latents_std),
        enable_thinking=export_utils.parse_bool_flag(
            extra.get("enable_thinking"),
            default=False,
            flag_name="enable_thinking",
        ),
        cache_length=cache_len,
        prefill_chunk_size=prefill_chunk,
        max_new_tokens=int(
            extra.get("max_new_tokens", _DEFAULT_MAX_NEW_TOKENS)
        ),
        generate_image=export_utils.parse_bool_flag(
            extra.get("generate_image"),
            default=False,
            flag_name="generate_image",
        ),
        negative_prompt=str(extra.get("negative_prompt", "")),
        add_resolution_template=export_utils.parse_bool_flag(
            extra.get("add_resolution_template"),
            default=True,
            flag_name="add_resolution_template",
        ),
    )
    metadata = any2any_metadata_pb2.Any2AnyMetadata(
        system_prompt="",
        supported_languages=["en-US"],
    )
    return extension_utils.pack_custom_model_metadata(metadata, proto)
