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
"""NVIDIA-Nemotron-Parse-2.0 Any2Any LiteRT exporter."""

from __future__ import annotations

from collections.abc import Callable
import json
import math
import os
from typing import Any

from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.core import export_utils
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.model_ext import extension_utils
import torch

from models.nemotron.nemotron_parse_2.export import modules
from models.nemotron.nemotron_parse_2.runner import nemotron_parse_2_pb2
from litert_lm_builder.runtime.proto import any2any_metadata_pb2

NEMOTRON_PARSE_2_EXTRA_KWARGS: tuple[str, ...] = (
    'decoder_quantization_recipe',
    'image_height',
    'image_width',
    'max_new_tokens',
    'repetition_penalty',
    'split_vision_encoder',
    'targets',
    'vision_quantization_recipe',
    'vision_query_block_size',
)
exportable_module_config.register_extra_kwargs_keys(
    NEMOTRON_PARSE_2_EXTRA_KWARGS
)

_EXTERNALIZED_CHECKPOINT_KEYS: frozenset[str] = frozenset({
    'encoder.model_encoder.radio_model.input_conditioner.norm_mean',
    'encoder.model_encoder.radio_model.input_conditioner.norm_std',
    'encoder.model_encoder.radio_model.summary_idxs',
})

_VALID_TARGETS: frozenset[str] = frozenset({
    'all',
    'vision_encoder',
    'vision_encoder_stage1',
    'cross_kv_projector',
    'llm_backbone',
})


def resolve_targets(
    export_config: exportable_module_config.ExportableModuleConfig,
) -> frozenset[str]:
  """Normalizes `extra_kwargs['targets']` into validated target names."""
  targets = export_utils.resolve_targets(export_config)
  unknown = targets - _VALID_TARGETS
  if unknown:
    raise ValueError(
        f'Unknown Nemotron-Parse-2.0 export targets: {sorted(unknown)}.'
        f' Supported: {sorted(_VALID_TARGETS)}.'
    )
  return targets


def expected_checkpoint_keys(
    config: modules.NemotronParse2ArchConfig,
) -> set[str]:
  """Returns the exact set of required model keys in `model.safetensors`."""
  pg = 'encoder.model_encoder.radio_model.model.patch_generator'
  keys = {
      f'{pg}.embedder.weight',
      f'{pg}.pos_embed',
      f'{pg}.cls_token.token',
      'encoder.conv1.weight',
      'encoder.conv1.bias',
      'encoder.layer_norm1.weight',
      'encoder.layer_norm1.bias',
      'encoder.conv2.weight',
      'encoder.layer_norm2.weight',
      'encoder.layer_norm2.bias',
      'encoder.sum_proj.weight',
      'encoder.sum_proj.bias',
      'encoder.layer_norm3.weight',
      'encoder.layer_norm3.bias',
      'decoder.embed_tokens.weight',
      'decoder.layernorm_embedding.weight',
      'decoder.layernorm_embedding.bias',
      'decoder.layer_norm.weight',
      'decoder.layer_norm.bias',
  }
  v_prefix = 'encoder.model_encoder.radio_model.model.blocks'
  for i in range(config.vision_num_layers):
    for name in (
        'norm1.weight',
        'norm1.bias',
        'attn.qkv.weight',
        'attn.qkv.bias',
        'attn.proj.weight',
        'attn.proj.bias',
        'norm2.weight',
        'norm2.bias',
        'mlp.fc1.weight',
        'mlp.fc1.bias',
        'mlp.fc2.weight',
        'mlp.fc2.bias',
    ):
      keys.add(f'{v_prefix}.{i}.{name}')
  for i in range(config.decoder_num_layers):
    base = f'decoder.layers.{i}'
    for name in (
        'self_attn_layer_norm.weight',
        'self_attn_layer_norm.bias',
        'self_attn.q_proj.weight',
        'self_attn.q_proj.bias',
        'self_attn.k_proj.weight',
        'self_attn.k_proj.bias',
        'self_attn.v_proj.weight',
        'self_attn.v_proj.bias',
        'self_attn.out_proj.weight',
        'self_attn.out_proj.bias',
        'encoder_attn_layer_norm.weight',
        'encoder_attn_layer_norm.bias',
        'encoder_attn.q_proj.weight',
        'encoder_attn.q_proj.bias',
        'encoder_attn.k_proj.weight',
        'encoder_attn.k_proj.bias',
        'encoder_attn.v_proj.weight',
        'encoder_attn.v_proj.bias',
        'encoder_attn.out_proj.weight',
        'encoder_attn.out_proj.bias',
        'final_layer_norm.weight',
        'final_layer_norm.bias',
        'fc1.weight',
        'fc1.bias',
        'fc2.weight',
        'fc2.bias',
    ):
      keys.add(f'{base}.{name}')
  return keys


def sanitize_tokenizer_json(
    src_tokenizer_path: str, work_dir: str
) -> str | None:
  """Strips fixed-length padding from `tokenizer.json` if present.

  Upstream `nvidia/NVIDIA-Nemotron-Parse-2.0` ships `tokenizer.json` with
  `"padding": {"strategy": {"Fixed": 9000}}`, which causes
  `HuggingFaceTokenizer`
  to pad every prompt to 9,000 `<pad>` tokens unless removed before packing.

  Args:
    src_tokenizer_path: Source checkpoint `tokenizer.json` path.
    work_dir: Working directory where the sanitized copy is written.

  Returns:
    Path to the sanitized `tokenizer.json`, or `None` if no patch was needed.
  """
  data = checkpoint_utils.read_json_if_exists(src_tokenizer_path)
  if not data or data.get('padding') is None:
    return None
  data['padding'] = None
  sanitized_path = os.path.join(work_dir, 'tokenizer_sanitized.json')
  with open(sanitized_path, 'w', encoding='utf-8') as f:
    json.dump(data, f)
  return sanitized_path


def build_decoder_sample_kwargs(
    config: modules.NemotronParse2ArchConfig,
) -> dict[str, torch.Tensor]:
  """Builds sample kwargs matching CL 1's strict named decoder contract."""
  cross_shape = (
      1,
      config.decoder_num_heads,
      config.num_encoder_tokens,
      config.decoder_head_dim,
  )
  self_shape = (
      1,
      config.decoder_num_heads,
      config.max_cache_length,
      config.decoder_head_dim,
  )
  kwargs: dict[str, torch.Tensor] = {
      'input_ids': torch.zeros((1, 1), dtype=torch.int32),
  }
  for layer_idx in range(config.decoder_num_layers):
    kwargs[f'cross_k_{layer_idx}'] = torch.zeros(
        cross_shape, dtype=torch.float32
    )
    kwargs[f'cross_v_{layer_idx}'] = torch.zeros(
        cross_shape, dtype=torch.float32
    )
  kwargs['step'] = torch.zeros((1,), dtype=torch.int32)
  for layer_idx in range(config.decoder_num_layers):
    kwargs[f'self_k_{layer_idx}'] = torch.zeros(self_shape, dtype=torch.float32)
    kwargs[f'self_v_{layer_idx}'] = torch.zeros(self_shape, dtype=torch.float32)
  return kwargs


class NemotronParse2:
  """Out-of-tree Any2Any LiteRT exporter for Nemotron-Parse-2.0."""

  def __init__(
      self,
      model_path: str,
      export_config: (
          exportable_module_config.ExportableModuleConfig | None
      ) = None,
  ):
    self.model_path = model_path
    self.model_dir = checkpoint_utils.resolve_checkpoint_dir(model_path)
    self.export_config = export_config
    self._weights_dir = (
        export_config.weights_dir if export_config is not None else None
    ) or self.model_dir
    self._raw_config = checkpoint_utils.read_json_if_exists(
        os.path.join(self.model_dir, 'config.json')
    )
    self._gen_config = checkpoint_utils.read_json_if_exists(
        os.path.join(self.model_dir, 'generation_config.json')
    )
    self._weights_loader: (
        weights_loader_lib.HFCheckpointWeightsLoader | None
    ) = None
    if export_config is None or not export_config.use_random_weights:
      try:
        has_shards = bool(
            checkpoint_utils.list_safetensors_shards(self._weights_dir)
        )
      except FileNotFoundError:
        has_shards = False
      if has_shards and checkpoint_utils.list_checkpoint_keys(
          self._weights_dir
      ):
        self._weights_loader = weights_loader_lib.HFCheckpointWeightsLoader(
            self.model_dir,
            tie_word_embeddings=True,
            weights_dir=self._weights_dir,
        )

  def resolve_arch_config(
      self,
      export_config: (
          exportable_module_config.ExportableModuleConfig | None
      ) = None,
  ) -> modules.NemotronParse2ArchConfig:
    """Builds `NemotronParse2ArchConfig` from config, weights, and flags."""
    cfg = export_config if export_config is not None else self.export_config
    extra = cfg.extra_kwargs if cfg is not None else {}
    enc_cfg = self._raw_config.get('encoder', {}) or {}
    dec_cfg = self._raw_config.get('decoder', {}) or {}

    image_height = int(extra.get('image_height', modules.DEFAULT_IMAGE_HEIGHT))
    image_width = int(extra.get('image_width', modules.DEFAULT_IMAGE_WIDTH))
    patch_size = int(enc_cfg.get('patch_size', modules.DEFAULT_PATCH_SIZE))
    hidden_size = int(
        dec_cfg.get(
            'd_model', dec_cfg.get('hidden_size', modules.DEFAULT_HIDDEN_SIZE)
        )
    )
    decoder_num_layers = int(
        dec_cfg.get('decoder_layers', modules.DEFAULT_DECODER_NUM_LAYERS)
    )
    decoder_num_heads = int(
        dec_cfg.get(
            'decoder_attention_heads', modules.DEFAULT_DECODER_NUM_HEADS
        )
    )
    decoder_ffn_dim = int(
        dec_cfg.get('decoder_ffn_dim', modules.DEFAULT_DECODER_FFN_DIM)
    )
    vocab_size = int(
        dec_cfg.get(
            'vocab_size',
            self._raw_config.get('vocab_size', modules.DEFAULT_VOCAB_SIZE),
        )
    )

    vision_embed_dim = int(
        enc_cfg.get('embed_dim', modules.DEFAULT_VISION_EMBED_DIM)
    )
    vision_num_heads = int(
        enc_cfg.get('num_heads', modules.DEFAULT_VISION_NUM_HEADS)
    )
    vision_num_layers = int(
        enc_cfg.get('num_hidden_layers', modules.DEFAULT_VISION_NUM_LAYERS)
    )
    vision_mlp_dim = int(enc_cfg.get('mlp_dim', modules.DEFAULT_VISION_MLP_DIM))
    vision_num_cls = int(
        enc_cfg.get('num_cls_tokens', modules.DEFAULT_VISION_NUM_CLS_TOKENS)
    )
    vision_num_reg = int(
        enc_cfg.get('num_registers', modules.DEFAULT_VISION_NUM_REGISTERS)
    )
    vision_pos_side = int(
        enc_cfg.get('pos_embed_size', modules.DEFAULT_VISION_POS_EMBED_SIZE)
    )
    summary_idxs = tuple(int(i) for i in enc_cfg.get('summary_idxs', (0, 1, 2)))

    # Infer exact vision dimensions from safetensors shapes when present so
    # tiny synthetic test checkpoints work without redundant config keys.
    if self._weights_loader is not None:
      pg = 'encoder.model_encoder.radio_model.model.patch_generator'
      if self._weights_loader.resolve_source(f'{pg}.embedder.weight'):
        emb_w = self._weights_loader(f'{pg}.embedder.weight')
        vision_embed_dim = int(emb_w.shape[0])
        patch_size = math.isqrt(int(emb_w.shape[1]) // 3)
      if self._weights_loader.resolve_source(f'{pg}.pos_embed'):
        pe = self._weights_loader(f'{pg}.pos_embed')
        vision_pos_side = math.isqrt(int(pe.shape[1]))
      if self._weights_loader.resolve_source(f'{pg}.cls_token.token'):
        num_skip = int(self._weights_loader(f'{pg}.cls_token.token').shape[0])
        if num_skip != vision_num_cls + vision_num_reg:
          vision_num_cls = num_skip
          vision_num_reg = 0
      fc1_key = (
          'encoder.model_encoder.radio_model.model.blocks.0.mlp.fc1.weight'
      )
      if self._weights_loader.resolve_source(fc1_key):
        vision_mlp_dim = int(self._weights_loader(fc1_key).shape[0])
      summary_key = 'encoder.model_encoder.radio_model.summary_idxs'
      if self._weights_loader.resolve_source(summary_key):
        summary_idxs = tuple(
            int(v) for v in self._weights_loader(summary_key).tolist()
        )
      v_prefix = 'encoder.model_encoder.radio_model.model.blocks.'
      block_indices = {
          int(k[len(v_prefix) :].split('.', 1)[0])
          for k in checkpoint_utils.list_checkpoint_keys(self._weights_dir)
          if k.startswith(v_prefix)
      }
      if block_indices:
        vision_num_layers = max(block_indices) + 1
      self._weights_loader.close()

    split_vision = export_utils.parse_bool_flag(
        extra.get('split_vision_encoder', True),
        flag_name='split_vision_encoder',
    )
    vision_split_layer = (
        vision_num_layers // 2
        if (split_vision and vision_num_layers >= 2)
        else vision_num_layers
    )
    query_block_size = int(
        extra.get(
            'vision_query_block_size', modules.DEFAULT_VISION_QUERY_BLOCK_SIZE
        )
    )
    max_cache_length = (
        int(cfg.cache_length)
        if cfg is not None and cfg.cache_length
        else modules.DEFAULT_MAX_CACHE_LENGTH
    )
    max_new_tokens = int(
        extra.get(
            'max_new_tokens',
            min(max_cache_length, modules.DEFAULT_MAX_NEW_TOKENS),
        )
    )
    repetition_penalty = float(
        extra.get(
            'repetition_penalty',
            self._gen_config.get(
                'repetition_penalty', modules.DEFAULT_REPETITION_PENALTY
            ),
        )
    )
    return modules.NemotronParse2ArchConfig(
        image_height=image_height,
        image_width=image_width,
        patch_size=patch_size,
        vision_embed_dim=vision_embed_dim,
        vision_num_heads=vision_num_heads,
        vision_num_layers=vision_num_layers,
        vision_mlp_dim=vision_mlp_dim,
        vision_num_cls_tokens=vision_num_cls,
        vision_num_registers=vision_num_reg,
        vision_pos_embed_size=vision_pos_side,
        vision_summary_idxs=summary_idxs,
        vision_split_layer=vision_split_layer,
        vision_query_block_size=query_block_size,
        hidden_size=hidden_size,
        decoder_num_layers=decoder_num_layers,
        decoder_num_heads=decoder_num_heads,
        decoder_head_dim=hidden_size // decoder_num_heads,
        decoder_ffn_dim=decoder_ffn_dim,
        vocab_size=vocab_size,
        max_cache_length=max_cache_length,
        max_new_tokens=max_new_tokens,
        bos_token_id=int(
            dec_cfg.get(
                'bos_token_id',
                self._raw_config.get(
                    'bos_token_id', modules.DEFAULT_BOS_TOKEN_ID
                ),
            )
        ),
        pad_token_id=int(
            dec_cfg.get(
                'pad_token_id',
                self._raw_config.get(
                    'pad_token_id', modules.DEFAULT_PAD_TOKEN_ID
                ),
            )
        ),
        eos_token_id=int(
            dec_cfg.get(
                'eos_token_id',
                self._raw_config.get(
                    'eos_token_id', modules.DEFAULT_EOS_TOKEN_ID
                ),
            )
        ),
        repetition_penalty=repetition_penalty,
        scale_embedding=bool(dec_cfg.get('scale_embedding', True)),
        default_prompt=modules.DEFAULT_PROMPT,
    )

  def verify_checkpoint_keys(
      self,
      arch_config: modules.NemotronParse2ArchConfig | None = None,
  ) -> set[str]:
    """Verifies every tensor in `model.safetensors` is accounted for."""
    arch = (
        arch_config if arch_config is not None else self.resolve_arch_config()
    )
    actual = checkpoint_utils.list_checkpoint_keys(self._weights_dir)
    if not actual:
      raise FileNotFoundError(
          f'No safetensors checkpoint weights found in {self._weights_dir}.'
      )
    required = expected_checkpoint_keys(arch)
    missing = sorted(required - actual)
    if missing:
      raise KeyError(
          'Missing required Nemotron-Parse-2.0 checkpoint keys in'
          f' {self._weights_dir}: {missing[:10]} (total {len(missing)}).'
      )
    unexpected = sorted(actual - required - _EXTERNALIZED_CHECKPOINT_KEYS)
    if unexpected:
      raise ValueError(
          'Unconsumed Nemotron-Parse-2.0 checkpoint keys in'
          f' {self._weights_dir}: {unexpected[:10]} (total {len(unexpected)}).'
      )
    return actual

  def _read_tensor(self, key: str) -> torch.Tensor:
    if self._weights_loader is None:
      raise RuntimeError('Weights loader not initialized.')
    return self._weights_loader(key)

  def _export_subgraph(
      self,
      *,
      name: str,
      output_dir: str,
      mod: torch.nn.Module,
      load_fn: Callable[[Any, Callable[[str], torch.Tensor]], set[str]],
      sample_kwargs: dict[str, torch.Tensor],
      quant_recipe: str | None,
      use_random_weights: bool,
      as_generic_binary: bool = False,
  ) -> tuple[str, set[str]]:
    """Loads weights, converts `mod` to LiteRT, and quantizes on disk."""
    mod = mod.eval()
    consumed: set[str] = set()
    if not use_random_weights:
      consumed = load_fn(mod, self._read_tensor)
      if self._weights_loader is not None:
        self._weights_loader.close()
    fp32_path = os.path.join(output_dir, f'{name}_fp32.tflite')
    final_output_path = (
        os.path.join(output_dir, f'{name}.bin') if as_generic_binary else None
    )
    path = export_utils.export_and_quantize_subgraph(
        [('serving_default', mod, sample_kwargs)],
        fp32_path,
        quantization_recipe=quant_recipe,
        final_output_path=final_output_path,
    )
    return path, consumed

  def export_vision_shard0(
      self,
      output_dir: str,
      arch: modules.NemotronParse2ArchConfig,
      export_config: exportable_module_config.ExportableModuleConfig,
  ) -> tuple[str, set[str]]:
    """Exports `tf_lite_vision_encoder` (stem, shard 0, and optional neck)."""
    return self._export_subgraph(
        name='vision_encoder',
        output_dir=output_dir,
        mod=modules.NemotronParse2VisionShard0(arch),
        load_fn=modules.load_vision_shard0_weights,
        sample_kwargs={
            'pixel_values': torch.zeros(
                1, 3, arch.image_height, arch.image_width, dtype=torch.float32
            )
        },
        quant_recipe=export_config.extra_kwargs.get(
            'vision_quantization_recipe', export_config.quantization_recipe
        ),
        use_random_weights=export_config.use_random_weights,
    )

  def export_vision_shard1(
      self,
      output_dir: str,
      arch: modules.NemotronParse2ArchConfig,
      export_config: exportable_module_config.ExportableModuleConfig,
  ) -> tuple[str, set[str]]:
    """Exports `GenericBinaryData("vision_encoder_stage1")` (`.bin`)."""
    return self._export_subgraph(
        name='vision_encoder_stage1',
        output_dir=output_dir,
        mod=modules.NemotronParse2VisionShard1(arch),
        load_fn=modules.load_vision_shard1_weights,
        sample_kwargs={
            'vit_hidden_states': torch.zeros(
                1,
                arch.num_vit_tokens,
                arch.vision_embed_dim,
                dtype=torch.float32,
            )
        },
        quant_recipe=export_config.extra_kwargs.get(
            'vision_quantization_recipe', export_config.quantization_recipe
        ),
        use_random_weights=export_config.use_random_weights,
        as_generic_binary=True,
    )

  def export_cross_kv_projector(
      self,
      output_dir: str,
      arch: modules.NemotronParse2ArchConfig,
      export_config: exportable_module_config.ExportableModuleConfig,
  ) -> tuple[str, set[str]]:
    """Exports `GenericBinaryData("cross_kv_projector")` (`.bin`)."""
    return self._export_subgraph(
        name='cross_kv_projector',
        output_dir=output_dir,
        mod=modules.NemotronParse2CrossKvProjector(arch),
        load_fn=modules.load_cross_kv_projector_weights,
        sample_kwargs={
            'encoder_hidden_states': torch.zeros(
                1,
                arch.num_encoder_tokens,
                arch.hidden_size,
                dtype=torch.float32,
            )
        },
        quant_recipe=export_config.extra_kwargs.get(
            'decoder_quantization_recipe', export_config.quantization_recipe
        ),
        use_random_weights=export_config.use_random_weights,
        as_generic_binary=True,
    )

  def export_decoder(
      self,
      output_dir: str,
      arch: modules.NemotronParse2ArchConfig,
      export_config: exportable_module_config.ExportableModuleConfig,
  ) -> tuple[str, set[str]]:
    """Exports `tf_lite_llm_backbone` (stateful 1-token mBART decoder)."""
    return self._export_subgraph(
        name='decoder',
        output_dir=output_dir,
        mod=modules.NemotronParse2DecoderStep(arch),
        load_fn=modules.load_decoder_step_weights,
        sample_kwargs=build_decoder_sample_kwargs(arch),
        quant_recipe=export_config.extra_kwargs.get(
            'decoder_quantization_recipe', export_config.quantization_recipe
        ),
        use_random_weights=export_config.use_random_weights,
    )

  def export(
      self, export_config: exportable_module_config.ExportableModuleConfig
  ) -> dict[str, str]:
    """Exports Nemotron-Parse-2.0 subgraphs and sanitizes `tokenizer.json`."""
    self.export_config = export_config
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
      raise ValueError('Either output_dir or work_dir must be specified.')
    os.makedirs(output_dir, exist_ok=True)

    arch = self.resolve_arch_config(export_config)
    if not export_config.use_random_weights:
      if self._weights_loader is None:
        raise FileNotFoundError(
            f'No checkpoint weights found in {self._weights_dir} and'
            ' use_random_weights=False.'
        )
      actual_keys = self.verify_checkpoint_keys(arch)
    else:
      actual_keys = set()

    if not export_config.tokenizer_path_override:
      sanitized = sanitize_tokenizer_json(
          os.path.join(self.model_dir, 'tokenizer.json'), output_dir
      )
      if sanitized is not None:
        export_config.tokenizer_path_override = sanitized

    targets = resolve_targets(export_config)
    export_all = 'all' in targets
    artifacts: dict[str, str] = {}
    consumed: set[str] = set()

    if export_all or 'vision_encoder' in targets:
      artifacts['vision_encoder'], keys = self.export_vision_shard0(
          output_dir, arch, export_config
      )
      consumed.update(keys)
    if arch.is_two_shard_vision and (
        export_all or 'vision_encoder_stage1' in targets
    ):
      artifacts['vision_encoder_stage1'], keys = self.export_vision_shard1(
          output_dir, arch, export_config
      )
      consumed.update(keys)
    if export_all or 'cross_kv_projector' in targets:
      artifacts['cross_kv_projector'], keys = self.export_cross_kv_projector(
          output_dir, arch, export_config
      )
      consumed.update(keys)
    if export_all or 'llm_backbone' in targets:
      artifacts['llm_backbone'], keys = self.export_decoder(
          output_dir, arch, export_config
      )
      consumed.update(keys)

    if export_all and not export_config.use_random_weights:
      unconsumed = sorted(
          actual_keys - consumed - _EXTERNALIZED_CHECKPOINT_KEYS
      )
      if unconsumed:
        raise ValueError(
            f'Checkpoint keys not consumed during full export: {unconsumed}'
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
    """Packs `nemotron_parse_2_pb2.NemotronParse2` into `Any2AnyMetadata`."""
    arch = self.resolve_arch_config(export_config)
    proto = nemotron_parse_2_pb2.NemotronParse2(
        image_height=arch.image_height,
        image_width=arch.image_width,
        patch_size=arch.patch_size,
        num_encoder_tokens=arch.num_encoder_tokens,
        hidden_size=arch.hidden_size,
        decoder_num_layers=arch.decoder_num_layers,
        decoder_num_heads=arch.decoder_num_heads,
        decoder_head_dim=arch.decoder_head_dim,
        vocab_size=arch.vocab_size,
        max_cache_length=arch.max_cache_length,
        max_new_tokens=arch.max_new_tokens,
        bos_token_id=arch.bos_token_id,
        pad_token_id=arch.pad_token_id,
        eos_token_id=arch.eos_token_id,
        repetition_penalty=arch.repetition_penalty,
        default_prompt=arch.default_prompt,
    )
    metadata = any2any_metadata_pb2.Any2AnyMetadata(
        supported_languages=['en-US'],
    )
    return extension_utils.pack_custom_model_metadata(metadata, proto)
