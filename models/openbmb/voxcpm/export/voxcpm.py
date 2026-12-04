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
"""OpenBMB VoxCPM1.5 (`openbmb/VoxCPM1.5`) LiteRT / LiteRT-LM exporter."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import os
import tempfile
from typing import Any

from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.core import export_utils
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import layers
from litert_torch.generative.export_hf.core import quantization
from litert_torch.generative.export_hf.core import weights_loader
from litert_torch.generative.export_hf.core.speech import tts_model
from litert_torch.generative.export_hf.model_ext import extension_utils
import torch

from models.openbmb.voxcpm.export import modules
from models.openbmb.voxcpm.runner import voxcpm_pb2
from litert_lm_builder.runtime.proto import text2speech_metadata_pb2

VOXCPM_EXTRA_KWARGS: tuple[str, ...] = (
    'audio_start_token_id',
    'audiovae_path',
    'bundle_filename',
    'cfm_cfg_value',
    'cfm_num_timesteps',
    'cfm_sway_coef',
    'default_seed',
    'max_cache_length',
    'max_patches',
    'min_patches',
    'pack_litertlm',
    'prefill_chunk_size',
    'tslm_quantization_recipe',
    'use_cfg_zero_star',
    'vae_chunk_frames',
    'vae_overlap_frames',
    'vae_quantization_recipe',
    'vae_short_chunk_frames',
)
exportable_module_config.register_extra_kwargs_keys(VOXCPM_EXTRA_KWARGS)

_DEFAULT_BUNDLE_FILENAME = 'voxcpm-1.5.litertlm'
_DEFAULT_SUPPORTED_LANGUAGES: tuple[str, ...] = ('en-US', 'zh-CN')
_DEFAULT_MAX_CACHE_LENGTH = 512
_DEFAULT_PREFILL_CHUNK_SIZE = 64
_DEFAULT_AUDIO_START_TOKEN_ID = 101
_DEFAULT_MIN_PATCHES = 2
_DEFAULT_MAX_PATCHES = 400
_DEFAULT_CFM_NUM_TIMESTEPS = 10
_DEFAULT_CFM_SWAY_COEF = 1.0
_DEFAULT_VAE_OVERLAP_FRAMES = 21
_DEFAULT_VAE_CHUNK_FRAMES = 32
_DEFAULT_VAE_SHORT_CHUNK_FRAMES = 12
_TFLITE_SECTIONS: tuple[
    tuple[str, text2speech_metadata_pb2.Text2SpeechMetadata.TfLiteModelType],
    ...,
] = (
    (
        'text_embedder',
        text2speech_metadata_pb2.Text2SpeechMetadata.TF_LITE_TEXT_EMBEDDING,
    ),
    ('tslm', text2speech_metadata_pb2.Text2SpeechMetadata.TF_LITE_TALKER),
    (
        'ralm',
        text2speech_metadata_pb2.Text2SpeechMetadata.TF_LITE_MTP_DRAFTER,
    ),
    (
        'loc_enc',
        text2speech_metadata_pb2.Text2SpeechMetadata.TF_LITE_CODEC_EMBEDDING,
    ),
    ('loc_dit', text2speech_metadata_pb2.Text2SpeechMetadata.TF_LITE_ACOUSTIC),
    (
        'audio_vae_decoder',
        text2speech_metadata_pb2.Text2SpeechMetadata.TF_LITE_VOCODER,
    ),
)


@dataclasses.dataclass(frozen=True)
class VoxCpmExportParams:
  """Resolved export and runtime metadata parameters for VoxCPM1.5.

  Attributes:
    max_cache_length: Maximum KV cache length for TSLM and RALM.
    prefill_chunk_size: Fixed chunk length for TSLM and RALM `prefill`.
    audio_start_token_id: Token ID appended to prompt text (`<|audio_start|>`).
    min_patches: Minimum autoregressive patches before `stop_head` stops.
    max_patches: Maximum autoregressive patches per utterance chunk.
    cfm_num_timesteps: Number of UnifiedCFM Euler denoising steps per patch.
    cfm_cfg_value: Classifier-Free Guidance scale for LocDiT.
    cfm_sway_coef: Cosine sway time-schedule coefficient.
    use_cfg_zero_star: Whether CFG-Zero* optimal scaling is enabled.
    vae_overlap_frames: Causal left-context overlap in latent frames.
    vae_chunk_frames: Primary AudioVAE `decode_chunk` window length in frames.
    vae_short_chunk_frames: Short AudioVAE `decode_short` window length.
    default_seed: Deterministic PRNG seed for UnifiedCFM noise sampling.
    pack_litertlm: Whether to pack all 6 TFLite subgraphs, HF tokenizer, and
      `Text2SpeechMetadata` into `<output_dir>/<bundle_filename>`.
    bundle_filename: Output `.litertlm` filename written inside `output_dir`.
    quantization_recipe: Default quantization recipe for non-VAE subgraphs.
    tslm_quantization_recipe: Optional quantization override for `tslm`.
    vae_quantization_recipe: Quantization recipe for `audio_vae_decoder`.
    audiovae_path: Optional explicit path to an AudioVAE checkpoint file or dir.
  """

  max_cache_length: int
  prefill_chunk_size: int
  audio_start_token_id: int
  min_patches: int
  max_patches: int
  cfm_num_timesteps: int
  cfm_cfg_value: float
  cfm_sway_coef: float
  use_cfg_zero_star: bool
  vae_overlap_frames: int
  vae_chunk_frames: int
  vae_short_chunk_frames: int
  default_seed: int
  pack_litertlm: bool
  bundle_filename: str
  quantization_recipe: str | None
  tslm_quantization_recipe: str | None
  vae_quantization_recipe: str | None
  audiovae_path: str | None


def _derive_sub_minicpm_config(
    base_cfg: modules.MiniCpm4Config,
    sub_dict: Mapping[str, Any] | None,
    *,
    default_layers: int,
) -> modules.MiniCpm4Config:
  """Derives a sub-backbone `MiniCpm4Config` from `lm_config` and overrides."""
  cfg = sub_dict or {}
  hidden_size = int(cfg.get('hidden_dim', base_cfg.hidden_size))
  num_heads = int(cfg.get('num_heads', base_cfg.num_attention_heads))
  kv_raw = cfg.get('kv_channels', base_cfg.kv_channels)
  kv_channels = int(kv_raw) if kv_raw is not None else None
  head_dim = (
      kv_channels if kv_channels is not None else hidden_size // num_heads
  )
  if 'rope_scaling' in cfg:
    rope_scaling = modules.RopeScalingConfig.from_dict(
        cfg.get('rope_scaling'), half_head_dim=head_dim // 2
    )
  else:
    rope_scaling = base_cfg.rope_scaling
    if not base_cfg.no_rope and (
        len(rope_scaling.short_factor) != head_dim // 2
        or len(rope_scaling.long_factor) != head_dim // 2
    ):
      raise ValueError(
          f'Sub-backbone head_dim // 2 ({head_dim // 2}) does not match '
          'inherited LongRoPE factor lengths '
          f'(short={len(rope_scaling.short_factor)}, '
          f'long={len(rope_scaling.long_factor)}).'
      )
  return dataclasses.replace(
      base_cfg,
      hidden_size=hidden_size,
      intermediate_size=int(cfg.get('ffn_dim', base_cfg.intermediate_size)),
      num_attention_heads=num_heads,
      num_hidden_layers=int(cfg.get('num_layers', default_layers)),
      kv_channels=kv_channels,
      rope_scaling=rope_scaling,
      vocab_size=0,
  )


def _load_main_module(
    module: torch.nn.Module, model_dir: str, prefix: str = ''
) -> None:
  """Streams `module`'s expected parameters via `checkpoint_utils`."""
  with checkpoint_utils.open_filtered_hf_weights_loader(
      model_dir,
      index_filenames=('model.safetensors.index.json',),
      single_filenames=('model.safetensors',),
      exclude_prefixes=('audiovae',),
  ) as loader:
    checkpoint_utils.load_module_weights_on_cpu(
        module,
        checkpoint_utils.float32_weights_loader(loader),
        prefix=prefix,
    )


def _load_torch_state_dict(path: str) -> dict[str, torch.Tensor]:
  """Loads a CPU PyTorch checkpoint state_dict safely with `weights_only`."""
  checkpoint = torch.load(path, map_location='cpu', weights_only=True)
  sd = (
      checkpoint['state_dict']
      if isinstance(checkpoint, Mapping) and 'state_dict' in checkpoint
      else checkpoint
  )
  if not isinstance(sd, Mapping):
    raise ValueError(f'Expected mapping state_dict in {path}.')
  return dict(sd)


def _expected_audiovae_encoder_keys(config: modules.AudioVaeConfig) -> set[str]:
  """Returns allowed `CausalEncoder` checkpoint keys (unused in TTS decode)."""
  conv_prefixes = {'encoder.block.0', 'encoder.fc_mu', 'encoder.fc_logvar'}
  keys: set[str] = set()
  for i in range(len(config.encoder_rates)):
    b_idx = i + 1
    for res_idx in range(3):
      rp = f'encoder.block.{b_idx}.block.{res_idx}.block'
      keys.update((f'{rp}.0.alpha', f'{rp}.2.alpha'))
      conv_prefixes.update((f'{rp}.1', f'{rp}.3'))
    keys.add(f'encoder.block.{b_idx}.block.3.alpha')
    conv_prefixes.add(f'encoder.block.{b_idx}.block.4')
  for prefix in conv_prefixes:
    keys.update((f'{prefix}.weight', f'{prefix}.bias'))
  return keys


def _normalize_weight_norm_key_names(raw_keys: set[str]) -> set[str]:
  """Maps `(.weight_g, .weight_v)` key pairs to fused `.weight` key names."""
  g_pre = {k[: -len('.weight_g')] for k in raw_keys if k.endswith('.weight_g')}
  v_pre = {k[: -len('.weight_v')] for k in raw_keys if k.endswith('.weight_v')}
  if g_pre != v_pre:
    raise ValueError(
        'Mismatched weight_norm keys in AudioVAE checkpoint: '
        f'missing weight_v for {sorted(g_pre - v_pre)}, '
        f'missing weight_g for {sorted(v_pre - g_pre)}.'
    )
  normalized = {
      k for k in raw_keys if not k.endswith(('.weight_g', '.weight_v'))
  }
  for prefix in g_pre:
    w_key = f'{prefix}.weight'
    if w_key in normalized:
      raise ValueError(
          f'Ambiguous AudioVAE keys: both {w_key} and '
          f'{prefix}.weight_{{g,v}} exist.'
      )
    normalized.add(w_key)
  return normalized


def _make_kv_sample_kwargs(
    cfg: modules.MiniCpm4Config,
    params: VoxCpmExportParams,
    *,
    include_fsq: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
  """Builds sample kwargs for `decode` and `prefill` KV-cached signatures."""
  h = cfg.hidden_size
  t_pf = params.prefill_chunk_size
  kv_shape = (
      1,
      cfg.num_hidden_layers * cfg.num_key_value_heads,
      params.max_cache_length,
      cfg.head_dim,
  )
  decode_kw: dict[str, torch.Tensor] = {
      'inputs_embeds': torch.zeros((1, 1, h), dtype=torch.float32),
      'position': torch.zeros((1,), dtype=torch.int32),
      'k_cache': torch.zeros(kv_shape, dtype=torch.float32),
      'v_cache': torch.zeros(kv_shape, dtype=torch.float32),
  }
  prefill_kw: dict[str, torch.Tensor] = {
      'inputs_embeds': torch.zeros((1, t_pf, h), dtype=torch.float32),
      'positions': torch.arange(t_pf, dtype=torch.int32).unsqueeze(0),
      'k_cache': torch.zeros(kv_shape, dtype=torch.float32),
      'v_cache': torch.zeros(kv_shape, dtype=torch.float32),
  }
  if include_fsq:
    decode_kw['apply_fsq'] = torch.zeros((1,), dtype=torch.float32)
    prefill_kw['apply_fsq'] = torch.zeros((1, t_pf), dtype=torch.float32)
  return decode_kw, prefill_kw


class VoxCpm(tts_model.TtsModel):
  """Top-level OpenBMB VoxCPM1.5 TTS model wrapper for `export_hf`."""

  def __init__(
      self,
      model_path: str,
      export_config: (
          exportable_module_config.ExportableModuleConfig | None
      ) = None,
  ):
    super().__init__(model_path, export_config)
    self.model_dir = checkpoint_utils.resolve_checkpoint_dir(
        model_path, allow_patterns=('*.safetensors', '*.json', '*.pth')
    )
    self.raw_config = checkpoint_utils.read_json_if_exists(
        os.path.join(self.model_dir, 'config.json')
    )

    self.audiovae_dir = os.path.join(self.model_dir, 'audiovae')
    split_vae_cfg = checkpoint_utils.read_json_if_exists(
        os.path.join(self.audiovae_dir, 'config.json')
    )
    self.raw_vae_config: dict[str, Any] = (
        split_vae_cfg
        if split_vae_cfg
        else dict(self.raw_config.get('audio_vae_config') or {})
    )
    self._parse_configs()

  def _parse_configs(self) -> None:
    arch = str(self.raw_config.get('architecture', '')).strip().lower()
    if arch and arch not in ('voxcpm', 'voxcpm1.5', 'voxcpm-1.5', 'voxcpm_1.5'):
      raise ValueError(
          f'Unsupported VoxCPM architecture {arch!r}; only VoxCPM1.5 '
          '(`architecture="voxcpm"`) is supported.'
      )
    if bool(self.raw_config.get('dit_mean_mode', False)):
      raise ValueError(
          'Unsupported VoxCPM config: `dit_mean_mode=True` is not supported '
          'by the VoxCPM1.5 LiteRT exporter (dt is fixed to 0).'
      )
    if not self.raw_vae_config:
      raise ValueError(
          'Missing `audio_vae_config` (or `audiovae/config.json`); only '
          'VoxCPM1.5 checkpoints with explicit AudioVAE config are supported.'
      )

    self.lm_config = modules.MiniCpm4Config.from_dict(
        dict(self.raw_config.get('lm_config') or {})
    )
    self.patch_size = int(self.raw_config.get('patch_size', 4))
    self.feat_dim = int(self.raw_config.get('feat_dim', 64))
    self.fsq_latent_dim = int(
        self.raw_config.get('scalar_quantization_latent_dim', 256)
    )
    self.fsq_scale = int(self.raw_config.get('scalar_quantization_scale', 9))
    self.residual_lm_num_layers = int(
        self.raw_config.get('residual_lm_num_layers', 8)
    )
    self.ralm_config = dataclasses.replace(
        self.lm_config,
        num_hidden_layers=self.residual_lm_num_layers,
        vocab_size=0,
    )
    self.encoder_config = _derive_sub_minicpm_config(
        self.lm_config, self.raw_config.get('encoder_config'), default_layers=8
    )
    dit_dict = dict(self.raw_config.get('dit_config') or {})
    self.dit_config = _derive_sub_minicpm_config(
        self.lm_config, dit_dict, default_layers=8
    )
    if self.dit_config.hidden_size != self.lm_config.hidden_size:
      raise ValueError(
          'Unsupported VoxCPM config: dit_config.hidden_dim '
          f'({self.dit_config.hidden_size}) must equal lm_config.hidden_size '
          f'({self.lm_config.hidden_size}).'
      )
    cfm_dict = dict(dit_dict.get('cfm_config') or {})
    self.default_cfm_cfg_value = float(cfm_dict.get('inference_cfg_rate', 2.0))
    self.audio_vae_config = modules.AudioVaeConfig.from_dict(
        self.raw_vae_config
    )

  def _resolve_export_params(
      self,
      export_config: (
          exportable_module_config.ExportableModuleConfig | None
      ) = None,
  ) -> VoxCpmExportParams:
    cfg = export_config if export_config is not None else self.export_config
    extra: Mapping[str, Any] = cfg.extra_kwargs if cfg is not None else {}

    if extra.get('max_cache_length') is not None:
      max_cache_length = int(extra['max_cache_length'])
    elif cfg and cfg.cache_length:
      max_cache_length = int(cfg.cache_length)
    else:
      max_cache_length = _DEFAULT_MAX_CACHE_LENGTH

    if extra.get('prefill_chunk_size') is not None:
      prefill_chunk_size = int(extra['prefill_chunk_size'])
    elif cfg and cfg.prefill_lengths:
      prefill_chunk_size = int(cfg.prefill_lengths[0])
    else:
      prefill_chunk_size = _DEFAULT_PREFILL_CHUNK_SIZE
    vae_overlap = int(
        extra.get('vae_overlap_frames', _DEFAULT_VAE_OVERLAP_FRAMES)
    )
    vae_chunk = int(extra.get('vae_chunk_frames', _DEFAULT_VAE_CHUNK_FRAMES))
    vae_short = int(
        extra.get('vae_short_chunk_frames', _DEFAULT_VAE_SHORT_CHUNK_FRAMES)
    )
    min_patches = int(extra.get('min_patches', _DEFAULT_MIN_PATCHES))
    max_patches = int(extra.get('max_patches', _DEFAULT_MAX_PATCHES))

    if max_cache_length <= 0:
      raise ValueError(
          f'max_cache_length must be positive, got {max_cache_length}.'
      )
    if not 1 <= prefill_chunk_size <= max_cache_length:
      raise ValueError(
          f'prefill_chunk_size ({prefill_chunk_size}) must be in '
          f'[1, max_cache_length={max_cache_length}].'
      )
    if vae_overlap < 0 or vae_chunk <= vae_overlap:
      raise ValueError(
          f'Invalid AudioVAE window: overlap={vae_overlap}, chunk={vae_chunk}.'
      )
    if not 1 <= vae_short <= vae_chunk:
      raise ValueError(
          f'vae_short_chunk_frames ({vae_short}) must be in [1, {vae_chunk}].'
      )
    if min_patches < 0 or max_patches <= 0 or min_patches > max_patches:
      raise ValueError(
          f'Invalid patch bounds: min={min_patches}, max={max_patches}.'
      )

    base_quant = (
        quantization.normalize_quant_recipe(cfg.quantization_recipe)
        if cfg is not None
        else 'dynamic_wi8_afp32'
    )
    raw_tslm_quant = extra.get('tslm_quantization_recipe')
    if raw_tslm_quant is None:
      tslm_quant = base_quant
    else:
      tslm_quant = quantization.normalize_quant_recipe(raw_tslm_quant)
    vae_quant = quantization.normalize_quant_recipe(
        extra.get('vae_quantization_recipe', 'none')
    )
    raw_vae_path = extra.get('audiovae_path')

    return VoxCpmExportParams(
        max_cache_length=max_cache_length,
        prefill_chunk_size=prefill_chunk_size,
        audio_start_token_id=int(
            extra.get('audio_start_token_id', _DEFAULT_AUDIO_START_TOKEN_ID)
        ),
        min_patches=min_patches,
        max_patches=max_patches,
        cfm_num_timesteps=int(
            extra.get('cfm_num_timesteps', _DEFAULT_CFM_NUM_TIMESTEPS)
        ),
        cfm_cfg_value=float(
            extra.get('cfm_cfg_value', self.default_cfm_cfg_value)
        ),
        cfm_sway_coef=float(extra.get('cfm_sway_coef', _DEFAULT_CFM_SWAY_COEF)),
        use_cfg_zero_star=export_utils.parse_bool_flag(
            extra.get('use_cfg_zero_star', True),
            default=True,
            flag_name='use_cfg_zero_star',
        ),
        vae_overlap_frames=vae_overlap,
        vae_chunk_frames=vae_chunk,
        vae_short_chunk_frames=vae_short,
        default_seed=int(extra.get('default_seed', 0)),
        pack_litertlm=export_utils.parse_bool_flag(
            extra.get('pack_litertlm', True),
            default=True,
            flag_name='pack_litertlm',
        ),
        bundle_filename=str(
            extra.get('bundle_filename', _DEFAULT_BUNDLE_FILENAME)
        ),
        quantization_recipe=base_quant,
        tslm_quantization_recipe=tslm_quant,
        vae_quantization_recipe=vae_quant,
        audiovae_path=str(raw_vae_path) if raw_vae_path else None,
    )

  def _resolve_audiovae_source(
      self, audiovae_path: str | None = None
  ) -> tuple[str, str]:
    if audiovae_path:
      if os.path.isdir(audiovae_path):
        candidates = [
            os.path.join(audiovae_path, name)
            for name in (
                'audiovae.safetensors',
                'audiovae.pth',
                'model.safetensors',
            )
        ]
      else:
        candidates = [audiovae_path]
    else:
      candidates = [
          os.path.join(self.model_dir, 'audiovae.safetensors'),
          os.path.join(self.model_dir, 'audiovae.pth'),
          os.path.join(self.audiovae_dir, 'audiovae.safetensors'),
          os.path.join(self.audiovae_dir, 'audiovae.pth'),
          os.path.join(self.audiovae_dir, 'model.safetensors'),
      ]
    for candidate in candidates:
      if os.path.isfile(candidate):
        fmt = 'safetensors' if candidate.endswith('.safetensors') else 'pth'
        return fmt, candidate
    raise FileNotFoundError(
        f'AudioVAE checkpoint not found in {self.model_dir}. Checked '
        f'{candidates}.'
    )

  def _load_audiovae_raw_state_dict(
      self, audiovae_path: str | None = None
  ) -> dict[str, torch.Tensor]:
    fmt, source_path = self._resolve_audiovae_source(audiovae_path)
    if fmt == 'safetensors':
      abs_path = os.path.abspath(source_path)
      return checkpoint_utils.load_safetensors_state_dict(
          os.path.dirname(abs_path),
          index_filenames=(),
          single_filenames=(os.path.basename(abs_path),),
          dtype=torch.float32,
      )
    return _load_torch_state_dict(source_path)

  def _list_audiovae_checkpoint_keys(
      self, audiovae_path: str | None = None
  ) -> set[str]:
    fmt, source_path = self._resolve_audiovae_source(audiovae_path)
    if fmt == 'safetensors':
      abs_path = os.path.abspath(source_path)
      return checkpoint_utils.list_checkpoint_keys(
          os.path.dirname(abs_path),
          index_filenames=(),
          single_filenames=(os.path.basename(abs_path),),
      )
    return set(_load_torch_state_dict(source_path).keys())

  def expected_main_checkpoint_keys(self) -> set[str]:
    with torch.device('meta'):
      text_emb = self.build_text_embedder_module(use_random_weights=True)
      tslm = self.build_tslm_module(max_cache_length=4, use_random_weights=True)
      ralm = self.build_ralm_module(max_cache_length=4, use_random_weights=True)
      loc_enc = self.build_loc_enc_module(use_random_weights=True)
      loc_dit = self.build_loc_dit_module(use_random_weights=True)
    return (
        {f'base_lm.{k}' for k in text_emb.state_dict()}
        | set(tslm.state_dict())
        | set(ralm.state_dict())
        | set(loc_enc.state_dict())
        | {f'feat_decoder.estimator.{k}' for k in loc_dit.state_dict()}
    )

  def expected_audiovae_decoder_keys(self) -> set[str]:
    with torch.device('meta'):
      vae = self.build_audio_vae_decoder_module(use_random_weights=True)
    return set(vae.state_dict())

  def verify_checkpoint_keys(
      self,
      export_config: (
          exportable_module_config.ExportableModuleConfig | None
      ) = None,
  ) -> None:
    """Verifies every key in `model.safetensors` and the AudioVAE checkpoint."""
    params = self._resolve_export_params(export_config)
    main_keys = checkpoint_utils.list_checkpoint_keys(
        self.model_dir,
        index_filenames=('model.safetensors.index.json',),
        single_filenames=('model.safetensors',),
        exclude_prefixes=('audiovae',),
    )
    expected_main = self.expected_main_checkpoint_keys()
    if extra_main := sorted(main_keys - expected_main):
      raise ValueError(
          f'Unconsumed checkpoint keys in {self.model_dir}: {extra_main}'
      )
    if missing_main := sorted(expected_main - main_keys):
      raise ValueError(
          f'Missing checkpoint keys in {self.model_dir}: {missing_main}'
      )

    norm_vae = _normalize_weight_norm_key_names(
        self._list_audiovae_checkpoint_keys(params.audiovae_path)
    )
    expected_dec = self.expected_audiovae_decoder_keys()
    allowed_enc = _expected_audiovae_encoder_keys(self.audio_vae_config)
    dec_keys = {k for k in norm_vae if k.startswith('decoder.')}
    extra_vae = sorted(
        (dec_keys - expected_dec) | ((norm_vae - dec_keys) - allowed_enc)
    )
    if extra_vae:
      raise ValueError(
          f'Unconsumed AudioVAE checkpoint keys in {self.model_dir}: '
          f'{extra_vae}'
      )
    if missing_dec := sorted(expected_dec - dec_keys):
      raise ValueError(
          f'Missing AudioVAE decoder keys in {self.model_dir}: {missing_dec}'
      )

  def build_text_embedder_module(
      self, use_random_weights: bool = False
  ) -> layers.TokenEmbedderWrapper:
    scale = self.lm_config.scale_emb if self.lm_config.use_mup else 1.0
    if use_random_weights:
      mod = layers.TokenEmbedderWrapper(
          self.lm_config.vocab_size,
          self.lm_config.hidden_size,
          scale=scale,
          output_key='embeddings',
      )
      return mod.eval()
    with weights_loader.init_params_on_meta():
      mod = layers.TokenEmbedderWrapper(
          self.lm_config.vocab_size,
          self.lm_config.hidden_size,
          scale=scale,
          output_key='embeddings',
      )
    mod.to_empty(device='cpu')
    _load_main_module(mod, self.model_dir, prefix='base_lm.')
    return mod.eval()

  def build_tslm_module(
      self,
      *,
      max_cache_length: int = _DEFAULT_MAX_CACHE_LENGTH,
      use_random_weights: bool = False,
  ) -> modules.VoxCpmTslmModule:
    mod = modules.VoxCpmTslmModule(
        self.lm_config,
        dit_hidden_dim=self.dit_config.hidden_size,
        fsq_latent_dim=self.fsq_latent_dim,
        fsq_scale=self.fsq_scale,
        max_cache_length=max_cache_length,
    )
    if not use_random_weights:
      _load_main_module(mod, self.model_dir)
    return mod.eval()

  def build_ralm_module(
      self,
      *,
      max_cache_length: int = _DEFAULT_MAX_CACHE_LENGTH,
      use_random_weights: bool = False,
  ) -> modules.VoxCpmRalmModule:
    mod = modules.VoxCpmRalmModule(
        self.ralm_config,
        dit_hidden_dim=self.dit_config.hidden_size,
        max_cache_length=max_cache_length,
    )
    if not use_random_weights:
      _load_main_module(mod, self.model_dir)
    return mod.eval()

  def build_loc_enc_module(
      self, use_random_weights: bool = False
  ) -> modules.VoxCpmLocEncModule:
    mod = modules.VoxCpmLocEncModule(
        self.encoder_config,
        lm_hidden_size=self.lm_config.hidden_size,
        feat_dim=self.feat_dim,
        patch_size=self.patch_size,
    )
    if not use_random_weights:
      _load_main_module(mod, self.model_dir)
    return mod.eval()

  def build_loc_dit_module(
      self, use_random_weights: bool = False
  ) -> modules.VoxCpmLocDitModule:
    mod = modules.VoxCpmLocDitModule(
        self.dit_config, feat_dim=self.feat_dim, patch_size=self.patch_size
    )
    if not use_random_weights:
      _load_main_module(mod, self.model_dir, prefix='feat_decoder.estimator.')
    return mod.eval()

  def build_audio_vae_decoder_module(
      self,
      *,
      use_random_weights: bool = False,
      audiovae_path: str | None = None,
  ) -> modules.VoxCpmAudioVaeDecoderModule:
    mod = modules.VoxCpmAudioVaeDecoderModule(self.audio_vae_config)
    if not use_random_weights:
      raw_sd = self._load_audiovae_raw_state_dict(audiovae_path=audiovae_path)
      dec_raw = {k: v for k, v in raw_sd.items() if k.startswith('decoder.')}
      mod.load_state_dict(
          modules.fuse_weight_norm_state_dict(dec_raw), strict=True
      )
    return mod.eval()

  def export_text_embedder(
      self,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
      params: VoxCpmExportParams,
  ) -> str:
    return export_utils.export_and_quantize_subgraph(
        [(
            'serving_default',
            self.build_text_embedder_module(export_config.use_random_weights),
            {'token_ids': torch.zeros((1, 1), dtype=torch.int32)},
        )],
        os.path.join(output_dir, 'text_embedder_fp32.tflite'),
        quantization_recipe=params.quantization_recipe,
        strict_export=False,
    )

  def export_tslm(
      self,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
      params: VoxCpmExportParams,
  ) -> str:
    tslm = self.build_tslm_module(
        max_cache_length=params.max_cache_length,
        use_random_weights=export_config.use_random_weights,
    )
    decode_kw, prefill_kw = _make_kv_sample_kwargs(
        self.lm_config, params, include_fsq=True
    )
    return export_utils.export_and_quantize_subgraph(
        [
            (
                'decode',
                export_utils.MethodSignature(tslm, 'forward_decode').eval(),
                decode_kw,
            ),
            (
                'prefill',
                export_utils.MethodSignature(tslm, 'forward_prefill').eval(),
                prefill_kw,
            ),
        ],
        os.path.join(output_dir, 'tslm_fp32.tflite'),
        quantization_recipe=params.tslm_quantization_recipe,
        strict_export=False,
    )

  def export_ralm(
      self,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
      params: VoxCpmExportParams,
  ) -> str:
    ralm = self.build_ralm_module(
        max_cache_length=params.max_cache_length,
        use_random_weights=export_config.use_random_weights,
    )
    decode_kw, prefill_kw = _make_kv_sample_kwargs(
        self.ralm_config, params, include_fsq=False
    )
    return export_utils.export_and_quantize_subgraph(
        [
            (
                'decode',
                export_utils.MethodSignature(ralm, 'forward_decode').eval(),
                decode_kw,
            ),
            (
                'prefill',
                export_utils.MethodSignature(ralm, 'forward_prefill').eval(),
                prefill_kw,
            ),
        ],
        os.path.join(output_dir, 'ralm_fp32.tflite'),
        quantization_recipe=params.quantization_recipe,
        strict_export=False,
    )

  def export_loc_enc(
      self,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
      params: VoxCpmExportParams,
  ) -> str:
    return export_utils.export_and_quantize_subgraph(
        [(
            'serving_default',
            self.build_loc_enc_module(export_config.use_random_weights),
            {
                'feat': torch.zeros(
                    (1, self.patch_size, self.feat_dim), dtype=torch.float32
                )
            },
        )],
        os.path.join(output_dir, 'loc_enc_fp32.tflite'),
        quantization_recipe=params.quantization_recipe,
        strict_export=False,
    )

  def export_loc_dit(
      self,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
      params: VoxCpmExportParams,
  ) -> str:
    return export_utils.export_and_quantize_subgraph(
        [(
            'serving_default',
            self.build_loc_dit_module(export_config.use_random_weights),
            {
                'x': torch.zeros(
                    (2, self.feat_dim, self.patch_size), dtype=torch.float32
                ),
                'mu': torch.zeros(
                    (2, self.dit_config.hidden_size), dtype=torch.float32
                ),
                't': torch.zeros((2,), dtype=torch.float32),
                'cond': torch.zeros(
                    (2, self.feat_dim, self.patch_size), dtype=torch.float32
                ),
            },
        )],
        os.path.join(output_dir, 'loc_dit_fp32.tflite'),
        quantization_recipe=params.quantization_recipe,
        strict_export=False,
    )

  def export_audio_vae_decoder(
      self,
      output_dir: str,
      export_config: exportable_module_config.ExportableModuleConfig,
      params: VoxCpmExportParams,
  ) -> str:
    mod = self.build_audio_vae_decoder_module(
        use_random_weights=export_config.use_random_weights,
        audiovae_path=params.audiovae_path,
    )
    d = self.audio_vae_config.latent_dim
    return export_utils.export_and_quantize_subgraph(
        [
            (
                'decode_chunk',
                mod,
                {
                    'latents': torch.zeros(
                        (1, d, params.vae_chunk_frames), dtype=torch.float32
                    )
                },
            ),
            (
                'decode_short',
                mod,
                {
                    'latents': torch.zeros(
                        (1, d, params.vae_short_chunk_frames),
                        dtype=torch.float32,
                    )
                },
            ),
        ],
        os.path.join(output_dir, 'audio_vae_decoder_fp32.tflite'),
        quantization_recipe=params.vae_quantization_recipe,
        strict_export=False,
    )

  def build_tts_metadata(
      self,
      export_config: (
          exportable_module_config.ExportableModuleConfig | None
      ) = None,
  ) -> text2speech_metadata_pb2.Text2SpeechMetadata:
    params = self._resolve_export_params(export_config)
    voxcpm_proto = voxcpm_pb2.VoxCpm(
        hidden_size=self.lm_config.hidden_size,
        feat_dim=self.feat_dim,
        patch_size=self.patch_size,
        audio_start_token_id=params.audio_start_token_id,
        max_cache_length=params.max_cache_length,
        prefill_chunk_size=params.prefill_chunk_size,
        min_patches=params.min_patches,
        max_patches=params.max_patches,
        cfm_num_timesteps=params.cfm_num_timesteps,
        cfm_cfg_value=params.cfm_cfg_value,
        cfm_sway_coef=params.cfm_sway_coef,
        use_cfg_zero_star=params.use_cfg_zero_star,
        vae_hop_length=self.audio_vae_config.hop_length,
        vae_overlap_frames=params.vae_overlap_frames,
        vae_chunk_frames=params.vae_chunk_frames,
        vae_short_chunk_frames=params.vae_short_chunk_frames,
        sample_rate_hz=self.audio_vae_config.sample_rate,
        default_seed=params.default_seed,
    )
    metadata = text2speech_metadata_pb2.Text2SpeechMetadata(
        output_sample_rate=self.audio_vae_config.sample_rate,
        supported_languages=list(_DEFAULT_SUPPORTED_LANGUAGES),
    )
    return extension_utils.pack_custom_model_metadata(metadata, voxcpm_proto)

  def pack_litertlm(
      self,
      artifacts: Mapping[str, str],
      output_path: str,
      export_config: (
          exportable_module_config.ExportableModuleConfig | None
      ) = None,
  ) -> str:
    tokenizer_path = os.path.join(self.model_dir, 'tokenizer.json')
    if not os.path.isfile(tokenizer_path):
      raise FileNotFoundError(
          f'Missing tokenizer.json in {self.model_dir} required for bundling.'
      )
    return extension_utils.build_litertlm_bundle(
        output_path,
        tflite_sections=[
            (artifacts[key], section_type)
            for key, section_type in _TFLITE_SECTIONS
        ],
        metadata=self.build_tts_metadata(export_config),
        hf_tokenizer_path=tokenizer_path,
    )

  def export(
      self, export_config: exportable_module_config.ExportableModuleConfig
  ) -> dict[str, str]:
    self.export_config = export_config
    params = self._resolve_export_params(export_config)
    output_dir = export_config.output_dir or export_config.work_dir
    if not output_dir:
      raise ValueError('Either output_dir or work_dir must be specified.')
    os.makedirs(output_dir, exist_ok=True)

    if not export_config.use_random_weights:
      self.verify_checkpoint_keys(export_config)

    def _export_all(dest_dir: str) -> dict[str, str]:
      return {
          'text_embedder': self.export_text_embedder(
              dest_dir, export_config, params
          ),
          'tslm': self.export_tslm(dest_dir, export_config, params),
          'ralm': self.export_ralm(dest_dir, export_config, params),
          'loc_enc': self.export_loc_enc(dest_dir, export_config, params),
          'loc_dit': self.export_loc_dit(dest_dir, export_config, params),
          'audio_vae_decoder': self.export_audio_vae_decoder(
              dest_dir, export_config, params
          ),
      }

    if params.pack_litertlm and not export_config.keep_temporary_files:
      staging_parent = export_config.work_dir or output_dir
      os.makedirs(staging_parent, exist_ok=True)
      with tempfile.TemporaryDirectory(dir=staging_parent) as tflite_tmpdir:
        subgraph_paths = _export_all(tflite_tmpdir)
        packed = self.pack_litertlm(
            subgraph_paths,
            os.path.join(output_dir, params.bundle_filename),
            export_config,
        )
      return {'litert_lm': packed}

    artifacts = _export_all(output_dir)
    if params.pack_litertlm:
      artifacts['litert_lm'] = self.pack_litertlm(
          artifacts,
          os.path.join(output_dir, params.bundle_filename),
          export_config,
      )
    return artifacts
