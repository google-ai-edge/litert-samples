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
"""LiteRT-LM exporter for `nvidia/nemotron-3.5-asr-streaming-0.6b`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
import gc
import os
from typing import Any

import litert_torch
from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import export_utils
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.core import quantization
from litert_torch.generative.export_hf.core.mu import mu_pass_lib
from litert_torch.generative.export_hf.core.speech import asr_model
from litert_torch.generative.export_hf.model_ext import extension_utils
import numpy as np
import torch
import transformers

from models.nemotron.nemotron_3_5_asr_streaming.export import modules
from models.nemotron.nemotron_3_5_asr_streaming.runner import nemotron_3_5_asr_streaming_pb2
from litert_lm_builder.runtime.proto import speech2text_metadata_pb2

NEMOTRON_ASR_EXTRA_KWARGS = ('num_lookahead_tokens',)
exportable_module_config.register_extra_kwargs_keys(NEMOTRON_ASR_EXTRA_KWARGS)

_DEFAULT_SAMPLE_RATE_HZ = 16000
_DEFAULT_WIN_LENGTH = 400
_DEFAULT_HOP_LENGTH = 160
_DEFAULT_N_FFT = 512
_DEFAULT_PREEMPHASIS = 0.97
_DEFAULT_LOG_ZERO_GUARD = 2.0**-24
_DEFAULT_LOOKAHEAD_TOKENS = 3


def expected_checkpoint_keys(config: Any) -> frozenset[str]:
  """Returns the exact set of expected safetensors keys for `config`.

  For `nvidia/nemotron-3.5-asr-streaming-0.6b` (24 encoder layers,
  `attention_bias=False`, `convolution_bias=False`, 2 decoder LSTM layers),
  this yields all 655 tensors in `model.safetensors`.

  Args:
    config: Loaded `Nemotron3_5AsrConfig` (or compatible object with
      `encoder_config`).

  Returns:
    Frozen set of every checkpoint tensor name required by the model.
  """
  enc = config.encoder_config
  keys: set[str] = {
      'encoder.subsampling.conv_in.weight',
      'encoder.subsampling.conv_in.bias',
      'encoder.subsampling.layers.0.depthwise_conv.weight',
      'encoder.subsampling.layers.0.depthwise_conv.bias',
      'encoder.subsampling.layers.0.pointwise_conv.weight',
      'encoder.subsampling.layers.0.pointwise_conv.bias',
      'encoder.subsampling.layers.1.depthwise_conv.weight',
      'encoder.subsampling.layers.1.depthwise_conv.bias',
      'encoder.subsampling.layers.1.pointwise_conv.weight',
      'encoder.subsampling.layers.1.pointwise_conv.bias',
      'encoder.subsampling.linear.weight',
      'encoder.subsampling.linear.bias',
      'prompt_projector.linear_1.weight',
      'prompt_projector.linear_1.bias',
      'prompt_projector.linear_2.weight',
      'prompt_projector.linear_2.bias',
      'encoder_projector.weight',
      'encoder_projector.bias',
      'decoder.embedding.weight',
      'decoder.decoder_projector.weight',
      'decoder.decoder_projector.bias',
      'joint.head.weight',
      'joint.head.bias',
  }

  attn_bias = bool(enc.attention_bias)
  conv_bias = bool(enc.convolution_bias)
  for i in range(int(enc.num_hidden_layers)):
    p = f'encoder.layers.{i}'
    keys.update({
        f'{p}.norm_feed_forward1.weight',
        f'{p}.norm_feed_forward1.bias',
        f'{p}.feed_forward1.linear1.weight',
        f'{p}.feed_forward1.linear2.weight',
        f'{p}.norm_self_att.weight',
        f'{p}.norm_self_att.bias',
        f'{p}.self_attn.q_proj.weight',
        f'{p}.self_attn.k_proj.weight',
        f'{p}.self_attn.v_proj.weight',
        f'{p}.self_attn.o_proj.weight',
        f'{p}.self_attn.relative_k_proj.weight',
        f'{p}.self_attn.bias_u',
        f'{p}.self_attn.bias_v',
        f'{p}.norm_conv.weight',
        f'{p}.norm_conv.bias',
        f'{p}.conv.pointwise_conv1.weight',
        f'{p}.conv.depthwise_conv.weight',
        f'{p}.conv.norm.weight',
        f'{p}.conv.norm.bias',
        f'{p}.conv.pointwise_conv2.weight',
        f'{p}.norm_feed_forward2.weight',
        f'{p}.norm_feed_forward2.bias',
        f'{p}.feed_forward2.linear1.weight',
        f'{p}.feed_forward2.linear2.weight',
        f'{p}.norm_out.weight',
        f'{p}.norm_out.bias',
    })
    if attn_bias:
      keys.update({
          f'{p}.feed_forward1.linear1.bias',
          f'{p}.feed_forward1.linear2.bias',
          f'{p}.self_attn.q_proj.bias',
          f'{p}.self_attn.k_proj.bias',
          f'{p}.self_attn.v_proj.bias',
          f'{p}.self_attn.o_proj.bias',
          f'{p}.feed_forward2.linear1.bias',
          f'{p}.feed_forward2.linear2.bias',
      })
    if conv_bias:
      keys.update({
          f'{p}.conv.pointwise_conv1.bias',
          f'{p}.conv.depthwise_conv.bias',
          f'{p}.conv.pointwise_conv2.bias',
      })

  for layer_idx in range(int(config.num_decoder_layers)):
    keys.update({
        f'decoder.lstm.weight_ih_l{layer_idx}',
        f'decoder.lstm.weight_hh_l{layer_idx}',
        f'decoder.lstm.bias_ih_l{layer_idx}',
        f'decoder.lstm.bias_hh_l{layer_idx}',
    })

  return frozenset(keys)


def verify_checkpoint_keys(checkpoint_dir: str, config: Any) -> None:
  """Validates that `checkpoint_dir` contains the exact expected tensor set.

  Args:
    checkpoint_dir: Local checkpoint directory path.
    config: Loaded `Nemotron3_5AsrConfig`.

  Raises:
    ValueError: If any expected key is missing or any unexpected key is present.
  """
  checkpoint_utils.verify_checkpoint_keys(
      checkpoint_dir, expected_checkpoint_keys(config)
  )


class Nemotron35AsrStreamingProcessor(asr_model.AsrProcessor):
  """Minimal `AsrProcessor` backed by `transformers.AutoProcessor`."""

  def __init__(self, model_id: str, sample_rate_hz: int):
    self._model_id = model_id
    self._sample_rate_hz = sample_rate_hz
    self._processor: Any = None

  def _ensure_processor(self) -> Any:
    if self._processor is None:
      self._processor = transformers.AutoProcessor.from_pretrained(
          self._model_id
      )
    return self._processor

  def get_sampling_rate(self) -> int:
    return self._sample_rate_hz

  def process(self, audio: np.ndarray) -> dict[str, torch.Tensor]:
    return self._ensure_processor()(audio=audio, return_tensors='pt')

  def decode(self, tokens: list[int] | torch.Tensor) -> list[str]:
    return self._ensure_processor().batch_decode(
        tokens, skip_special_tokens=True
    )


class Nemotron35AsrStreaming(asr_model.AsrModel):
  """Exportable `AsrModel` for `nvidia/nemotron-3.5-asr-streaming-0.6b`."""

  HF_MODEL_ID = 'nvidia/nemotron-3.5-asr-streaming-0.6b'

  def __init__(
      self,
      model_id: str = HF_MODEL_ID,
      override_transformers: bool = False,
      *,
      num_lookahead_tokens: int | None = None,
  ):
    super().__init__(override_transformers=override_transformers)
    self._model_id = model_id
    self._checkpoint_dir = checkpoint_utils.resolve_checkpoint_dir(model_id)
    self.config = transformers.AutoConfig.from_pretrained(self._checkpoint_dir)
    self._processor_cfg = checkpoint_utils.read_json_if_exists(
        os.path.join(self._checkpoint_dir, 'processor_config.json')
    )

    fe_cfg = self._processor_cfg.get('feature_extractor', {})
    self._sample_rate_hz = int(
        fe_cfg.get('sampling_rate', _DEFAULT_SAMPLE_RATE_HZ)
    )
    self._win_length = int(fe_cfg.get('win_length', _DEFAULT_WIN_LENGTH))
    self._hop_length = int(fe_cfg.get('hop_length', _DEFAULT_HOP_LENGTH))
    self._n_fft = int(fe_cfg.get('n_fft', _DEFAULT_N_FFT))
    self._preemphasis = float(fe_cfg.get('preemphasis', _DEFAULT_PREEMPHASIS))
    self._log_zero_guard = float(
        fe_cfg.get('log_zero_guard_value', _DEFAULT_LOG_ZERO_GUARD)
    )

    raw_prompt_dict = self._processor_cfg.get('prompt_dictionary')
    if isinstance(raw_prompt_dict, Mapping) and raw_prompt_dict:
      self._prompt_dictionary: dict[str, int] = {
          str(k): int(v) for k, v in raw_prompt_dict.items()
      }
    else:
      from transformers.models.nemotron3_5_asr import processing_nemotron3_5_asr  # pylint: disable=g-import-not-at-top

      self._prompt_dictionary = dict(
          processing_nemotron3_5_asr.DEFAULT_PROMPT_DICTIONARY
      )

    raw_supported = self._processor_cfg.get('supported_num_lookahead_tokens')
    self._supported_lookaheads: tuple[int, ...] = (
        tuple(int(x) for x in raw_supported)
        if isinstance(raw_supported, Sequence) and raw_supported
        else ()
    )
    default_lookahead = self._processor_cfg.get('default_num_lookahead_tokens')
    if default_lookahead is None:
      default_lookahead = getattr(
          self.config.encoder_config,
          'default_num_lookahead_tokens',
          _DEFAULT_LOOKAHEAD_TOKENS,
      )
    self._default_num_lookahead_tokens = int(default_lookahead)
    resolved_lookahead = (
        self._default_num_lookahead_tokens
        if num_lookahead_tokens is None
        else int(num_lookahead_tokens)
    )
    self._validate_lookahead(resolved_lookahead)
    self._num_lookahead_tokens = resolved_lookahead

    verify_checkpoint_keys(self._checkpoint_dir, self.config)

    encoder = modules.StreamingConformerEncoder(
        self.config, num_lookahead_tokens=self._num_lookahead_tokens
    )
    predictor = modules.StreamingRnntPredictor(self.config)
    joint = modules.StreamingRnntJoint(self.config)

    with checkpoint_utils.open_filtered_hf_weights_loader(
        self._checkpoint_dir
    ) as loader:
      modules.load_streaming_weights(encoder, predictor, joint, loader)

    modules.replace_layernorms_with_asr_composite(encoder)
    self._encoder: modules.StreamingConformerEncoder | None = (
        encoder.float().eval()
    )
    self._predictor: modules.StreamingRnntPredictor | None = (
        predictor.float().eval()
    )
    self._joint: modules.StreamingRnntJoint | None = joint.float().eval()
    self._processor = Nemotron35AsrStreamingProcessor(
        self._checkpoint_dir, self._sample_rate_hz
    )

  def _validate_lookahead(self, num_lookahead_tokens: int) -> None:
    if num_lookahead_tokens < 0:
      raise ValueError(
          f'num_lookahead_tokens must be >= 0, got {num_lookahead_tokens}.'
      )
    if (
        self._supported_lookaheads
        and num_lookahead_tokens not in self._supported_lookaheads
    ):
      raise ValueError(
          f'num_lookahead_tokens={num_lookahead_tokens} is not in checkpoint '
          f'supported_num_lookahead_tokens={list(self._supported_lookaheads)}.'
      )

  def resolve_num_lookahead_tokens(
      self,
      export_config: exportable_module_config.ExportableModuleConfig | None,
  ) -> int:
    """Resolves `num_lookahead_tokens` from `export_config` or model default."""
    if export_config is not None and export_config.extra_kwargs:
      raw = export_config.extra_kwargs.get('num_lookahead_tokens')
      if raw is not None:
        resolved = export_utils.parse_int_flag(
            raw, flag_name='num_lookahead_tokens', min_value=0
        )
        self._validate_lookahead(resolved)
        return resolved
    return self._num_lookahead_tokens

  def configure_lookahead(self, num_lookahead_tokens: int) -> None:
    """Updates static encoder chunk lookahead before tracing."""
    self._validate_lookahead(num_lookahead_tokens)
    self._num_lookahead_tokens = num_lookahead_tokens
    if self._encoder is not None:
      self._encoder.set_num_lookahead_tokens(num_lookahead_tokens)

  def release_weights(self) -> None:
    """Drops FP32 PyTorch module references to lower peak RSS before PTQ."""
    self._encoder = None
    self._predictor = None
    self._joint = None
    gc.collect()

  def get_speech2text_metadata(
      self, export_config: exportable_module_config.ExportableModuleConfig
  ) -> speech2text_metadata_pb2.Speech2TextMetadata:
    """Builds `Speech2TextMetadata` with packed `Nemotron35AsrStreaming`."""
    enc = self.config.encoder_config
    lookahead = self.resolve_num_lookahead_tokens(export_config)
    blank_id = int(self.config.blank_token_id)

    custom_proto = nemotron_3_5_asr_streaming_pb2.Nemotron35AsrStreaming(
        sample_rate_hz=self._sample_rate_hz,
        num_mel_bins=int(enc.num_mel_bins),
        win_length=self._win_length,
        hop_length=self._hop_length,
        n_fft=self._n_fft,
        preemphasis=self._preemphasis,
        log_zero_guard=self._log_zero_guard,
        subsampling_factor=int(enc.subsampling_factor),
        left_context_frames=int(enc.sliding_window) - 1,
        num_lookahead_tokens=lookahead,
        num_prompts=int(self.config.num_prompts),
        default_prompt_id=int(self.config.default_prompt_id),
        prompt_dictionary=self._prompt_dictionary,
        decoder_hidden_size=int(self.config.decoder_hidden_size),
        vocab_size=int(self.config.vocab_size),
        blank_token_id=blank_id,
        max_symbols_per_step=int(self.config.max_symbols_per_step),
        skip_special_tokens=True,
    )

    metadata = speech2text_metadata_pb2.Speech2TextMetadata(
        sample_rate_hz=self._sample_rate_hz,
        decode_start_token_ids=[blank_id],
        vocab_size=int(self.config.vocab_size),
        blank_token_id=blank_id,
    )
    return extension_utils.pack_custom_model_metadata(metadata, custom_proto)

  def get_encoder(self) -> modules.StreamingConformerEncoder:
    if self._encoder is None:
      raise RuntimeError('Encoder weights have already been released.')
    return self._encoder

  def get_predictor(self) -> modules.StreamingRnntPredictor:
    if self._predictor is None:
      raise RuntimeError('Predictor weights have already been released.')
    return self._predictor

  def get_joint(self) -> modules.StreamingRnntJoint:
    if self._joint is None:
      raise RuntimeError('Joint weights have already been released.')
    return self._joint

  def get_decoder(self) -> modules.StreamingRnntPredictor:
    return self.get_predictor()

  def get_processor(self) -> asr_model.AsrProcessor:
    return self._processor

  def get_encode_sample_kwargs(self) -> dict[str, torch.Tensor]:
    """Returns named sample tensors for the `encode` signature."""
    enc = self.config.encoder_config
    chunk_frames = self._num_lookahead_tokens + 1
    mel_frames = int(enc.subsampling_factor) * chunk_frames
    num_mel_bins = int(enc.num_mel_bins)
    num_layers = int(enc.num_hidden_layers)
    num_heads = int(enc.num_attention_heads)
    hidden_size = int(enc.hidden_size)
    head_dim = int(getattr(enc, 'head_dim', hidden_size // num_heads))
    left_context = int(enc.sliding_window) - 1
    conv_left_pad = int(enc.conv_kernel_size) - 1
    sub_channels = int(enc.subsampling_conv_channels)
    padded_freqs, _ = modules.compute_subsampling_freq_dims(
        num_mel_bins,
        int(enc.subsampling_factor),
        int(enc.subsampling_conv_kernel_size),
        int(enc.subsampling_conv_stride),
    )

    prompt_one_hot = torch.zeros(
        (1, int(self.config.num_prompts)), dtype=torch.float32
    )
    prompt_one_hot[0, int(self.config.default_prompt_id)] = 1.0

    return {
        'mel_chunk': torch.zeros(
            (1, mel_frames, num_mel_bins), dtype=torch.float32
        ),
        'is_first_chunk': torch.ones((1,), dtype=torch.float32),
        'cache_k': torch.zeros(
            (num_layers, num_heads, left_context, head_dim), dtype=torch.float32
        ),
        'cache_v': torch.zeros(
            (num_layers, num_heads, left_context, head_dim), dtype=torch.float32
        ),
        'cache_conv': torch.zeros(
            (num_layers, 1, hidden_size, conv_left_pad), dtype=torch.float32
        ),
        'sub_cache_0': torch.zeros(
            (1, 1, 1, padded_freqs[0]), dtype=torch.float32
        ),
        'sub_cache_1': torch.zeros(
            (1, sub_channels, 1, padded_freqs[1]), dtype=torch.float32
        ),
        'sub_cache_2': torch.zeros(
            (1, sub_channels, 1, padded_freqs[2]), dtype=torch.float32
        ),
        'cache_len': torch.zeros((1,), dtype=torch.int32),
        'prompt_one_hot': prompt_one_hot,
    }

  def get_predict_sample_kwargs(self) -> dict[str, torch.Tensor]:
    """Returns named sample tensors for the `predict` signature."""
    dec_layers = int(self.config.num_decoder_layers)
    dec_hidden = int(self.config.decoder_hidden_size)
    return {
        'token_id': torch.tensor(
            [[int(self.config.blank_token_id)]], dtype=torch.int32
        ),
        'h_in': torch.zeros((dec_layers, 1, dec_hidden), dtype=torch.float32),
        'c_in': torch.zeros((dec_layers, 1, dec_hidden), dtype=torch.float32),
    }

  def get_joint_sample_kwargs(self) -> dict[str, torch.Tensor]:
    """Returns named sample tensors for the `joint` signature."""
    dec_hidden = int(self.config.decoder_hidden_size)
    return {
        'enc_frame': torch.zeros((1, dec_hidden), dtype=torch.float32),
        'dec_out': torch.zeros((1, dec_hidden), dtype=torch.float32),
    }

  def get_encoder_sample_input(
      self, processed_audio: Any
  ) -> tuple[torch.Tensor, ...]:
    del processed_audio
    raise NotImplementedError(
        'Nemotron35AsrStreaming requires named multi-signature tracing '
        '(encode/predict/joint) and cannot be exported via generic '
        'export_lib.export_asr_models. Use extension.export(...) or the '
        ':export_main CLI instead.'
    )

  def get_decoder_sample_input(
      self, encoder_output: Any, num_tokens: int
  ) -> tuple[torch.Tensor, ...]:
    del encoder_output, num_tokens
    raise NotImplementedError(
        'Nemotron35AsrStreaming requires named multi-signature tracing '
        '(encode/predict/joint) and cannot be exported via generic '
        'export_lib.export_asr_models. Use extension.export(...) or the '
        ':export_main CLI instead.'
    )

  def get_decode_start_token_id(self) -> int:
    return int(self.config.blank_token_id)

  def get_decode_stop_token_id(self) -> int:
    return int(self.config.blank_token_id)

  def run_original_model(
      self, processed_audio: dict[str, torch.Tensor]
  ) -> asr_model.AsrModel.OriginalModelOutput:
    """Runs HuggingFace `Nemotron3_5AsrForRNNT.generate` for parity checks."""
    hf_model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(
        self._checkpoint_dir
    ).eval()
    with torch.no_grad():
      tokens = hf_model.generate(**processed_audio)
    return asr_model.AsrModel.OriginalModelOutput(
        logits=torch.zeros(
            (tokens.shape[0], tokens.shape[1], int(self.config.vocab_size)),
            dtype=torch.float32,
        ),
        tokens=tokens,
    )


def export_nemotron_asr_models(
    source_model_artifacts: export_lib.SourceModelArtifacts,
    export_config: exportable_module_config.ExportableModuleConfig,
    exported_model_artifacts: export_lib.ExportedModelArtifacts,
) -> export_lib.ExportedModelArtifacts:
  """Exports `encode`, `predict`, and `joint` with exact named TFLite I/O.

  Core `export_lib.export_asr_models` binds signatures via positional
  `sample_args` (producing `args_0..args_N` input tensor names) and holds FP32
  modules alive across quantization. This task uses `litert_torch.Converter`
  with `sample_kwargs` so every signature exposes semantic tensor names matching
  the C++ runner, and drops FP32 PyTorch weights before quantization to bound
  peak RSS.

  Args:
    source_model_artifacts: Loaded `Nemotron35AsrStreaming` + config/tokenizer.
    export_config: Active `ExportableModuleConfig`.
    exported_model_artifacts: Accumulated export artifact paths.

  Returns:
    Updated `ExportedModelArtifacts` with `prefill_decode_model_path` set.
  """
  asr_obj = source_model_artifacts.model
  if not isinstance(asr_obj, Nemotron35AsrStreaming):
    raise TypeError(
        f'Expected Nemotron35AsrStreaming, got {type(asr_obj).__name__}.'
    )
  work_dir = export_config.work_dir or export_config.output_dir
  if not work_dir:
    raise ValueError('export_config.work_dir or output_dir must be set.')

  lookahead = asr_obj.resolve_num_lookahead_tokens(export_config)
  asr_obj.configure_lookahead(lookahead)

  encode_mod = asr_obj.get_encoder().eval()
  predict_mod = asr_obj.get_predictor().eval()
  joint_mod = asr_obj.get_joint().eval()

  converter = litert_torch.Converter()
  converter.add_signature(
      'encode', encode_mod, sample_kwargs=asr_obj.get_encode_sample_kwargs()
  )
  converter.add_signature(
      'predict', predict_mod, sample_kwargs=asr_obj.get_predict_sample_kwargs()
  )
  converter.add_signature(
      'joint', joint_mod, sample_kwargs=asr_obj.get_joint_sample_kwargs()
  )

  lightweight = export_config.experimental_lightweight_conversion
  with export_lib.patch_builtin_tuple_for_export():
    lrt_model = converter.convert(
        lightweight_conversion=lightweight,
        strict_export=False,
    )

  if not isinstance(lrt_model, litert_torch.Model):
    raise TypeError(
        f'Expected litert_torch.Model from convert(), got {type(lrt_model)}.'
    )
  lrt_model = mu_pass_lib.update_model(lrt_model)
  if export_config.experimental_use_mixed_precision:
    lrt_model = mu_pass_lib.apply_mixed_precision(lrt_model)

  model_path = os.path.join(work_dir, 'asr_model.tflite')
  lrt_model.export(model_path)

  # Drop all FP32 PyTorch and MLIR references before quantization so peak RSS
  # stays bounded on 0.6B (~2.38 GiB FP32) checkpoints.
  del lrt_model
  del converter
  del encode_mod
  del predict_mod
  del joint_mod
  asr_obj.release_weights()
  gc.collect()

  model_path = quantization.quantize_and_cleanup(
      model_path,
      export_config.quantization_recipe,
      keep_temporary_files=bool(export_config.keep_temporary_files),
  )

  return dataclasses.replace(
      exported_model_artifacts,
      prefill_decode_model_path=model_path,
  )
