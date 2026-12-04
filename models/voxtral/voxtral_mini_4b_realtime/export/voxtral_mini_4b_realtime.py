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
"""LiteRT-LM exporter for mistralai/Voxtral-Mini-4B-Realtime-2602."""

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import dataclasses
import gc
import json
import os
import re
import shutil
import tempfile
from typing import Any, cast

from absl import logging
import litert_torch
from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.core import export_lib
from litert_torch.generative.export_hf.core import export_utils
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.core import layers
from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
from litert_torch.generative.export_hf.model_ext import extension_utils
import torch
import transformers

from models.voxtral.voxtral_mini_4b_realtime.export import modules
from models.voxtral.voxtral_mini_4b_realtime.runner import voxtral_mini_4b_realtime_pb2
from litert_lm_builder import litertlm_builder
from litert_lm_builder.runtime.proto import speech2text_metadata_pb2

DEFAULT_MODEL_ID = "mistralai/Voxtral-Mini-4B-Realtime-2602"
DEFAULT_SAMPLE_RATE_HZ = 16000
DEFAULT_N_FFT = 400
DEFAULT_HOP_LENGTH = 160
DEFAULT_GLOBAL_LOG_MEL_MAX = 1.5
DEFAULT_DELAY_TOKENS = 6
DEFAULT_LEFT_PAD_TOKENS = 32
DEFAULT_RIGHT_PAD_EXTRA_TOKENS = 10
DEFAULT_BOS_TOKEN_ID = 1
DEFAULT_EOS_TOKEN_ID = 2
DEFAULT_STREAMING_PAD_TOKEN_ID = 32
DEFAULT_NUM_SPECIAL_TOKENS = 1000
DEFAULT_CACHE_LENGTH = 2048
DEFAULT_QUANTIZATION_RECIPE = "dynamic_wi4b32_afp32"

VOXTRAL_EXTRA_KWARGS: tuple[str, ...] = (
    "audio_encoder_quantization_recipe",
    "embedder_quantization_recipe",
    "delay_tokens",
    "left_pad_tokens",
    "right_pad_extra_tokens",
    "externalize_weights",
)

_HF_SNAPSHOT_PATTERNS = (
    "config.json",
    "generation_config.json",
    "tekken.json",
    "tokenizer.json",
    "model.safetensors",
    "model-*.safetensors",
    "model.safetensors.index.json",
)
_INDEX_FILE = "model.safetensors.index.json"
_POST_ATTN_NORM_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.post_attention_layernorm\.weight$"
)


def load_hf_config_dict(checkpoint_dir: str) -> dict[str, Any]:
  """Loads `config.json` from a local checkpoint directory."""
  config_path = os.path.join(checkpoint_dir, "config.json")
  if not os.path.exists(config_path):
    raise FileNotFoundError(f"Missing config.json in {checkpoint_dir!r}.")
  with open(config_path, "r", encoding="utf-8") as f:
    return json.load(f)


def build_expected_checkpoint_keys(
    config_dict: Mapping[str, Any],
    *,
    root_prefix: str = "",
    llm_prefix: str | None = None,
) -> tuple[set[str], set[str], set[str], set[str]]:
  """Builds the exact expected HF safetensors key sets for a Voxtral config."""
  audio_cfg = modules.VoxtralAudioEncoderConfig.from_hf_config(config_dict)
  text_cfg = config_dict.get("text_config") or {}
  num_text_layers = int(text_cfg.get("num_hidden_layers", 26))
  resolved_llm_prefix = (
      llm_prefix if llm_prefix is not None else f"{root_prefix}language_model."
  )

  audio_keys: set[str] = {
      f"{root_prefix}audio_tower.embedder.conv1.weight",
      f"{root_prefix}audio_tower.embedder.conv1.bias",
      f"{root_prefix}audio_tower.embedder.conv2.weight",
      f"{root_prefix}audio_tower.embedder.conv2.bias",
      f"{root_prefix}audio_tower.norm.weight",
  }
  for idx in range(audio_cfg.num_hidden_layers):
    p = f"{root_prefix}audio_tower.layers.{idx}"
    audio_keys.update({
        f"{p}.self_attn_layer_norm.weight",
        f"{p}.final_layer_norm.weight",
        f"{p}.self_attn.q_proj.weight",
        f"{p}.self_attn.q_proj.bias",
        f"{p}.self_attn.k_proj.weight",
        f"{p}.self_attn.v_proj.weight",
        f"{p}.self_attn.v_proj.bias",
        f"{p}.self_attn.o_proj.weight",
        f"{p}.self_attn.o_proj.bias",
        f"{p}.mlp.gate_proj.weight",
        f"{p}.mlp.up_proj.weight",
        f"{p}.mlp.down_proj.weight",
        f"{p}.mlp.down_proj.bias",
    })

  projector_keys: set[str] = {
      f"{root_prefix}multi_modal_projector.linear_1.weight",
      f"{root_prefix}multi_modal_projector.linear_2.weight",
  }

  llm_keys: set[str] = {
      f"{resolved_llm_prefix}embed_tokens.weight",
      f"{resolved_llm_prefix}norm.weight",
  }
  ada_keys: set[str] = set()
  for idx in range(num_text_layers):
    p = f"{resolved_llm_prefix}layers.{idx}"
    llm_keys.update({
        f"{p}.input_layernorm.weight",
        f"{p}.post_attention_layernorm.weight",
        f"{p}.self_attn.q_proj.weight",
        f"{p}.self_attn.k_proj.weight",
        f"{p}.self_attn.v_proj.weight",
        f"{p}.self_attn.o_proj.weight",
        f"{p}.mlp.gate_proj.weight",
        f"{p}.mlp.up_proj.weight",
        f"{p}.mlp.down_proj.weight",
    })
    ada_keys.update({
        f"{p}.ada_rms_norm.linear1.weight",
        f"{p}.ada_rms_norm.linear2.weight",
    })
  if not bool(text_cfg.get("tie_word_embeddings", True)):
    llm_keys.add("lm_head.weight")

  return audio_keys, projector_keys, llm_keys, ada_keys


def verify_checkpoint_keys(
    checkpoint_dir: str, config_dict: Mapping[str, Any]
) -> dict[str, int]:
  """Verifies all HF safetensors keys are accounted for (no silent drops)."""
  found_keys = checkpoint_utils.list_checkpoint_keys(
      checkpoint_dir,
      index_filenames=(_INDEX_FILE,),
      exclude_prefixes=("consolidated",),
  )

  root_prefix = (
      "model."
      if any(k.startswith("model.audio_tower.") for k in found_keys)
      else ""
  )
  if any(k.startswith("language_model.model.") for k in found_keys):
    llm_prefix = "language_model.model."
  elif any(k.startswith("model.language_model.") for k in found_keys):
    llm_prefix = "model.language_model."
  else:
    llm_prefix = f"{root_prefix}language_model."

  audio_keys, projector_keys, llm_keys, ada_keys = (
      build_expected_checkpoint_keys(
          config_dict, root_prefix=root_prefix, llm_prefix=llm_prefix
      )
  )
  expected = audio_keys | projector_keys | llm_keys | ada_keys
  # Allow optional explicit lm_head.weight even when tie_word_embeddings=True.
  optional = {"lm_head.weight"}

  missing = sorted(expected - found_keys)
  unexpected = sorted(found_keys - expected - optional)
  if missing or unexpected:
    raise ValueError(
        "Checkpoint key verification failed for"
        f" {checkpoint_dir!r}: missing={missing[:10]} (total {len(missing)}),"
        f" unexpected={unexpected[:10]} (total {len(unexpected)})."
    )

  return {
      "total_keys": len(found_keys),
      "audio_encoder_keys": len(audio_keys),
      "projector_keys": len(projector_keys),
      "llm_keys": len(llm_keys),
      "folded_ada_rms_keys": len(ada_keys),
  }


@contextlib.contextmanager
def open_hf_weights_loader(
    checkpoint_dir: str,
    *,
    tie_word_embeddings: bool = False,
    extra_prefixes: Sequence[str] = (),
    tensor_resolver: (
        Callable[
            [str, Callable[[str], torch.Tensor | None]], torch.Tensor | None
        ]
        | None
    ) = None,
) -> Iterator[weights_loader_lib.HFCheckpointWeightsLoader]:
  """Opens `HFCheckpointWeightsLoader` on HF shards (skips `consolidated*`)."""
  with checkpoint_utils.open_filtered_hf_weights_loader(
      checkpoint_dir,
      tie_word_embeddings=tie_word_embeddings,
      extra_prefixes=extra_prefixes,
      tensor_resolver=tensor_resolver,
      exclude_prefixes=("consolidated",),
      index_filenames=(_INDEX_FILE,),
  ) as loader:
    yield loader


def make_ada_rms_folding_resolver(
    t_cond: torch.Tensor,
) -> Callable[[str, Callable[[str], torch.Tensor | None]], torch.Tensor | None]:
  """Creates a `tensor_resolver` folding AdaRMSNorm into post-attn RMSNorm."""

  def resolve(
      param_name: str,
      try_load: Callable[[str], torch.Tensor | None],
  ) -> torch.Tensor | None:
    match = _POST_ATTN_NORM_RE.search(param_name)
    if match is None:
      return None
    layer_idx = int(match.group(1))
    norm_w = try_load(f"layers.{layer_idx}.post_attention_layernorm.weight")
    if norm_w is None:
      return None
    w1 = try_load(f"layers.{layer_idx}.ada_rms_norm.linear1.weight")
    w2 = try_load(f"layers.{layer_idx}.ada_rms_norm.linear2.weight")
    if w1 is None or w2 is None:
      raise KeyError(
          f"Missing ada_rms_norm weights for layer {layer_idx} when folding"
          f" '{param_name}'."
      )
    return modules.fold_ada_rms_norm_weight(norm_w, w1, w2, t_cond)

  return resolve


def build_folded_mistral_config(
    config_dict: Mapping[str, Any], cache_length: int
) -> transformers.MistralConfig:
  """Builds a `MistralConfig` matching the AdaRMSNorm-folded Voxtral LLM."""
  text_cfg = config_dict.get("text_config") or {}
  rope_params = text_cfg.get("rope_parameters") or {}
  rope_theta = float(
      rope_params.get("rope_theta", text_cfg.get("rope_theta", 1_000_000.0))
  )
  raw_sliding_window = text_cfg.get("sliding_window", 8192)
  # When cache_length <= sliding_window, sliding-window attention is
  # mathematically identical to standard causal attention and avoids requiring
  # a separate ring-buffer local_mask tensor.
  if raw_sliding_window is not None and int(raw_sliding_window) >= cache_length:
    effective_sliding_window = None
  else:
    effective_sliding_window = raw_sliding_window

  num_heads = int(text_cfg.get("num_attention_heads", 32))
  hidden_size = int(text_cfg.get("hidden_size", 3072))
  head_dim = int(text_cfg.get("head_dim", hidden_size // num_heads))
  return transformers.MistralConfig(
      vocab_size=int(text_cfg.get("vocab_size", 131072)),
      hidden_size=hidden_size,
      intermediate_size=int(text_cfg.get("intermediate_size", 9216)),
      num_hidden_layers=int(text_cfg.get("num_hidden_layers", 26)),
      num_attention_heads=num_heads,
      num_key_value_heads=int(text_cfg.get("num_key_value_heads", 8)),
      head_dim=head_dim,
      hidden_act=str(text_cfg.get("hidden_act", "silu")),
      max_position_embeddings=int(
          text_cfg.get("max_position_embeddings", 131072)
      ),
      rms_norm_eps=float(text_cfg.get("rms_norm_eps", 1e-5)),
      rope_parameters={"rope_type": "default", "rope_theta": rope_theta},
      sliding_window=effective_sliding_window,
      tie_word_embeddings=bool(text_cfg.get("tie_word_embeddings", True)),
      bos_token_id=int(text_cfg.get("bos_token_id", DEFAULT_BOS_TOKEN_ID)),
      eos_token_id=int(text_cfg.get("eos_token_id", DEFAULT_EOS_TOKEN_ID)),
      pad_token_id=text_cfg.get("pad_token_id"),
      use_cache=True,
  )


def _extract_audio_preproc_params(
    config_dict: Mapping[str, Any],
) -> tuple[int, int, int, float]:
  """Extracts `(sample_rate_hz, n_fft, hop_length, global_log_mel_max)`."""
  audio_cfg = config_dict.get("audio_config") or {}
  sample_rate_hz = int(
      audio_cfg.get(
          "sampling_rate",
          config_dict.get("sampling_rate", DEFAULT_SAMPLE_RATE_HZ),
      )
  )
  n_fft = int(audio_cfg.get("n_fft", DEFAULT_N_FFT))
  hop_length = int(audio_cfg.get("hop_length", DEFAULT_HOP_LENGTH))
  global_log_mel_max = float(
      audio_cfg.get(
          "global_log_mel_max",
          config_dict.get("global_log_mel_max", DEFAULT_GLOBAL_LOG_MEL_MAX),
      )
  )
  return sample_rate_hz, n_fft, hop_length, global_log_mel_max


def _detect_num_special_tokens(
    checkpoint_dir: str | None, config_dict: Mapping[str, Any]
) -> int:
  """Determines `num_special_tokens` from tekken.json or config."""
  if checkpoint_dir:
    tekken_data = checkpoint_utils.read_json_if_exists(
        os.path.join(checkpoint_dir, "tekken.json")
    )
    tekken_cfg = tekken_data.get("config") or {}
    if "default_num_special_tokens" in tekken_cfg:
      return int(tekken_cfg["default_num_special_tokens"])
  text_cfg = config_dict.get("text_config") or {}
  vocab_size = int(text_cfg.get("vocab_size", 131072))
  if "num_special_tokens" in config_dict:
    return int(config_dict["num_special_tokens"])
  return min(DEFAULT_NUM_SPECIAL_TOKENS, max(3, vocab_size // 4))


def _resolve_streaming_pad_token_id(
    checkpoint_dir: str | None, config_dict: Mapping[str, Any]
) -> int:
  """Resolves `[STREAMING_PAD]` token ID from tekken.json or config."""
  if checkpoint_dir:
    tekken_data = checkpoint_utils.read_json_if_exists(
        os.path.join(checkpoint_dir, "tekken.json")
    )
    for entry in tekken_data.get("special_tokens") or []:
      if entry.get("token_str") == "[STREAMING_PAD]":
        return int(entry["rank"])
  if "streaming_pad_token_id" in config_dict:
    return int(config_dict["streaming_pad_token_id"])
  return DEFAULT_STREAMING_PAD_TOKEN_ID


def build_speech2text_metadata(
    config_dict: Mapping[str, Any],
    *,
    checkpoint_dir: str | None = None,
    delay_tokens: int = DEFAULT_DELAY_TOKENS,
    left_pad_tokens: int = DEFAULT_LEFT_PAD_TOKENS,
    right_pad_extra_tokens: int = DEFAULT_RIGHT_PAD_EXTRA_TOKENS,
    cache_length: int = DEFAULT_CACHE_LENGTH,
) -> speech2text_metadata_pb2.Speech2TextMetadata:
  """Constructs `Speech2TextMetadata` with packed `VoxtralRealtime` proto."""
  enc_cfg = modules.VoxtralAudioEncoderConfig.from_hf_config(config_dict)
  text_cfg = config_dict.get("text_config") or {}
  sample_rate_hz, n_fft, hop_length, global_log_mel_max = (
      _extract_audio_preproc_params(config_dict)
  )
  vocab_size = int(text_cfg.get("vocab_size", 131072))
  bos_token_id = int(text_cfg.get("bos_token_id", DEFAULT_BOS_TOKEN_ID))
  eos_token_id = int(text_cfg.get("eos_token_id", DEFAULT_EOS_TOKEN_ID))
  streaming_pad_token_id = _resolve_streaming_pad_token_id(
      checkpoint_dir, config_dict
  )
  num_special_tokens = _detect_num_special_tokens(checkpoint_dir, config_dict)

  voxtral_proto = voxtral_mini_4b_realtime_pb2.VoxtralRealtime(
      n_fft=n_fft,
      hop_length=hop_length,
      n_mels=enc_cfg.num_mel_bins,
      global_log_mel_max=global_log_mel_max,
      mel_frames_per_token=enc_cfg.mel_frames_per_token,
      encoder_dim=enc_cfg.hidden_size,
      encoder_layers=enc_cfg.num_hidden_layers,
      encoder_heads=enc_cfg.num_attention_heads,
      encoder_head_dim=enc_cfg.head_dim,
      encoder_sliding_window=enc_cfg.sliding_window,
      encoder_downsample_factor=enc_cfg.downsample_factor,
      llm_hidden_size=enc_cfg.llm_hidden_size,
      delay_tokens=delay_tokens,
      left_pad_tokens=left_pad_tokens,
      right_pad_extra_tokens=right_pad_extra_tokens,
      bos_token_id=bos_token_id,
      streaming_pad_token_id=streaming_pad_token_id,
      num_special_tokens=num_special_tokens,
      max_cache_length=cache_length,
  )

  metadata = speech2text_metadata_pb2.Speech2TextMetadata(
      sample_rate_hz=sample_rate_hz,
      vocab_size=vocab_size,
      decode_stop_token_id=eos_token_id,
  )
  return extension_utils.pack_custom_model_metadata(metadata, voxtral_proto)


def _normalize_prefill_lengths(
    prefill_lengths: int | Sequence[int] | None,
    default_prefill_tokens: int,
) -> list[int]:
  """Validates and normalizes LLM prefill lengths for Voxtral."""
  if prefill_lengths is None:
    return [default_prefill_tokens]
  if isinstance(prefill_lengths, int):
    lengths = [prefill_lengths]
  else:
    lengths = [int(x) for x in prefill_lengths]
  if not lengths or any(x <= 0 for x in lengths):
    raise ValueError(
        f"prefill_lengths must contain positive integers, got {lengths!r}."
    )
  if max(lengths) < default_prefill_tokens:
    raise ValueError(
        f"max(prefill_lengths)={max(lengths)} must be >= prefill_tokens"
        f" ({default_prefill_tokens} = left_pad_tokens + delay_tokens + 1) so"
        " LiteRtLmRunner::Prefill executes in a single external-embedding"
        " work group."
    )
  if any(x < default_prefill_tokens for x in lengths):
    raise ValueError(
        f"prefill_lengths={lengths} contains a length smaller than"
        f" prefill_tokens ({default_prefill_tokens}), which would split"
        " external-embedding Prefill across multiple chunks. Use"
        f" [{default_prefill_tokens}] (or lengths >= {default_prefill_tokens})."
    )
  return sorted(set(lengths))


@dataclasses.dataclass(frozen=True)
class VoxtralExportResult:
  """Paths produced by `VoxtralMini4BRealtime.export`."""

  audio_encoder_path: str
  text_embedder_path: str
  llm_backbone_path: str
  tokenizer_json_path: str
  speech2text_metadata_path: str
  litert_lm_path: str | None = None
  checkpoint_key_summary: dict[str, int] | None = None


class VoxtralMini4BRealtime:
  """End-to-end LiteRT-LM exporter for Voxtral-Mini-4B-Realtime-2602."""

  def __init__(
      self,
      checkpoint_dir: str | None,
      config_dict: Mapping[str, Any],
      *,
      use_random_weights: bool = False,
  ):
    self.checkpoint_dir = checkpoint_dir
    self.config_dict = dict(config_dict)
    self.use_random_weights = use_random_weights
    self.audio_config = modules.VoxtralAudioEncoderConfig.from_hf_config(
        self.config_dict
    )

  def export_audio_encoder(
      self,
      work_dir: str,
      *,
      use_v2: bool,
      quantization_recipe: str,
      keep_temporary_files: bool,
  ) -> str:
    """Exports `tf_lite_audio_encoder` (signature `'encode'`)."""
    del keep_temporary_files
    cfg = self.audio_config
    use_streaming_meta = use_v2 and not self.use_random_weights
    model_path = os.path.join(work_dir, "audio_encoder.tflite")

    with contextlib.ExitStack() as stack:
      raw_loader: weights_loader_lib.WeightsLoader | None = None
      if use_streaming_meta:
        with weights_loader_lib.init_params_on_meta():
          encoder = modules.VoxtralCausalAudioEncoder(cfg).eval()
        raw_loader = stack.enter_context(
            open_hf_weights_loader(
                self.checkpoint_dir,  # type: ignore[arg-type]
                extra_prefixes=("audio_tower.", "model.audio_tower.", "model."),
            )
        )
        device = torch.device("meta")
      else:
        encoder = modules.VoxtralCausalAudioEncoder(cfg).eval()
        if not self.use_random_weights:
          with open_hf_weights_loader(
              self.checkpoint_dir,  # type: ignore[arg-type]
              extra_prefixes=("audio_tower.", "model.audio_tower.", "model."),
          ) as cpu_loader:
            checkpoint_utils.load_module_weights_on_cpu(encoder, cpu_loader)
        device = torch.device("cpu")

      sample_kwargs = {
          "mel": torch.zeros(
              (1, cfg.num_mel_bins, cfg.mel_frames_per_token),
              dtype=torch.float32,
              device=device,
          ),
          "conv1_state": torch.zeros(
              (1, cfg.num_mel_bins, 2), dtype=torch.float32, device=device
          ),
          "conv2_state": torch.zeros(
              (1, cfg.hidden_size, 1), dtype=torch.float32, device=device
          ),
          "cache_k": torch.zeros(
              (
                  1,
                  cfg.num_hidden_layers * cfg.num_key_value_heads,
                  cfg.sliding_window,
                  cfg.head_dim,
              ),
              dtype=torch.float32,
              device=device,
          ),
          "cache_v": torch.zeros(
              (
                  1,
                  cfg.num_hidden_layers * cfg.num_key_value_heads,
                  cfg.sliding_window,
                  cfg.head_dim,
              ),
              dtype=torch.float32,
              device=device,
          ),
          "pos": torch.zeros((1,), dtype=torch.int32, device=device),
      }
      return export_utils.export_and_quantize_subgraph(
          [("encode", encoder, sample_kwargs)],
          model_path,
          quantization_recipe=quantization_recipe,
          use_v2=use_v2,
          weights_loader=raw_loader,
          strict_export=False,
      )

  def export_text_embedder(
      self,
      work_dir: str,
      *,
      mistral_config: transformers.MistralConfig,
      use_v2: bool,
      quantization_recipe: str,
      keep_temporary_files: bool,
  ) -> str:
    """Exports `tf_lite_text_embedder` (signature `'embed'`)."""
    del keep_temporary_files
    use_streaming_meta = use_v2 and not self.use_random_weights
    model_path = os.path.join(work_dir, "text_embedder.tflite")
    emb_prefixes = (
        "language_model.model.",
        "language_model.",
        "model.language_model.",
    )

    with contextlib.ExitStack() as stack:
      raw_loader: weights_loader_lib.WeightsLoader | None = None
      if use_streaming_meta:
        with weights_loader_lib.init_params_on_meta():
          embedder_module = layers.TokenEmbedderWrapper(
              mistral_config.vocab_size,
              mistral_config.hidden_size,
              output_key="embeddings",
          ).eval()
        raw_loader = stack.enter_context(
            open_hf_weights_loader(
                self.checkpoint_dir,  # type: ignore[arg-type]
                extra_prefixes=emb_prefixes,
            )
        )
        device = torch.device("meta")
      else:
        embedder_module = layers.TokenEmbedderWrapper(
            mistral_config.vocab_size,
            mistral_config.hidden_size,
            output_key="embeddings",
        ).eval()
        if not self.use_random_weights:
          with open_hf_weights_loader(
              self.checkpoint_dir,  # type: ignore[arg-type]
              extra_prefixes=emb_prefixes,
          ) as cpu_loader:
            checkpoint_utils.load_module_weights_on_cpu(
                embedder_module, cpu_loader
            )
        device = torch.device("cpu")

      sample_kwargs = {
          "token_ids": torch.ones((1, 1), dtype=torch.int32, device=device)
      }
      return export_utils.export_and_quantize_subgraph(
          [("embed", embedder_module, sample_kwargs)],
          model_path,
          quantization_recipe=quantization_recipe,
          use_v2=use_v2,
          weights_loader=raw_loader,
          strict_export=False,
      )

  def export_llm_backbone(
      self,
      work_dir: str,
      *,
      mistral_config: transformers.MistralConfig,
      delay_tokens: int,
      prefill_lengths: list[int],
      cache_length: int,
      use_v2: bool,
      quantization_recipe: str,
      keep_temporary_files: bool,
  ) -> str:
    """Exports AdaRMSNorm-folded Mistral LLM backbone via `export_lib`."""
    t_cond = modules.compute_time_embedding(
        delay_tokens, mistral_config.hidden_size
    )
    resolver = make_ada_rms_folding_resolver(t_cond)
    use_streaming_meta = use_v2 and not self.use_random_weights
    llm_work_dir = os.path.join(work_dir, "llm_backbone_work")
    os.makedirs(llm_work_dir, exist_ok=True)

    with contextlib.ExitStack() as stack:
      weights_loader: weights_loader_lib.HFCheckpointWeightsLoader | None = None
      if use_streaming_meta:
        with weights_loader_lib.init_params_on_meta():
          llm_model = transformers.MistralForCausalLM(
              mistral_config  # pyrefly: ignore[bad-argument-type]
          ).eval()
        weights_loader = stack.enter_context(
            open_hf_weights_loader(
                self.checkpoint_dir,  # type: ignore[arg-type]
                tie_word_embeddings=bool(mistral_config.tie_word_embeddings),
                extra_prefixes=(
                    "language_model.model.",
                    "language_model.",
                    "model.language_model.",
                ),
                tensor_resolver=resolver,
            )
        )
      else:
        llm_model = transformers.MistralForCausalLM(
            mistral_config  # pyrefly: ignore[bad-argument-type]
        ).eval()
        if not self.use_random_weights:
          with open_hf_weights_loader(
              self.checkpoint_dir,  # type: ignore[arg-type]
              tie_word_embeddings=bool(mistral_config.tie_word_embeddings),
              extra_prefixes=(
                  "language_model.model.",
                  "language_model.",
                  "model.language_model.",
              ),
              tensor_resolver=resolver,
          ) as cpu_loader:
            checkpoint_utils.load_module_weights_on_cpu(llm_model, cpu_loader)

      source_artifacts = export_lib.SourceModelArtifacts(
          model=llm_model,
          model_config=mistral_config,
          text_model_config=mistral_config,
          tokenizer=cast(Any, None),
          weights_loader=weights_loader,
      )
      llm_export_config = exportable_module.ExportableModuleConfig(
          model=self.checkpoint_dir or DEFAULT_MODEL_ID,
          output_dir=llm_work_dir,
          work_dir=llm_work_dir,
          prefill_lengths=prefill_lengths,
          cache_length=cache_length,
          cache_lengths=[cache_length],
          externalize_embedder=True,
          quantization_recipe=quantization_recipe,
          use_v2=use_v2,
          delete_in_memory_params=use_streaming_meta,
          keep_temporary_files=keep_temporary_files,
          bundle_litert_lm=False,
      )
      exported_artifacts = export_lib.export_text_prefill_decode_model(
          source_artifacts,
          llm_export_config,
          export_lib.ExportedModelArtifacts(),
      )

    assert exported_artifacts.prefill_decode_model_path is not None
    final_path = os.path.join(work_dir, "llm_backbone.tflite")
    shutil.move(exported_artifacts.prefill_decode_model_path, final_path)
    if not keep_temporary_files:
      shutil.rmtree(llm_work_dir, ignore_errors=True)
    del llm_model
    gc.collect()
    return final_path

  def export_tokenizer(self, work_dir: str) -> str:
    """Produces HF `tokenizer.json` from `tekken.json` (or copies existing)."""
    out_path = os.path.join(work_dir, "tokenizer.json")
    if self.checkpoint_dir:
      existing_hf = os.path.join(self.checkpoint_dir, "tokenizer.json")
      if os.path.exists(existing_hf):
        shutil.copyfile(existing_hf, out_path)
        return out_path
      tekken_path = os.path.join(self.checkpoint_dir, "tekken.json")
      if os.path.exists(tekken_path):
        return modules.convert_tekken_to_hf_tokenizer_json(
            tekken_path, out_path
        )
    raise FileNotFoundError(
        "Voxtral export requires either `tekken.json` or `tokenizer.json` in"
        f" checkpoint directory {self.checkpoint_dir!r}."
    )

  def export(
      self,
      output_dir: str,
      *,
      quantization_recipe: str = DEFAULT_QUANTIZATION_RECIPE,
      audio_encoder_quantization_recipe: str | None = None,
      embedder_quantization_recipe: str | None = None,
      cache_length: int = DEFAULT_CACHE_LENGTH,
      prefill_lengths: int | Sequence[int] | None = None,
      delay_tokens: int = DEFAULT_DELAY_TOKENS,
      left_pad_tokens: int = DEFAULT_LEFT_PAD_TOKENS,
      right_pad_extra_tokens: int = DEFAULT_RIGHT_PAD_EXTRA_TOKENS,
      use_v2: bool = True,
      bundle_litert_lm: bool = True,
      externalize_weights: bool = False,
      keep_temporary_files: bool = False,
      output_name: str = "model.litertlm",
  ) -> VoxtralExportResult:
    """Exports all 3 subgraphs, tokenizer, metadata, and `.litertlm` bundle."""
    os.makedirs(output_dir, exist_ok=True)
    effective_v2 = bool(use_v2 and litert_torch.converter_v2.is_supported())
    if use_v2 and not effective_v2:
      logging.warning(
          "Converter V2 is not supported in this environment; falling back to"
          " V1 converter."
      )

    key_summary: dict[str, int] | None = None
    if not self.use_random_weights:
      if not self.checkpoint_dir:
        raise ValueError(
            "checkpoint_dir is required unless use_random_weights."
        )
      key_summary = verify_checkpoint_keys(
          self.checkpoint_dir, self.config_dict
      )
      logging.info("Verified Voxtral checkpoint keys: %s", key_summary)

    prefill_tokens = left_pad_tokens + delay_tokens + 1
    normalized_prefill_lengths = _normalize_prefill_lengths(
        prefill_lengths, prefill_tokens
    )
    mistral_config = build_folded_mistral_config(self.config_dict, cache_length)

    enc_recipe = (
        audio_encoder_quantization_recipe
        if audio_encoder_quantization_recipe is not None
        else quantization_recipe
    )
    emb_recipe = (
        embedder_quantization_recipe
        if embedder_quantization_recipe is not None
        else quantization_recipe
    )

    work_dir = (
        output_dir
        if keep_temporary_files or not bundle_litert_lm
        else tempfile.mkdtemp(prefix="voxtral_export_work_", dir=output_dir)
    )
    cleanup_work_dir = work_dir != output_dir
    try:
      audio_encoder_path = self.export_audio_encoder(
          work_dir,
          use_v2=effective_v2,
          quantization_recipe=enc_recipe,
          keep_temporary_files=keep_temporary_files,
      )
      text_embedder_path = self.export_text_embedder(
          work_dir,
          mistral_config=mistral_config,
          use_v2=effective_v2,
          quantization_recipe=emb_recipe,
          keep_temporary_files=keep_temporary_files,
      )
      llm_backbone_path = self.export_llm_backbone(
          work_dir,
          mistral_config=mistral_config,
          delay_tokens=delay_tokens,
          prefill_lengths=normalized_prefill_lengths,
          cache_length=cache_length,
          use_v2=effective_v2,
          quantization_recipe=quantization_recipe,
          keep_temporary_files=keep_temporary_files,
      )
      tokenizer_json_path = self.export_tokenizer(work_dir)
      metadata = build_speech2text_metadata(
          self.config_dict,
          checkpoint_dir=self.checkpoint_dir,
          delay_tokens=delay_tokens,
          left_pad_tokens=left_pad_tokens,
          right_pad_extra_tokens=right_pad_extra_tokens,
          cache_length=cache_length,
      )
      metadata_path = os.path.join(work_dir, "speech2text_metadata.pb")
      with open(metadata_path, "wb") as f:
        f.write(metadata.SerializeToString())

      litert_lm_path: str | None = None
      if bundle_litert_lm:
        litert_lm_path = os.path.join(output_dir, output_name)
        if not externalize_weights:
          extension_utils.build_litertlm_bundle(
              litert_lm_path,
              tflite_sections=[
                  (audio_encoder_path, "audio_encoder"),
                  (text_embedder_path, "text_embedder"),
                  (llm_backbone_path, "llm_backbone"),
              ],
              metadata=metadata,
              hf_tokenizer_path=tokenizer_json_path,
              system_metadata={"Authors": "ODML"},
          )
        else:
          builder = litertlm_builder.LitertLmFileBuilder()
          builder.add_system_metadata(
              litertlm_builder.Metadata(
                  key="Authors",
                  value="ODML",
                  dtype=litertlm_builder.DType.STRING,
              )
          )
          builder.add_speech2text_metadata(metadata_path)
          builder.add_hf_tokenizer(tokenizer_json_path)
          builder.add_tflite_model(audio_encoder_path, "audio_encoder")
          builder.add_tflite_model(text_embedder_path, "text_embedder")
          builder.add_tflite_model(llm_backbone_path, "llm_backbone")
          with open(litert_lm_path, "wb") as f:
            builder.build(
                f,
                weights_in_model_graph=False,
                dedupe_shared_weights=True,
            )
        logging.info("Bundled LiteRT-LM artifact at %s", litert_lm_path)

      return VoxtralExportResult(
          audio_encoder_path=audio_encoder_path,
          text_embedder_path=text_embedder_path,
          llm_backbone_path=llm_backbone_path,
          tokenizer_json_path=tokenizer_json_path,
          speech2text_metadata_path=metadata_path,
          litert_lm_path=litert_lm_path,
          checkpoint_key_summary=key_summary,
      )
    finally:
      if cleanup_work_dir:
        shutil.rmtree(work_dir, ignore_errors=True)


def export_voxtral_realtime(
    model: str = DEFAULT_MODEL_ID,
    output_dir: str = "",
    *,
    quantization_recipe: str = DEFAULT_QUANTIZATION_RECIPE,
    audio_encoder_quantization_recipe: str | None = None,
    embedder_quantization_recipe: str | None = None,
    cache_length: int = DEFAULT_CACHE_LENGTH,
    prefill_lengths: int | Sequence[int] | None = None,
    delay_tokens: int = DEFAULT_DELAY_TOKENS,
    left_pad_tokens: int = DEFAULT_LEFT_PAD_TOKENS,
    right_pad_extra_tokens: int = DEFAULT_RIGHT_PAD_EXTRA_TOKENS,
    use_v2: bool | str = True,
    use_random_weights: bool | str = False,
    bundle_litert_lm: bool | str = True,
    externalize_weights: bool | str = False,
    keep_temporary_files: bool | str = False,
    output_name: str = "model.litertlm",
    dry_run: bool | str = False,
) -> dict[str, Any]:
  """CLI entrypoint for exporting Voxtral-Mini-4B-Realtime-2602 to LiteRT-LM.

  Args:
    model: Local HuggingFace checkpoint directory or repo ID.
    output_dir: Output directory for exported `.litertlm` / `.tflite` files.
    quantization_recipe: Quantization recipe for LLM backbone (and default for
      audio encoder & text embedder).
    audio_encoder_quantization_recipe: Optional recipe override for the audio
      encoder subgraph.
    embedder_quantization_recipe: Optional recipe override for the text embedder
      subgraph.
    cache_length: Maximum decoder KV cache length in tokens.
    prefill_lengths: Optional LLM prefill signature length(s); defaults to
      `[left_pad_tokens + delay_tokens + 1]`.
    delay_tokens: Delayed-streams transcription lookahead in 80 ms tokens.
    left_pad_tokens: Leading silence audio tokens prepended before stream start.
    right_pad_extra_tokens: Extra trailing silence tokens appended on flush.
    use_v2: Whether to use LiteRT Converter V2 (auto-falls back if unavailable).
    use_random_weights: If True, exports random weights matching `config.json`.
    bundle_litert_lm: Whether to bundle sections into a `.litertlm` file.
    externalize_weights: Whether to move TFLite weights into `TFLiteWeights`
      sections (and deduplicate identical weight buffers across subgraphs).
    keep_temporary_files: Whether to keep intermediate `.tflite` / `.pb` files.
    output_name: Output `.litertlm` filename inside `output_dir`.
    dry_run: If True, resolves config/plan without running conversion.

  Returns:
    Dictionary summarizing the export plan (on `dry_run`) or output paths.
  """
  use_v2_bool = export_utils.parse_bool_flag(
      use_v2, default=True, flag_name="use_v2"
  )
  use_random_weights_bool = export_utils.parse_bool_flag(
      use_random_weights, default=False, flag_name="use_random_weights"
  )
  bundle_litert_lm_bool = export_utils.parse_bool_flag(
      bundle_litert_lm, default=True, flag_name="bundle_litert_lm"
  )
  externalize_weights_bool = export_utils.parse_bool_flag(
      externalize_weights, default=False, flag_name="externalize_weights"
  )
  keep_temporary_files_bool = export_utils.parse_bool_flag(
      keep_temporary_files, default=False, flag_name="keep_temporary_files"
  )
  dry_run_bool = export_utils.parse_bool_flag(
      dry_run, default=False, flag_name="dry_run"
  )

  prefill_tokens = left_pad_tokens + delay_tokens + 1
  normalized_prefill = _normalize_prefill_lengths(
      prefill_lengths, prefill_tokens
  )
  effective_v2 = bool(use_v2_bool and litert_torch.converter_v2.is_supported())
  plan: dict[str, Any] = {
      "model": model,
      "output_dir": output_dir,
      "quantization_recipe": quantization_recipe,
      "audio_encoder_quantization_recipe": (
          audio_encoder_quantization_recipe
          if audio_encoder_quantization_recipe is not None
          else quantization_recipe
      ),
      "embedder_quantization_recipe": (
          embedder_quantization_recipe
          if embedder_quantization_recipe is not None
          else quantization_recipe
      ),
      "cache_length": cache_length,
      "prefill_lengths": normalized_prefill,
      "delay_tokens": delay_tokens,
      "left_pad_tokens": left_pad_tokens,
      "right_pad_extra_tokens": right_pad_extra_tokens,
      "use_v2": effective_v2,
      "bundle_litert_lm": bundle_litert_lm_bool,
      "externalize_weights": externalize_weights_bool,
      "output_name": output_name,
  }
  if dry_run_bool:
    logging.info("Voxtral export dry-run plan: %s", json.dumps(plan, indent=2))
    return plan

  if not output_dir:
    raise ValueError("output_dir must be specified unless dry_run=True.")

  checkpoint_dir = checkpoint_utils.resolve_checkpoint_dir(
      model,
      allow_patterns=_HF_SNAPSHOT_PATTERNS,
      index_filenames=(_INDEX_FILE,),
      exclude_prefixes=("consolidated",),
  )
  config_dict = load_hf_config_dict(checkpoint_dir)
  exporter = VoxtralMini4BRealtime(
      checkpoint_dir=checkpoint_dir,
      config_dict=config_dict,
      use_random_weights=use_random_weights_bool,
  )
  result = exporter.export(
      output_dir=output_dir,
      quantization_recipe=quantization_recipe,
      audio_encoder_quantization_recipe=audio_encoder_quantization_recipe,
      embedder_quantization_recipe=embedder_quantization_recipe,
      cache_length=cache_length,
      prefill_lengths=normalized_prefill,
      delay_tokens=delay_tokens,
      left_pad_tokens=left_pad_tokens,
      right_pad_extra_tokens=right_pad_extra_tokens,
      use_v2=use_v2_bool,
      bundle_litert_lm=bundle_litert_lm_bool,
      externalize_weights=externalize_weights_bool,
      keep_temporary_files=keep_temporary_files_bool,
      output_name=output_name,
  )
  return dataclasses.asdict(result)
