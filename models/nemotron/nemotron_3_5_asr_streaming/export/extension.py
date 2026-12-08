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
"""Out-of-tree `ModelExtension` for `nvidia/nemotron-3.5-asr-streaming-0.6b`."""

from collections.abc import Mapping
from typing import Any

from litert_torch.generative.export_hf import export as export_hf_export
from litert_torch.generative.export_hf import export_pipeline
from litert_torch.generative.export_hf.core import export_utils
from litert_torch.generative.export_hf.core import exportable_module_config
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import extension_utils

from models.nemotron.nemotron_3_5_asr_streaming.export import nemotron_3_5_asr_streaming as nemotron_lib


@extension_lib.register_model_extension()
class Nemotron35AsrStreamingExtension(extension_lib.ModelExtension):
  """Extension for NVIDIA Nemotron-3.5-ASR-Streaming cache-aware RNN-T ASR."""

  model_types = (
      'nemotron3_5_asr',
      'nemotron-3.5-asr-streaming-0.6b',
      'nemotron_3_5_asr_streaming',
  )
  extra_kwargs_keys = nemotron_lib.NEMOTRON_ASR_EXTRA_KWARGS

  @classmethod
  def match_checkpoint(
      cls,
      model_path: str,
      task: Any = None,
      config_dict: Mapping[str, Any] | None = None,
  ) -> bool:
    """Identifies Nemotron-3.5-ASR-Streaming checkpoints by config or path."""
    return extension_utils.match_checkpoint_by_metadata(
        model_path,
        task=task,
        config_dict=config_dict,
        allowed_tasks=(
            None,
            extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
        ),
        model_types=('nemotron3_5_asr',),
        architectures=('Nemotron3_5AsrForRNNT',),
        path_substrings=(
            'nemotron-3.5-asr-streaming',
            'nemotron_3_5_asr_streaming',
            'nemotron3_5_asr',
        ),
    )

  def get_export_defaults(
      self,
      config_dict: Mapping[str, Any],
      task: str | None = None,
      target: str = 'cpu_gpu',
  ) -> extension_lib.ExportDefaults:
    """Returns recommended task and INT8 weight-quantization defaults."""
    del config_dict, task, target
    return extension_lib.ExportDefaults(
        task=extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
        export_kwargs={
            'quantization_recipe': 'dynamic_wi8_afp32',
        },
    )

  def get_speech_model_cls(
      self, model_type: str
  ) -> type[nemotron_lib.Nemotron35AsrStreaming]:
    """See base class."""
    del model_type
    return nemotron_lib.Nemotron35AsrStreaming


def export(
    model: str,
    output_dir: str | None = None,
    *,
    task: exportable_module_config.ExportTask | str | None = (
        export_hf_export.TASK_AUTO
    ),
    target: str | None = None,
    keep_temporary_files: bool = False,
    dry_run: bool = False,
    quantization_recipe: str | None = None,
    bundle_litert_lm: bool = True,
    num_lookahead_tokens: int | None = None,
    experimental_lightweight_conversion: bool | None = None,
    experimental_use_mixed_precision: bool | None = None,
    **kwargs: Any,
) -> export_hf_export.ExportPlan:
  """Exports a Nemotron-3.5-ASR-Streaming checkpoint to `.litertlm` / `.tflite`.

  Resolves defaults through `export_hf`'s `ModelExtension` registry and executes
  `export_nemotron_asr_models` -> `export_lib.export_tokenizer` ->
  `litert_lm_builder.package_model` via `export_pipeline`.

  Args:
    model: HuggingFace repo ID or local checkpoint directory.
    output_dir: Directory where `model.litertlm` (or `asr_model*.tflite`) is
      written. Required when `dry_run=False`.
    task: Export task (defaults to `'auto'`, resolving to
      `'automatic_speech_recognition'`).
    target: Hardware target preset (defaults to `'cpu_gpu'`).
    keep_temporary_files: Whether to preserve intermediate `.tflite` / `.pb` /
      `tokenizer.json` files in `output_dir`.
    dry_run: When `True`, resolves and returns the `ExportPlan` without loading
      weights or creating `output_dir`.
    quantization_recipe: Optional quantization recipe override (defaults to
      `'dynamic_wi8_afp32'` via `Nemotron35AsrStreamingExtension`; pass `'none'`
      for FP32).
    bundle_litert_lm: Whether to package into `model.litertlm` (default `True`).
    num_lookahead_tokens: Optional right lookahead frames override (`r` in `{3,
      0, 6, 13}`; defaults to checkpoint `default_num_lookahead_tokens`).
    experimental_lightweight_conversion: Optional `litert_torch` converter flag.
    experimental_use_mixed_precision: Optional mixed-precision pass flag.
    **kwargs: Additional `ExportableModuleConfig` keyword overrides.

  Returns:
    Resolved `ExportPlan` with `artifacts` populated when `dry_run=False`.

  Raises:
    ValueError: If `output_dir` is omitted when `dry_run=False`.
  """
  plan_kwargs: dict[str, Any] = dict(kwargs)
  if quantization_recipe is not None:
    plan_kwargs['quantization_recipe'] = quantization_recipe
  if num_lookahead_tokens is not None:
    plan_kwargs['num_lookahead_tokens'] = export_utils.parse_int_flag(
        num_lookahead_tokens, flag_name='num_lookahead_tokens', min_value=0
    )
  if experimental_lightweight_conversion is not None:
    plan_kwargs['experimental_lightweight_conversion'] = (
        experimental_lightweight_conversion
    )
  if experimental_use_mixed_precision is not None:
    plan_kwargs['experimental_use_mixed_precision'] = (
        experimental_use_mixed_precision
    )

  return export_pipeline.run_custom_export_pipeline(
      model,
      output_dir,
      [nemotron_lib.export_nemotron_asr_models],
      task=task,
      target=target,
      keep_temporary_files=keep_temporary_files,
      dry_run=dry_run,
      bundle_litert_lm=bundle_litert_lm,
      include_tokenizer_and_package=True,
      **plan_kwargs,
  )
