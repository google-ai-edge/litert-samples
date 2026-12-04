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
"""Out-of-tree `ModelExtension` for LiquidAI LFM2.5-Audio (`lfm2_audio`)."""

from collections.abc import Mapping
from typing import Any

from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import extension_utils

from models.lfm.lfm2_5_audio.export import lfm2_audio as lfm2_audio_lib


@extension_lib.register_model_extension()
class Lfm2AudioExtension(extension_lib.ModelExtension):
  """Extension for LiquidAI LFM2.5-Audio Any2Any multimodal models."""

  model_types = (
      'lfm2_audio',
      'lfm2-audio',
      'lfm2.5-audio-1.5b',
      'LFM2.5-Audio-1.5B',
  )
  extra_kwargs_keys = lfm2_audio_lib.LFM2_AUDIO_EXTRA_KWARGS

  @classmethod
  def match_checkpoint(
      cls,
      model_path: str,
      task: Any = None,
      config_dict: Mapping[str, Any] | None = None,
  ) -> bool:
    """Identifies LFM2.5-Audio checkpoints without top-level model_type."""
    if extension_utils.match_checkpoint_by_metadata(
        model_path,
        task=task,
        config_dict=config_dict,
        allowed_tasks=(extension_lib.ExportTask.ANY_TO_ANY,),
        architectures=('Lfm2AudioForConditionalGeneration',),
        path_substrings=('lfm2.5-audio', 'lfm2-audio', 'lfm2_audio'),
    ):
      return True
    task_name = getattr(task, 'value', task)
    if task_name not in (
        'auto',
        extension_lib.ExportTask.ANY_TO_ANY,
        extension_lib.ExportTask.ANY_TO_ANY.value,
    ):
      return False
    return bool(
        config_dict and 'lfm' in config_dict and 'depthformer' in config_dict
    )

  def get_export_defaults(
      self,
      config_dict: Mapping[str, Any],
      task: str | None = None,
      target: str = 'cpu_gpu',
  ) -> extension_lib.ExportDefaults:
    """See base class."""
    del config_dict, task, target
    return extension_lib.ExportDefaults(
        task=extension_lib.ExportTask.ANY_TO_ANY,
    )

  def get_any2any_model_cls(
      self, model_type: str
  ) -> type[lfm2_audio_lib.Lfm2Audio]:
    """See base class."""
    del model_type
    return lfm2_audio_lib.Lfm2Audio
