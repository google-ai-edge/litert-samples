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
"""Out-of-tree `ModelExtension` for OpenBMB VoxCPM1.5 (`voxcpm`)."""

from collections.abc import Mapping
from typing import Any

from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import extension_utils

from models.openbmb.voxcpm.export import voxcpm as voxcpm_lib


@extension_lib.register_model_extension()
class VoxCpmExtension(extension_lib.ModelExtension):
  """Extension for OpenBMB VoxCPM1.5 text-to-speech checkpoints."""

  model_types = (
      'voxcpm',
      'voxcpm-1.5',
      'voxcpm1.5',
      'voxcpm_1.5',
  )
  extra_kwargs_keys = voxcpm_lib.VOXCPM_EXTRA_KWARGS

  @classmethod
  def match_checkpoint(
      cls,
      model_path: str,
      task: Any = None,
      config_dict: Mapping[str, Any] | None = None,
  ) -> bool:
    """Identifies VoxCPM checkpoints whose `config.json` omits `model_type`."""
    if config_dict:
      arch = str(config_dict.get('architecture', '')).lower()
      model_type = str(config_dict.get('model_type', '')).lower()
      architectures = [
          str(a).lower() for a in config_dict.get('architectures') or ()
      ]
      if (
          'voxcpm2' in arch
          or 'voxcpm2' in model_type
          or any('voxcpm2' in a for a in architectures)
      ):
        return False
    lowered_path = (model_path or '').lower()
    if any(tok in lowered_path for tok in ('voxcpm2', 'voxcpm-2', 'voxcpm_2')):
      return False

    if extension_utils.match_checkpoint_by_metadata(
        model_path,
        task=task,
        config_dict=config_dict,
        allowed_tasks=(extension_lib.ExportTask.TEXT_TO_SPEECH,),
        model_types=cls.model_types,
        path_substrings=('voxcpm',),
    ):
      return True

    task_name = getattr(task, 'value', task)
    if task_name not in (
        'auto',
        extension_lib.ExportTask.TEXT_TO_SPEECH,
        extension_lib.ExportTask.TEXT_TO_SPEECH.value,
    ):
      return False
    if config_dict:
      arch = str(config_dict.get('architecture', '')).lower()
      model_type = str(config_dict.get('model_type', '')).lower()
      architectures = [
          str(a).lower() for a in config_dict.get('architectures') or ()
      ]
      if (
          arch in cls.model_types
          or model_type in cls.model_types
          or any(
              a in cls.model_types or a.startswith('voxcpm1')
              for a in architectures
          )
          or (
              'lm_config' in config_dict
              and 'dit_config' in config_dict
              and 'audio_vae_config' in config_dict
          )
      ):
        return True
    return False

  @classmethod
  def is_matching_tts_checkpoint(
      cls, config_dict: Mapping[str, Any], model_path: str
  ) -> bool:
    """Identifies VoxCPM TTS checkpoints lacking `config.model_type`."""
    return cls.match_checkpoint(
        model_path,
        task=extension_lib.ExportTask.TEXT_TO_SPEECH,
        config_dict=config_dict,
    )

  def get_export_defaults(
      self,
      config_dict: Mapping[str, Any],
      task: str | None = None,
      target: str = 'cpu_gpu',
  ) -> extension_lib.ExportDefaults:
    """Returns recommended TTS export defaults for VoxCPM1.5."""
    del config_dict, task, target
    return extension_lib.ExportDefaults(
        task=extension_lib.ExportTask.TEXT_TO_SPEECH,
        export_kwargs={
            'quantization_recipe': 'dynamic_wi8_afp32',
            'cache_length': 512,
            'prefill_lengths': [64],
            'pack_litertlm': True,
        },
    )

  def get_tts_model_cls(self, model_type: str) -> type[voxcpm_lib.VoxCpm]:
    """Returns `VoxCpm` TTS model exporter class."""
    del model_type
    return voxcpm_lib.VoxCpm
