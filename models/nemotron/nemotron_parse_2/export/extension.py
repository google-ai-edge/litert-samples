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
"""Out-of-tree `ModelExtension` for NVIDIA-Nemotron-Parse-2.0."""

from collections.abc import Mapping
import re
from typing import Any

from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import extension_utils

from models.nemotron.nemotron_parse_2.export import nemotron_parse_2 as nemotron_parse_2_lib

_NEMOTRON_PARSE_PATTERN = re.compile(r'nemotron[-_]?parse', re.IGNORECASE)


@extension_lib.register_model_extension()
class NemotronParse2Extension(extension_lib.ModelExtension):
  """Extension for `nvidia/NVIDIA-Nemotron-Parse-2.0` Any2Any document OCR."""

  model_types = (
      'nemotron_parse',
      'nemotron_parse_2',
      'nemotron-parse-2.0',
      'nemotron-parse-2',
      'nemotron_parse_2_0',
      'nemotron-parse',
      'nvidia/NVIDIA-Nemotron-Parse-2.0',
  )
  extra_kwargs_keys = nemotron_parse_2_lib.NEMOTRON_PARSE_2_EXTRA_KWARGS

  @classmethod
  def match_checkpoint(
      cls,
      model_path: str,
      task: Any = None,
      config_dict: Mapping[str, Any] | None = None,
  ) -> bool:
    """Matches Nemotron-Parse-2.0 checkpoints by config or repo/dir path."""
    return extension_utils.match_checkpoint_by_metadata(
        model_path,
        task=task,
        config_dict=config_dict,
        allowed_tasks=(extension_lib.ExportTask.ANY_TO_ANY,),
        model_types=('nemotron_parse',),
        architectures=('NemotronParseForConditionalGeneration',),
        path_pattern=_NEMOTRON_PARSE_PATTERN,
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
        export_kwargs={'quantization_recipe': 'dynamic_wi8_afp32'},
    )

  def get_any2any_model_cls(
      self, model_type: str
  ) -> type[nemotron_parse_2_lib.NemotronParse2]:
    """See base class."""
    del model_type
    return nemotron_parse_2_lib.NemotronParse2
