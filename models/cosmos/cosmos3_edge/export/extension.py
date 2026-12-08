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
"""Out-of-tree `ModelExtension` for NVIDIA Cosmos3-Edge (`cosmos3_edge`)."""

from collections.abc import Mapping
import re
from typing import Any

from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import extension_utils

from models.cosmos.cosmos3_edge.export import cosmos3_edge as cosmos3_edge_lib

_COSMOS3_EDGE_PATTERN = re.compile(r'cosmos[-_]?3[-_]?edge', re.IGNORECASE)


@extension_lib.register_model_extension()
class Cosmos3EdgeExtension(extension_lib.ModelExtension):
  """Extension for NVIDIA Cosmos3-Edge unified MoT Any2Any checkpoints."""

  model_types = (
      'cosmos3_edge',
      'cosmos3-edge',
      'Cosmos3-Edge',
      'nvidia/Cosmos3-Edge',
      'nvidia/cosmos3-edge',
  )
  extra_kwargs_keys = cosmos3_edge_lib.COSMOS3_EDGE_EXTRA_KWARGS

  @classmethod
  def match_checkpoint(
      cls,
      model_path: str,
      task: Any = None,
      config_dict: Mapping[str, Any] | None = None,
  ) -> bool:
    """Matches Cosmos3-Edge checkpoints by config metadata or model path."""
    return extension_utils.match_checkpoint_by_metadata(
        model_path,
        task=task,
        config_dict=config_dict,
        allowed_tasks=(extension_lib.ExportTask.ANY_TO_ANY,),
        model_types=('cosmos3_edge',),
        architectures=('Cosmos3EdgeForConditionalGeneration',),
        class_names=('Cosmos3OmniPipeline', 'Cosmos3OmniTransformer'),
        path_pattern=_COSMOS3_EDGE_PATTERN,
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
        export_kwargs={
            'export_vision_encoder': True,
            'externalize_weights': False,
            'quantization_recipe': 'dynamic_wi4b32_afp32',
        },
    )

  def get_any2any_model_cls(
      self, model_type: str
  ) -> type[cosmos3_edge_lib.Cosmos3Edge]:
    """See base class."""
    del model_type
    return cosmos3_edge_lib.Cosmos3Edge
