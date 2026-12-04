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
"""Out-of-tree `ModelExtension` for mistralai/Voxtral-Mini-4B-Realtime-2602."""

from collections.abc import Mapping
from typing import Any

from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import extension_utils

from models.voxtral.voxtral_mini_4b_realtime.export import voxtral_mini_4b_realtime as voxtral_lib


@extension_lib.register_model_extension()
class VoxtralMini4BRealtimeExtension(extension_lib.ModelExtension):
  """Extension registering Voxtral-Mini-4B-Realtime-2602 metadata & defaults."""

  model_types = (
      "voxtral_realtime",
      "voxtral-mini-4b-realtime-2602",
      "voxtral_mini_4b_realtime",
      "voxtral-realtime",
  )
  extra_kwargs_keys = voxtral_lib.VOXTRAL_EXTRA_KWARGS

  @classmethod
  def match_checkpoint(
      cls,
      model_path: str,
      task: Any = None,
      config_dict: Mapping[str, Any] | None = None,
  ) -> bool:
    """Identifies Voxtral Realtime checkpoints from config or repo/path name."""
    return extension_utils.match_checkpoint_by_metadata(
        model_path,
        task=task,
        config_dict=config_dict,
        allowed_tasks=(
            None,
            extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
        ),
        model_types=("voxtral_realtime",),
        architectures=("VoxtralRealtimeForConditionalGeneration",),
        path_substrings=(
            "voxtral-mini-4b-realtime",
            "voxtral_mini_4b_realtime",
            "voxtral-realtime",
            "voxtral_realtime",
        ),
    )

  def get_export_defaults(
      self,
      config_dict: Mapping[str, Any],
      task: str | None = None,
      target: str = "cpu_gpu",
  ) -> extension_lib.ExportDefaults:
    """See base class."""
    del config_dict, task, target
    return extension_lib.ExportDefaults(
        task=extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
        export_kwargs={
            "quantization_recipe": voxtral_lib.DEFAULT_QUANTIZATION_RECIPE,
        },
    )
