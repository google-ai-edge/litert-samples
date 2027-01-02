# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Out-of-tree litert-torch `ModelExtension` for LiquidAI/LFM2.5 on the CPU.

The stock (non-split-cache) export with litert-torch's built-in `lfm2` patches
and the NPU extension's `build_llm_metadata`, so the CPU and NPU bundles share
their stop token and chat template. build_lfm2_5.py puts this folder on
`PYTHONPATH`, which the import below needs.
"""

import contextlib

from litert_torch.generative.export_hf.model_ext import extension
import lfm2_5_npu_extension


@extension.register_model_extension()
class Lfm25CpuExtension(lfm2_5_npu_extension.Lfm25NpuExtension):
  """LFM2.5 int8 export for the CPU, without the NPU model changes."""

  def get_export_defaults(self, config_dict, task=None, target='cpu_gpu'):
    del config_dict, task, target
    return extension.ExportDefaults(
        task=extension.ExportTask.TEXT_GENERATION,
        export_kwargs={
            'quantization_recipe': 'dynamic_wi8_afp32',
            'use_jinja_template': True,
            'apply_gpu_composites': False,
            'use_rope_composite': False,
        },
    )

  def patch_model(self, model, export_config):
    del model, export_config
    return contextlib.nullcontext()
