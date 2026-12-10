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
"""CLI entrypoint for exporting `openbmb/VoxCPM1.5` to LiteRT / LiteRT-LM."""

from typing import Any

import fire
from litert_torch.generative.export_hf import export as lib

from models.openbmb.voxcpm.export import extension as _  # pylint: disable=unused-import


def export_voxcpm(
    model: str | None = None,
    *,
    model_path: str | None = None,
    **kwargs: Any,
) -> lib.ExportPlan:
  """Exports VoxCPM1.5 via `export_hf` (`--model` or `--model_path`)."""
  if model is not None and model_path is not None and model != model_path:
    raise ValueError(
        f'Conflicting --model ({model!r}) and --model_path ({model_path!r}).'
    )
  resolved_model = model if model is not None else model_path
  if not resolved_model:
    raise ValueError('Either --model or --model_path must be specified.')
  if 'bundle_litert_lm' in kwargs and 'pack_litertlm' not in kwargs:
    kwargs['pack_litertlm'] = kwargs['bundle_litert_lm']
  return lib.export(model=resolved_model, **kwargs)


def main(_=None) -> None:
  fire.Fire(export_voxcpm)


if __name__ == '__main__':
  main()
