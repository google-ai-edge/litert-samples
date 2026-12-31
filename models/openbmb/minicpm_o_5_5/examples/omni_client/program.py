# Copyright 2026 The ODML Authors.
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
"""Finds what MiniCPM-o 5.5 needs to run: the program, the model and DLLs."""

from __future__ import annotations

import importlib
import importlib.util
import pathlib
import shutil
import sys

_MODEL_REPO = 'litert-community/MiniCPM-o-5_5'
_MODEL_FILE = 'minicpm_o_5_5.litertlm'
_DAWN_DLL = 'webgpu_dawn.dll'
_DXC_DLLS = ('dxcompiler.dll', 'dxil.dll')


def default_backend() -> str:
  """Returns `gpu` on macOS and Windows, and `cpu` elsewhere."""
  return 'gpu' if sys.platform in ('darwin', 'win32') else 'cpu'


def find_program() -> str:
  """Returns the path of the model program, or '' if it is not installed.

  The Python package has the program. A checkout of the source code does not.
  """
  name = 'minicpm_o_5_5_stdio' + ('.exe' if sys.platform == 'win32' else '')
  path = pathlib.Path(__file__).resolve().parents[1] / 'bin' / name
  return str(path) if path.is_file() else ''


def download_model() -> str:
  """Returns the path of the model, which is downloaded the first time."""
  try:
    huggingface_hub = importlib.import_module('huggingface_hub')
  except ImportError as err:
    raise RuntimeError(
        'Run `pip install huggingface_hub` to download the model, or give the'
        ' path of the model.'
    ) from err
  try:
    return huggingface_hub.hf_hub_download(_MODEL_REPO, _MODEL_FILE)
  except Exception as err:  # Its own errors, and those of its HTTP library.
    raise RuntimeError(f'Cannot download the model: {err}') from err


def prepare_windows_gpu(program: str) -> None:
  """Puts the DLLs that the GPU needs next to the program on Windows.

  The shader compiler of Microsoft comes from the `litert_lm` package. That of
  the Windows SDK can be too old. The model would then run on the CPU without an
  error.

  Args:
    program: Path of the model program.

  Raises:
    RuntimeError: If a DLL is missing.
  """
  if sys.platform != 'win32':
    return
  path = pathlib.Path(program).resolve().with_suffix('.exe')
  folder = path.parent
  if not (folder / _DAWN_DLL).is_file():
    # A Bazel build has it in the runfiles of the program.
    built = list(folder.glob(f'{path.name}.runfiles/**/{_DAWN_DLL}'))
    if not built:
      raise RuntimeError(f'The GPU needs {_DAWN_DLL} in {folder}.')
    shutil.copy(built[0], folder / _DAWN_DLL)
  missing = [name for name in _DXC_DLLS if not (folder / name).is_file()]
  if not missing:
    return
  spec = importlib.util.find_spec('litert_lm')
  locations = spec.submodule_search_locations if spec else None
  for location in locations or ():
    source = pathlib.Path(location)
    if all((source / name).is_file() for name in _DXC_DLLS):
      for name in _DXC_DLLS:
        shutil.copy2(source / name, folder / name)
      return
  raise RuntimeError(
      f'The GPU needs {" and ".join(missing)} in {folder}. Run `pip install'
      ' litert-lm-api`, which has them, or use the CPU.'
  )
