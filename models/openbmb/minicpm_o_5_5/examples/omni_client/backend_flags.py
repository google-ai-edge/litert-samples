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
"""Flags of all demos that say where the model runs.

A demo starts `minicpm_o_5_5_stdio` itself unless `--base_url` is set. Then it
uses that server, such as `litert serve`.
"""

from __future__ import annotations

from collections.abc import Mapping
import os
import pathlib
import sys

from absl import app
from absl import flags

from models.openbmb.minicpm_o_5_5.examples.omni_client import backends
from models.openbmb.minicpm_o_5_5.examples.omni_client import program

_PROGRAM = flags.DEFINE_string(
    'program',
    default='',
    help=(
        'Path to minicpm_o_5_5_stdio, which runs the model. The Python package'
        ' has one.'
    ),
)
_MODEL_PATH = flags.DEFINE_string(
    'model_path',
    default='',
    help=(
        'Path to the MiniCPM-o 5.5 .litertlm file. By default, it is downloaded'
        ' from Hugging Face (20.7 GB).'
    ),
)
_BACKEND = flags.DEFINE_enum(
    'backend',
    default=program.default_backend(),
    enum_values=['cpu', 'gpu'],
    help='Where --program runs the model.',
)
_CACHE_DIR = flags.DEFINE_string(
    'cache_dir',
    default='',
    help=(
        'Where --program keeps compiled models (or :nocache). For the GPU, the'
        ' default is a cache directory of the user on macOS and Linux.'
    ),
)
_BASE_URL = flags.DEFINE_string(
    'base_url',
    default='',
    help=(
        'Uses this server, such as http://127.0.0.1:8000 of `litert serve`,'
        ' instead of --program.'
    ),
)
_MODEL_NAME = flags.DEFINE_string(
    'model_name',
    default='minicpm-o-5.5',
    help='Name of the model on the server at --base_url.',
)
_API_KEY = flags.DEFINE_string(
    'api_key',
    default='',
    help='Optional bearer token for the server at --base_url.',
)


def default_gpu_cache_dir(
    *,
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    home: pathlib.Path | None = None,
) -> str:
  """Returns a per-user cache directory for GPU shaders on macOS and Linux.

  Args:
    platform: Platform name (defaults to `sys.platform`).
    env: Environment variables (defaults to `os.environ`).
    home: Home directory (defaults to `pathlib.Path.home()`).

  Returns:
    Path to the created cache directory, or an empty string on Windows or if
    creating the directory fails.
  """
  plat = sys.platform if platform is None else platform
  if plat == 'win32':
    return ''
  home_dir = pathlib.Path.home() if home is None else home
  if plat == 'darwin':
    base = home_dir / 'Library' / 'Caches'
  else:
    environ = os.environ if env is None else env
    xdg_cache = environ.get('XDG_CACHE_HOME', '')
    base = pathlib.Path(xdg_cache) if xdg_cache else home_dir / '.cache'
  cache_dir = base / 'minicpm_o_5_5_gpu_cache'
  try:
    cache_dir.mkdir(parents=True, exist_ok=True)
  except OSError:
    return ''
  return str(cache_dir)


def create_backend(
    *,
    system_prompt: str,
    max_new_tokens: int = 256,
) -> backends.OmniBackend:
  """Creates the backend that the flags ask for.

  Args:
    system_prompt: System prompt of each turn.
    max_new_tokens: Maximum number of text tokens per answer.

  Returns:
    The backend. The caller has to close it.
  """
  if _BASE_URL.value:
    return backends.ServerBackend(
        _BASE_URL.value,
        _MODEL_NAME.value,
        api_key=_API_KEY.value,
        max_new_tokens=max_new_tokens,
        system_prompt=system_prompt,
    )
  program_path = _PROGRAM.value or program.find_program()
  if not program_path:
    raise app.UsageError(
        'Set --program to run the model here, or --base_url to use a server.'
    )
  cache_dir = _CACHE_DIR.value
  if _BACKEND.value == 'gpu':
    program.prepare_windows_gpu(program_path)
    cache_dir = cache_dir or default_gpu_cache_dir()
  return backends.LocalBackend(
      program_path,
      _MODEL_PATH.value or program.download_model(),
      backend=_BACKEND.value,
      cache_dir=cache_dir,
      max_new_tokens=max_new_tokens,
      system_prompt=system_prompt,
  )
