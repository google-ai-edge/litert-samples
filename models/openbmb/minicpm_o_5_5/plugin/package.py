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
"""Builds the Python package `litert-minicpm-o-5-5`.

Each system has its own wheel with the model program. It has the plugin for
LiteRT CLI and the `minicpm-o` command with the demos.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Mapping, Sequence
import hashlib
import json
import pathlib
import re
import stat
import zipfile

_NAME = 'litert_minicpm_o_5_5'
_PROGRAM = 'minicpm_o_5_5_stdio'
_ROOT = pathlib.Path(__file__).absolute().parents[1]
_DEMO_FOLDERS = ('chat', 'chrome_agent', 'omni_client', 'screen_assistant')
_EXAMPLES_RE = re.compile(r'[\w.]+\.openbmb\.minicpm_o_5_5\.examples\b')
_SYSTEMS = ('linux-x86_64', 'macos-arm64', 'windows-x86_64')


def _python_files() -> dict[str, bytes]:
  """Returns the Python files of the package."""
  sources = {
      name: _ROOT / 'plugin' / name for name in ('command.py', 'runner.py')
  }
  for folder in _DEMO_FOLDERS:
    for path in sorted((_ROOT / 'examples' / folder).glob('*.py')):
      if not path.name.endswith('_test.py'):
        sources[f'{folder}/{path.name}'] = path
  files = {f'{_NAME}/__init__.py': b''}
  for name, path in sources.items():
    text = _EXAMPLES_RE.sub(_NAME, path.read_text(encoding='utf-8'))
    files[f'{_NAME}/{name}'] = text.encode('utf-8')
  return files


def _wheel_tag(system: str, program: bytes) -> str:
  """Returns the platform tag of a wheel with this program."""
  if system == 'windows-x86_64':
    return 'win_amd64'
  if system == 'macos-arm64':
    return 'macosx_11_0_arm64'  # `--config=omni_macos` builds for macOS 11.
  versions = re.findall(rb'GLIBC_2\.(\d+)', program)
  return f'manylinux_2_{max(map(int, versions), default=17)}_x86_64'


def _write_wheel(
    path: pathlib.Path, files: Mapping[str, bytes], executable: str
) -> None:
  """Writes the files and their RECORD to a wheel."""
  with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as wheel:
    record = ''
    for name, data in files.items():
      digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
      record += f'{name},sha256={digest.decode().rstrip("=")},{len(data)}\n'
    record_name = next(n for n in files if n.endswith('/WHEEL'))[:-5] + 'RECORD'
    record += f'{record_name},,\n'
    for name, data in {**files, record_name: record.encode()}.items():
      # A fixed date, so that the same input gives the same wheel.
      info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
      info.compress_type = zipfile.ZIP_DEFLATED
      # Without S_IFREG, pip does not make the program executable.
      mode = stat.S_IFREG | (0o755 if name == executable else 0o644)
      info.external_attr = mode << 16
      wheel.writestr(info, data)


def build(
    system: str, program: pathlib.Path, version: str, output_dir: pathlib.Path
) -> pathlib.Path:
  """Builds the wheel for one system.

  Args:
    system: One of `linux-x86_64`, `macos-arm64` and `windows-x86_64`.
    program: The built `minicpm_o_5_5_stdio`. For Windows, `webgpu_dawn.dll` has
      to be in the same folder or in the runfiles.
    version: Version of the package.
    output_dir: Where to write the wheel.

  Returns:
    Path of the wheel.

  Raises:
    FileNotFoundError: If `webgpu_dawn.dll` is missing for Windows.
    ValueError: If the system is unknown.
  """
  if system not in _SYSTEMS:
    raise ValueError(f'{system!r} is not one of {", ".join(_SYSTEMS)}.')
  files = _python_files()
  executable = f'{_NAME}/bin/{_PROGRAM}'
  if system == 'windows-x86_64':
    executable += '.exe'
    program = program.with_suffix('.exe')
    # Bazel puts the DLL into the runfiles of the program.
    dll = 'webgpu_dawn.dll'
    paths = [program.parent / dll]
    paths += program.parent.glob(f'{program.name}.runfiles/**/{dll}')
    found = [path for path in paths if path.is_file()]
    if not found:
      raise FileNotFoundError(f'There is no {dll} next to {program}.')
    files[f'{_NAME}/bin/{dll}'] = found[0].read_bytes()
  data = program.read_bytes()
  files[executable] = data

  tag = f'py3-none-{_wheel_tag(system, data)}'
  info = f'{_NAME}-{version}.dist-info'
  files[f'{info}/METADATA'] = (
      'Metadata-Version: 2.1\n'
      f'Name: {_NAME.replace("_", "-")}\n'
      f'Version: {version}\n'
      'Summary: MiniCPM-o 5.5 on your own machine: demos, and a plugin for'
      ' LiteRT CLI.\n'
      'License: Apache-2.0\n'
      'Requires-Python: >=3.11\n'
      'Requires-Dist: absl-py\n'
      'Requires-Dist: huggingface_hub\n'
      # Has the shader compiler that the GPU needs.
      'Requires-Dist: litert-lm-api; sys_platform == "win32"\n'
  ).encode()
  files[f'{info}/WHEEL'] = (
      f'Wheel-Version: 1.0\nGenerator: {_NAME}\nRoot-Is-Purelib: false\n'
      f'Tag: {tag}\n'
  ).encode()
  files[f'{info}/entry_points.txt'] = (
      f'[console_scripts]\nminicpm-o = {_NAME}.command:main\n\n'
      f'[litert_cli.runners]\nminicpm-o-5.5 = {_NAME}.runner:MiniCpmO55Runner\n'
  ).encode()
  output_dir.mkdir(parents=True, exist_ok=True)
  path = output_dir / f'{_NAME}-{version}-{tag}.whl'
  _write_wheel(path, files, executable)
  return path


def write_index(
    wheels: Mapping[str, pathlib.Path], version: str, output_dir: pathlib.Path
) -> pathlib.Path:
  """Writes the index.json that `litert plugin install` reads."""
  packages = []
  for system, wheel in wheels.items():
    platform, arch = system.split('-')
    packages.append({
        'platform': platform,
        'arch': arch,
        'url': wheel.name,
        'sha256': hashlib.sha256(wheel.read_bytes()).hexdigest(),
    })
  index = {
      'schema': '0.1',
      'plugins': [{
          'id': 'minicpm-o-5.5',
          'version': version,
          'description': 'MiniCPM-o 5.5 for litert serve.',
          'packages': packages,
      }],
  }
  path = output_dir / 'index.json'
  path.write_text(json.dumps(index, indent=2) + '\n', encoding='utf-8')
  return path


def main(argv: Sequence[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output_dir', required=True, type=pathlib.Path)
  parser.add_argument('--version', default='0.1.0')
  parser.add_argument(
      '--program',
      action='append',
      required=True,
      metavar='SYSTEM=PATH',
      help=(
          'The minicpm_o_5_5_stdio of a system, such as macos-arm64=PATH. Can'
          f' be repeated. Systems: {", ".join(_SYSTEMS)}.'
      ),
  )
  args = parser.parse_args(argv)
  wheels = {}
  for item in args.program:
    system, _, path = item.partition('=')
    wheels[system] = build(
        system, pathlib.Path(path), args.version, args.output_dir
    )
    print(wheels[system])
  print(write_index(wheels, args.version, args.output_dir))


if __name__ == '__main__':
  main()
