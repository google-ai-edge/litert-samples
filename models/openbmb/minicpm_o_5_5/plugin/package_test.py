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
from __future__ import annotations

import importlib
import importlib.util
import json
import pathlib
import sys
from unittest import mock
import zipfile

from absl.testing import absltest

from models.openbmb.minicpm_o_5_5.plugin import package


class PackageTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(self.create_tempdir().full_path)
    self.program = self.dir / 'minicpm_o_5_5_stdio'
    self.program.write_bytes(b'program GLIBC_2.17 GLIBC_2.31 GLIBC_2.4')

  def test_wheel_has_the_program_the_plugin_and_the_demos(self):
    wheel = package.build('linux-x86_64', self.program, '0.1.0', self.dir)

    self.assertEqual(
        'litert_minicpm_o_5_5-0.1.0-py3-none-manylinux_2_31_x86_64.whl',
        wheel.name,
    )
    with zipfile.ZipFile(wheel) as z:
      program = z.getinfo('litert_minicpm_o_5_5/bin/minicpm_o_5_5_stdio')
      self.assertEqual(0o100755, program.external_attr >> 16)
      names = z.namelist()
      for name in ('runner.py', 'command.py', 'chat/chat.py'):
        self.assertIn(f'litert_minicpm_o_5_5/{name}', names)
      self.assertFalse([n for n in names if n.endswith('_test.py')])
      for name in names:
        if name.endswith('.py'):
          text = z.read(name).decode('utf-8')
          self.assertNotIn('.openbmb.', text)

  def test_installed_command_finds_its_demos(self):
    wheel = package.build('linux-x86_64', self.program, '0.1.0', self.dir)
    with zipfile.ZipFile(wheel) as z:
      z.extractall(self.dir / 'site')
    self.enter_context(
        mock.patch.object(sys, 'path', [str(self.dir / 'site'), *sys.path])
    )

    command = importlib.import_module('litert_minicpm_o_5_5.command')
    self.enter_context(mock.patch.object(sys, 'argv', ['minicpm-o']))
    with self.assertRaisesRegex(SystemExit, 'minicpm-o chat'):
      command.main()
    for name, _ in command._DEMOS.values():
      self.assertIsNotNone(importlib.util.find_spec(name), name)
    importlib.import_module('litert_minicpm_o_5_5.chat.chat')

  def test_windows_wheel_has_webgpu(self):
    self.program.with_suffix('.exe').write_bytes(b'program')
    runfiles = self.dir / 'minicpm_o_5_5_stdio.exe.runfiles' / 'dawn'
    runfiles.mkdir(parents=True)
    (runfiles / 'webgpu_dawn.dll').write_bytes(b'dawn')

    wheel = package.build('windows-x86_64', self.program, '0.1.0', self.dir)

    self.assertEndsWith(wheel.name, '-win_amd64.whl')
    with zipfile.ZipFile(wheel) as z:
      self.assertContainsSubset(
          (
              'litert_minicpm_o_5_5/bin/minicpm_o_5_5_stdio.exe',
              'litert_minicpm_o_5_5/bin/webgpu_dawn.dll',
          ),
          z.namelist(),
      )

  def test_windows_wheel_needs_webgpu(self):
    self.program.with_suffix('.exe').write_bytes(b'program')
    with self.assertRaisesRegex(FileNotFoundError, 'webgpu_dawn.dll'):
      package.build('windows-x86_64', self.program, '0.1.0', self.dir)

  def test_index_lists_the_wheel_of_each_system(self):
    package.main([
        f'--output_dir={self.dir / "out"}',
        f'--program=linux-x86_64={self.program}',
        f'--program=macos-arm64={self.program}',
    ])

    index = json.loads((self.dir / 'out' / 'index.json').read_text())
    packages = index['plugins'][0]['packages']
    self.assertEqual(
        [('linux', 'x86_64'), ('macos', 'arm64')],
        [(p['platform'], p['arch']) for p in packages],
    )
    for p in packages:
      self.assertTrue((self.dir / 'out' / p['url']).is_file())

  def test_rejects_an_unknown_system(self):
    with self.assertRaisesRegex(ValueError, 'macos-x86_64'):
      package.build('macos-x86_64', self.program, '0.1.0', self.dir)


if __name__ == '__main__':
  absltest.main()
