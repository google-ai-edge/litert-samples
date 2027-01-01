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

import importlib.machinery
import pathlib
import sys
from unittest import mock

from absl.testing import absltest

from models.openbmb.minicpm_o_5_5.examples.omni_client import program


class DownloadModelTest(absltest.TestCase):

  def test_reports_a_failed_download(self):
    huggingface_hub = mock.Mock()
    huggingface_hub.hf_hub_download.side_effect = ValueError('no internet')
    with mock.patch.dict(sys.modules, huggingface_hub=huggingface_hub):
      with self.assertRaisesRegex(RuntimeError, 'no internet'):
        program.download_model()


class PrepareWindowsGpuTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.enter_context(mock.patch.object(sys, 'platform', 'win32'))
    root = pathlib.Path(self.create_tempdir().full_path)
    self.folder = root / 'bin'
    self.folder.mkdir()
    self.program = str(self.folder / 'minicpm_o_5_5_stdio.exe')
    self.litert_lm = root / 'litert_lm'
    self.litert_lm.mkdir()
    spec = importlib.machinery.ModuleSpec('litert_lm', None, is_package=True)
    spec.submodule_search_locations = [str(self.litert_lm)]
    self.find_spec = self.enter_context(
        mock.patch.object(program.importlib.util, 'find_spec', autospec=True)
    )
    self.find_spec.return_value = spec

  def test_copies_the_shader_compiler_of_litert_lm(self):
    (self.folder / 'webgpu_dawn.dll').write_bytes(b'dawn')
    for name in ('dxcompiler.dll', 'dxil.dll'):
      (self.litert_lm / name).write_bytes(name.encode())

    program.prepare_windows_gpu(self.program)

    for name in ('dxcompiler.dll', 'dxil.dll'):
      self.assertEqual(name.encode(), (self.folder / name).read_bytes())

  def test_says_how_to_get_a_missing_shader_compiler(self):
    (self.folder / 'webgpu_dawn.dll').write_bytes(b'dawn')
    for spec in (self.find_spec.return_value, None):
      with self.subTest(spec=spec):
        self.find_spec.return_value = spec
        with self.assertRaisesRegex(RuntimeError, 'pip install litert-lm-api'):
          program.prepare_windows_gpu(self.program)

  def test_finds_webgpu_in_a_bazel_build(self):
    runfiles = self.folder / 'minicpm_o_5_5_stdio.exe.runfiles' / 'dawn'
    runfiles.mkdir(parents=True)
    (runfiles / 'webgpu_dawn.dll').write_bytes(b'dawn')
    for name in ('dxcompiler.dll', 'dxil.dll'):
      (self.litert_lm / name).write_bytes(b'')

    program.prepare_windows_gpu(self.program)

    self.assertEqual(b'dawn', (self.folder / 'webgpu_dawn.dll').read_bytes())

  def test_needs_webgpu(self):
    with self.assertRaisesRegex(RuntimeError, 'webgpu_dawn.dll'):
      program.prepare_windows_gpu(self.program)

  def test_other_systems_need_nothing(self):
    with mock.patch.object(sys, 'platform', 'darwin'):
      program.prepare_windows_gpu(self.program)
    self.assertEmpty(list(self.folder.iterdir()))


if __name__ == '__main__':
  absltest.main()
