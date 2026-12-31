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

import pathlib
from unittest import mock

from absl import app
from absl.testing import absltest
from absl.testing import flagsaver

from models.openbmb.minicpm_o_5_5.examples.omni_client import backend_flags
from models.openbmb.minicpm_o_5_5.examples.omni_client import backends
from models.openbmb.minicpm_o_5_5.examples.omni_client import program


class BackendFlagsTest(absltest.TestCase):

  @flagsaver.flagsaver(program='/bin/stdio', model_path='/model.litertlm')
  def test_starts_the_program_by_default(self):
    self.assertIsInstance(
        backend_flags.create_backend(system_prompt='Hi'), backends.LocalBackend
    )

  @flagsaver.flagsaver(base_url='http://127.0.0.1:8000')
  def test_base_url_selects_the_server(self):
    self.assertIsInstance(
        backend_flags.create_backend(system_prompt='Hi'), backends.ServerBackend
    )

  @flagsaver.flagsaver(model_path='/model.litertlm')
  def test_needs_a_program_or_a_server(self):
    with self.assertRaisesRegex(app.UsageError, '--base_url'):
      backend_flags.create_backend(system_prompt='Hi')

  @flagsaver.flagsaver
  def test_uses_the_program_of_the_package_and_downloads_the_model(self):
    find_program = self.enter_context(
        mock.patch.object(program, 'find_program', autospec=True)
    )
    find_program.return_value = '/package/bin/stdio'
    download_model = self.enter_context(
        mock.patch.object(program, 'download_model', autospec=True)
    )
    download_model.return_value = '/cache/model.litertlm'
    local_backend = self.enter_context(
        mock.patch.object(backends, 'LocalBackend', autospec=True)
    )

    backend_flags.create_backend(system_prompt='Hi')

    self.assertEqual(
        ('/package/bin/stdio', '/cache/model.litertlm'),
        local_backend.call_args.args,
    )

  def test_default_gpu_cache_dir_per_platform(self):
    tmp_home = pathlib.Path(self.create_tempdir().full_path)
    mac_dir = backend_flags.default_gpu_cache_dir(
        platform='darwin', home=tmp_home
    )
    self.assertEqual(
        mac_dir,
        str(tmp_home / 'Library' / 'Caches' / 'minicpm_o_5_5_gpu_cache'),
    )
    self.assertTrue(pathlib.Path(mac_dir).is_dir())

    xdg_dir = tmp_home / 'xdg'
    linux_dir = backend_flags.default_gpu_cache_dir(
        platform='linux', env={'XDG_CACHE_HOME': str(xdg_dir)}, home=tmp_home
    )
    self.assertEqual(linux_dir, str(xdg_dir / 'minicpm_o_5_5_gpu_cache'))
    self.assertTrue(pathlib.Path(linux_dir).is_dir())

    self.assertEqual(
        backend_flags.default_gpu_cache_dir(platform='win32', home=tmp_home),
        '',
    )


if __name__ == '__main__':
  absltest.main()
