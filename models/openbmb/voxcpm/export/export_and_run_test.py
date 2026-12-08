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
"""Cross-language exporter-to-C++-runner E2E tests for OpenBMB VoxCPM1.5."""

import os

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext import omni_testing

from models.openbmb.voxcpm.export import test_fixtures


def _runfiles_path(rel_path: str) -> str:
  """Resolves a workspace-relative data dependency path inside TEST_SRCDIR."""
  srcdir = os.environ.get('TEST_SRCDIR') or absltest.TEST_SRCDIR.value
  return os.path.join(srcdir, os.environ.get('TEST_WORKSPACE', 'litert'), rel_path)


class ExportAndRunEndToEndTest(absltest.TestCase):
  """Real subprocess tests for `:export_main` and `:voxcpm_runner`."""

  def setUp(self):
    super().setUp()
    self.export_main_bin = _runfiles_path(
        'models/openbmb/voxcpm/export/export_main'
    )
    self.runner_bin = _runfiles_path(
        'models/openbmb/voxcpm/runner/voxcpm_runner'
    )
    self.assertTrue(os.path.exists(self.export_main_bin))
    self.assertTrue(os.path.exists(self.runner_bin))

  def test_export_main_cli_dry_run(self):
    ckpt_dir = os.path.join(self.create_tempdir().full_path, 'ckpt')
    test_fixtures.write_tiny_voxcpm_checkpoint(ckpt_dir, for_e2e=True)
    proc = omni_testing.run_omni_runner(
        self.export_main_bin,
        [f'--model_path={ckpt_dir}', '--dry_run=True'],
    )
    combined = f'{proc.stdout}\n{proc.stderr}'
    self.assertEqual(proc.returncode, 0, combined)
    self.assertIn('voxcpm', combined)
    self.assertIn('text_to_speech', combined)

  def test_export_main_to_cpp_runner_english_and_chinese_end_to_end(self):
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    out_dir = os.path.join(tmpdir, 'exported')
    test_fixtures.write_tiny_voxcpm_checkpoint(ckpt_dir, for_e2e=True)

    export_proc = omni_testing.run_omni_runner(
        self.export_main_bin,
        [
            f'--model_path={ckpt_dir}',
            f'--output_dir={out_dir}',
            '--quantization_recipe=dynamic_wi8_afp32',
            '--vae_quantization_recipe=none',
            '--max_cache_length=32',
            '--prefill_chunk_size=4',
            '--audio_start_token_id=15',
            '--min_patches=2',
            '--max_patches=6',
            '--cfm_num_timesteps=2',
            '--vae_overlap_frames=21',
            '--vae_chunk_frames=32',
            '--vae_short_chunk_frames=12',
        ],
    )
    self.assertEqual(
        export_proc.returncode,
        0,
        f'{export_proc.stdout}\n{export_proc.stderr}',
    )
    litertlm_path = os.path.join(out_dir, 'voxcpm-1.5.litertlm')
    self.assertTrue(os.path.isfile(litertlm_path))

    for name, text, lang in (
        ('out_en.wav', 'Hello world', 'en-US'),
        ('out_zh.wav', '你好世界', 'zh-CN'),
    ):
      wav_path = os.path.join(tmpdir, name)
      proc = omni_testing.run_omni_runner(
          self.runner_bin,
          [
              f'--model_path={litertlm_path}',
              f'--text={text}',
              f'--language={lang}',
              '--num_threads=1',
              '--cache_dir=:nocache',
              f'--output_path={wav_path}',
          ],
      )
      self.assertEqual(proc.returncode, 0, f'{proc.stdout}\n{proc.stderr}')
      self.assertIn('@ 44100 Hz', proc.stdout)
      omni_testing.assert_valid_non_zero_wav(
          wav_path, expected_sample_rate_hz=44100
      )


if __name__ == '__main__':
  absltest.main()
