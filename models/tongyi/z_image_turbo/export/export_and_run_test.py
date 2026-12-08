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
"""Cross-language CLI and exporter-to-C++-runner E2E tests for Z-Image-Turbo."""

import os
import shutil

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext import omni_testing

from models.tongyi.z_image_turbo.export import test_fixtures


def _runfiles_path(rel_path: str) -> str:
  """Resolves a workspace-relative data dependency path inside TEST_SRCDIR."""
  srcdir = os.environ.get('TEST_SRCDIR') or absltest.TEST_SRCDIR.value
  return os.path.join(srcdir, os.environ.get('TEST_WORKSPACE', 'litert'), rel_path)


class ExportAndRunEndToEndTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.export_main_bin = _runfiles_path(
        'models/tongyi/z_image_turbo/export/'
        'export_main'
    )
    self.runner_bin = _runfiles_path(
        'models/tongyi/z_image_turbo/runner/'
        'z_image_turbo_runner'
    )
    self.assertTrue(
        os.path.exists(self.export_main_bin),
        f'Missing export_main binary at {self.export_main_bin}',
    )
    self.assertTrue(
        os.path.exists(self.runner_bin),
        f'Missing z_image_turbo_runner binary at {self.runner_bin}',
    )

  def test_export_main_cli_dry_run(self):
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    test_fixtures.write_split_checkpoint(ckpt_dir, deterministic_e2e=True)

    proc = omni_testing.run_omni_runner(
        self.export_main_bin,
        [f'--model={ckpt_dir}', '--dry_run=True'],
    )
    combined = f'{proc.stdout}\n{proc.stderr}'
    self.assertEqual(
        proc.returncode,
        0,
        f'export_main --dry_run failed (rc={proc.returncode}):\n{combined}',
    )
    self.assertIn('ZImagePipeline', combined)
    self.assertIn('text_to_image', combined)

  def test_export_main_to_cpp_runner_end_to_end(self):
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    out_dir = os.path.join(tmpdir, 'exported')
    test_fixtures.write_split_checkpoint(ckpt_dir, deterministic_e2e=True)

    # 1. Run Python `:export_main` CLI binary to emit `model.litertlm`.
    export_proc = omni_testing.run_omni_runner(
        self.export_main_bin,
        [
            f'--model={ckpt_dir}',
            f'--output_dir={out_dir}',
            '--task=auto',
            '--quantization_recipe=none',
            '--use_random_weights=False',
            '--bundle_litert_lm=True',
            '--t2i_output_image_size=32',
            '--max_seq_len=16',
        ],
    )
    self.assertEqual(
        export_proc.returncode,
        0,
        f'export_main failed (rc={export_proc.returncode}):\n'
        f'STDOUT:\n{export_proc.stdout}\nSTDERR:\n{export_proc.stderr}',
    )
    litertlm_path = os.path.join(out_dir, 'model.litertlm')
    self.assertTrue(os.path.exists(litertlm_path))

    # 2. Run C++ `:z_image_turbo_runner` with explicit `--model_name`.
    out_png = os.path.join(tmpdir, 'out_explicit.png')
    run_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            '--model_name=z-image-turbo',
            f'--model_path={litertlm_path}',
            '--text=a red fox in snow',
            '--steps=2',
            '--seed=42',
            '--num_threads=1',
            '--cache_dir=:nocache',
            f'--output_path={out_png}',
        ],
    )
    self.assertEqual(
        run_proc.returncode,
        0,
        f'z_image_turbo_runner failed (rc={run_proc.returncode}):\n'
        f'STDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}',
    )
    self.assertIn('Saved 32x32 image to', run_proc.stdout)
    self.assertTrue(os.path.exists(out_png))
    width, height, raw_rgb = omni_testing.parse_rgb_png(out_png)
    self.assertEqual((width, height), (32, 32))
    self.assertLen(raw_rgb, 32 * 32 * 3)
    self.assertTrue(any(b != 0 for b in raw_rgb))

    # 3. Run C++ `:z_image_turbo_runner` with filename-inferred model name.
    inferred_path = os.path.join(tmpdir, 'z_image_turbo_exported.litertlm')
    shutil.copyfile(litertlm_path, inferred_path)
    inferred_png = os.path.join(tmpdir, 'out_inferred.png')
    infer_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            f'--model_path={inferred_path}',
            '--text=cat',
            '--steps=2',
            '--seed=7',
            '--num_threads=1',
            '--cache_dir=:nocache',
            f'--output_path={inferred_png}',
        ],
    )
    self.assertEqual(
        infer_proc.returncode,
        0,
        'z_image_turbo_runner (filename inference) failed '
        f'(rc={infer_proc.returncode}):\nSTDOUT:\n{infer_proc.stdout}\n'
        f'STDERR:\n{infer_proc.stderr}',
    )
    width2, height2, raw_rgb2 = omni_testing.parse_rgb_png(inferred_png)
    self.assertEqual((width2, height2), (32, 32))
    self.assertLen(raw_rgb2, 32 * 32 * 3)


if __name__ == '__main__':
  absltest.main()
