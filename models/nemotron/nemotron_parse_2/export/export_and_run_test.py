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
"""Cross-language subprocess E2E test (`:export_main` -> C++ runner)."""

from __future__ import annotations

import os
import shutil

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext import omni_testing

from models.nemotron.nemotron_parse_2.export import test_fixtures


def _runfiles_path(rel_path: str) -> str:
  """Resolves a workspace-relative data dependency path inside TEST_SRCDIR."""
  srcdir = os.environ.get('TEST_SRCDIR') or absltest.TEST_SRCDIR.value
  return os.path.join(srcdir, os.environ.get('TEST_WORKSPACE', 'litert'), rel_path)


class ExportAndRunEndToEndTest(absltest.TestCase):
  """Subprocess E2E test for `:export_main` and `:nemotron_parse_2_runner`."""

  def setUp(self):
    super().setUp()
    self.export_main_bin = _runfiles_path(
        'models/nemotron/nemotron_parse_2/export/'
        'export_main'
    )
    self.runner_bin = _runfiles_path(
        'models/nemotron/nemotron_parse_2/runner/'
        'nemotron_parse_2_runner'
    )
    self.assertTrue(os.path.exists(self.export_main_bin))
    self.assertTrue(os.path.exists(self.runner_bin))

  def test_export_main_to_cpp_runner_end_to_end(self):
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    out_dir = os.path.join(tmpdir, 'exported')
    arch = test_fixtures.make_tiny_arch(max_cache_length=16, max_new_tokens=6)
    test_fixtures.write_synthetic_checkpoint(
        ckpt_dir,
        arch,
        fixed_padding_len=9000,
        seed=123,
        weight_scale=0.08,
        zero_biases=True,
        bias_for_e2e_decode=True,
        write_extra_aux_file=False,
    )

    # 1. CLI `--dry_run=True` resolves `nemotron_parse` + `any_to_any`.
    dry = omni_testing.run_omni_runner(
        self.export_main_bin, [f'--model={ckpt_dir}', '--dry_run=True']
    )
    self.assertEqual(dry.returncode, 0, f'{dry.stdout}\n{dry.stderr}')
    self.assertIn('any_to_any', f'{dry.stdout}\n{dry.stderr}')

    # 2. Export real INT8-quantized `.litertlm` via `:export_main`.
    exp = omni_testing.run_omni_runner(
        self.export_main_bin,
        [
            f'--model={ckpt_dir}',
            f'--output_dir={out_dir}',
            '--task=auto',
            '--quantization_recipe=dynamic_wi8_afp32',
            '--cache_length=16',
            '--image_height=32',
            '--image_width=64',
            '--max_new_tokens=6',
            '--bundle_litert_lm=True',
        ],
    )
    self.assertEqual(exp.returncode, 0, f'{exp.stdout}\n{exp.stderr}')
    litertlm_path = os.path.join(out_dir, 'model.litertlm')
    self.assertTrue(os.path.exists(litertlm_path))

    # 3. Run C++ `:nemotron_parse_2_runner` on an RGB PNG (default prompt).
    page_png = os.path.join(tmpdir, 'page.png')
    omni_testing.write_test_png(page_png, width=24, height=20)
    out_md = os.path.join(tmpdir, 'parsed.md')
    run1 = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            '--model_name=nemotron-parse-2.0',
            f'--model_path={litertlm_path}',
            f'--image_path={page_png}',
            '--max_new_tokens=4',
            '--temperature=0.0',
            '--num_threads=1',
            '--cache_dir=:nocache',
            f'--output_path={out_md}',
        ],
    )
    self.assertEqual(run1.returncode, 0, f'{run1.stdout}\n{run1.stderr}')
    self.assertTrue(os.path.exists(out_md))
    with open(out_md, 'r', encoding='utf-8') as f:
      parsed_text = f.read().strip()
    self.assertNotEmpty(parsed_text)
    self.assertNotIn('<pad>', parsed_text)

    # 4. Run with filename auto-detection (no `--model_name`) and custom prompt.
    inferred_path = os.path.join(tmpdir, 'nemotron-parse-2.0.litertlm')
    shutil.copyfile(litertlm_path, inferred_path)
    run2 = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            f'--model_path={inferred_path}',
            f'--image_path={page_png}',
            '--text=</s><s><output_plain>',
            '--max_new_tokens=4',
            '--temperature=0.0',
            '--num_threads=1',
            '--cache_dir=:nocache',
        ],
    )
    self.assertEqual(run2.returncode, 0, f'{run2.stdout}\n{run2.stderr}')
    self.assertNotEmpty(run2.stdout.strip())


if __name__ == '__main__':
  absltest.main()
