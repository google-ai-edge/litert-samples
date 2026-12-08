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
"""Cross-language CLI and exporter-to-C++-runner E2E tests for OmniGen2."""

import os
import shutil

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext import omni_testing

from models.omnigen.omnigen2.export import test_fixtures


def _runfiles_path(rel_path: str) -> str:
  """Resolves a workspace-relative data dependency path inside TEST_SRCDIR."""
  srcdir = os.environ.get("TEST_SRCDIR") or absltest.TEST_SRCDIR.value
  return os.path.join(srcdir, os.environ.get("TEST_WORKSPACE", "litert"), rel_path)


class ExportAndRunEndToEndTest(absltest.TestCase):
  """Real subprocess tests for `:export_main` and `:omnigen2_runner`."""

  def setUp(self):
    super().setUp()
    self.export_main_bin = _runfiles_path(
        "models/omnigen/omnigen2/export/export_main"
    )
    self.runner_bin = _runfiles_path(
        "models/omnigen/omnigen2/runner/"
        "omnigen2_runner"
    )
    self.assertTrue(
        os.path.exists(self.export_main_bin),
        f"Missing export_main binary at {self.export_main_bin}",
    )
    self.assertTrue(
        os.path.exists(self.runner_bin),
        f"Missing omnigen2_runner binary at {self.runner_bin}",
    )

  def test_export_main_cli_dry_run(self):
    """Verifies real `:export_main` CLI entrypoint auto-detects OmniGen2."""
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, "ckpt")
    test_fixtures.write_compact_checkpoint_configs(
        ckpt_dir,
        tokenizer_layout="processor",
        write_weights=True,
        deterministic_e2e=True,
    )

    proc = omni_testing.run_omni_runner(
        self.export_main_bin,
        [f"--model={ckpt_dir}", "--dry_run=True"],
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    self.assertEqual(
        proc.returncode,
        0,
        f"export_main --dry_run failed (rc={proc.returncode}):\n{combined}",
    )
    self.assertIn("OmniGen2Pipeline", combined)
    self.assertIn("text_to_image", combined)

  def test_export_main_to_cpp_runner_end_to_end(self):
    """Exports real `.litertlm` via `:export_main` and runs `:omnigen2_runner`."""
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, "ckpt")
    out_dir = os.path.join(tmpdir, "exported")
    test_fixtures.write_compact_checkpoint_configs(
        ckpt_dir,
        tokenizer_layout="processor",
        write_weights=True,
        deterministic_e2e=True,
    )

    # 1. Run real Python `:export_main` CLI binary to produce `model.litertlm`.
    export_proc = omni_testing.run_omni_runner(
        self.export_main_bin,
        [
            f"--model={ckpt_dir}",
            f"--output_dir={out_dir}",
            "--task=auto",
            "--quantization_recipe=none",
            "--use_random_weights=False",
            "--bundle_litert_lm=True",
            "--t2i_output_image_size=32",
            "--seq_len=32",
            "--steps=2",
            "--text_guidance_scale=2.0",
        ],
    )
    self.assertEqual(
        export_proc.returncode,
        0,
        f"export_main failed (rc={export_proc.returncode}):\n"
        f"STDOUT:\n{export_proc.stdout}\nSTDERR:\n{export_proc.stderr}",
    )
    litertlm_path = os.path.join(out_dir, "model.litertlm")
    self.assertTrue(os.path.exists(litertlm_path))

    # 2. Run real C++ `:omnigen2_runner` binary with explicit `--model_name`.
    explicit_png = os.path.join(tmpdir, "out_explicit.png")
    explicit_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            "--model_name=omnigen2",
            f"--model_path={litertlm_path}",
            "--text=a robot painting a canvas",
            "--steps=2",
            "--seed=42",
            "--num_threads=1",
            "--cache_dir=:nocache",
            f"--output_path={explicit_png}",
        ],
    )
    self.assertEqual(
        explicit_proc.returncode,
        0,
        f"omnigen2_runner (explicit) failed (rc={explicit_proc.returncode}):\n"
        f"STDOUT:\n{explicit_proc.stdout}\nSTDERR:\n{explicit_proc.stderr}",
    )
    self.assertIn("Saved 32x32 image", explicit_proc.stdout)
    self.assertTrue(os.path.exists(explicit_png))
    width, height, raw_rgb = omni_testing.parse_rgb_png(explicit_png)
    self.assertEqual((width, height), (32, 32))
    self.assertLen(raw_rgb, 32 * 32 * 3)

    # 3. Filename-inferred model name without `--model_name`.
    inferred_bundle = os.path.join(tmpdir, "omnigen2_exported.litertlm")
    shutil.copyfile(litertlm_path, inferred_bundle)
    inferred_png = os.path.join(tmpdir, "out_inferred.png")
    infer_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            f"--model_path={inferred_bundle}",
            "--text=a cat",
            "--steps=2",
            "--num_threads=1",
            "--cache_dir=:nocache",
            f"--output_path={inferred_png}",
        ],
    )
    self.assertEqual(
        infer_proc.returncode,
        0,
        f"omnigen2_runner (inferred) failed (rc={infer_proc.returncode}):\n"
        f"STDOUT:\n{infer_proc.stdout}\nSTDERR:\n{infer_proc.stderr}",
    )
    self.assertIn("Saved 32x32 image", infer_proc.stdout)
    self.assertTrue(os.path.exists(inferred_png))
    width2, height2, raw_rgb2 = omni_testing.parse_rgb_png(inferred_png)
    self.assertEqual((width2, height2), (32, 32))
    self.assertLen(raw_rgb2, 32 * 32 * 3)


if __name__ == "__main__":
  absltest.main()
