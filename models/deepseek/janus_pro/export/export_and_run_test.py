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
"""Cross-language CLI and exporter-to-C++-runner E2E tests for Janus-Pro."""

from __future__ import annotations

import os
import shutil

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext import omni_testing

from models.deepseek.janus_pro.export import test_fixtures


def _runfiles_path(rel_path: str) -> str:
  """Resolves a workspace-relative data dependency path inside TEST_SRCDIR."""
  srcdir = os.environ.get("TEST_SRCDIR") or absltest.TEST_SRCDIR.value
  return os.path.join(srcdir, os.environ.get("TEST_WORKSPACE", "litert"), rel_path)


class ExportAndRunEndToEndTest(absltest.TestCase):
  """Real subprocess tests for `:export_main` and `:janus_pro_runner`."""

  def setUp(self):
    super().setUp()
    self.export_main_bin = _runfiles_path(
        "models/"
        "deepseek/janus_pro/export/export_main"
    )
    self.runner_bin = _runfiles_path(
        "models/deepseek/janus_pro/runner/"
        "janus_pro_runner"
    )
    self.assertTrue(
        os.path.exists(self.export_main_bin),
        f"Missing export_main binary at {self.export_main_bin}",
    )
    self.assertTrue(
        os.path.exists(self.runner_bin),
        f"Missing janus_pro_runner binary at {self.runner_bin}",
    )

  def test_export_main_cli_dry_run(self):
    """Verifies real `:export_main` CLI entrypoint detects Janus-Pro."""
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, "ckpt")
    test_fixtures.write_tiny_checkpoint(ckpt_dir, deterministic_e2e=True)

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
    self.assertIn("multi_modality", combined)
    self.assertIn("any_to_any", combined)

  def test_export_main_to_cpp_runner_end_to_end(self):
    """Exports real `.litertlm` via `:export_main` and runs `:janus_pro_runner`."""
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, "ckpt")
    out_dir = os.path.join(tmpdir, "exported")
    test_fixtures.write_tiny_checkpoint(ckpt_dir, deterministic_e2e=True)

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
            "--cache_length=128",
            "--prefill_lengths=[64]",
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

    # 2. Image + Text -> Text understanding via real C++ `:janus_pro_runner`.
    input_png_path = os.path.join(tmpdir, "input.png")
    omni_testing.write_test_png(
        input_png_path, width=16, height=16, rgb=(180, 120, 60)
    )
    transcript_path = os.path.join(tmpdir, "understanding_out.txt")
    und_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            "--model_name=janus-pro-1b",
            f"--model_path={litertlm_path}",
            f"--image_path={input_png_path}",
            "--text=Describe",
            "--generate_image=false",
            "--max_new_tokens=4",
            "--temperature=0.0",
            "--num_threads=1",
            "--cache_dir=:nocache",
            f"--output_path={transcript_path}",
        ],
    )
    self.assertEqual(
        und_proc.returncode,
        0,
        "janus_pro_runner (understanding) failed "
        f"(rc={und_proc.returncode}):\nSTDOUT:\n{und_proc.stdout}\n"
        f"STDERR:\n{und_proc.stderr}",
    )
    self.assertIn("Hello", und_proc.stdout)
    self.assertTrue(os.path.exists(transcript_path))
    with open(transcript_path, "r", encoding="utf-8") as f:
      self.assertIn("Hello", f.read())

    # 3. Text -> Image generation (`--generate_image=true`) writing a valid PNG.
    generated_png_path = os.path.join(tmpdir, "generated.png")
    gen_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            "--model_name=janus-pro-1b",
            f"--model_path={litertlm_path}",
            "--text=fox",
            "--generate_image=true",
            "--cfg_weight=5.0",
            "--image_temperature=0.0",
            "--seed=42",
            "--num_threads=1",
            "--cache_dir=:nocache",
            f"--output_path={generated_png_path}",
        ],
    )
    self.assertEqual(
        gen_proc.returncode,
        0,
        "janus_pro_runner (visual generation) failed "
        f"(rc={gen_proc.returncode}):\nSTDOUT:\n{gen_proc.stdout}\n"
        f"STDERR:\n{gen_proc.stderr}",
    )
    self.assertIn("Saved 32x32 image to", gen_proc.stdout)
    self.assertTrue(os.path.exists(generated_png_path))
    width, height, raw_rgb = omni_testing.parse_rgb_png(generated_png_path)
    self.assertEqual(width, 32)
    self.assertEqual(height, 32)
    self.assertTrue(any(b != 0 for b in raw_rgb))

    # 4. Filename-inferred model name (omitting `--model_name`).
    inferred_path = os.path.join(tmpdir, "janus_pro_exported.litertlm")
    shutil.copyfile(litertlm_path, inferred_path)
    infer_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            f"--model_path={inferred_path}",
            "--text=Describe",
            "--generate_image=false",
            "--max_new_tokens=2",
            "--temperature=0.0",
            "--num_threads=1",
            "--cache_dir=:nocache",
        ],
    )
    self.assertEqual(
        infer_proc.returncode,
        0,
        "janus_pro_runner (filename inference) failed "
        f"(rc={infer_proc.returncode}):\nSTDOUT:\n{infer_proc.stdout}\n"
        f"STDERR:\n{infer_proc.stderr}",
    )
    self.assertIn("Hello", infer_proc.stdout)


if __name__ == "__main__":
  absltest.main()
