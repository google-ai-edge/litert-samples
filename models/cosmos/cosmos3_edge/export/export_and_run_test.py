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
"""Cross-language E2E test: `:export_main` -> `cosmos3_edge_runner`."""

from __future__ import annotations

import os
import tempfile

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext import omni_testing

from models.cosmos.cosmos3_edge.export import test_fixtures


def _runfiles_path(rel_path: str) -> str:
  srcdir = os.environ.get("TEST_SRCDIR") or absltest.TEST_SRCDIR.value
  return os.path.join(srcdir, os.environ.get("TEST_WORKSPACE", "litert"), rel_path)


class Cosmos3EdgeExportAndRunTest(absltest.TestCase):

  def test_export_main_and_run_vlm_and_t2i(self) -> None:
    model_pkg = "models/cosmos/cosmos3_edge"
    export_bin = _runfiles_path(f"{model_pkg}/export/export_main")
    runner_bin = _runfiles_path(f"{model_pkg}/runner/cosmos3_edge_runner")
    self.assertTrue(os.path.isfile(export_bin), export_bin)
    self.assertTrue(os.path.isfile(runner_bin), runner_bin)

    with tempfile.TemporaryDirectory() as tmp:
      ckpt_dir = os.path.join(tmp, "cosmos3_edge_ckpt")
      out_dir = os.path.join(tmp, "exported")
      cfg = test_fixtures.make_tiny_config(gen_seq_len=32)
      test_fixtures.write_tiny_checkpoint(
          ckpt_dir,
          cfg,
          split_dirs=True,
          seed=123,
          weight_scale=0.1,
          e2e_bias=True,
      )

      # 1. Export synthetic checkpoint via `:export_main` into `.litertlm`.
      exp_proc = omni_testing.run_omni_runner(
          export_bin,
          [
              f"--model={ckpt_dir}",
              f"--output_dir={out_dir}",
              "--cache_length=48",
              "--prefill_lengths=8",
              "--prefill_chunk_size=8",
              f"--vision_image_size={cfg.vision_image_size}",
              f"--gen_image_size={cfg.gen_image_size}",
              f"--gen_seq_len={cfg.gen_seq_len}",
              "--default_steps=2",
              "--cfg_weight=3.0",
              "--quantization_recipe=dynamic_wi8_afp32",
              "--use_v2=False",
          ],
      )
      self.assertEqual(
          exp_proc.returncode,
          0,
          "export_main"
          f" failed:\nSTDOUT:\n{exp_proc.stdout}\nSTDERR:\n{exp_proc.stderr}",
      )
      bundles = [
          os.path.join(out_dir, f)
          for f in os.listdir(out_dir)
          if f.endswith(".litertlm")
      ]
      self.assertLen(bundles, 1)
      bundle_path = os.path.join(out_dir, "cosmos3-edge.litertlm")
      os.rename(bundles[0], bundle_path)

      # 2. Mode A VLM subprocess (synthetic RGB PNG + filename auto-detect).
      in_img_path = os.path.join(tmp, "input.png")
      omni_testing.write_test_png(in_img_path, 32, 32)

      vlm_out_path = os.path.join(tmp, "vlm_out.txt")
      vlm_proc = omni_testing.run_omni_runner(
          runner_bin,
          [
              f"--model_path={bundle_path}",
              f"--image_path={in_img_path}",
              "--text=hello scene",
              "--generate_image=false",
              "--max_new_tokens=4",
              "--temperature=0.0",
              "--cache_dir=:nocache",
              f"--output_path={vlm_out_path}",
          ],
      )
      self.assertEqual(
          vlm_proc.returncode,
          0,
          "Mode A runner"
          f" failed:\nSTDOUT:\n{vlm_proc.stdout}\nSTDERR:\n{vlm_proc.stderr}",
      )
      with open(vlm_out_path, "r", encoding="utf-8") as f:
        vlm_text = f.read().strip()
      self.assertNotEmpty(vlm_text)

      # 3. Mode B T2I subprocess -> valid non-blank 32x32 RGB PNG.
      t2i_out_path = os.path.join(tmp, "t2i_out.png")
      t2i_proc = omni_testing.run_omni_runner(
          runner_bin,
          [
              "--model_name=cosmos3-edge",
              f"--model_path={bundle_path}",
              "--text=hello scene",
              "--generate_image=true",
              "--cfg_weight=3.0",
              "--seed=42",
              "--cache_dir=:nocache",
              f"--output_path={t2i_out_path}",
          ],
      )
      self.assertEqual(
          t2i_proc.returncode,
          0,
          "Mode B runner"
          f" failed:\nSTDOUT:\n{t2i_proc.stdout}\nSTDERR:\n{t2i_proc.stderr}",
      )
      self.assertTrue(os.path.isfile(t2i_out_path))
      w, h, rgb_bytes = omni_testing.parse_rgb_png(t2i_out_path)
      self.assertEqual((w, h), (cfg.gen_image_size, cfg.gen_image_size))
      self.assertGreater(max(rgb_bytes), min(rgb_bytes))


if __name__ == "__main__":
  absltest.main()
