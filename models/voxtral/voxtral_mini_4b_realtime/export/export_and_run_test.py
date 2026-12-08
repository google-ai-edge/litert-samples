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
"""Cross-language E2E test: Python exporter -> C++ Voxtral Realtime runner."""

import os
import tempfile

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext import omni_testing

from models.voxtral.voxtral_mini_4b_realtime.export import test_fixtures


def _runfiles_path(rel_path: str) -> str:
  """Resolves a workspace-relative data dependency inside TEST_SRCDIR."""
  srcdir = os.environ.get("TEST_SRCDIR") or absltest.TEST_SRCDIR.value
  return os.path.join(srcdir, os.environ.get("TEST_WORKSPACE", "litert"), rel_path)


class VoxtralExportAndRunTest(absltest.TestCase):
  """End-to-end test from Python exporter CLI to C++ Voxtral runner."""

  def test_export_cli_to_cpp_runner_e2e(self):
    """Exports a tiny checkpoint and transcribes a WAV via the C++ runner."""
    model_root = (
        "models/voxtral/voxtral_mini_4b_realtime"
    )
    export_bin = _runfiles_path(f"{model_root}/export/export_main")
    runner_bin = _runfiles_path(
        f"{model_root}/runner/voxtral_mini_4b_realtime_runner"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt_dir = os.path.join(tmpdir, "tiny_ckpt")
      out_dir = os.path.join(tmpdir, "exported")
      wav_path = os.path.join(tmpdir, "input.wav")
      transcript_path = os.path.join(tmpdir, "transcript.txt")

      test_fixtures.write_tiny_voxtral_checkpoint(ckpt_dir, for_e2e=True)
      omni_testing.write_test_wav(
          wav_path, sample_rate_hz=16000, num_samples=8000, amplitude=0.4
      )

      export_proc = omni_testing.run_omni_runner(
          export_bin,
          [
              f"--model={ckpt_dir}",
              f"--output_dir={out_dir}",
              "--quantization_recipe=none",
              "--cache_length=64",
              "--delay_tokens=1",
              "--left_pad_tokens=2",
              "--right_pad_extra_tokens=2",
              "--output_name=voxtral_mini_4b_realtime.litertlm",
          ],
      )
      self.assertEqual(
          export_proc.returncode,
          0,
          msg=(
              f"export_main failed (rc={export_proc.returncode}):\n"
              f"STDOUT:\n{export_proc.stdout}\nSTDERR:\n{export_proc.stderr}"
          ),
      )

      bundle_path = os.path.join(out_dir, "voxtral_mini_4b_realtime.litertlm")
      self.assertTrue(os.path.exists(bundle_path))

      runner_proc = omni_testing.run_omni_runner(
          runner_bin,
          [
              "--model_name=voxtral-mini-4b-realtime-2602",
              f"--model_path={bundle_path}",
              f"--audio_path={wav_path}",
              "--backend=cpu",
              "--num_threads=1",
              "--cache_dir=:nocache",
              f"--output_path={transcript_path}",
          ],
      )
      self.assertEqual(
          runner_proc.returncode,
          0,
          msg=(
              f"C++ runner failed (rc={runner_proc.returncode}):\n"
              f"STDOUT:\n{runner_proc.stdout}\nSTDERR:\n{runner_proc.stderr}"
          ),
      )

      with open(transcript_path, "r", encoding="utf-8") as f:
        transcript = f.read().strip()
      self.assertNotEmpty(
          transcript,
          msg=(
              "Expected non-empty transcript from exported Voxtral bundle.\n"
              f"Runner stdout:\n{runner_proc.stdout}\n"
              f"Runner stderr:\n{runner_proc.stderr}"
          ),
      )
      self.assertIn("hello", transcript)


if __name__ == "__main__":
  absltest.main()
