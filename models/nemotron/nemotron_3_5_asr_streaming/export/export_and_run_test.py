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
"""Cross-language subprocess E2E tests for Nemotron-3.5-ASR-Streaming."""

import os
import shutil

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext import omni_testing

from models.nemotron.nemotron_3_5_asr_streaming.export import test_fixtures


def _runfiles_path(rel_path: str) -> str:
  """Resolves a workspace-relative data dependency path inside TEST_SRCDIR."""
  srcdir = os.environ.get('TEST_SRCDIR') or absltest.TEST_SRCDIR.value
  return os.path.join(srcdir, os.environ.get('TEST_WORKSPACE', 'litert'), rel_path)


class ExportAndRunEndToEndTest(absltest.TestCase):
  """Real subprocess tests for `:export_main` -> C++ runner."""

  def setUp(self):
    super().setUp()
    self.export_main_bin = _runfiles_path(
        'models/nemotron/'
        'nemotron_3_5_asr_streaming/export/export_main'
    )
    self.runner_bin = _runfiles_path(
        'models/nemotron/'
        'nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_runner'
    )
    self.assertTrue(
        os.path.exists(self.export_main_bin),
        f'Missing export_main binary at {self.export_main_bin}',
    )
    self.assertTrue(
        os.path.exists(self.runner_bin),
        f'Missing runner binary at {self.runner_bin}',
    )

  def test_export_main_cli_dry_run(self):
    """Verifies real `:export_main` CLI resolves Nemotron-3.5-ASR-Streaming."""
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    test_fixtures.write_tiny_nemotron_checkpoint(ckpt_dir, for_e2e=True)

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
    self.assertIn('nemotron3_5_asr', combined)
    self.assertIn('automatic_speech_recognition', combined)

  def test_export_main_to_cpp_runner_end_to_end(self):
    """Exports `.litertlm` via `:export_main` and runs the C++ ASR runner."""
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, 'ckpt')
    out_dir = os.path.join(tmpdir, 'exported')
    test_fixtures.write_tiny_nemotron_checkpoint(ckpt_dir, for_e2e=True)

    # 1. Run real Python `:export_main` CLI to produce `model.litertlm`.
    export_proc = omni_testing.run_omni_runner(
        self.export_main_bin,
        [
            f'--model={ckpt_dir}',
            f'--output_dir={out_dir}',
            '--quantization_recipe=none',
            '--num_lookahead_tokens=3',
            '--bundle_litert_lm=True',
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

    # 2. Transcribe a 16 kHz mono WAV via the C++ runner binary.
    wav_path = os.path.join(tmpdir, 'input_16k.wav')
    omni_testing.write_test_wav(
        wav_path, sample_rate_hz=16000, num_samples=16000
    )
    transcript_path = os.path.join(tmpdir, 'transcript.txt')
    run_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            '--model_name=nemotron-3.5-asr-streaming-0.6b',
            f'--model_path={litertlm_path}',
            f'--audio_path={wav_path}',
            '--num_threads=1',
            '--cache_dir=:nocache',
            f'--output_path={transcript_path}',
        ],
    )
    self.assertEqual(
        run_proc.returncode,
        0,
        f'runner failed (rc={run_proc.returncode}):\n'
        f'STDOUT:\n{run_proc.stdout}\nSTDERR:\n{run_proc.stderr}',
    )
    self.assertTrue(os.path.exists(transcript_path))
    with open(transcript_path, 'r') as f:
      transcript = f.read().strip()
    self.assertIn('hello', transcript)

    # 3. Verify filename-inferred model name works without `--model_name`.
    inferred_path = os.path.join(tmpdir, 'nemotron_3_5_asr_streaming.litertlm')
    shutil.copyfile(litertlm_path, inferred_path)
    infer_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            f'--model_path={inferred_path}',
            f'--audio_path={wav_path}',
            '--num_threads=1',
            '--cache_dir=:nocache',
        ],
    )
    self.assertEqual(
        infer_proc.returncode,
        0,
        f'runner (filename inference) failed (rc={infer_proc.returncode}):\n'
        f'STDOUT:\n{infer_proc.stdout}\nSTDERR:\n{infer_proc.stderr}',
    )
    self.assertIn('hello', infer_proc.stdout)


if __name__ == '__main__':
  absltest.main()
