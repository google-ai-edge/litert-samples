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
"""Cross-language CLI and exporter-to-C++-runner E2E tests for LFM2.5-Audio."""

import os
import shutil

from absl.testing import absltest
from litert_torch.generative.export_hf.model_ext import omni_testing

from models.lfm.lfm2_5_audio.export import test_fixtures


def _runfiles_path(rel_path: str) -> str:
  """Resolves a repo-relative data dependency path inside TEST_SRCDIR."""
  srcdir = os.environ.get("TEST_SRCDIR") or absltest.TEST_SRCDIR.value
  return os.path.join(srcdir, os.environ.get("TEST_WORKSPACE", "litert"), rel_path)


def _write_tiny_e2e_checkpoint(model_dir: str) -> None:
  """Writes a tiny deterministic LFM2.5-Audio HF checkpoint with tokenizer."""
  test_fixtures.write_tiny_lfm2_audio_checkpoint(
      model_dir,
      llm_vocab_size=144,
      seed=42,
      weight_scale=0.005,
      write_tokenizer=True,
      bias_for_e2e_decode=True,
  )


class ExportAndRunEndToEndTest(absltest.TestCase):
  """Real subprocess tests for `:export_main` and `:lfm2_audio_runner`."""

  def setUp(self):
    super().setUp()
    self.export_main_bin = _runfiles_path(
        "models/lfm/lfm2_5_audio/export/export_main"
    )
    self.runner_bin = _runfiles_path(
        "models/lfm/lfm2_5_audio/runner/"
        "lfm2_audio_runner"
    )
    self.assertTrue(
        os.path.exists(self.export_main_bin),
        f"Missing export_main binary at {self.export_main_bin}",
    )
    self.assertTrue(
        os.path.exists(self.runner_bin),
        f"Missing lfm2_audio_runner binary at {self.runner_bin}",
    )

  def test_export_main_cli_dry_run(self):
    """Verifies real `:export_main` CLI entrypoint detects LFM2-Audio."""
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, "ckpt")
    _write_tiny_e2e_checkpoint(ckpt_dir)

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
    self.assertIn("lfm2_audio", combined)
    self.assertIn("any_to_any", combined)

  def test_export_main_to_cpp_runner_end_to_end(self):
    """Exports `.litertlm` via `:export_main` and runs `:lfm2_audio_runner`."""
    tmpdir = self.create_tempdir().full_path
    ckpt_dir = os.path.join(tmpdir, "ckpt")
    out_dir = os.path.join(tmpdir, "exported")
    _write_tiny_e2e_checkpoint(ckpt_dir)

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
            "--cache_length=64",
            "--prefill_lengths=[16]",
            "--audio_mel_frames=16",
            "--detok_chunk_frames=4",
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

    # 2. Text -> Text + Speech via real C++ `:lfm2_audio_runner` binary.
    speech_wav_path = os.path.join(tmpdir, "out_speech.wav")
    tts_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            "--model_name=lfm2.5-audio-1.5b",
            f"--model_path={litertlm_path}",
            "--text=Hello",
            "--generate_audio=true",
            "--max_new_tokens=8",
            "--temperature=0.0",
            "--num_threads=1",
            "--cache_dir=:nocache",
            f"--output_path={speech_wav_path}",
        ],
    )
    self.assertEqual(
        tts_proc.returncode,
        0,
        "lfm2_audio_runner (text->text+speech) failed "
        f"(rc={tts_proc.returncode}):\nSTDOUT:\n{tts_proc.stdout}\n"
        f"STDERR:\n{tts_proc.stderr}",
    )
    self.assertIn("Hello", tts_proc.stdout)
    self.assertIn("@ 24000 Hz", tts_proc.stdout)
    omni_testing.assert_valid_non_zero_wav(
        speech_wav_path,
        expected_sample_rate_hz=24000,
        expected_channels=1,
        expected_sample_width=2,
        min_frames=1,
    )

    # 3. Speech -> Text via real C++ `:lfm2_audio_runner` binary with a real
    #    16 kHz mono 16-bit PCM WAV input.
    input_wav_path = os.path.join(tmpdir, "input_16k.wav")
    omni_testing.write_test_wav(
        input_wav_path, sample_rate_hz=16000, num_samples=3200
    )
    transcript_path = os.path.join(tmpdir, "transcript.txt")
    asr_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            "--model_name=lfm2.5-audio-1.5b",
            f"--model_path={litertlm_path}",
            f"--audio_path={input_wav_path}",
            "--generate_audio=false",
            "--max_new_tokens=2",
            "--temperature=0.0",
            "--num_threads=1",
            "--cache_dir=:nocache",
            f"--output_path={transcript_path}",
        ],
    )
    self.assertEqual(
        asr_proc.returncode,
        0,
        f"lfm2_audio_runner (speech->text) failed (rc={asr_proc.returncode}):\n"
        f"STDOUT:\n{asr_proc.stdout}\nSTDERR:\n{asr_proc.stderr}",
    )
    self.assertTrue(os.path.exists(transcript_path))
    with open(transcript_path, "r") as f:
      self.assertNotEmpty(f.read().strip())

    # 4. Filename-inferred model name (without `--model_name`).
    inferred_path = os.path.join(tmpdir, "lfm2_audio_exported.litertlm")
    shutil.copyfile(litertlm_path, inferred_path)
    infer_proc = omni_testing.run_omni_runner(
        self.runner_bin,
        [
            f"--model_path={inferred_path}",
            "--text=Hello",
            "--generate_audio=false",
            "--max_new_tokens=2",
            "--temperature=0.0",
            "--num_threads=1",
            "--cache_dir=:nocache",
        ],
    )
    self.assertEqual(
        infer_proc.returncode,
        0,
        "lfm2_audio_runner (filename inference) failed "
        f"(rc={infer_proc.returncode}):\nSTDOUT:\n{infer_proc.stdout}\n"
        f"STDERR:\n{infer_proc.stderr}",
    )
    self.assertIn("Hello", infer_proc.stdout)


if __name__ == "__main__":
  absltest.main()
