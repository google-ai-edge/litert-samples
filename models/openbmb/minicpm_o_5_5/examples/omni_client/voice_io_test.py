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

from absl.testing import absltest

from models.openbmb.minicpm_o_5_5.examples.omni_client import voice_io


class VoiceIoLibTest(absltest.TestCase):

  def test_pcm16_wav_roundtrip_and_rms(self):
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    wav_path = tmp_dir / 'tone.wav'
    tone = voice_io.build_tone_pcm16(0.5, freq_hz=440.0, amplitude=10000)
    voice_io.write_pcm16_wav(wav_path, tone, sample_rate_hz=16000)

    loaded_pcm, sr = voice_io.read_pcm16_wav(wav_path)
    self.assertEqual(sr, 16000)
    self.assertEqual(loaded_pcm, tone)
    self.assertGreater(voice_io.compute_pcm16_rms(tone[:640]), 5000.0)
    self.assertEqual(voice_io.compute_pcm16_rms(b'\x00' * 640), 0.0)

  def test_energy_vad_endpoints_utterance_from_wav_stream(self):
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    src_wav = tmp_dir / 'user_prompt.wav'
    tone = voice_io.build_tone_pcm16(0.4, freq_hz=320.0, amplitude=9000)
    voice_io.write_pcm16_wav(src_wav, tone, sample_rate_hz=16000)

    stream = voice_io.WavFileAudioStream(
        src_wav, lead_silence_sec=0.2, tail_silence_sec=0.6, realtime=False
    )
    vad = voice_io.EnergyVad(
        voice_io.VadConfig(
            speech_rms_threshold=400.0,
            speech_start_frames=3,
            speech_end_frames=10,
        )
    )
    started = False
    captured = b''
    while not stream.eof:
      frame = stream.read_frame()
      if not frame:
        break
      ev = vad.feed_frame(frame)
      if ev.speech_started:
        started = True
      if ev.utterance_complete:
        captured = ev.utterance_pcm
        break

    self.assertTrue(started)
    self.assertGreater(len(captured) / float(16000 * 2), 0.35)

  def test_energy_vad_uses_higher_barge_in_threshold(self):
    cfg = voice_io.VadConfig(
        speech_rms_threshold=400.0,
        barge_in_rms_threshold=1200.0,
        speech_start_frames=2,
    )
    idle_vad = voice_io.EnergyVad(cfg)
    busy_vad = voice_io.EnergyVad(cfg, use_barge_in_threshold=True)
    # Amplitude ~1000 yields RMS ~707: above idle threshold, below barge-in.
    soft_frame = voice_io.build_tone_pcm16(0.02, amplitude=1000)
    loud_frame = voice_io.build_tone_pcm16(0.02, amplitude=3000)

    self.assertTrue(idle_vad.feed_frame(soft_frame).is_speech_frame)
    self.assertFalse(busy_vad.feed_frame(soft_frame).is_speech_frame)
    self.assertTrue(busy_vad.feed_frame(loud_frame).is_speech_frame)


class StreamingTest(absltest.TestCase):

  def test_background_stream_delivers_all_frames_then_eof(self):
    wav_path = pathlib.Path(self.create_tempdir().full_path) / 'tone.wav'
    voice_io.write_pcm16_wav(
        wav_path, voice_io.build_tone_pcm16(0.2), sample_rate_hz=16000
    )
    stream = voice_io.BackgroundAudioStream(
        voice_io.WavFileAudioStream(wav_path, tail_silence_sec=0.0)
    )
    self.addCleanup(stream.close)

    frames = []
    while not stream.eof:
      frame = stream.read_frame()
      if frame:
        frames.append(frame)

    self.assertLen(frames, 10)

  def test_speaker_clear_drops_queued_speech(self):
    out_path = pathlib.Path(self.create_tempdir().full_path) / 'played.raw'
    speaker = voice_io.StreamingSpeaker(
        command=['/bin/sh', '-c', f'cat > {out_path}']
    )
    speaker.play(b'\x01\x01' * 24000 * 30, 24000)
    self.assertTrue(speaker.is_speaking())

    speaker.clear()

    self.assertFalse(speaker.is_speaking())
    speaker.close()
    self.assertLess(out_path.stat().st_size, 24000 * 2 * 30)

  def test_speaker_rejects_other_sample_rates(self):
    speaker = voice_io.StreamingSpeaker(
        command=['/bin/sh', '-c', 'cat > /dev/null']
    )
    self.addCleanup(speaker.close)

    with self.assertRaisesRegex(ValueError, '24000 Hz'):
      speaker.play(b'\x00\x00', 16000)

  def test_sox_fallback_for_windows_mic_and_playback(self):
    def fake_which(name: str) -> str | None:
      return r'C:\sox\sox.exe' if name == 'sox' else None

    self.enter_context(
        mock.patch.object(voice_io.shutil, 'which', side_effect=fake_which)
    )
    self.enter_context(
        mock.patch.object(voice_io.platform, 'system', return_value='Windows')
    )

    mic_cmd = voice_io.detect_mic_capture_command(sample_rate_hz=16000)
    self.assertEqual(mic_cmd[:3], [r'C:\sox\sox.exe', '-q', '-d'])
    self.assertEqual(mic_cmd[-1], '-')

    player_cmd = voice_io.detect_pcm_player_command(24000)
    self.assertIsNotNone(player_cmd)
    self.assertEqual(player_cmd[0], r'C:\sox\sox.exe')
    self.assertEqual(player_cmd[-2:], ['-', '-d'])


if __name__ == '__main__':
  absltest.main()
