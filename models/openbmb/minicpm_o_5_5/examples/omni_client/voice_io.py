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
"""Pure-stdlib voice I/O, energy VAD, live mic capture, and streaming speaker.

Designed to stay dependency-free (no PyAudio, sounddevice, or NumPy) so the
MiniCPM-o 5.5 Omni agent runs cleanly across macOS, Linux, and Windows:
- `EnergyVad`: 16 kHz PCM16 frame-level RMS voice activity detector with speech
  onset confirmation, pre-roll buffering, and silence endpointing.
- `LiveMicAudioStream` and `BackgroundAudioStream`: continuously capture 16 kHz
  mono PCM16 frames from the local microphone via standard OS tools (`rec`,
  `sox`, `ffmpeg`, or `arecord`).
- `StreamingSpeaker` and `open_headset`: stream 24 kHz mono PCM16 replies with
  immediate silence/clear on barge-in.
- `WavFileAudioStream`: replays fixed 16 kHz WAV prompts for deterministic tests
  and offline recordings.
"""

from __future__ import annotations

import array
import collections
from collections.abc import Sequence
import contextlib
import dataclasses
import math
import pathlib
import platform
import queue
import shutil
import subprocess
import threading
import time
from typing import Protocol
import wave

DEFAULT_INPUT_SAMPLE_RATE_HZ = 16000
DEFAULT_FRAME_MS = 20


@dataclasses.dataclass(frozen=True)
class VadConfig:
  """Configuration for 16 kHz PCM16 RMS energy voice activity detection.

  Attributes:
    sample_rate_hz: Input PCM sample rate in Hz.
    frame_ms: Frame duration in milliseconds.
    speech_rms_threshold: RMS threshold to trigger speech detection while idle.
    barge_in_rms_threshold: Higher RMS threshold used while assistant is
      speaking to reduce accidental echo triggers.
    speech_start_frames: Consecutive above-threshold frames to start speech.
    speech_end_frames: Consecutive silent frames to endpoint an utterance.
    pre_roll_frames: Pre-onset frames kept so leading syllables are not clipped.
    max_utterance_sec: Maximum utterance duration before forced endpointing.
  """

  sample_rate_hz: int = DEFAULT_INPUT_SAMPLE_RATE_HZ
  frame_ms: int = DEFAULT_FRAME_MS
  speech_rms_threshold: float = 450.0
  barge_in_rms_threshold: float = 650.0
  speech_start_frames: int = 3
  speech_end_frames: int = 25
  # Keeps soft first syllables that start before speech is detected.
  pre_roll_frames: int = 15
  max_utterance_sec: float = 12.0

  @property
  def frame_samples(self) -> int:
    """Number of PCM16 samples per VAD frame."""
    return int(self.sample_rate_hz * self.frame_ms / 1000)

  @property
  def frame_bytes(self) -> int:
    """Number of PCM16 bytes per VAD frame."""
    return self.frame_samples * 2


@dataclasses.dataclass(frozen=True)
class VadFrameEvent:
  """Output of feeding one 20 ms PCM16 frame into `EnergyVad`.

  Attributes:
    rms: Computed RMS amplitude of the frame (0..32768).
    is_speech_frame: True if `rms` met or exceeded the active threshold.
    speech_started: True on the transition frame into active speech.
    utterance_complete: True when endpointed speech is emitted.
    utterance_pcm: Endpointed mono PCM16 bytes when `utterance_complete` is
      True.
  """

  rms: float
  is_speech_frame: bool
  speech_started: bool = False
  utterance_complete: bool = False
  utterance_pcm: bytes = b''


def compute_pcm16_rms(frame_bytes: bytes) -> float:
  """Computes RMS amplitude (0..32768) for little-endian signed 16-bit PCM."""
  usable_len = len(frame_bytes) - (len(frame_bytes) % 2)
  if usable_len <= 0:
    return 0.0
  samples = array.array('h')
  samples.frombytes(frame_bytes[:usable_len])
  if not samples:
    return 0.0
  sum_sq = sum(s * s for s in samples)
  return math.sqrt(sum_sq / len(samples))


def read_pcm16_wav(path: pathlib.Path) -> tuple[bytes, int]:
  """Reads a mono PCM16 WAV file and returns `(pcm_bytes, sample_rate_hz)`."""
  with wave.open(str(path), 'rb') as wf:
    channels = wf.getnchannels()
    sampwidth = wf.getsampwidth()
    sample_rate = wf.getframerate()
    raw = wf.readframes(wf.getnframes())
  if sampwidth != 2:
    raise ValueError(f'Expected 16-bit PCM WAV at {path}, got {sampwidth*8}b.')
  if channels == 1:
    return raw, sample_rate
  # Downmix interleaved multi-channel PCM16 to mono by averaging channels.
  samples = array.array('h')
  samples.frombytes(raw)
  mono = array.array('h')
  for i in range(0, len(samples) - channels + 1, channels):
    mono.append(int(sum(samples[i : i + channels]) / channels))
  return mono.tobytes(), sample_rate


def write_pcm16_wav(
    path: pathlib.Path,
    pcm_bytes: bytes,
    sample_rate_hz: int = DEFAULT_INPUT_SAMPLE_RATE_HZ,
) -> pathlib.Path:
  """Writes little-endian mono PCM16 bytes to a `.wav` file."""
  path.parent.mkdir(parents=True, exist_ok=True)
  usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
  with wave.open(str(path), 'wb') as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sample_rate_hz)
    wf.writeframes(pcm_bytes[:usable_len])
  return path


def build_tone_pcm16(
    duration_sec: float,
    *,
    freq_hz: float = 440.0,
    amplitude: int = 8000,
    sample_rate_hz: int = DEFAULT_INPUT_SAMPLE_RATE_HZ,
) -> bytes:
  """Generates synthetic mono PCM16 sine-wave audio for tones and tests."""
  num_samples = max(0, int(duration_sec * sample_rate_hz))
  samples = array.array(
      'h',
      (
          int(
              amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate_hz)
          )
          for i in range(num_samples)
      ),
  )
  return samples.tobytes()


class EnergyVad:
  """Stateful frame-by-frame RMS voice activity detector and endpointer."""

  def __init__(
      self,
      config: VadConfig | None = None,
      *,
      use_barge_in_threshold: bool = False,
  ):
    """Initializes the VAD with idle or barge-in threshold settings."""
    self._cfg = config or VadConfig()
    self._threshold = (
        self._cfg.barge_in_rms_threshold
        if use_barge_in_threshold
        else self._cfg.speech_rms_threshold
    )
    self._pre_roll: collections.deque[bytes] = collections.deque(
        maxlen=max(1, self._cfg.pre_roll_frames)
    )
    self._in_speech = False
    self._consecutive_speech = 0
    self._consecutive_silence = 0
    self._buffer = bytearray()
    self._max_bytes = int(
        self._cfg.max_utterance_sec * self._cfg.sample_rate_hz * 2
    )

  @property
  def in_speech(self) -> bool:
    """Whether speech onset has been detected and not yet endpointed."""
    return self._in_speech

  def reset(self) -> None:
    """Clears buffered audio and returns the detector to idle state."""
    self._pre_roll.clear()
    self._in_speech = False
    self._consecutive_speech = 0
    self._consecutive_silence = 0
    self._buffer.clear()

  def feed_frame(self, frame_bytes: bytes) -> VadFrameEvent:
    """Processes one PCM16 frame and emits onset/endpointing transitions."""
    rms = compute_pcm16_rms(frame_bytes)
    is_speech = rms >= self._threshold
    speech_started = False

    if not self._in_speech:
      self._pre_roll.append(frame_bytes)
      if is_speech:
        self._consecutive_speech += 1
        if self._consecutive_speech >= self._cfg.speech_start_frames:
          self._in_speech = True
          self._consecutive_silence = 0
          speech_started = True
          for prev in self._pre_roll:
            self._buffer.extend(prev)
          self._pre_roll.clear()
      else:
        self._consecutive_speech = 0
      return VadFrameEvent(
          rms=rms,
          is_speech_frame=is_speech,
          speech_started=speech_started,
      )

    self._buffer.extend(frame_bytes)
    if is_speech:
      self._consecutive_silence = 0
    else:
      self._consecutive_silence += 1

    if (
        self._consecutive_silence >= self._cfg.speech_end_frames
        or len(self._buffer) >= self._max_bytes
    ):
      pcm = bytes(self._buffer)
      self.reset()
      return VadFrameEvent(
          rms=rms,
          is_speech_frame=is_speech,
          utterance_complete=True,
          utterance_pcm=pcm,
      )
    return VadFrameEvent(rms=rms, is_speech_frame=is_speech)

  def flush(self) -> bytes:
    """Returns any buffered in-progress utterance on EOF and resets state."""
    if not self._in_speech or not self._buffer:
      self.reset()
      return b''
    pcm = bytes(self._buffer)
    self.reset()
    return pcm


class AudioInputStream(Protocol):
  """Frame-oriented 16 kHz mono PCM16 input stream (mic or WAV replay)."""

  @property
  def sample_rate_hz(self) -> int:
    """Sample rate of returned PCM16 frames."""

  @property
  def eof(self) -> bool:
    """True once the underlying audio stream has reached EOF."""

  def read_frame(self) -> bytes:
    """Returns the next PCM16 frame, or `b''` on EOF."""

  def close(self) -> None:
    """Releases underlying microphone or file handles."""


class WavFileAudioStream:
  """Streams a fixed 16 kHz PCM16 WAV file (optionally preceded by silence)."""

  def __init__(
      self,
      wav_path: pathlib.Path,
      *,
      frame_ms: int = DEFAULT_FRAME_MS,
      lead_silence_sec: float = 0.0,
      tail_silence_sec: float = 0.5,
      realtime: bool = False,
  ):
    """Loads `wav_path` and configures optional silence padding."""
    pcm, sample_rate = read_pcm16_wav(wav_path)
    self._sample_rate = sample_rate
    self._frame_ms = frame_ms
    self._frame_bytes = int(sample_rate * frame_ms / 1000) * 2
    lead_bytes = b'\x00' * (int(lead_silence_sec * sample_rate) * 2)
    tail_bytes = b'\x00' * (int(tail_silence_sec * sample_rate) * 2)
    self._pcm = lead_bytes + pcm + tail_bytes
    self._offset = 0
    self._realtime = realtime

  @property
  def sample_rate_hz(self) -> int:
    """Sample rate of the loaded WAV file in Hz."""
    return self._sample_rate

  @property
  def eof(self) -> bool:
    """True once all frames have been read."""
    return self._offset >= len(self._pcm)

  def read_frame(self) -> bytes:
    """Returns the next PCM16 frame, or `b''` after EOF."""
    if self._offset >= len(self._pcm):
      return b''
    if self._realtime:
      time.sleep(self._frame_ms / 1000.0)
    end = min(len(self._pcm), self._offset + self._frame_bytes)
    chunk = self._pcm[self._offset : end]
    self._offset = end
    if len(chunk) < self._frame_bytes:
      chunk += b'\x00' * (self._frame_bytes - len(chunk))
    return chunk

  def close(self) -> None:
    """Marks the stream as exhausted."""
    self._offset = len(self._pcm)


def detect_mic_capture_command(
    *, sample_rate_hz: int = DEFAULT_INPUT_SAMPLE_RATE_HZ
) -> list[str]:
  """Builds an OS-native command piping 16 kHz mono s16le PCM to stdout."""
  raw_format = [
      '-t',
      'raw',
      '-b',
      '16',
      '-e',
      'signed-integer',
      '-c',
      '1',
      '-r',
      str(sample_rate_hz),
      '-',
  ]
  rec_bin = shutil.which('rec')
  if rec_bin:
    return [rec_bin, '-q', *raw_format]
  sox_bin = shutil.which('sox')
  if sox_bin:
    return [sox_bin, '-q', '-d', *raw_format]
  sys_name = platform.system().lower()
  ffmpeg_bin = shutil.which('ffmpeg')
  if ffmpeg_bin and sys_name != 'windows':
    if sys_name == 'darwin':
      return [
          ffmpeg_bin,
          '-loglevel',
          'error',
          '-f',
          'avfoundation',
          '-i',
          ':0',
          '-ac',
          '1',
          '-ar',
          str(sample_rate_hz),
          '-f',
          's16le',
          'pipe:1',
      ]
    return [
        ffmpeg_bin,
        '-loglevel',
        'error',
        '-f',
        'pulse',
        '-i',
        'default',
        '-ac',
        '1',
        '-ar',
        str(sample_rate_hz),
        '-f',
        's16le',
        'pipe:1',
    ]
  arecord_bin = shutil.which('arecord')
  if arecord_bin:
    return [
        arecord_bin,
        '-q',
        '-f',
        'S16_LE',
        '-c',
        '1',
        '-r',
        str(sample_rate_hz),
        '-t',
        'raw',
    ]
  raise RuntimeError(
      'No microphone capture binary found (tried rec, sox, ffmpeg, arecord). '
      'Install sox (`brew install sox` on macOS, `sudo apt install sox` on '
      'Linux, or SoX on Windows).'
  )


class LiveMicAudioStream:
  """Captures live 16 kHz mono PCM16 frames from the system microphone."""

  def __init__(
      self,
      *,
      sample_rate_hz: int = DEFAULT_INPUT_SAMPLE_RATE_HZ,
      frame_ms: int = DEFAULT_FRAME_MS,
      command: Sequence[str] | None = None,
  ):
    """Starts the microphone capture subprocess."""
    self._sample_rate = sample_rate_hz
    self._frame_bytes = int(sample_rate_hz * frame_ms / 1000) * 2
    cmd = list(
        command
        if command is not None
        else detect_mic_capture_command(sample_rate_hz=sample_rate_hz)
    )
    self._proc: subprocess.Popen[bytes] | None = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    self._eof = False

  @property
  def sample_rate_hz(self) -> int:
    """Capture sample rate in Hz."""
    return self._sample_rate

  @property
  def eof(self) -> bool:
    """True once the capture subprocess stdout has closed."""
    return self._eof

  def read_frame(self) -> bytes:
    """Reads one PCM16 frame from the microphone capture subprocess."""
    proc = self._proc
    if proc is None or proc.stdout is None:
      self._eof = True
      return b''
    buf = bytearray()
    while len(buf) < self._frame_bytes:
      chunk = proc.stdout.read(self._frame_bytes - len(buf))
      if not chunk:
        self._eof = True
        break
      buf.extend(chunk)
    return bytes(buf)

  def close(self) -> None:
    """Stops the recorder subprocess."""
    proc = self._proc
    self._proc = None
    if proc is not None:
      # Ends a read on another thread before its pipe is closed.
      proc.terminate()
      try:
        proc.wait(timeout=2)
      except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
      if proc.stdout is not None:
        proc.stdout.close()


class BackgroundAudioStream:
  """Keeps an input stream open and reads it on a background thread.

  Opening a microphone takes time and can switch a Bluetooth headset to another
  audio profile, which clips whatever is said or played meanwhile. Keeping one
  stream open for the whole session avoids both.
  """

  def __init__(self, source: AudioInputStream, *, max_frames: int = 1500):
    """Starts the background reader thread wrapping `source`."""
    self._source = source
    self._frames: queue.Queue[bytes] = queue.Queue(maxsize=max_frames)
    self._eof = False
    self._closed = threading.Event()
    self._thread = threading.Thread(target=self._read_loop, daemon=True)
    self._thread.start()

  def _read_loop(self) -> None:
    """Moves frames from the source to the queue until the stream ends."""
    while not self._closed.is_set():
      try:
        frame = self._source.read_frame()
      except (OSError, ValueError):
        if not self._closed.is_set():
          self._eof = True
          raise
        frame = b''  # The source was closed during the read.
      if not frame:
        self._eof = True
        return
      try:
        self._frames.put_nowait(frame)
      except queue.Full:
        # Drop the oldest audio rather than falling behind.
        try:
          self._frames.get_nowait()
        except queue.Empty:
          pass
        self._frames.put_nowait(frame)

  @property
  def sample_rate_hz(self) -> int:
    """Sample rate of the wrapped input stream in Hz."""
    return self._source.sample_rate_hz

  @property
  def eof(self) -> bool:
    """True once the wrapped stream ended and buffered frames are drained."""
    return self._eof and self._frames.empty()

  def read_frame(self, timeout_sec: float = 0.1) -> bytes:
    """Returns the next frame, or `b''` if none arrives within the timeout."""
    try:
      return self._frames.get(timeout=timeout_sec)
    except queue.Empty:
      return b''

  def close(self) -> None:
    """Stops the background thread and closes the wrapped stream."""
    self._closed.set()
    self._source.close()
    self._thread.join(timeout=2)


def detect_pcm_player_command(sample_rate_hz: int) -> list[str] | None:
  """Returns a command that plays raw mono PCM16 from stdin, or None."""
  raw_format = [
      '-t',
      'raw',
      '-b',
      '16',
      '-e',
      'signed-integer',
      '-c',
      '1',
      '-r',
      str(sample_rate_hz),
      '-',
  ]
  play_bin = shutil.which('play')  # Installed with sox on POSIX.
  if play_bin is not None:
    return [play_bin, '-q', '--buffer', '2048', *raw_format]
  sox_bin = shutil.which('sox')  # Works on Windows, macOS, and Linux.
  if sox_bin is not None:
    return [sox_bin, '-q', '--buffer', '2048', *raw_format, '-d']
  return None


class StreamingSpeaker:
  """Plays PCM16 speech as it arrives and can be silenced immediately.

  The output device stays open and is fed silence between replies, so the start
  of a reply is not lost while a Bluetooth headset wakes up.
  """

  _CHUNK_SEC = 0.02
  # Audio handed to the player ahead of time. It cannot be taken back, so this
  # bounds how long speech continues after `clear()`.
  _LEAD_SEC = 0.12

  def __init__(self, sample_rate_hz: int = 24000, command: Sequence[str] = ()):
    """Starts the persistent streaming audio player subprocess."""
    cmd = list(command) or detect_pcm_player_command(sample_rate_hz)
    if not cmd:
      raise RuntimeError('No streaming player found. Install sox.')
    self._sample_rate_hz = sample_rate_hz
    self._chunk_bytes = int(sample_rate_hz * self._CHUNK_SEC) * 2
    self._lock = threading.Lock()
    self._pending = bytearray()
    self._closed = threading.Event()
    self._proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    self._thread = threading.Thread(target=self._write_loop, daemon=True)
    self._thread.start()

  def _write_loop(self) -> None:
    """Feeds the player at real-time speed, padding with silence."""
    stdin = self._proc.stdin
    if stdin is None:
      return
    next_write = time.monotonic()
    while not self._closed.is_set():
      with self._lock:
        chunk = bytes(self._pending[: self._chunk_bytes])
        del self._pending[: self._chunk_bytes]
      try:
        stdin.write(chunk.ljust(self._chunk_bytes, b'\x00'))
        stdin.flush()
      except (OSError, ValueError):
        return
      next_write += self._CHUNK_SEC
      delay = next_write - self._LEAD_SEC - time.monotonic()
      if delay > 0:
        time.sleep(delay)
      elif delay < -1.0:
        next_write = time.monotonic()  # The process was suspended.

  def play(self, pcm16: bytes, sample_rate_hz: int) -> None:
    """Queues speech to play after anything already queued."""
    if sample_rate_hz != self._sample_rate_hz:
      raise ValueError(
          f'Expected {self._sample_rate_hz} Hz speech, got {sample_rate_hz} Hz.'
      )
    with self._lock:
      self._pending.extend(pcm16)

  def is_speaking(self) -> bool:
    """Returns True while queued speech bytes remain to be played."""
    with self._lock:
      return bool(self._pending)

  def clear(self) -> None:
    """Drops queued speech so that playback stops at once."""
    with self._lock:
      self._pending.clear()

  def close(self) -> None:
    """Stops the player without playing queued speech."""
    self._closed.set()
    self._thread.join(timeout=1)
    # Ends a write on the other thread before its pipe is closed.
    self._proc.terminate()
    try:
      self._proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
      self._proc.kill()
      self._proc.wait()
    self._thread.join(timeout=1)
    if self._proc.stdin is not None:
      with contextlib.suppress(OSError):  # Unplayed speech cannot be flushed.
        self._proc.stdin.close()


def open_headset(
    settle_sec: float = 2.0,
) -> tuple[BackgroundAudioStream, StreamingSpeaker]:
  """Opens the microphone and then the speaker, and plays a ready tone.

  Opening the microphone of a Bluetooth headset switches it to a call profile
  with another sample rate. A player that is already open goes silent, so the
  speaker is opened only after the switch.

  Args:
    settle_sec: Time to wait for the headset to switch.

  Returns:
    The open microphone and speaker. The caller must close both.
  """
  microphone = BackgroundAudioStream(LiveMicAudioStream())
  time.sleep(settle_sec)
  try:
    speaker = StreamingSpeaker()
  except (OSError, RuntimeError):
    microphone.close()
    raise
  tone = build_tone_pcm16(
      0.25, freq_hz=660.0, amplitude=5000, sample_rate_hz=24000
  )
  speaker.play(tone, 24000)
  return microphone, speaker
