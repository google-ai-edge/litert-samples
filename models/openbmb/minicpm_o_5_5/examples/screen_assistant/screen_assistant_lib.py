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
"""Continuous live screen interaction demo powered by MiniCPM-o 5.5.

Periodically captures desktop screen frames (macOS `screencapture` or a replay
directory of frames), detects visual changes, indexes screen observations into
a local personal memory store, and answers live multimodal text/voice queries
about both the current screen and previously viewed windows — optionally
speaking replies back as 24 kHz WAV audio.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import datetime
import hashlib
import json
import pathlib
import subprocess
import time
from typing import Any, Protocol, TextIO

from models.openbmb.minicpm_o_5_5.examples.omni_client import agent as agent_lib
from models.openbmb.minicpm_o_5_5.examples.omni_client import terminal

_IMAGE_SUFFIXES = frozenset({'.png', '.jpg', '.jpeg', '.webp'})

DEFAULT_SCREEN_OBSERVATION_PROMPT = (
    'Briefly summarize the active window, key UI elements, and any important '
    'numbers or text visible on this screen in 1 to 2 concise sentences.'
)


@dataclasses.dataclass(frozen=True)
class ScreenObservation:
  """One recorded screen observation event in a continuous session.

  Attributes:
    frame_index: One-based capture tick index.
    timestamp_utc: ISO-8601 UTC timestamp of the capture.
    frame_path: Path to the captured image file.
    changed: Whether the frame differed from the previous capture.
    summary: MiniCPM-o 5.5 visual summary (empty when `changed` is False).
    latency_sec: Visual inference latency in seconds.
  """

  frame_index: int
  timestamp_utc: str
  frame_path: str
  changed: bool
  summary: str = ''
  latency_sec: float = 0.0


@dataclasses.dataclass(frozen=True)
class ScriptedScreenQuery:
  """One scheduled user query executed after a specified screen frame tick.

  Attributes:
    after_frame: One-based frame index after which to ask this question.
    question: Text question for the assistant.
    audio_path: Optional 16 kHz WAV spoken question path.
    attach_latest_frame: Whether to also attach the current screen image.
    generate_audio: Whether to request 24 kHz synthesized voice reply.
  """

  after_frame: int
  question: str
  audio_path: str = ''
  attach_latest_frame: bool = True
  generate_audio: bool = False


class ScreenCapturer(Protocol):
  """Protocol for capturing sequential desktop or video frames."""

  def capture(self, output_dir: pathlib.Path, frame_index: int) -> str | None:
    """Captures the next frame and returns its path, or None if exhausted."""


class MacOsScreenCapturer:
  """Captures live macOS desktop screenshots via `/usr/sbin/screencapture`."""

  def __init__(self, display_id: int = 0):
    """Initializes the macOS screen capturer.

    Args:
      display_id: Optional macOS display index (`0` captures the main display).
    """
    self._display_id = display_id

  def capture(self, output_dir: pathlib.Path, frame_index: int) -> str | None:
    """Captures one silent JPEG screenshot of the current desktop."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / f'screen_{frame_index:04d}.jpg'
    cmd = ['/usr/sbin/screencapture', '-x', '-t', 'jpg']
    if self._display_id > 0:
      cmd.extend(['-D', str(self._display_id)])
    cmd.append(str(dest))
    subprocess.run(cmd, check=True)
    return str(dest)


class DirectoryReplayCapturer:
  """Replays sorted image frames from a folder as a continuous screen stream."""

  def __init__(self, frames_dir: pathlib.Path):
    """Initializes the capturer with sorted images inside `frames_dir`."""
    self._frames = tuple(
        sorted(
            p
            for p in frames_dir.iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
        )
    )
    self._cursor = 0

  def capture(self, output_dir: pathlib.Path, frame_index: int) -> str | None:
    """Returns the next image path from the replay folder, or None when done."""
    del output_dir, frame_index
    if self._cursor >= len(self._frames):
      return None
    frame = self._frames[self._cursor]
    self._cursor += 1
    return str(frame)


def _sha256_file(path: pathlib.Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


class LiveScreenAssistant:
  """Continuous screen-watching + memory + voice assistant for MiniCPM-o 5.5."""

  def __init__(
      self,
      agent: agent_lib.OmniMemoryAgent,
      *,
      output_dir: pathlib.Path,
      observation_prompt: str = DEFAULT_SCREEN_OBSERVATION_PROMPT,
      auto_play_audio: bool = False,
      clock_fn: Callable[[], datetime.datetime] | None = None,
  ):
    """Initializes the continuous live screen assistant.

    Args:
      agent: Underlying multimodal + memory + tool-calling agent.
      output_dir: Directory where captured frames, WAV replies, and traces go.
      observation_prompt: Prompt sent to MiniCPM-o 5.5 for each changed frame.
      auto_play_audio: When True on macOS, plays synthesized WAV via `afplay`.
      clock_fn: Optional UTC clock callback for deterministic tests. Passing
        `None` uses the system UTC clock.
    """
    self._agent = agent
    self._output_dir = output_dir
    self._observation_prompt = observation_prompt
    self._auto_play_audio = auto_play_audio
    self._clock_fn = clock_fn or (
        lambda: datetime.datetime.now(datetime.timezone.utc)
    )
    self._last_frame_hash = ''
    self._latest_frame_path = ''
    self._observations: list[ScreenObservation] = []
    self._trace_events: list[dict[str, Any]] = []
    self._reply_counter = 0
    self._player: subprocess.Popen[bytes] | None = None

  @property
  def latest_frame_path(self) -> str:
    """Path of the most recently captured screen frame, or empty string."""
    return self._latest_frame_path

  @property
  def observations(self) -> tuple[ScreenObservation, ...]:
    """Ordered tuple of all screen observations processed so far."""
    return tuple(self._observations)

  @property
  def trace_events(self) -> tuple[dict[str, Any], ...]:
    """Structured timeline events suitable for JSONL export or playback."""
    return tuple(self._trace_events)

  def observe_frame(
      self, frame_path: str, frame_index: int
  ) -> ScreenObservation:
    """Analyzes a screen frame if visually changed and indexes it in memory."""
    now_iso = self._clock_fn().isoformat()
    file_hash = _sha256_file(pathlib.Path(frame_path))
    self._latest_frame_path = frame_path

    if file_hash == self._last_frame_hash:
      obs = ScreenObservation(
          frame_index=frame_index,
          timestamp_utc=now_iso,
          frame_path=frame_path,
          changed=False,
      )
      self._observations.append(obs)
      self._trace_events.append({
          'type': 'screen_unchanged',
          'frame_index': frame_index,
          'timestamp_utc': now_iso,
          'frame_path': frame_path,
      })
      return obs

    self._last_frame_hash = file_hash
    res = self._agent.run_turn(
        self._observation_prompt,
        image_path=frame_path,
        generate_audio=False,
        reset_session=True,
    )
    memory_entry = f'[Screen frame #{frame_index}] {res.text}'
    self._agent.remember(
        memory_entry,
        tags=('screen', f'frame_{frame_index}'),
        source='screen',
    )
    obs = ScreenObservation(
        frame_index=frame_index,
        timestamp_utc=now_iso,
        frame_path=frame_path,
        changed=True,
        summary=res.text,
        latency_sec=res.latency_sec,
    )
    self._observations.append(obs)
    self._trace_events.append({
        'type': 'screen_observed',
        'frame_index': frame_index,
        'timestamp_utc': now_iso,
        'frame_path': frame_path,
        'summary': res.text,
        'latency_sec': res.latency_sec,
    })
    return obs

  def ask_about_screen(
      self,
      question: str,
      *,
      audio_path: str = '',
      attach_latest_frame: bool = True,
      generate_audio: bool = False,
  ) -> agent_lib.AgentTurnResult:
    """Answers a live user question using current screen + screen memory."""
    self.stop_speaking()
    self._reply_counter += 1
    self._output_dir.mkdir(parents=True, exist_ok=True)
    wav_out = (
        str(self._output_dir / f'screen_reply_{self._reply_counter:03d}.wav')
        if generate_audio
        else ''
    )
    image_path = self._latest_frame_path if attach_latest_frame else ''
    res = self._agent.run_turn(
        question,
        image_path=image_path,
        audio_path=audio_path,
        generate_audio=generate_audio,
        wav_output_path=wav_out,
        reset_session=True,
    )
    self._trace_events.append({
        'type': 'user_query',
        'timestamp_utc': self._clock_fn().isoformat(),
        'question': question,
        'image_path': image_path,
        'audio_path': audio_path,
        'answer': res.text,
        'recall_hits': [note.text for note in res.recall_hits],
        'tool_calls': [
            {'name': rec.name, 'output': rec.output}
            for rec in res.tool_calls_executed
        ],
        'wav_path': res.wav_output_path,
        'audio_duration_sec': res.audio_duration_sec,
        'latency_sec': res.latency_sec,
    })
    if self._auto_play_audio and res.wav_output_path:
      # Runs in the background, so that the user can read and ask on.
      self._player = subprocess.Popen(['/usr/bin/afplay', res.wav_output_path])
    return res

  def finish_speaking(self) -> None:
    """Waits until the answer has been read aloud."""
    if self._player is not None:
      self._player.wait()
      self._player = None

  def stop_speaking(self) -> None:
    """Stops the answer that is being read aloud, if any."""
    if self._player is not None:
      self._player.terminate()
    self.finish_speaking()

  def write_trace(self, trace_path: pathlib.Path) -> None:
    """Writes all recorded session events as JSONL to `trace_path`."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open('w', encoding='utf-8') as f:
      for event in self._trace_events:
        f.write(json.dumps(event, ensure_ascii=False) + '\n')

  def run_continuous_session(
      self,
      capturer: ScreenCapturer,
      *,
      max_frames: int,
      interval_sec: float = 0.0,
      queries: Sequence[ScriptedScreenQuery] = (),
      out: TextIO,
      sleep_fn: Callable[[float], None] = time.sleep,
  ) -> tuple[agent_lib.AgentTurnResult, ...]:
    """Runs a continuous screen-capture, memory-indexing, and Q&A session."""
    query_map: dict[int, list[ScriptedScreenQuery]] = {}
    for q in queries:
      query_map.setdefault(q.after_frame, []).append(q)

    answers: list[agent_lib.AgentTurnResult] = []
    frames_dir = self._output_dir / 'frames'
    for frame_idx in range(1, max_frames + 1):
      frame_path = capturer.capture(frames_dir, frame_idx)
      if frame_path is None:
        break
      obs = self.observe_frame(frame_path, frame_idx)
      if obs.changed:
        out.write(
            f'[Frame #{frame_idx}] ({obs.latency_sec:.2f}s) '
            f'{pathlib.Path(frame_path).name}\n'
            f'  Screen Memory+: {obs.summary}\n'
        )
      else:
        out.write(f'[Frame #{frame_idx}] (unchanged screen, skipped)\n')
      out.flush()

      for query in query_map.get(frame_idx, ()):
        res = self.ask_about_screen(
            query.question,
            audio_path=query.audio_path,
            attach_latest_frame=query.attach_latest_frame,
            generate_audio=query.generate_audio,
        )
        answers.append(res)
        out.write(
            f'  User> {query.question}\n'
            f'  Assistant ({res.latency_sec:.2f}s)> {res.text}\n'
        )
        if res.recall_hits:
          out.write(f'  [Recalled {len(res.recall_hits)} screen note(s)]\n')
        if res.wav_output_path:
          out.write(
              f'  [Speech WAV ({res.audio_duration_sec:.2f}s) -> '
              f'{res.wav_output_path}]\n'
          )
        out.flush()
        self.finish_speaking()

      if interval_sec > 0.0 and frame_idx < max_frames:
        sleep_fn(interval_sec)

    self.write_trace(self._output_dir / 'session_trace.jsonl')
    return tuple(answers)


def run_live_screen_repl(
    assistant: LiveScreenAssistant,
    capturer: ScreenCapturer,
    *,
    output_dir: pathlib.Path,
    generate_audio: bool,
    inp: TextIO,
    out: TextIO,
) -> None:
  """Runs an interactive live screen-watching REPL.

  Supported commands: `/snap`, `/memories`, `/audio <wav>`, `/voice on|off`,
  and `/quit`.

  Args:
    assistant: Live screen assistant managing observations and queries.
    capturer: Frame source invoked on `/snap` and before each question.
    output_dir: Directory where captured frames and session traces are saved.
    generate_audio: Initial state for 24 kHz spoken voice replies.
    inp: Input stream providing interactive lines.
    out: Output stream receiving assistant replies and status updates.
  """
  frames_dir = output_dir / 'frames'
  frame_idx = 0
  voice_enabled = generate_audio
  pending_audio = ''

  out.write(
      'Ask MiniCPM-o 5.5 about your screen, as often as you like. It looks at'
      ' the screen before each answer.\n'
      'Commands: /snap, /memories, /audio <wav>, /voice on|off, /quit\n'
  )
  out.flush()

  for line in terminal.read_lines(inp, out):
    if line in ('/quit', '/exit'):
      out.write('Bye!\n')
      out.flush()
      break
    if line == '/snap':
      frame_idx += 1
      path = capturer.capture(frames_dir, frame_idx)
      if path is None:
        out.write('[No more frames available]\n')
      else:
        obs = assistant.observe_frame(path, frame_idx)
        if obs.changed:
          out.write(
              f'[Captured frame #{frame_idx} ({obs.latency_sec:.2f}s)]: '
              f'{obs.summary}\n'
          )
        else:
          out.write(f'[Frame #{frame_idx} unchanged]\n')
      out.flush()
      continue
    if line == '/memories':
      for idx, obs in enumerate(assistant.observations, start=1):
        if obs.changed:
          out.write(f'  {idx}. [frame #{obs.frame_index}] {obs.summary}\n')
      out.flush()
      continue
    if line.startswith('/audio '):
      pending_audio = line[len('/audio ') :].strip()
      out.write(f'[Attached audio: {pending_audio}]\n')
      out.flush()
      continue
    if line.startswith('/voice '):
      setting = line[len('/voice ') :].strip().lower()
      voice_enabled = setting in ('on', 'true', '1')
      out.write(f'[Voice output: {"on" if voice_enabled else "off"}]\n')
      out.flush()
      continue

    frame_idx += 1
    captured = capturer.capture(frames_dir, frame_idx)
    if captured is not None:
      obs = assistant.observe_frame(captured, frame_idx)
      if obs.changed:
        out.write(f'[Screen updated #{frame_idx}: {obs.summary}]\n')

    res = assistant.ask_about_screen(
        line,
        audio_path=pending_audio,
        attach_latest_frame=bool(assistant.latest_frame_path),
        generate_audio=voice_enabled,
    )
    pending_audio = ''
    out.write(f'assistant ({res.latency_sec:.2f}s)> {res.text}\n')
    if res.wav_output_path:
      out.write(f'[Saved speech -> {res.wav_output_path}]\n')
    out.flush()

  assistant.write_trace(output_dir / 'session_trace.jsonl')
