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

from collections.abc import Sequence
import datetime
import io
import json
import pathlib
import subprocess
from unittest import mock

from absl.testing import absltest

from models.openbmb.minicpm_o_5_5.examples.omni_client import agent as agent_lib
from models.openbmb.minicpm_o_5_5.examples.omni_client import backends
from models.openbmb.minicpm_o_5_5.examples.screen_assistant import screen_assistant_lib


class _FakeOmniBackend:
  """In-memory fake backend returning scripted screen observations & answers."""

  def __init__(self, replies: Sequence[str]):
    self._replies = list(replies)
    self.requests: list[backends.BackendTurnRequest] = []

  def generate(
      self, request: backends.BackendTurnRequest
  ) -> backends.BackendTurnResponse:
    self.requests.append(request)
    text = self._replies.pop(0) if self._replies else 'ok'
    wav_path = request.wav_output_path if request.generate_audio else ''
    return backends.BackendTurnResponse(
        text=text,
        wav_output_path=wav_path,
        audio_duration_sec=1.5 if wav_path else 0.0,
        latency_sec=0.25,
    )

  def search_remote_recall(self, query: str, limit: int = 3) -> Sequence[str]:
    del query, limit
    return ()

  def reset(self) -> None:
    pass

  def close(self) -> None:
    pass


class LiveScreenLibTest(absltest.TestCase):

  def test_continuous_session_deduplicates_unchanged_frames_and_recalls(self):
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    frames_dir = tmp_dir / 'input_frames'
    frames_dir.mkdir()
    out_dir = tmp_dir / 'out'
    (frames_dir / '01_red.png').write_bytes(b'220, 30, 30')
    (frames_dir / '02_red_dup.png').write_bytes(b'220, 30, 30')
    (frames_dir / '03_blue.png').write_bytes(b'30, 60, 220')

    backend = _FakeOmniBackend([
        'Screen shows a product label with batch 0101.',
        'Screen switched to a blue dashboard showing latency 0.4s.',
        'Earlier on screen #1, the product label showed batch 0101.',
    ])
    agent = agent_lib.OmniMemoryAgent(backend=backend)
    fixed_clock = lambda: datetime.datetime(
        2026, 12, 30, 15, 0, tzinfo=datetime.timezone.utc
    )
    assistant = screen_assistant_lib.LiveScreenAssistant(
        agent, output_dir=out_dir, clock_fn=fixed_clock
    )
    capturer = screen_assistant_lib.DirectoryReplayCapturer(frames_dir)
    out = io.StringIO()

    answers = assistant.run_continuous_session(
        capturer,
        max_frames=3,
        queries=(
            screen_assistant_lib.ScriptedScreenQuery(
                after_frame=3,
                question='What batch number was on the product label earlier?',
                generate_audio=True,
            ),
        ),
        out=out,
        sleep_fn=lambda _: None,
    )

    # Frame #2 is byte-identical to #1 and must skip VLM inference.
    self.assertLen(assistant.observations, 3)
    self.assertTrue(assistant.observations[0].changed)
    self.assertFalse(assistant.observations[1].changed)
    self.assertTrue(assistant.observations[2].changed)
    self.assertLen(backend.requests, 3)
    self.assertLen(answers, 1)
    self.assertIn('batch 0101', answers[0].text)
    self.assertNotEmpty(answers[0].recall_hits)
    self.assertIn('screen_reply_001.wav', answers[0].wav_output_path)

    trace_path = out_dir / 'session_trace.jsonl'
    self.assertTrue(trace_path.exists())
    events = [
        json.loads(line)
        for line in trace_path.read_text('utf-8').splitlines()
        if line.strip()
    ]
    self.assertEqual(
        [
            'screen_observed',
            'screen_unchanged',
            'screen_observed',
            'user_query',
        ],
        [e['type'] for e in events],
    )

  def test_macos_screen_capturer_invokes_screencapture(self):
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    mock_run = self.enter_context(
        mock.patch.object(subprocess, 'run', autospec=True)
    )
    capturer = screen_assistant_lib.MacOsScreenCapturer(display_id=1)
    captured_path = capturer.capture(tmp_dir, frame_index=2)
    self.assertEqual(str(tmp_dir / 'screen_0002.jpg'), captured_path)
    cmd = mock_run.call_args.args[0]
    self.assertEqual(
        [
            '/usr/sbin/screencapture',
            '-x',
            '-t',
            'jpg',
            '-D',
            '1',
            str(tmp_dir / 'screen_0002.jpg'),
        ],
        cmd,
    )

  def test_a_new_question_stops_the_answer_that_is_read_aloud(self):
    backend = mock.Mock()
    backend.search_remote_recall.return_value = ()
    backend.generate.return_value = backends.BackendTurnResponse(
        text='A page.', wav_output_path='answer.wav'
    )
    assistant = screen_assistant_lib.LiveScreenAssistant(
        agent_lib.OmniMemoryAgent(backend=backend),
        output_dir=pathlib.Path(self.create_tempdir().full_path),
        auto_play_audio=True,
    )
    popen = self.enter_context(
        mock.patch.object(subprocess, 'Popen', autospec=True)
    )

    assistant.ask_about_screen('What is this?', generate_audio=True)
    popen.return_value.terminate.assert_not_called()
    assistant.ask_about_screen('And now?', generate_audio=True)

    popen.return_value.terminate.assert_called_once_with()
    self.assertEqual(
        [mock.call(['/usr/bin/afplay', 'answer.wav'])] * 2, popen.call_args_list
    )

  def test_live_screen_repl_snap_memories_and_question(self):
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    frames_dir = tmp_dir / 'frames_in'
    frames_dir.mkdir()
    (frames_dir / '01.png').write_bytes(b'10, 200, 10')
    (frames_dir / '02.png').write_bytes(b'200, 200, 10')
    backend = _FakeOmniBackend([
        'Green terminal window.',
        'Yellow slide deck.',
        'You are viewing a yellow slide deck.',
    ])
    agent = agent_lib.OmniMemoryAgent(backend=backend)
    assistant = screen_assistant_lib.LiveScreenAssistant(
        agent, output_dir=tmp_dir / 'out'
    )
    capturer = screen_assistant_lib.DirectoryReplayCapturer(frames_dir)

    repl_in = io.StringIO('/snap\n/memories\nWhat am I viewing now?\n/quit\n')
    repl_out = io.StringIO()
    screen_assistant_lib.run_live_screen_repl(
        assistant,
        capturer,
        output_dir=tmp_dir / 'out',
        generate_audio=False,
        inp=repl_in,
        out=repl_out,
    )
    text = repl_out.getvalue()
    self.assertIn('Green terminal window.', text)
    self.assertIn('You are viewing a yellow slide deck.', text)
    self.assertIn('Bye!', text)


if __name__ == '__main__':
  absltest.main()
