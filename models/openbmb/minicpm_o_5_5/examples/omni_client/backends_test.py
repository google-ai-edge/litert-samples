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

import base64
import http.server
import io
import json
import pathlib
import subprocess
import threading
from typing import Any
from unittest import mock
import wave

from absl.testing import absltest
from absl.testing import parameterized

from models.openbmb.minicpm_o_5_5.examples.omni_client import backends


class _FakeStdin(io.StringIO):
  """Keeps what is written to a program."""

  def messages(self) -> list[Any]:
    return [json.loads(line) for line in self.getvalue().splitlines()]


class BackendsTest(parameterized.TestCase):

  def test_reads_the_tool_calls_that_it_writes(self):
    text = 'Heard: hi\n' + '\n'.join([
        backends.format_tool_call('search', query='长城'),
        backends.format_tool_call('note', title='a', text='b\nc'),
        backends.format_tool_call('talk'),
    ])

    calls = backends.parse_inline_tool_calls(text)

    self.assertEqual(
        [(c.name, c.arguments) for c in calls],
        [
            ('search', {'query': '长城'}),
            ('note', {'title': 'a', 'text': 'b\nc'}),
            ('talk', {}),
        ],
    )

  @parameterized.parameters(
      'Use <function=talk></function>.',
      '<tool_call><function=talk></function>',
  )
  def test_a_function_without_a_tool_call_is_text(self, text):
    self.assertEmpty(backends.parse_inline_tool_calls(text))

  def test_describes_each_tool_on_its_own_line(self):
    prompt = backends.format_tools(({'name': '搜索'}, {'name': 'b'}))

    self.assertIn('<tools>\n{"name": "搜索"}\n{"name": "b"}\n</tools>', prompt)

  def test_parse_inline_tool_calls(self):
    raw = (
        'Let me check.\n'
        '<tool_call>{"name": "get_hours", "arguments": {"store_name": "cafe"}}'
        '</tool_call>'
    )
    calls = backends.parse_inline_tool_calls(raw)
    self.assertLen(calls, 1)
    self.assertEqual('get_hours', calls[0].name)
    self.assertEqual({'store_name': 'cafe'}, calls[0].arguments)

  def test_server_backend_plays_speech_while_it_arrives(self):
    received: list[dict[str, object]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):

      def do_POST(self):  # pylint: disable=invalid-name
        length = int(self.headers['Content-Length'])
        received.append(json.loads(self.rfile.read(length)))
        self.send_response(200)
        self.end_headers()
        for delta in (
            {'content': 'Hello '},
            {'audio': {'data': base64.b64encode(b'ab').decode('ascii')}},
            {'content': 'there.'},
            {'audio': {'data': base64.b64encode(b'cd').decode('ascii')}},
        ):
          event = json.dumps({'choices': [{'delta': delta}]})
          self.wfile.write(f': wait\n\ndata: {event}\n\n'.encode('utf-8'))
        self.wfile.write(b'data: [DONE]\n\n')

      def log_message(self, fmt: str, *args: object) -> None:
        del fmt, args

    server = http.server.HTTPServer(('127.0.0.1', 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    self.addCleanup(server.server_close)
    self.addCleanup(server.shutdown)
    backend = backends.ServerBackend(
        f'http://127.0.0.1:{server.server_address[1]}', system_prompt='Be nice.'
    )
    played: list[tuple[bytes, int]] = []

    response = backend.generate(
        backends.BackendTurnRequest(
            messages=(),
            prompt_text='Hi',
            generate_audio=True,
            on_audio=lambda pcm, rate: played.append((pcm, rate)),
        )
    )

    self.assertEqual('Hello there.', response.text)
    self.assertEqual([(b'ab', 24000), (b'cd', 24000)], played)
    self.assertEqual(
        [
            {'role': 'system', 'content': 'Be nice.'},
            {'role': 'user', 'content': 'Hi'},
        ],
        received[0]['messages'],
    )

  def _start_fake_program(self, *answers: dict[str, object]) -> '_FakeStdin':
    """Makes `LocalBackend` start a program that writes `answers`."""
    process = mock.create_autospec(subprocess.Popen, instance=True)
    process.stdin = _FakeStdin()
    process.stdout = io.StringIO(
        'Loading the model\n'
        + ''.join(f'@@ {json.dumps(answer)}\n' for answer in answers)
    )
    process.poll.return_value = None
    process.wait.return_value = 1
    self.enter_context(
        mock.patch.object(
            subprocess, 'Popen', autospec=True, return_value=process
        )
    )
    return process.stdin

  def test_local_backend_sends_media_and_reads_speech(self):
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    image = tmp_dir / 'red.png'
    image.write_bytes(b'a picture')
    sound = base64.b64encode(b'abcd').decode('ascii')
    stdin = self._start_fake_program(
        {'ready': True},
        {'id': 1, 'text': 'It is red.'},
        {'id': 1, 'audio': sound, 'sample_rate': 24000},
        {'id': 1, 'finish': 'stop'},
    )
    backend = backends.LocalBackend(
        '/fake/stdio', '/fake/model.litertlm', system_prompt='Be nice.'
    )
    played: list[tuple[bytes, int]] = []

    response = backend.generate(
        backends.BackendTurnRequest(
            messages=(),
            prompt_text='Which color?',
            image_path=str(image),
            generate_audio=True,
            wav_output_path=str(tmp_dir / 'out.wav'),
            on_audio=lambda pcm, rate: played.append((pcm, rate)),
        )
    )

    self.assertEqual('It is red.', response.text)
    self.assertEqual([(b'abcd', 24000)], played)
    with wave.open(response.wav_output_path, 'rb') as wav:
      self.assertEqual(b'abcd', wav.readframes(10))
    (request,) = stdin.messages()
    self.assertEqual('Be nice.', request['system'])
    self.assertTrue(request['generate_audio'])
    image_part, text_part = request['messages'][0]['content']
    self.assertStartsWith(
        image_part['image_url']['url'], 'data:image/png;base64,'
    )
    self.assertEqual('Which color?', text_part['text'])

  def test_local_backend_repeats_earlier_turns_until_reset(self):
    stdin = self._start_fake_program(
        {'id': 1, 'text': 'Hello Lin.'},
        {'id': 1, 'finish': 'stop'},
        {'id': 2, 'text': 'Lin.'},
        {'id': 2, 'finish': 'stop'},
        {'id': 3, 'text': 'I do not know.'},
        {'id': 3, 'finish': 'stop'},
    )
    backend = backends.LocalBackend('/fake/stdio', '/fake/model.litertlm')

    for prompt in ('I am Lin.', 'Who am I?'):
      backend.generate(
          backends.BackendTurnRequest(messages=(), prompt_text=prompt)
      )
    backend.reset()
    backend.generate(
        backends.BackendTurnRequest(messages=(), prompt_text='Who am I?')
    )

    self.assertEqual(
        [
            'I am Lin.',
            (
                'Previous conversation:\nUser: I am Lin.\nAssistant: Hello Lin.'
                '\n\nCurrent user message:\nWho am I?'
            ),
            'Who am I?',
        ],
        [m['messages'][0]['content'] for m in stdin.messages()],
    )

  def test_local_backend_cancels_an_unwanted_answer_once(self):
    stdin = self._start_fake_program(
        {'id': 1, 'text': 'A long'},
        {'id': 1, 'text': ' story'},
        {'id': 1, 'finish': 'cancelled'},
    )
    cancelled = threading.Event()
    cancelled.set()

    backends.LocalBackend('/fake/stdio', '/fake/model.litertlm').generate(
        backends.BackendTurnRequest(
            messages=(), prompt_text='Tell a story.', cancelled=cancelled
        )
    )

    self.assertEqual([{'cancel': 1}], stdin.messages()[1:])

  @parameterized.named_parameters(
      ('request_fails', ({'id': 1, 'error': 'too long'},), 'too long'),
      ('program_stops', (), 'has stopped with code 1'),
  )
  def test_local_backend_reports_failures(self, answers, message):
    self._start_fake_program(*answers)
    backend = backends.LocalBackend('/fake/stdio', '/fake/model.litertlm')

    with self.assertRaisesRegex(RuntimeError, message):
      backend.generate(
          backends.BackendTurnRequest(messages=(), prompt_text='Hi')
      )

  def test_local_backend_shows_the_log_of_a_failed_program(self):
    program = pathlib.Path(self.create_tempdir().full_path) / 'stdio'
    program.write_text('#!/bin/sh\necho "No such model" >&2\nexit 3\n')
    program.chmod(0o755)
    backend = backends.LocalBackend(str(program), '/fake/model.litertlm')

    with self.assertRaisesRegex(RuntimeError, 'code 3:\nNo such model'):
      backend.generate(backends.BackendTurnRequest(prompt_text='Hi'))

  def test_local_backend_system_prompt_override(self):
    stdin = self._start_fake_program(
        {'id': 1, 'text': 'ok'},
        {'id': 1, 'finish': 'stop'},
        {'id': 2, 'text': 'ok'},
        {'id': 2, 'finish': 'stop'},
    )
    backend = backends.LocalBackend(
        '/fake/stdio', '/fake/model.litertlm', system_prompt='Default.'
    )

    backend.generate(
        backends.BackendTurnRequest(prompt_text='a', system_prompt='Override.')
    )
    backend.generate(backends.BackendTurnRequest(prompt_text='b'))

    self.assertEqual(
        ['Override.', 'Default.'], [m['system'] for m in stdin.messages()]
    )

  def test_server_backend_system_prompt_override(self):
    received: list[dict[str, Any]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):

      def do_POST(self):  # pylint: disable=invalid-name
        length = int(self.headers['Content-Length'])
        received.append(json.loads(self.rfile.read(length)))
        self.send_response(200)
        self.end_headers()
        body = json.dumps({'choices': [{'message': {'content': 'ok'}}]})
        self.wfile.write(body.encode('utf-8'))

      def log_message(self, fmt: str, *args: object) -> None:
        del fmt, args

    server = http.server.HTTPServer(('127.0.0.1', 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    self.addCleanup(server.server_close)
    self.addCleanup(server.shutdown)
    backend = backends.ServerBackend(
        f'http://127.0.0.1:{server.server_address[1]}', system_prompt='Default.'
    )

    backend.generate(
        backends.BackendTurnRequest(prompt_text='a', system_prompt='Override.')
    )
    backend.generate(backends.BackendTurnRequest(prompt_text='b'))

    self.assertEqual(
        ['Override.', 'Default.'],
        [r['messages'][0]['content'] for r in received],
    )


if __name__ == '__main__':
  absltest.main()
