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
from collections.abc import Sequence
import datetime
import http.server
import io
import json
import pathlib
import threading
import wave

from absl.testing import absltest

from models.openbmb.minicpm_o_5_5.examples.omni_client import agent as agent_lib
from models.openbmb.minicpm_o_5_5.examples.omni_client import backends


class _ScriptedBackend:
  """In-memory fake OmniBackend returning scripted responses."""

  def __init__(self, responses: Sequence[backends.BackendTurnResponse]):
    self._responses = list(responses)
    self.requests: list[backends.BackendTurnRequest] = []
    self.reset_count = 0

  def generate(
      self, request: backends.BackendTurnRequest
  ) -> backends.BackendTurnResponse:
    self.requests.append(request)
    if not self._responses:
      return backends.BackendTurnResponse(text='ok')
    return self._responses.pop(0)

  def search_remote_recall(self, query: str, limit: int = 3) -> Sequence[str]:
    del query, limit
    return ()

  def reset(self) -> None:
    self.reset_count += 1

  def close(self) -> None:
    pass


class OmniMemoryAgentTest(absltest.TestCase):

  def test_recording_comes_without_notes(self):
    backend = _ScriptedBackend([])
    agent = agent_lib.OmniMemoryAgent(backend=backend)
    agent.remember('The recording is on my phone.')
    sound = self.create_tempfile('voice.wav', content='a sound').full_path

    result = agent.run_turn('Listen to this recording.', audio_path=sound)

    self.assertEmpty(result.recall_hits)
    self.assertEqual(
        'Listen to this recording.', backend.requests[0].prompt_text
    )

  def test_agent_executes_tool_loop_and_injects_recall(self):
    backend = _ScriptedBackend([
        backends.BackendTurnResponse(
            text='Checking hours...',
            tool_calls=(
                backends.ToolCall(
                    call_id='tc_1',
                    name='get_hours',
                    arguments={'store_name': 'default'},
                ),
            ),
            latency_sec=0.1,
        ),
        backends.BackendTurnResponse(
            text='The store is open from 09:00-18:00.',
            latency_sec=0.2,
        ),
    ])
    fixed_clock = lambda: datetime.datetime(
        2026, 12, 30, 12, 0, tzinfo=datetime.timezone.utc
    )
    agent = agent_lib.OmniMemoryAgent(backend=backend, clock_fn=fixed_clock)
    agent.remember('Store loyalty card number is 4242.')
    image = self.create_tempfile('sign.jpg', content='a picture').full_path

    result = agent.run_turn('Is this store open today?', image_path=image)

    self.assertEqual('The store is open from 09:00-18:00.', result.text)
    self.assertLen(result.recall_hits, 1)
    self.assertLen(result.tool_calls_executed, 1)
    self.assertEqual('get_hours', result.tool_calls_executed[0].name)
    self.assertIn('09:00-18:00', result.tool_calls_executed[0].output)
    self.assertLen(backend.requests, 2)
    self.assertIn('<recall_notes>', backend.requests[0].prompt_text)
    self.assertIn('09:00-18:00', backend.requests[1].prompt_text)
    self.assertEqual(
        [image] * 2, [request.image_path for request in backend.requests]
    )

  def test_server_backend_multimodal_recall_tools_and_audio(self):
    received_paths: list[str] = []
    received_payloads: list[dict[str, object]] = []
    wav_file = io.BytesIO()
    with wave.open(wav_file, 'wb') as wav:
      wav.setnchannels(1)
      wav.setsampwidth(2)
      wav.setframerate(24000)
      wav.writeframes(bytes(24000))
    fake_wav_bytes = wav_file.getvalue()

    class _Handler(http.server.BaseHTTPRequestHandler):

      def do_POST(self):  # pylint: disable=invalid-name
        length = int(self.headers.get('Content-Length', '0'))
        body = json.loads(self.rfile.read(length).decode('utf-8'))
        received_paths.append(self.path)
        received_payloads.append(body)
        if self.path == '/v1/recall/search':
          resp = {'hits': [{'text': 'Gate B12 at 09:30'}]}
        elif self.path == '/v1/chat/completions':
          if len(received_payloads) == 2:
            resp = {
                'choices': [{
                    'message': {
                        'role': 'assistant',
                        'content': '',
                        'tool_calls': [{
                            'id': 'call_1',
                            'type': 'function',
                            'function': {
                                'name': 'calculate',
                                'arguments': '{"expression": "2 + 2"}',
                            },
                        }],
                    }
                }]
            }
          else:
            resp = {
                'choices': [{
                    'message': {
                        'role': 'assistant',
                        'content': '2 + 2 is 4, and your gate is B12.',
                        'audio': {
                            'data': (
                                base64.b64encode(fake_wav_bytes).decode('ascii')
                            )
                        },
                    }
                }]
            }
        else:
          self.send_response(404)
          self.end_headers()
          return
        encoded = json.dumps(resp).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

      def log_message(self, fmt: str, *args: object) -> None:
        del fmt, args

    server = http.server.HTTPServer(('127.0.0.1', 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    self.addCleanup(server.shutdown)
    self.addCleanup(server.server_close)

    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    png_path = tmp_dir / 'red.png'
    png_path.write_bytes(b'a picture')
    wav_out = tmp_dir / 'reply.wav'

    backend = backends.ServerBackend(
        base_url=f'http://127.0.0.1:{port}', model='minicpm-o-5.5'
    )
    agent = agent_lib.OmniMemoryAgent(backend=backend)
    res = agent.run_turn(
        'Check 2 + 2 and remind me of my gate.',
        image_path=str(png_path),
        generate_audio=True,
        wav_output_path=str(wav_out),
    )

    self.assertEqual('2 + 2 is 4, and your gate is B12.', res.text)
    self.assertEqual(str(wav_out), res.wav_output_path)
    self.assertEqual(fake_wav_bytes, wav_out.read_bytes())
    self.assertEqual(0.5, res.audio_duration_sec)
    self.assertLen(res.recall_hits, 1)
    self.assertLen(res.tool_calls_executed, 1)
    self.assertEqual('calculate', res.tool_calls_executed[0].name)
    self.assertEqual(
        ['/v1/recall/search', '/v1/chat/completions', '/v1/chat/completions'],
        received_paths,
    )


if __name__ == '__main__':
  absltest.main()
