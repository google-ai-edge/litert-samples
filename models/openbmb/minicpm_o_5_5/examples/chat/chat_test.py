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
import io
import pathlib

from absl.testing import absltest

from models.openbmb.minicpm_o_5_5.examples.chat import chat_lib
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


class ChatTest(absltest.TestCase):

  def test_run_showcase_and_interactive_loop(self):
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    backend = _ScriptedBackend([
        backends.BackendTurnResponse(text='Gate B12 and green tea.'),
        backends.BackendTurnResponse(text='09:00-18:00.'),
        backends.BackendTurnResponse(text='Red.'),
        backends.BackendTurnResponse(text='Hello back!'),
    ])
    agent = agent_lib.OmniMemoryAgent(backend=backend)
    showcase_out = io.StringIO()
    results = chat_lib.run_showcase(
        agent, 'all', output_dir=tmp_dir, out=showcase_out
    )
    self.assertIn('memory', results)
    self.assertIn('tool_calling', results)
    self.assertIn('vision_ocr', results)
    self.assertTrue((tmp_dir / 'synthetic_red_square.png').exists())

    repl_in = io.StringIO(
        '/remember Blue mug on desk\n/memories\n/voice off\nHello!\n/quit\n'
    )
    repl_out = io.StringIO()
    chat_lib.run_interactive_loop(
        agent,
        output_dir=tmp_dir,
        generate_audio=False,
        inp=repl_in,
        out=repl_out,
    )
    self.assertIn('Remembered: Blue mug on desk', repl_out.getvalue())
    self.assertIn('assistant> Hello back!', repl_out.getvalue())
    self.assertIn('Bye!', repl_out.getvalue())


if __name__ == '__main__':
  absltest.main()
