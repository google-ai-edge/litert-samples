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

import builtins
import io
import sys
from unittest import mock

from absl.testing import absltest

from models.openbmb.minicpm_o_5_5.examples.omni_client import terminal


class _Terminal(io.StringIO):

  def isatty(self) -> bool:
    return True


class TerminalTest(absltest.TestCase):

  def test_reads_a_pipe_to_its_end(self):
    lines = terminal.read_lines(io.StringIO('Hi\n\n  Bye  \n'), io.StringIO())
    self.assertEqual(['Hi', 'Bye'], list(lines))

  def test_asks_again_in_a_terminal_until_the_user_leaves(self):
    stdin = self.enter_context(mock.patch.object(sys, 'stdin', _Terminal()))
    for leave in (EOFError, KeyboardInterrupt):
      with self.subTest(leave=leave):
        with mock.patch.object(
            builtins, 'input', side_effect=['Hi', '', 'Bye', leave]
        ) as ask:
          lines = list(terminal.read_lines(stdin, io.StringIO()))
        self.assertEqual(['Hi', 'Bye'], lines)
        self.assertEqual([mock.call('You> ')] * 4, ask.mock_calls)


if __name__ == '__main__':
  absltest.main()
