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
"""Reads what the user types in a terminal."""

from __future__ import annotations

from collections.abc import Iterator
import sys
from typing import TextIO

try:
  import readline  # pylint: disable=unused-import,g-import-not-at-top
except ImportError:
  pass  # Windows has no `readline`, and edits the line itself.


def read_lines(
    inp: TextIO, out: TextIO, prompt: str = 'You> '
) -> Iterator[str]:
  """Asks for one line after another until the input ends.

  Args:
    inp: Terminal or pipe to read from. In a terminal, the user can edit the
      line and go back to earlier ones.
    out: Gets an empty line before each message.
    prompt: Shows in a terminal that the user can type.

  Yields:
    The lines without spaces around them. Empty lines are left out.
  """
  while True:
    out.write('\n')
    out.flush()
    try:
      if inp is sys.stdin and inp.isatty():
        line = input(prompt)
      else:
        line = inp.readline()
        if not line:
          return
    except (EOFError, KeyboardInterrupt):  # Ctrl+D and Ctrl+C.
      out.write('\n')
      return
    if line := line.strip():
      yield line
