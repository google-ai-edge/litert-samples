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
"""The `minicpm-o` command, which starts the demos."""

from __future__ import annotations

import runpy
import sys

_DEMOS = {
    'chat': (
        'models.openbmb.minicpm_o_5_5.examples.chat.chat',
        'Chat in the terminal.',
    ),
    'screen': (
        'models.openbmb.minicpm_o_5_5.examples.screen_assistant.screen_assistant',
        'Ask about what is on the screen.',
    ),
    'chrome': (
        'models.openbmb.minicpm_o_5_5.examples.chrome_agent.chrome_agent',
        'Control Google Chrome by voice.',
    ),
}


def main() -> None:
  """Runs the demo that the first argument names."""
  if len(sys.argv) < 2 or sys.argv[1] not in _DEMOS:
    lines = [
        f'  minicpm-o {name:<8}{what}' for name, (_, what) in _DEMOS.items()
    ]
    sys.exit(
        '\n'.join(['Usage:', *lines, 'Add --help to see the flags of a demo.'])
    )
  module, _ = _DEMOS[sys.argv[1]]
  del sys.argv[0]
  runpy.run_module(module, run_name='__main__', alter_sys=True)


if __name__ == '__main__':
  main()
