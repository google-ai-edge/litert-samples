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
"""Control Google Chrome by voice with MiniCPM-o 5.5."""

from __future__ import annotations

from collections.abc import Sequence
import pathlib
import sys
import tempfile
import threading

from absl import app
from absl import flags

from models.openbmb.minicpm_o_5_5.examples.chrome_agent import chrome_agent_lib
from models.openbmb.minicpm_o_5_5.examples.chrome_agent import chrome_cdp
from models.openbmb.minicpm_o_5_5.examples.omni_client import backend_flags
from models.openbmb.minicpm_o_5_5.examples.omni_client import backends
from models.openbmb.minicpm_o_5_5.examples.omni_client import voice_io

flags.adopt_module_key_flags(backend_flags)
_CDP_URL = flags.DEFINE_string(
    'cdp_url',
    default='',
    help=(
        'Optional existing Chrome CDP URL (for example http://127.0.0.1:9222).'
    ),
)
_CHROME_BINARY = flags.DEFINE_string(
    'chrome_binary',
    default='',
    help='Optional explicit path to Google Chrome executable.',
)
_START_URL = flags.DEFINE_string(
    'start_url',
    default='https://en.wikipedia.org/wiki/Main_Page',
    help='Initial URL to open in Chrome.',
)
_HEADLESS = flags.DEFINE_boolean(
    'headless',
    default=False,
    help='Launch Chrome in --headless=new mode when --cdp_url is empty.',
)
_DISABLE_SANDBOX = flags.DEFINE_boolean(
    'disable_sandbox',
    default=False,
    help=(
        'Pass --no-sandbox/--disable-gpu-sandbox to Chrome (opt-in for'
        ' containerized environments only).'
    ),
)
_AUTO_APPROVE_ACTIONS = flags.DEFINE_boolean(
    'auto_approve_actions',
    default=False,
    help=(
        'Skip interactive confirmation before executing non-sensitive browser'
        ' actions (use only with an unsigned-in browser profile).'
    ),
)
_SHOW_HUD = flags.DEFINE_boolean(
    'show_hud',
    default=True,
    help=(
        'Show a floating status pill and click/search highlights inside Chrome.'
    ),
)
_OUTPUT_DIR = flags.DEFINE_string(
    'output_dir',
    default='',
    help=(
        'Output directory for temporary turn screenshots and audio files'
        ' (defaults to a new temporary directory).'
    ),
)


def _default_output_dir() -> pathlib.Path:
  if _OUTPUT_DIR.value:
    return pathlib.Path(_OUTPUT_DIR.value)
  return pathlib.Path(tempfile.mkdtemp(prefix='minicpm_o_5_5_chrome_'))


def _run_voice_mode(
    browser: chrome_cdp.ChromeCdpSession,
    backend: backends.OmniBackend,
) -> None:
  """Runs hands-free voice control until the user presses Ctrl+C."""
  output_dir = _default_output_dir()
  output_dir.mkdir(parents=True, exist_ok=True)

  def approve(description: str, cancelled: threading.Event) -> bool:
    return chrome_agent_lib.ask_in_terminal(
        description, cancelled, inp=sys.stdin, out=sys.stdout
    )

  backend.generate(
      backends.BackendTurnRequest(prompt_text='Hi', reset_session=True)
  )
  microphone, speaker = voice_io.open_headset()
  try:
    chrome_agent_lib.run_voice_loop(
        chrome_agent_lib.ChromeLiveAgent(
            browser,
            backend,
            output_dir=output_dir,
            out=sys.stdout,
            approve=None if _AUTO_APPROVE_ACTIONS.value else approve,
            approve_sensitive=approve,
            show_hud=_SHOW_HUD.value,
        ),
        microphone,
        speaker,
        output_dir=output_dir,
        out=sys.stdout,
    )
  finally:
    microphone.close()
    speaker.close()


def run_cli() -> None:
  """Launches Chrome CDP and runs the hands-free voice Chrome agent."""
  backend = backend_flags.create_backend(
      system_prompt=chrome_agent_lib.CHROME_SYSTEM_PROMPT, max_new_tokens=160
  )
  browser: chrome_cdp.ChromeCdpSession | None = None
  try:
    browser = chrome_cdp.ChromeCdpSession(
        cdp_url=_CDP_URL.value,
        chrome_binary=_CHROME_BINARY.value,
        headless=_HEADLESS.value,
        start_url=_START_URL.value,
        disable_sandbox=_DISABLE_SANDBOX.value,
        follow_window=True,
    )
    _run_voice_mode(browser, backend)
  finally:
    if browser is not None:
      browser.close()
    backend.close()


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f'Unexpected positional arguments: {argv[1:]}')
  run_cli()


if __name__ == '__main__':
  app.run(main)
