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
"""Ask MiniCPM-o 5.5 about what is on the screen."""

from __future__ import annotations

from collections.abc import Sequence
import json
import pathlib
import sys
import tempfile

from absl import app
from absl import flags

from models.openbmb.minicpm_o_5_5.examples.omni_client import agent as agent_lib
from models.openbmb.minicpm_o_5_5.examples.omni_client import backend_flags
from models.openbmb.minicpm_o_5_5.examples.omni_client import memory
from models.openbmb.minicpm_o_5_5.examples.omni_client import tools
from models.openbmb.minicpm_o_5_5.examples.screen_assistant import screen_assistant_lib

flags.adopt_module_key_flags(backend_flags)
_CAPTURE_SOURCE = flags.DEFINE_enum(
    'capture_source',
    default='macos_screen',
    enum_values=['macos_screen', 'replay_dir'],
    help='Frame source: live macOS screencapture or image replay directory.',
)
_REPLAY_DIR = flags.DEFINE_string(
    'replay_dir',
    default='',
    help=(
        'Directory of ordered PNG/JPG frames when --capture_source=replay_dir.'
    ),
)
_MODE = flags.DEFINE_enum(
    'mode',
    default='interactive',
    enum_values=['interactive', 'continuous'],
    help='interactive (live screen REPL) or continuous (timed capture loop).',
)
_MEMORY_PATH = flags.DEFINE_string(
    'memory_path',
    default='',
    help='Optional JSONL path for continuous screen & personal memories.',
)
_OUTPUT_DIR = flags.DEFINE_string(
    'output_dir',
    default='',
    help=(
        'Directory for captured frames, WAV replies, and session_trace.jsonl '
        '(defaults to a new temporary directory).'
    ),
)
_MAX_FRAMES = flags.DEFINE_integer(
    'max_frames',
    default=10,
    lower_bound=1,
    help='Maximum frames to capture in --mode=continuous.',
)
_INTERVAL_SEC = flags.DEFINE_float(
    'interval_sec',
    default=3.0,
    lower_bound=0.0,
    help='Seconds between captures in --mode=continuous.',
)
_QUERIES_JSON = flags.DEFINE_string(
    'queries_json',
    default='',
    help=(
        'Optional path to a JSON list of scripted queries '
        '[{"after_frame": 2, "question": "...", "generate_audio": true}].'
    ),
)
_GENERATE_AUDIO = flags.DEFINE_boolean(
    'generate_audio',
    default=False,
    help='Synthesize 24 kHz spoken voice replies.',
)
_AUTO_PLAY_AUDIO = flags.DEFINE_boolean(
    'auto_play_audio',
    default=False,
    help='Automatically play synthesized WAV replies via macOS afplay.',
)


def _build_capturer() -> screen_assistant_lib.ScreenCapturer:
  """Constructs the configured screen capturer."""
  if _CAPTURE_SOURCE.value == 'replay_dir':
    if not _REPLAY_DIR.value:
      raise app.UsageError(
          '--replay_dir is required for --capture_source=replay_dir.'
      )
    return screen_assistant_lib.DirectoryReplayCapturer(
        pathlib.Path(_REPLAY_DIR.value)
    )
  return screen_assistant_lib.MacOsScreenCapturer()


def _load_scripted_queries() -> (
    tuple[screen_assistant_lib.ScriptedScreenQuery, ...]
):
  """Loads optional scripted screen queries from `--queries_json`."""
  if not _QUERIES_JSON.value:
    return ()
  raw = json.loads(pathlib.Path(_QUERIES_JSON.value).read_text('utf-8'))
  return tuple(
      screen_assistant_lib.ScriptedScreenQuery(
          after_frame=int(item['after_frame']),
          question=str(item['question']),
          audio_path=str(item.get('audio_path', '')),
          attach_latest_frame=bool(item.get('attach_latest_frame', True)),
          generate_audio=bool(
              item.get('generate_audio', _GENERATE_AUDIO.value)
          ),
      )
      for item in raw
  )


def run_cli() -> None:
  """Runs the continuous or interactive live screen assistant."""
  backend = backend_flags.create_backend(
      system_prompt=tools.LOCAL_TOOL_INSTRUCTIONS
  )
  capturer = _build_capturer()
  output_dir = (
      pathlib.Path(_OUTPUT_DIR.value)
      if _OUTPUT_DIR.value
      else pathlib.Path(tempfile.mkdtemp(prefix='minicpm_o_5_5_screen_'))
  )
  memory_path = pathlib.Path(_MEMORY_PATH.value) if _MEMORY_PATH.value else None
  agent = agent_lib.OmniMemoryAgent(
      backend=backend,
      memory_store=memory.PersonalMemoryStore(memory_path),
  )
  assistant = screen_assistant_lib.LiveScreenAssistant(
      agent,
      output_dir=output_dir,
      auto_play_audio=_AUTO_PLAY_AUDIO.value,
  )
  try:
    if _MODE.value == 'continuous':
      assistant.run_continuous_session(
          capturer,
          max_frames=_MAX_FRAMES.value,
          interval_sec=_INTERVAL_SEC.value,
          queries=_load_scripted_queries(),
          out=sys.stdout,
      )
    else:
      screen_assistant_lib.run_live_screen_repl(
          assistant,
          capturer,
          output_dir=output_dir,
          generate_audio=_GENERATE_AUDIO.value,
          inp=sys.stdin,
          out=sys.stdout,
      )
  finally:
    assistant.stop_speaking()
    backend.close()


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f'Unexpected positional arguments: {argv[1:]}')
  run_cli()


if __name__ == '__main__':
  app.run(main)
