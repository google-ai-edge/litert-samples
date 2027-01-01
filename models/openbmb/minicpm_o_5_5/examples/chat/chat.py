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
"""Chat with MiniCPM-o 5.5 in the terminal."""

from __future__ import annotations

from collections.abc import Sequence
import pathlib
import sys
import tempfile

from absl import app
from absl import flags

from models.openbmb.minicpm_o_5_5.examples.chat import chat_lib
from models.openbmb.minicpm_o_5_5.examples.omni_client import agent as agent_lib
from models.openbmb.minicpm_o_5_5.examples.omni_client import backend_flags
from models.openbmb.minicpm_o_5_5.examples.omni_client import memory
from models.openbmb.minicpm_o_5_5.examples.omni_client import tools

flags.adopt_module_key_flags(backend_flags)
_MODE = flags.DEFINE_enum(
    'mode',
    default='interactive',
    enum_values=['interactive', 'turn', 'showcase'],
    help='Chat, ask only --prompt, or run scripted examples.',
)
_SHOWCASE = flags.DEFINE_string(
    'showcase',
    default='all',
    help=(
        'Showcase to run when --mode=showcase: all, memory, '
        'tool_calling, vision_ocr, audio_qa, full_omni, or speech_roundtrip.'
    ),
)
_MEMORY_PATH = flags.DEFINE_string(
    'memory_path',
    default='',
    help='Optional JSONL path for persistent personal recall memories.',
)
_OUTPUT_DIR = flags.DEFINE_string(
    'output_dir',
    default='',
    help=(
        'Output directory for synthetic assets and generated WAV files '
        '(defaults to a new temporary directory).'
    ),
)
_PROMPT = flags.DEFINE_string(
    'prompt', default='', help='Prompt text when --mode=turn.'
)
_IMAGE = flags.DEFINE_string(
    'image', default='', help='Optional input image path.'
)
_AUDIO = flags.DEFINE_string(
    'audio', default='', help='Optional 16 kHz input WAV audio path.'
)
_GENERATE_AUDIO = flags.DEFINE_boolean(
    'generate_audio',
    default=False,
    help='Request 24 kHz synthesized speech output alongside text.',
)
_MAX_NEW_TOKENS = flags.DEFINE_integer(
    'max_new_tokens',
    default=256,
    lower_bound=1,
    help='Maximum number of text tokens per answer.',
)


def run_cli() -> None:
  """Dispatches the selected CLI mode and cleanly closes backend resources."""
  backend = backend_flags.create_backend(
      system_prompt=tools.LOCAL_TOOL_INSTRUCTIONS,
      max_new_tokens=_MAX_NEW_TOKENS.value,
  )
  memory_path = pathlib.Path(_MEMORY_PATH.value) if _MEMORY_PATH.value else None
  output_dir = (
      pathlib.Path(_OUTPUT_DIR.value)
      if _OUTPUT_DIR.value
      else pathlib.Path(tempfile.mkdtemp(prefix='minicpm_o_5_5_chat_'))
  )
  agent = agent_lib.OmniMemoryAgent(
      backend=backend,
      memory_store=memory.PersonalMemoryStore(memory_path),
  )
  try:
    if _MODE.value == 'showcase':
      chat_lib.run_showcase(
          agent,
          _SHOWCASE.value,
          output_dir=output_dir,
          image_path=_IMAGE.value,
          audio_path=_AUDIO.value,
          generate_audio=_GENERATE_AUDIO.value,
          out=sys.stdout,
      )
    elif _MODE.value == 'turn':
      if not _PROMPT.value and not _IMAGE.value and not _AUDIO.value:
        raise app.UsageError(
            '--mode=turn requires at least one of --prompt, --image, or '
            '--audio.'
        )
      wav_out = (
          str(output_dir / 'omni_turn.wav') if _GENERATE_AUDIO.value else ''
      )
      if wav_out:
        output_dir.mkdir(parents=True, exist_ok=True)
      res = agent.run_turn(
          _PROMPT.value,
          image_path=_IMAGE.value,
          audio_path=_AUDIO.value,
          generate_audio=_GENERATE_AUDIO.value,
          wav_output_path=wav_out,
      )
      sys.stdout.write(f'{res.text}\n')
      if res.wav_output_path:
        sys.stdout.write(f'[Saved speech -> {res.wav_output_path}]\n')
    else:
      chat_lib.run_interactive_loop(
          agent,
          output_dir=output_dir,
          generate_audio=_GENERATE_AUDIO.value,
          inp=sys.stdin,
          out=sys.stdout,
      )
  finally:
    backend.close()


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f'Unexpected positional arguments: {argv[1:]}')
  run_cli()


if __name__ == '__main__':
  app.run(main)
