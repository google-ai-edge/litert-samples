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
"""The terminal chat and its scripted examples."""

from __future__ import annotations

from collections.abc import Mapping
import pathlib
import struct
from typing import TextIO
import zlib

from models.openbmb.minicpm_o_5_5.examples.omni_client import agent as agent_lib
from models.openbmb.minicpm_o_5_5.examples.omni_client import terminal


def write_solid_color_png(
    output_path: pathlib.Path,
    width: int = 336,
    height: int = 336,
    rgb: tuple[int, int, int] = (220, 30, 30),
) -> pathlib.Path:
  """Writes an uncompressed RGB PNG file using Python stdlib only."""
  row = b'\x00' + bytes(rgb) * width
  raw = row * height
  compressed = zlib.compress(raw, level=6)

  def _chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return (
        struct.pack('>I', len(data))
        + chunk_type
        + data
        + struct.pack('>I', crc)
    )

  ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
  png_bytes = (
      b'\x89PNG\r\n\x1a\n'
      + _chunk(b'IHDR', ihdr)
      + _chunk(b'IDAT', compressed)
      + _chunk(b'IEND', b'')
  )
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_bytes(png_bytes)
  return output_path


def run_showcase(
    agent: agent_lib.OmniMemoryAgent,
    showcase: str,
    *,
    output_dir: pathlib.Path,
    image_path: str = '',
    audio_path: str = '',
    generate_audio: bool = False,
    out: TextIO,
) -> Mapping[str, agent_lib.AgentTurnResult]:
  """Runs one or all multimodal showcases on `agent`."""
  output_dir.mkdir(parents=True, exist_ok=True)
  valid = (
      'all',
      'memory',
      'tool_calling',
      'vision_ocr',
      'audio_qa',
      'full_omni',
      'speech_roundtrip',
  )
  if showcase not in valid:
    raise ValueError(
        f'Unknown showcase {showcase!r}. Expected one of: {", ".join(valid)}.'
    )

  results: dict[str, agent_lib.AgentTurnResult] = {}

  def _record(name: str, res: agent_lib.AgentTurnResult) -> None:
    results[name] = res
    out.write(f'=== [{name}] ({res.latency_sec:.2f}s) ===\n')
    if res.recall_hits:
      out.write(f'Recalled {len(res.recall_hits)} memory note(s)\n')
    if res.tool_calls_executed:
      tool_names = ', '.join(t.name for t in res.tool_calls_executed)
      out.write(f'Executed tools: {tool_names}\n')
    out.write(f'Assistant: {res.text}\n')
    if res.wav_output_path:
      out.write(
          f'Audio WAV: {res.wav_output_path} ({res.audio_duration_sec:.2f}s)\n'
      )
    out.write('\n')
    out.flush()

  if showcase in ('all', 'memory'):
    agent.remember(
        'My flight NH848 to Tokyo departs Friday at 09:30 from Gate B12.',
        tags=('travel', 'flight'),
        source='user',
    )
    agent.remember(
        'I prefer a window seat and unsweetened green tea on flights.',
        tags=('travel', 'preference'),
        source='user',
    )
    _record(
        'memory',
        agent.run_turn(
            'What gate does my Tokyo flight leave from, and what drink should '
            'I ask for?',
            reset_session=True,
        ),
    )

  if showcase in ('all', 'tool_calling'):
    _record(
        'tool_calling',
        agent.run_turn(
            'What time does the store open and close today? Call get_hours '
            'first, then answer briefly.',
            reset_session=True,
        ),
    )

  if showcase in ('all', 'vision_ocr'):
    resolved_image = image_path
    prompt = 'Describe this image and transcribe any visible text.'
    if not resolved_image:
      resolved_image = str(
          write_solid_color_png(output_dir / 'synthetic_red_square.png')
      )
      prompt = 'What color is this image? Answer with just the color.'
    _record(
        'vision_ocr',
        agent.run_turn(prompt, image_path=resolved_image, reset_session=True),
    )

  if showcase in ('all', 'audio_qa'):
    if audio_path:
      _record(
          'audio_qa',
          agent.run_turn(
              'Listen to the audio recording and answer briefly.',
              audio_path=audio_path,
              reset_session=True,
          ),
      )
    elif showcase == 'audio_qa':
      raise ValueError('Showcase "audio_qa" requires --audio=<wav_path>.')
    else:
      out.write('=== [audio_qa] Skipped (pass --audio=<wav> to enable) ===\n\n')

  if showcase in ('all', 'full_omni'):
    if audio_path:
      resolved_image = image_path or str(
          write_solid_color_png(output_dir / 'synthetic_red_square.png')
      )
      wav_out = str(output_dir / 'omni_full_omni.wav') if generate_audio else ''
      _record(
          'full_omni',
          agent.run_turn(
              'Use both the image and the audio clip to respond concisely.',
              image_path=resolved_image,
              audio_path=audio_path,
              generate_audio=generate_audio,
              wav_output_path=wav_out,
              reset_session=True,
          ),
      )
    elif showcase == 'full_omni':
      raise ValueError('Showcase "full_omni" requires --audio=<wav_path>.')
    else:
      out.write(
          '=== [full_omni] Skipped (pass --audio=<wav> to enable) ===\n\n'
      )

  if showcase in ('all', 'speech_roundtrip'):
    if generate_audio:
      wav_out = str(output_dir / 'omni_speech_roundtrip.wav')
      synth = agent.run_turn(
          'Say exactly: Hello, it is nice to meet you.',
          generate_audio=True,
          wav_output_path=wav_out,
          reset_session=True,
      )
      _record('speech_roundtrip:synthesize', synth)
      if synth.wav_output_path:
        verify = agent.run_turn(
            'Transcribe this spoken audio clip verbatim.',
            audio_path=synth.wav_output_path,
            generate_audio=False,
            reset_session=True,
        )
        _record('speech_roundtrip:verify_asr', verify)
    elif showcase == 'speech_roundtrip':
      raise ValueError(
          'Showcase "speech_roundtrip" requires --generate_audio=true.'
      )
    else:
      out.write(
          '=== [speech_roundtrip] Skipped (pass --generate_audio=true to '
          'enable) ===\n\n'
      )

  return results


def run_interactive_loop(
    agent: agent_lib.OmniMemoryAgent,
    *,
    output_dir: pathlib.Path,
    generate_audio: bool,
    inp: TextIO,
    out: TextIO,
) -> None:
  """Runs an interactive local Omni terminal session."""
  output_dir.mkdir(parents=True, exist_ok=True)
  voice_enabled = generate_audio
  pending_image = ''
  pending_audio = ''
  turn_idx = 0

  out.write(
      'Chat with MiniCPM-o 5.5. Type as many messages as you like.\n'
      'Commands: /remember <note>, /memories, /image <path>, /audio <path>, '
      '/voice on|off, /reset, /quit\n'
  )
  out.flush()

  for line in terminal.read_lines(inp, out):
    if line in ('/quit', '/exit'):
      out.write('Bye!\n')
      out.flush()
      break
    if line == '/reset':
      agent.reset()
      pending_image = ''
      pending_audio = ''
      out.write('[Session reset; personal memories retained]\n')
      out.flush()
      continue
    if line == '/memories':
      notes = agent.memory_store.list_all()
      if not notes:
        out.write('[No personal memories stored yet]\n')
      else:
        for idx, note in enumerate(notes, start=1):
          out.write(f'  {idx}. ({note.source}) {note.text}\n')
      out.flush()
      continue
    if line.startswith('/remember '):
      note_text = line[len('/remember ') :].strip()
      if note_text:
        agent.remember(note_text)
        out.write(f'[Remembered: {note_text}]\n')
        out.flush()
      continue
    if line.startswith('/image '):
      pending_image = line[len('/image ') :].strip()
      out.write(f'[Attached image: {pending_image}]\n')
      out.flush()
      continue
    if line.startswith('/audio '):
      pending_audio = line[len('/audio ') :].strip()
      out.write(f'[Attached audio: {pending_audio}]\n')
      out.flush()
      continue
    if line.startswith('/voice '):
      setting = line[len('/voice ') :].strip().lower()
      voice_enabled = setting in ('on', 'true', '1')
      out.write(f'[Voice output: {"on" if voice_enabled else "off"}]\n')
      out.flush()
      continue

    turn_idx += 1
    wav_out = (
        str(output_dir / f'omni_turn_{turn_idx:03d}.wav')
        if voice_enabled
        else ''
    )
    res = agent.run_turn(
        line,
        image_path=pending_image,
        audio_path=pending_audio,
        generate_audio=voice_enabled,
        wav_output_path=wav_out,
    )
    pending_image = ''
    pending_audio = ''
    out.write(f'assistant> {res.text}\n')
    if res.wav_output_path:
      out.write(f'[Saved speech -> {res.wav_output_path}]\n')
    out.flush()
