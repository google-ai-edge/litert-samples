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
"""Two ways to run MiniCPM-o 5.5 with the same interface.

- `LocalBackend` starts `minicpm_o_5_5_stdio` and needs no server.
- `ServerBackend` talks to `litert serve` or another OpenAI-compatible server.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterator, Mapping, Sequence
import dataclasses
import http.client
import io
import json
import mimetypes
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, IO, Protocol
import urllib.error
import urllib.request
import wave

Json = Any

_SPEECH_SAMPLE_RATE_HZ = 24000
_SEED = 42  # The same question gets the same answer.

_TOOL_CALL_TAG_RE = re.compile(
    r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.DOTALL
)
# The format that the model was trained with.
_FUNCTION_RE = re.compile(
    r'<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>',
    re.DOTALL,
)
_PARAMETER_RE = re.compile(
    r'<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>', re.DOTALL
)
# From the chat template of the model, which was trained with these words.
_TOOLS_PROMPT = """# Tools

You have access to the following functions:

<tools>
{tools}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""


@dataclasses.dataclass(frozen=True)
class ToolCall:
  """One normalized tool invocation requested by the model.

  Attributes:
    call_id: Identifier echoed back in tool-result messages.
    name: Registered tool name.
    arguments: Parsed JSON argument mapping.
  """

  call_id: str
  name: str
  arguments: Mapping[str, Json]


@dataclasses.dataclass(frozen=True)
class BackendTurnRequest:
  """Backend-agnostic request for one multimodal model turn.

  Attributes:
    messages: OpenAI-style conversation for `ServerBackend`. If empty, it sends
      the other fields, as `LocalBackend` always does.
    prompt_text: Text of the user.
    system_prompt: Replaces the system prompt of the backend on this turn.
    image_path: Optional path to an image file.
    audio_path: Optional path to a WAV audio file.
    generate_audio: Whether synthesized 24 kHz speech output is requested.
    wav_output_path: Optional destination path for synthesized WAV output.
    tools: Optional OpenAI-format tool definitions offered on this turn.
    reset_session: Whether to forget the earlier turns first.
    on_audio: Optional callback for streamed speech. It receives mono PCM16
      bytes and their sample rate as soon as each spoken segment is ready.
    cancelled: Stops the answer once set. This is checked for each part of the
      answer.
  """

  messages: Sequence[Mapping[str, Json]] = ()
  prompt_text: str = ''
  system_prompt: str = ''
  image_path: str = ''
  audio_path: str = ''
  generate_audio: bool = False
  wav_output_path: str = ''
  tools: Sequence[Mapping[str, Json]] = ()
  reset_session: bool = False
  on_audio: Callable[[bytes, int], None] | None = None
  cancelled: threading.Event | None = None

  def is_cancelled(self) -> bool:
    """Returns whether the rest of the answer is not wanted any more."""
    return self.cancelled is not None and self.cancelled.is_set()


@dataclasses.dataclass(frozen=True)
class BackendTurnResponse:
  """Backend-agnostic result of one multimodal model turn.

  Attributes:
    text: Assistant text reply.
    tool_calls: Structured tool calls returned by the backend (if any).
    wav_output_path: Path to saved synthesized WAV file, or empty string.
    audio_duration_sec: Duration of synthesized audio in seconds.
    latency_sec: Wall-clock turn latency in seconds.
  """

  text: str
  tool_calls: tuple[ToolCall, ...] = ()
  wav_output_path: str = ''
  audio_duration_sec: float = 0.0
  latency_sec: float = 0.0


class OmniBackend(Protocol):
  """Protocol implemented by local and `litert serve` MiniCPM-o 5.5 backends."""

  def generate(self, request: BackendTurnRequest) -> BackendTurnResponse:
    """Executes one model turn."""

  def search_remote_recall(self, query: str, limit: int = 3) -> Sequence[str]:
    """Queries optional remote recall notes (for `litert serve`)."""

  def reset(self) -> None:
    """Resets stateful conversation context when supported."""

  def close(self) -> None:
    """Releases any underlying subprocess or connection resources."""


def format_tools(tools: Sequence[Mapping[str, Json]]) -> str:
  """Describes tools to the model, for the start of a system prompt."""
  lines = '\n'.join(json.dumps(tool, ensure_ascii=False) for tool in tools)
  return _TOOLS_PROMPT.replace('{tools}', lines)


def format_tool_call(name: str, **arguments: str) -> str:
  """Writes a tool call like the model does, for the examples in a prompt."""
  parameters = ''.join(
      f'<parameter={key}>\n{value}\n</parameter>\n'
      for key, value in arguments.items()
  )
  return (
      f'<tool_call>\n<function={name}>\n{parameters}</function>\n</tool_call>'
  )


def parse_inline_tool_calls(text: str) -> tuple[ToolCall, ...]:
  """Reads the tool calls in an answer, in the native format or as JSON."""
  native_calls = tuple(
      ToolCall(
          call_id=f'local_call_{idx}',
          name=match.group(1).strip(),
          arguments={
              key.strip(): value
              for key, value in _PARAMETER_RE.findall(match.group(2))
          },
      )
      for idx, match in enumerate(_FUNCTION_RE.finditer(text))
  )
  if native_calls:
    return native_calls
  parsed_calls: list[ToolCall] = []
  for idx, match in enumerate(_TOOL_CALL_TAG_RE.finditer(text)):
    try:
      payload = json.loads(match.group(1))
    except ValueError:
      continue
    if not isinstance(payload, dict):
      continue
    name = payload.get('name')
    raw_args = payload.get('arguments', {})
    if not isinstance(name, str) or not name:
      continue
    if isinstance(raw_args, str):
      try:
        raw_args = json.loads(raw_args or '{}')
      except ValueError:
        continue
    if not isinstance(raw_args, dict):
      continue
    parsed_calls.append(
        ToolCall(call_id=f'local_call_{idx}', name=name, arguments=raw_args)
    )
  return tuple(parsed_calls)


def _encode_data_uri(path: str, default_mime: str) -> str:
  file_path = pathlib.Path(path)
  mime, _ = mimetypes.guess_type(str(file_path))
  encoded = base64.b64encode(file_path.read_bytes()).decode('ascii')
  return f'data:{mime or default_mime};base64,{encoded}'


def user_content(text: str, image_path: str, audio_path: str) -> Json:
  """Builds the content of an OpenAI-style user message."""
  if not image_path and not audio_path:
    return text
  parts: list[dict[str, Json]] = []
  if image_path:
    parts.append({
        'type': 'image_url',
        'image_url': {'url': _encode_data_uri(image_path, 'image/png')},
    })
  if audio_path:
    sound = base64.b64encode(pathlib.Path(audio_path).read_bytes())
    parts.append({
        'type': 'input_audio',
        'input_audio': {'data': sound.decode('ascii'), 'format': 'wav'},
    })
  if text:
    parts.append({'type': 'text', 'text': text})
  return parts


def _write_wav(path: str, pcm16: bytes, sample_rate_hz: int) -> str:
  """Writes mono PCM16 bytes to a WAV file and returns its path."""
  pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
  with wave.open(path, 'wb') as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(sample_rate_hz)
    wav.writeframes(pcm16)
  return path


def _wav_duration_sec(wav: bytes) -> float:
  """Returns the length of a WAV file, or 0 if `wave` cannot read it."""
  try:
    with wave.open(io.BytesIO(wav), 'rb') as f:
      return f.getnframes() / f.getframerate()
  except (EOFError, wave.Error):
    return 0.0


class LocalBackend:
  """Starts `minicpm_o_5_5_stdio` and keeps the model loaded between turns.

  The program reads one JSON request per line and answers with lines that start
  with `@@ `. `litert serve` starts the same program.
  """

  def __init__(
      self,
      program: str,
      model_path: str,
      *,
      backend: str = 'gpu',
      cache_dir: str = '',
      max_new_tokens: int = 256,
      system_prompt: str = '',
  ):
    """Initializes the backend. The first turn starts the program."""
    self._cmd = [
        program,
        '--serve_stdio',
        '--model_name=minicpm-o-5.5',
        f'--model_path={model_path}',
        f'--backend={backend}',
        f'--cache_dir={cache_dir}',
    ]
    self._max_new_tokens = max_new_tokens
    self._system_prompt = system_prompt
    self._process: subprocess.Popen[str] | None = None
    self._log: IO[bytes] | None = None  # What the program logs.
    self._request_id = 0
    # What the user and the model said in earlier turns.
    self._turns: list[tuple[str, str]] = []

  def _send(self, message: Mapping[str, Json]) -> None:
    """Writes one line to the program, which is started if necessary."""
    if self._process is None or self._process.poll() is not None:
      if self._log is not None:
        self._log.close()
      self._log = tempfile.TemporaryFile()
      print('Loading the model. This can take a few minutes.', file=sys.stderr)
      self._process = subprocess.Popen(
          self._cmd,
          stdin=subprocess.PIPE,
          stdout=subprocess.PIPE,
          stderr=self._log,
          encoding='utf-8',
          errors='replace',
      )
    assert self._process.stdin is not None
    try:
      self._process.stdin.write(json.dumps(message) + '\n')
      self._process.stdin.flush()
    except OSError:
      pass  # `_answers` says why the program has stopped.

  def _answers(self) -> Iterator[Mapping[str, Json]]:
    """Yields what the program says about the current request."""
    assert self._process is not None and self._process.stdout is not None
    for line in self._process.stdout:
      if not line.startswith('@@ '):
        continue
      answer = json.loads(line.removeprefix('@@ '))
      if answer.get('id') == self._request_id:
        yield answer
    assert self._log is not None
    code = self._process.wait()
    self._log.seek(0)
    log = self._log.read().decode('utf-8', 'replace').splitlines()
    raise RuntimeError(
        '\n'.join([f'{self._cmd[0]} has stopped with code {code}:', *log[-10:]])
    )

  def _prompt_with_history(self, prompt: str) -> str:
    if not self._turns:
      return prompt
    turns = ''.join(f'User: {u}\nAssistant: {a}\n' for u, a in self._turns)
    return f'Previous conversation:\n{turns}\nCurrent user message:\n{prompt}'

  def generate(self, request: BackendTurnRequest) -> BackendTurnResponse:
    """Runs one turn."""
    if request.reset_session:
      self.reset()
    content = user_content(
        self._prompt_with_history(request.prompt_text),
        request.image_path,
        request.audio_path,
    )
    start_sec = time.monotonic()
    self._request_id += 1
    self._send({
        'id': self._request_id,
        'system': request.system_prompt or self._system_prompt,
        'messages': [{'role': 'user', 'content': content}],
        'generate_audio': request.generate_audio,
        'max_tokens': self._max_new_tokens,
        'temperature': 0,
        'seed': _SEED,
    })
    text = ''
    pcm16 = bytearray()
    sample_rate_hz = _SPEECH_SAMPLE_RATE_HZ
    is_cancelled = False
    for answer in self._answers():
      if 'error' in answer:
        raise RuntimeError(f'The model has failed: {answer["error"]}')
      if 'finish' in answer:
        break
      text += answer.get('text', '')
      if 'audio' in answer:
        sample_rate_hz = int(answer.get('sample_rate', sample_rate_hz))
        chunk = base64.b64decode(answer['audio'])
        pcm16 += chunk
        if request.on_audio is not None:
          request.on_audio(chunk, sample_rate_hz)
      if not is_cancelled and request.is_cancelled():
        is_cancelled = True
        self._send({'cancel': self._request_id})
    latency_sec = time.monotonic() - start_sec

    media = '[image] ' if request.image_path else ''
    if request.audio_path:
      media = f'[audio] {media}'
    self._turns.append((media + request.prompt_text, text))
    wav_path = ''
    if pcm16 and request.wav_output_path:
      wav_path = _write_wav(
          request.wav_output_path, bytes(pcm16), sample_rate_hz
      )
    return BackendTurnResponse(
        text=text,
        tool_calls=parse_inline_tool_calls(text),
        wav_output_path=wav_path,
        audio_duration_sec=len(pcm16) / 2 / sample_rate_hz,
        latency_sec=latency_sec,
    )

  def search_remote_recall(self, query: str, limit: int = 3) -> Sequence[str]:
    """Returns nothing, as local notes are in `PersonalMemoryStore`."""
    del query, limit
    return ()

  def reset(self) -> None:
    """Forgets the earlier turns."""
    self._turns.clear()

  def close(self) -> None:
    """Stops the program."""
    if self._log is not None:
      self._log.close()
      self._log = None
    if self._process is None:
      return
    assert self._process.stdin is not None
    assert self._process.stdout is not None
    try:
      self._process.stdin.close()  # The program ends when its input ends.
      self._process.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
      self._process.kill()
      self._process.wait()
    self._process.stdout.close()
    self._process = None


class ServerBackend:
  """Client for `litert serve` and other OpenAI-compatible servers."""

  def __init__(
      self,
      base_url: str,
      model: str = 'minicpm-o-5.5',
      *,
      api_key: str = '',
      timeout_sec: int = 600,
      max_new_tokens: int = 256,
      system_prompt: str = '',
  ):
    """Initializes the client.

    Args:
      base_url: Address of the server, such as `http://127.0.0.1:8000`.
      model: Name of the model on the server.
      api_key: Optional bearer token.
      timeout_sec: How long to wait for the next part of an answer.
      max_new_tokens: Maximum number of text tokens per answer.
      system_prompt: System prompt of requests that have no messages.
    """
    self._base_url = base_url.rstrip('/')
    self._model = model
    self._api_key = api_key
    self._timeout_sec = timeout_sec
    self._max_new_tokens = max_new_tokens
    self._system_prompt = system_prompt

  def _post(
      self, path: str, body: Mapping[str, Json]
  ) -> http.client.HTTPResponse:
    headers = {'Content-Type': 'application/json'}
    if self._api_key:
      headers['Authorization'] = f'Bearer {self._api_key}'
    return urllib.request.urlopen(
        urllib.request.Request(
            f'{self._base_url}{path}',
            data=json.dumps(body).encode('utf-8'),
            headers=headers,
        ),
        timeout=self._timeout_sec,
    )

  def _stream(
      self, payload: Mapping[str, Json], request: BackendTurnRequest
  ) -> tuple[Mapping[str, Json], bytes]:
    """Plays an answer while it arrives. Returns its message and speech."""
    text = ''
    pcm16 = bytearray()
    with self._post('/v1/chat/completions', payload) as response:
      for line in response:
        field, _, data = line.decode('utf-8').partition(':')
        data = data.strip()
        if field != 'data' or not data:
          continue  # Such as a comment that keeps the connection alive.
        if data == '[DONE]':
          break
        event = json.loads(data)
        if 'error' in event:
          raise RuntimeError(f'The server has failed: {event["error"]}')
        for choice in event.get('choices') or ():
          delta = choice.get('delta') or {}
          text += delta.get('content') or ''
          sound = (delta.get('audio') or {}).get('data')
          if sound:
            chunk = base64.b64decode(sound)
            pcm16 += chunk
            if request.on_audio is not None:
              request.on_audio(chunk, _SPEECH_SAMPLE_RATE_HZ)
        if request.is_cancelled():
          break  # This closes the connection, which stops the server.
    return {'content': text}, bytes(pcm16)

  def generate(self, request: BackendTurnRequest) -> BackendTurnResponse:
    """Runs one turn. Speech is streamed if the request has `on_audio`."""
    messages = list(request.messages) or [
        {
            'role': 'system',
            'content': request.system_prompt or self._system_prompt,
        },
        {
            'role': 'user',
            'content': user_content(
                request.prompt_text, request.image_path, request.audio_path
            ),
        },
    ]
    payload: dict[str, Json] = {
        'model': self._model,
        'messages': messages,
        'max_completion_tokens': self._max_new_tokens,
        'temperature': 0,
        'seed': _SEED,
    }
    # Tool calls are only read from answers that arrive in one piece.
    is_streaming = request.generate_audio and request.on_audio is not None
    if request.tools:
      if is_streaming:
        raise ValueError('Tools cannot be used with on_audio.')
      payload['tools'] = list(request.tools)
    if request.generate_audio:
      payload['modalities'] = ['text', 'audio']
      payload['audio'] = {
          'format': 'pcm16' if is_streaming else 'wav',
          'voice': 'default',
      }

    start_sec = time.monotonic()
    wav = b''
    pcm16 = b''
    if is_streaming:
      payload['stream'] = True
      message, pcm16 = self._stream(payload, request)
    else:
      with self._post('/v1/chat/completions', payload) as response:
        choices = json.load(response).get('choices') or ({},)
      message = choices[0].get('message') or {}
      wav = base64.b64decode((message.get('audio') or {}).get('data') or '')
    latency_sec = time.monotonic() - start_sec

    wav_path = ''
    if request.wav_output_path and wav:
      wav_path = request.wav_output_path
      pathlib.Path(wav_path).parent.mkdir(parents=True, exist_ok=True)
      pathlib.Path(wav_path).write_bytes(wav)
    elif request.wav_output_path and pcm16:
      wav_path = _write_wav(
          request.wav_output_path, pcm16, _SPEECH_SAMPLE_RATE_HZ
      )
    text = str(message.get('content') or '')
    return BackendTurnResponse(
        text=text,
        tool_calls=(
            _read_tool_calls(message.get('tool_calls') or ())
            or parse_inline_tool_calls(text)
        ),
        wav_output_path=wav_path,
        audio_duration_sec=(
            _wav_duration_sec(wav)
            if wav
            else len(pcm16) / 2 / _SPEECH_SAMPLE_RATE_HZ
        ),
        latency_sec=latency_sec,
    )

  def search_remote_recall(self, query: str, limit: int = 3) -> Sequence[str]:
    """Searches the notes of the server, if it has `/v1/recall/search`."""
    try:
      with self._post(
          '/v1/recall/search', {'query': query, 'limit': limit}
      ) as response:
        data = json.load(response)
    except (urllib.error.URLError, ValueError):
      return ()
    hits = data.get('hits') or data.get('results') or ()
    return tuple(
        str(hit['text'])
        for hit in hits
        if isinstance(hit, dict) and hit.get('text')
    )

  def reset(self) -> None:
    """Does nothing, as each request has the whole conversation."""

  def close(self) -> None:
    """Does nothing, as there is no open connection between turns."""


def _read_tool_calls(calls: Sequence[Json]) -> tuple[ToolCall, ...]:
  """Reads the `tool_calls` of an OpenAI-style message."""
  result: list[ToolCall] = []
  for i, call in enumerate(calls):
    if not isinstance(call, dict):
      continue
    function = call.get('function') or {}
    name = function.get('name')
    arguments = function.get('arguments', {})
    if isinstance(arguments, str):
      try:
        arguments = json.loads(arguments or '{}')
      except ValueError:
        arguments = {}
    if isinstance(name, str) and name and isinstance(arguments, dict):
      result.append(
          ToolCall(
              call_id=str(call.get('id') or f'serve_call_{i}'),
              name=name,
              arguments=arguments,
          )
      )
  return tuple(result)
