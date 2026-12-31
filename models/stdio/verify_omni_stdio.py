# Copyright 2026 Google LLC.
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
"""Conformance verifier for `omni_stdio` v1 binaries and LiteRT CLI plugins.

Uses only the Python standard library (Python 3.11+) so external model authors
can validate their binaries, `index.json` manifests, installed `litert_cli`
runner plugins, and live `litert serve` endpoints without extra dependencies.

See `models/stdio/PROTOCOL.md` for the full specification.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Mapping, Sequence
import dataclasses
import hashlib
import importlib.metadata
import io
import json
import pathlib
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import wave

_MARK = "@@ "
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ALLOWED_PLATFORMS = frozenset(
    ("any", "linux", "macos", "darwin", "osx", "windows", "win32")
)
_ALLOWED_ARCHES = frozenset(("any", "x86_64", "amd64", "arm64", "aarch64"))
_RESPONSE_KEYS = frozenset(
    ("id", "text", "audio", "sample_rate", "image", "finish", "error")
)
_VALID_FINISH = frozenset(("stop", "cancelled"))
_KNOWN_RUNNER_APIS = frozenset((
    "chat_completions",
    "audio_transcriptions",
    "audio_speech",
    "images_generations",
    "embeddings",
))


@dataclasses.dataclass
class CheckResult:
  """Result of a single conformance check."""

  name: str
  passed: bool
  detail: str
  duration_s: float = 0.0


def _make_silent_wav_b64(duration_s: float = 0.25, rate: int = 16000) -> str:
  buf = io.BytesIO()
  nframes = max(1, int(duration_s * rate))
  with wave.open(buf, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(rate)
    wf.writeframes(b"\x00\x00" * nframes)
  return base64.b64encode(buf.getvalue()).decode("ascii")


class _LineReader:
  """Reads lines from a subprocess pipe on a daemon thread with timeout."""

  def __init__(self, stream: Any) -> None:
    self._queue: queue.Queue[str | None] = queue.Queue()
    self._thread = threading.Thread(
        target=self._pump, args=(stream,), daemon=True
    )
    self._thread.start()

  def _pump(self, stream: Any) -> None:
    try:
      for line in stream:
        self._queue.put(line)
    finally:
      self._queue.put(None)

  def readline(self, timeout_s: float) -> str | None:
    try:
      return self._queue.get(timeout=max(timeout_s, 0.01))
    except queue.Empty as e:
      raise TimeoutError(
          f"Timed out after {timeout_s:.1f}s waiting for output"
      ) from e


def _read_protocol_line(
    proc: subprocess.Popen[str],
    reader: _LineReader,
    *,
    timeout_s: float,
    stderr_path: pathlib.Path | None = None,
) -> dict[str, Any]:
  """Reads lines from `proc.stdout` until an `@@ ` JSON object arrives."""
  deadline = time.monotonic() + timeout_s
  while True:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
      raise TimeoutError(
          f"Timed out after {timeout_s:.1f}s waiting for @@ line"
      )
    line = reader.readline(remaining)
    if line is None:
      rc = proc.wait(timeout=5)
      tail = ""
      if stderr_path and stderr_path.is_file():
        tail = "\n" + stderr_path.read_text("utf-8", "replace")[-1200:]
      raise RuntimeError(
          f"Process exited unexpectedly with code {rc} before answering.{tail}"
      )
    if not line.startswith(_MARK):
      continue
    raw = line[len(_MARK) :].strip()
    try:
      obj = json.loads(raw)
    except json.JSONDecodeError as e:
      raise ValueError(f"Invalid JSON after '@@ ': {raw!r} ({e})") from e
    if not isinstance(obj, dict):
      raise ValueError(
          f"Expected JSON object after '@@ ', got {type(obj).__name__}"
      )
    return obj


def _send_line(proc: subprocess.Popen[str], line: str) -> None:
  assert proc.stdin is not None
  proc.stdin.write(line + "\n")
  proc.stdin.flush()


def _collect_response(
    proc: subprocess.Popen[str],
    reader: _LineReader,
    req_id: int,
    *,
    timeout_s: float,
    stderr_path: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
  """Reads all frames for `req_id` until a terminal `finish` or `error`."""
  frames: list[dict[str, Any]] = []
  deadline = time.monotonic() + timeout_s
  while True:
    remaining = max(deadline - time.monotonic(), 0.01)
    msg = _read_protocol_line(
        proc, reader, timeout_s=remaining, stderr_path=stderr_path
    )
    unknown = set(msg) - _RESPONSE_KEYS
    if unknown:
      raise ValueError(
          f"Response frame contains unknown keys {sorted(unknown)}: {msg}"
      )
    if msg.get("id") != req_id:
      raise ValueError(
          f"Response frame id mismatch: expected {req_id}, got {msg.get('id')!r}"
      )
    frames.append(msg)
    if "error" in msg:
      if not isinstance(msg["error"], str) or not msg["error"]:
        raise ValueError(f"'error' must be a non-empty string: {msg}")
      return frames
    if "finish" in msg:
      if msg["finish"] not in _VALID_FINISH:
        raise ValueError(
            f"Invalid finish value {msg['finish']!r}; expected one of"
            f" {sorted(_VALID_FINISH)}"
        )
      return frames
    # Validate payload frames.
    if "text" in msg and not isinstance(msg["text"], str):
      raise ValueError(f"'text' must be a string: {msg}")
    if "audio" in msg:
      if not isinstance(msg["audio"], str):
        raise ValueError(f"'audio' must be a base64 string: {msg}")
      pcm = base64.b64decode(msg["audio"], validate=True)
      if len(pcm) % 2 != 0:
        raise ValueError(
            f"'audio' PCM16 payload length must be even, got {len(pcm)} bytes"
        )
      rate = msg.get("sample_rate")
      if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
        raise ValueError(
            f"'audio' frame requires positive int 'sample_rate', got {rate!r}"
        )
    if "image" in msg:
      if not isinstance(msg["image"], str):
        raise ValueError(f"'image' must be a base64 string: {msg}")
      png = base64.b64decode(msg["image"], validate=True)
      if not png.startswith(_PNG_MAGIC):
        raise ValueError("'image' payload is not a valid PNG (bad magic bytes)")


def _build_valid_request(
    req_id: int,
    *,
    task: str,
    prompt: str,
    audio_file: pathlib.Path | None,
    generate_audio: bool,
    width: int | None,
    height: int | None,
    steps: int | None,
) -> dict[str, Any]:
  if task == "chat":
    req: dict[str, Any] = {
        "id": req_id,
        "messages": [{"role": "user", "content": prompt}],
        "generate_audio": generate_audio,
        "max_tokens": 32,
    }
    return req
  if task == "tts":
    return {"id": req_id, "text": prompt}
  if task == "asr":
    if audio_file:
      data = base64.b64encode(audio_file.read_bytes()).decode("ascii")
    else:
      data = _make_silent_wav_b64()
    return {"id": req_id, "audio_file": data}
  if task == "t2i":
    req = {"id": req_id, "text": prompt}
    if width:
      req["width"] = width
    if height:
      req["height"] = height
    if steps:
      req["steps"] = steps
    return req
  raise ValueError(f"Unsupported task: {task!r}")


def verify_binary(
    *,
    binary: pathlib.Path,
    model_path: pathlib.Path,
    task: str,
    model_name: str = "",
    backend: str = "cpu",
    gpu_precision: str = "",
    num_threads: int = 4,
    cache_dir: str = ":nocache",
    timeout_s: float = 300.0,
    prompt: str = "Say hello in three words.",
    audio_file: pathlib.Path | None = None,
    generate_audio: bool = False,
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    check_cancel: bool = False,
    extra_flags: Sequence[str] = (),
) -> list[CheckResult]:
  """Runs the `omni_stdio` v1 conformance suite against `binary`."""
  results: list[CheckResult] = []

  # 1. --list_models
  t0 = time.monotonic()
  try:
    res = subprocess.run(
        [str(binary), "--list_models"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=min(timeout_s, 30.0),
        check=False,
    )
    models = [l.strip() for l in res.stdout.splitlines() if l.strip()]
    if res.returncode != 0:
      raise RuntimeError(
          f"--list_models exited {res.returncode}: {res.stderr.strip()[:300]}"
      )
    if not models:
      raise ValueError("--list_models printed no model names")
    if model_name and model_name not in models:
      raise ValueError(
          f"--model_name={model_name!r} not in --list_models output: {models}"
      )
    results.append(
        CheckResult(
            "list_models",
            True,
            f"{len(models)} model(s): {', '.join(models[:6])}",
            time.monotonic() - t0,
        )
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    results.append(
        CheckResult("list_models", False, str(e), time.monotonic() - t0)
    )

  # 2. Launch server & verify handshake
  argv = [
      str(binary),
      "--serve_stdio",
      f"--model_path={model_path}",
      f"--backend={backend}",
      f"--num_threads={num_threads}",
      f"--cache_dir={cache_dir}",
  ]
  if model_name:
    argv.append(f"--model_name={model_name}")
  if gpu_precision:
    argv.append(f"--gpu_precision={gpu_precision}")
  argv.extend(extra_flags)

  tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="verify_omni_stdio_"))
  stderr_file = tmp_dir / "stderr.log"

  proc: subprocess.Popen[str] | None = None
  try:
    t0 = time.monotonic()
    with stderr_file.open("w", encoding="utf-8", errors="replace") as err_fh:
      proc = subprocess.Popen(
          argv,
          stdin=subprocess.PIPE,
          stdout=subprocess.PIPE,
          stderr=err_fh,
          text=True,
          encoding="utf-8",
          errors="replace",
      )
    assert proc.stdout is not None
    reader = _LineReader(proc.stdout)
    try:
      handshake = _read_protocol_line(
          proc, reader, timeout_s=timeout_s, stderr_path=stderr_file
      )
      if handshake.get("ready") is not True:
        raise ValueError(f"Expected ready=true, got {handshake}")
      if handshake.get("version") != 1:
        raise ValueError(
            f"Expected version=1, got {handshake.get('version')!r}"
        )
      if "voices" in handshake and not (
          isinstance(handshake["voices"], list)
          and all(isinstance(v, str) for v in handshake["voices"])
      ):
        raise ValueError(f"Invalid 'voices' in handshake: {handshake['voices']}")
      results.append(
          CheckResult(
              "handshake",
              True,
              f"ready=true version=1 ({json.dumps(handshake)})",
              time.monotonic() - t0,
          )
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      results.append(
          CheckResult("handshake", False, str(e), time.monotonic() - t0)
      )
      return results

    # 3. Error recovery: malformed JSON
    t0 = time.monotonic()
    try:
      _send_line(proc, "not valid json")
      frames = _collect_response(
          proc, reader, 0, timeout_s=30.0, stderr_path=stderr_file
      )
      if "error" not in frames[-1]:
        raise ValueError(f"Expected error frame for malformed JSON: {frames}")
      results.append(
          CheckResult(
              "error_recovery_malformed_json",
              True,
              f"error={frames[-1]['error']!r}",
              time.monotonic() - t0,
          )
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      results.append(
          CheckResult(
              "error_recovery_malformed_json",
              False,
              str(e),
              time.monotonic() - t0,
          )
      )
      return results

    # 4. Error recovery: missing required fields with explicit id
    t0 = time.monotonic()
    try:
      _send_line(proc, json.dumps({"id": 9001}))
      frames = _collect_response(
          proc, reader, 9001, timeout_s=30.0, stderr_path=stderr_file
      )
      if "error" not in frames[-1]:
        raise ValueError(f"Expected error frame for empty request: {frames}")
      results.append(
          CheckResult(
              "error_recovery_missing_fields",
              True,
              f"error={frames[-1]['error']!r}",
              time.monotonic() - t0,
          )
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      results.append(
          CheckResult(
              "error_recovery_missing_fields",
              False,
              str(e),
              time.monotonic() - t0,
          )
      )
      return results

    # 5. Security validation checks
    sec_cases: list[tuple[str, dict[str, Any]]] = []
    if task == "chat":
      sec_cases.append((
          "security_reject_remote_image_url",
          {
              "id": 9002,
              "messages": [{
                  "role": "user",
                  "content": [{
                      "type": "image_url",
                      "image_url": {"url": "http://example.com/a.png"},
                  }],
              }],
          },
      ))
      sec_cases.append((
          "security_reject_voice_traversal",
          {
              "id": 9003,
              "voice": "../etc/passwd",
              "messages": [{"role": "user", "content": "Hi"}],
          },
      ))
    elif task == "tts":
      sec_cases.append((
          "security_reject_voice_traversal",
          {"id": 9003, "text": "Hi", "voice": "../etc/passwd"},
      ))
    elif task == "asr":
      sec_cases.append((
          "security_reject_bad_base64",
          {"id": 9004, "audio_file": "!!!not-base64!!!"},
      ))

    for check_name, payload in sec_cases:
      t0 = time.monotonic()
      try:
        _send_line(proc, json.dumps(payload))
        frames = _collect_response(
            proc, reader, payload["id"], timeout_s=30.0, stderr_path=stderr_file
        )
        if "error" not in frames[-1]:
          raise ValueError(f"Expected error frame, got {frames}")
        results.append(
            CheckResult(
                check_name,
                True,
                f"rejected: {frames[-1]['error']!r}",
                time.monotonic() - t0,
            )
        )
      except Exception as e:  # pylint: disable=broad-exception-caught
        results.append(
            CheckResult(check_name, False, str(e), time.monotonic() - t0)
        )
        return results

    # 6. Valid end-to-end request (proves server survived errors and emits valid frames)
    t0 = time.monotonic()
    try:
      req = _build_valid_request(
          1,
          task=task,
          prompt=prompt,
          audio_file=audio_file,
          generate_audio=generate_audio,
          width=width,
          height=height,
          steps=steps,
      )
      _send_line(proc, json.dumps(req))
      frames = _collect_response(
          proc, reader, 1, timeout_s=timeout_s, stderr_path=stderr_file
      )
      if frames[-1].get("finish") != "stop":
        raise ValueError(f"Expected finish='stop', got {frames[-1]}")
      text = "".join(f.get("text", "") for f in frames)
      audio_bytes = sum(
          len(base64.b64decode(f["audio"])) for f in frames if "audio" in f
      )
      image_count = sum(1 for f in frames if "image" in f)
      if task == "chat" and not text and audio_bytes == 0:
        raise ValueError("Chat request produced neither text nor audio frames")
      if task == "tts" and audio_bytes == 0:
        raise ValueError("TTS request produced no audio frames")
      if task == "t2i" and image_count == 0:
        raise ValueError("T2I request produced no image frames")
      summary_parts = [f"frames={len(frames)}"]
      if text:
        summary_parts.append(f"text={text.strip()[:80]!r}")
      if audio_bytes:
        summary_parts.append(f"audio_bytes={audio_bytes}")
      if image_count:
        summary_parts.append(f"images={image_count}")
      results.append(
          CheckResult(
              "valid_request",
              True,
              ", ".join(summary_parts),
              time.monotonic() - t0,
          )
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      results.append(
          CheckResult("valid_request", False, str(e), time.monotonic() - t0)
      )
      return results

    # 7. Optional cancellation check
    if check_cancel:
      t0 = time.monotonic()
      try:
        req2 = _build_valid_request(
            2,
            task=task,
            prompt=prompt,
            audio_file=audio_file,
            generate_audio=generate_audio,
            width=width,
            height=height,
            steps=steps,
        )
        _send_line(proc, json.dumps(req2))
        _send_line(proc, json.dumps({"cancel": 2}))
        frames = _collect_response(
            proc, reader, 2, timeout_s=timeout_s, stderr_path=stderr_file
        )
        fin = frames[-1].get("finish")
        if fin not in _VALID_FINISH:
          raise ValueError(f"Expected finish stop/cancelled, got {frames[-1]}")
        results.append(
            CheckResult(
                "cancel",
                True,
                f"finish={fin!r}, frames={len(frames)}",
                time.monotonic() - t0,
            )
        )
      except Exception as e:  # pylint: disable=broad-exception-caught
        results.append(
            CheckResult("cancel", False, str(e), time.monotonic() - t0)
        )
        return results

    # 8. Graceful EOF shutdown
    t0 = time.monotonic()
    try:
      assert proc.stdin is not None
      proc.stdin.close()
      rc = proc.wait(timeout=30)
      if rc != 0:
        raise RuntimeError(f"Expected exit code 0 on stdin EOF, got {rc}")
      results.append(
          CheckResult("graceful_eof", True, "exit_code=0", time.monotonic() - t0)
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      results.append(
          CheckResult("graceful_eof", False, str(e), time.monotonic() - t0)
      )
  finally:
    if proc is not None:
      if proc.stdin is not None:
        proc.stdin.close()
      if proc.poll() is None:
        proc.kill()
        proc.wait()
      if proc.stdout is not None:
        proc.stdout.close()
    shutil.rmtree(tmp_dir, ignore_errors=True)
  return results


def _sha256_file(path: pathlib.Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as fh:
    while chunk := fh.read(65536):
      h.update(chunk)
  return h.hexdigest()


def verify_index(index_source: str) -> list[CheckResult]:
  """Validates a LiteRT CLI plugin `index.json` (schema v0.1)."""
  results: list[CheckResult] = []
  t0 = time.monotonic()
  is_remote = index_source.startswith(("http://", "https://"))
  base_dir: pathlib.Path | None = None
  try:
    if is_remote:
      parsed = urllib.parse.urlsplit(index_source)
      if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(
            f"Remote index must use https://, got {index_source!r}"
        )
      with urllib.request.urlopen(index_source, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    else:
      p = pathlib.Path(index_source).expanduser().resolve()
      base_dir = p.parent
      data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
      raise ValueError("index.json root must be a JSON object")
    results.append(
        CheckResult("index_parse", True, index_source, time.monotonic() - t0)
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    return [CheckResult("index_parse", False, str(e), time.monotonic() - t0)]

  t0 = time.monotonic()
  schema = str(data.get("schema"))
  if schema != "0.1":
    results.append(
        CheckResult(
            "index_schema",
            False,
            f"Expected schema '0.1', got {schema!r}",
            time.monotonic() - t0,
        )
    )
  else:
    results.append(
        CheckResult("index_schema", True, "schema='0.1'", time.monotonic() - t0)
    )

  t0 = time.monotonic()
  plugins = data.get("plugins")
  if not isinstance(plugins, list) or not plugins:
    results.append(
        CheckResult(
            "index_plugins",
            False,
            "'plugins' must be a non-empty list",
            time.monotonic() - t0,
        )
    )
    return results

  errors: list[str] = []
  pkg_count = 0
  for i, entry in enumerate(plugins):
    if not isinstance(entry, Mapping):
      errors.append(f"plugins[{i}] is not an object")
      continue
    pid = entry.get("id")
    if not isinstance(pid, str) or not pid.strip():
      errors.append(f"plugins[{i}].id must be a non-empty string")
    packages = entry.get("packages")
    if not isinstance(packages, list) or not packages:
      errors.append(f"plugins[{i}].packages must be a non-empty list")
      continue
    for j, pkg in enumerate(packages):
      pkg_count += 1
      if not isinstance(pkg, Mapping):
        errors.append(f"plugins[{i}].packages[{j}] is not an object")
        continue
      plat = str(pkg.get("platform") or "any").lower()
      arch = str(pkg.get("arch") or "any").lower()
      if plat not in _ALLOWED_PLATFORMS:
        errors.append(f"plugins[{i}].packages[{j}].platform invalid: {plat!r}")
      if arch not in _ALLOWED_ARCHES:
        errors.append(f"plugins[{i}].packages[{j}].arch invalid: {arch!r}")
      url = pkg.get("url")
      if not isinstance(url, str) or not url.strip():
        errors.append(f"plugins[{i}].packages[{j}].url missing")
      elif "://" in url:
        p_url = urllib.parse.urlsplit(url)
        if p_url.scheme != "https" or not p_url.netloc:
          errors.append(f"plugins[{i}].packages[{j}].url must be https://")
      sha = pkg.get("sha256")
      if sha is not None:
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
          errors.append(
              f"plugins[{i}].packages[{j}].sha256 must be 64 hex chars"
          )
        elif base_dir is not None and isinstance(url, str) and "://" not in url:
          local_pkg = (base_dir / url).resolve()
          if not local_pkg.is_file():
            errors.append(f"Referenced local package missing: {local_pkg}")
          else:
            actual = _sha256_file(local_pkg)
            if actual.lower() != sha.lower():
              errors.append(
                  f"SHA-256 mismatch for {url}: expected {sha.lower()}, got"
                  f" {actual.lower()}"
              )
  if errors:
    results.append(
        CheckResult(
            "index_packages", False, "; ".join(errors), time.monotonic() - t0
        )
    )
  else:
    results.append(
        CheckResult(
            "index_packages",
            True,
            f"{len(plugins)} plugin(s), {pkg_count} package(s) valid",
            time.monotonic() - t0,
        )
    )
  return results


def verify_plugin(
    *,
    runner_name: str,
    model: str = "",
    base_url: str = "",
    prompt: str = "Say hello in three words.",
) -> list[CheckResult]:
  """Verifies an installed `litert_cli.runners` plugin and optional HTTP API."""
  results: list[CheckResult] = []

  t0 = time.monotonic()
  points = [
      p
      for p in importlib.metadata.entry_points(group="litert_cli.runners")
      if p.name == runner_name
  ]
  if not points:
    return [
        CheckResult(
            "entry_point",
            False,
            f"Runner {runner_name!r} not found in entry point group"
            " 'litert_cli.runners'",
            time.monotonic() - t0,
        )
    ]
  point = points[0]
  try:
    cls = point.load()
    inst = cls()
    api_ver = getattr(inst, "api_version", None)
    if api_ver != 1:
      raise ValueError(f"Expected api_version=1, got {api_ver!r}")
    if not callable(getattr(inst, "match", None)):
      raise TypeError("Runner missing callable match(model) method")
    has_load = callable(getattr(inst, "load", None))
    has_server = callable(getattr(inst, "server", None))
    if not (has_load or has_server):
      raise TypeError("Runner must implement load() or server()")
    results.append(
        CheckResult(
            "entry_point",
            True,
            f"{point.name} -> {point.value} (api_version=1)",
            time.monotonic() - t0,
        )
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    return [CheckResult("entry_point", False, str(e), time.monotonic() - t0)]

  if model:
    t0 = time.monotonic()
    try:
      info = inst.match(model)
      if info is None:
        raise ValueError(f"runner.match({model!r}) returned None")
      apis = getattr(info, "apis", None)
      if not isinstance(apis, Mapping) or not apis:
        raise ValueError(f"ModelInfo.apis must be a non-empty mapping: {apis}")
      unknown = set(apis) - _KNOWN_RUNNER_APIS
      if unknown:
        raise ValueError(f"Unknown API names in ModelInfo.apis: {sorted(unknown)}")
      results.append(
          CheckResult(
              "runner_match",
              True,
              f"apis={sorted(apis)}, served_name={getattr(info, 'served_name', None)!r}",
              time.monotonic() - t0,
          )
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      results.append(
          CheckResult("runner_match", False, str(e), time.monotonic() - t0)
      )

  if base_url:
    root = base_url.rstrip("/")
    t0 = time.monotonic()
    served_id = ""
    try:
      with urllib.request.urlopen(f"{root}/models", timeout=30) as resp:
        models_doc = json.loads(resp.read().decode("utf-8"))
      data_list = models_doc.get("data") or []
      ids = [m.get("id") for m in data_list if isinstance(m, Mapping)]
      if not ids:
        raise ValueError(f"/models returned no models: {models_doc}")
      served_id = str(ids[0])
      results.append(
          CheckResult(
              "http_models",
              True,
              f"models={ids}",
              time.monotonic() - t0,
          )
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      results.append(
          CheckResult("http_models", False, str(e), time.monotonic() - t0)
      )
      return results

    t0 = time.monotonic()
    try:
      body = json.dumps({
          "model": served_id,
          "messages": [{"role": "user", "content": prompt}],
          "max_completion_tokens": 32,
      }).encode("utf-8")
      req = urllib.request.Request(
          f"{root}/chat/completions",
          data=body,
          headers={"Content-Type": "application/json"},
          method="POST",
      )
      with urllib.request.urlopen(req, timeout=180) as resp:
        chat_doc = json.loads(resp.read().decode("utf-8"))
      choices = chat_doc.get("choices") or []
      if not choices:
        raise ValueError(f"Empty choices in response: {chat_doc}")
      msg = choices[0].get("message") or {}
      content = msg.get("content") or ""
      results.append(
          CheckResult(
              "http_chat_completions",
              True,
              f"finish={choices[0].get('finish_reason')!r},"
              f" content={content[:80]!r}",
              time.monotonic() - t0,
          )
      )
    except (urllib.error.URLError, ValueError, KeyError) as e:
      results.append(
          CheckResult(
              "http_chat_completions", False, str(e), time.monotonic() - t0
          )
      )

  return results


def _print_report(results: Sequence[CheckResult], *, as_json: bool) -> int:
  passed = all(r.passed for r in results) and bool(results)
  if as_json:
    print(
        json.dumps(
            {
                "passed": passed,
                "checks": [dataclasses.asdict(r) for r in results],
            },
            indent=2,
        )
    )
  else:
    for r in results:
      tag = "PASS" if r.passed else "FAIL"
      print(f"[{tag}] {r.name} ({r.duration_s:.2f}s): {r.detail}")
    ok = sum(1 for r in results if r.passed)
    print(f"\nSummary: {ok}/{len(results)} checks passed.")
  return 0 if passed else 1


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description=(
          "Verify conformance of an omni_stdio v1 binary, plugin index.json,"
          " or installed LiteRT CLI runner plugin."
      )
  )
  parser.add_argument(
      "--json",
      dest="as_json",
      action="store_true",
      help="Emit machine-readable JSON report.",
  )
  sub = parser.add_subparsers(dest="command", required=True)

  p_bin = sub.add_parser("binary", help="Verify an omni_stdio v1 binary.")
  p_bin.add_argument("--binary", required=True, help="Path to stdio executable.")
  p_bin.add_argument("--model_path", required=True, help="Path to .litertlm.")
  p_bin.add_argument(
      "--task",
      required=True,
      choices=("chat", "tts", "asr", "t2i"),
      help="Model task type.",
  )
  p_bin.add_argument("--model_name", default="", help="Registered model name.")
  p_bin.add_argument("--backend", default="cpu", choices=("cpu", "gpu"))
  p_bin.add_argument("--gpu_precision", default="")
  p_bin.add_argument("--num_threads", type=int, default=4)
  p_bin.add_argument("--cache_dir", default=":nocache")
  p_bin.add_argument("--timeout", type=float, default=300.0)
  p_bin.add_argument("--prompt", default="Say hello in three words.")
  p_bin.add_argument("--audio_file", default="")
  p_bin.add_argument("--generate_audio", action="store_true")
  p_bin.add_argument("--width", type=int, default=None)
  p_bin.add_argument("--height", type=int, default=None)
  p_bin.add_argument("--steps", type=int, default=None)
  p_bin.add_argument("--check_cancel", action="store_true")
  p_bin.add_argument("--extra_flag", action="append", default=[])

  p_idx = sub.add_parser("index", help="Verify a plugin index.json (v0.1).")
  p_idx.add_argument("--index", required=True, help="Local path or https:// URL.")

  p_plg = sub.add_parser(
      "plugin",
      help="Verify an installed litert_cli.runners plugin and optional endpoint.",
  )
  p_plg.add_argument("--runner", required=True, help="Registered runner name.")
  p_plg.add_argument("--model", default="", help="Model string to test match().")
  p_plg.add_argument(
      "--base_url",
      default="",
      help="Optional running litert serve base URL (e.g. http://127.0.0.1:8000/v1).",
  )
  p_plg.add_argument("--prompt", default="Say hello in three words.")

  args = parser.parse_args(argv)
  if args.command == "binary":
    results = verify_binary(
        binary=pathlib.Path(args.binary).expanduser().resolve(),
        model_path=pathlib.Path(args.model_path).expanduser().resolve(),
        task=args.task,
        model_name=args.model_name,
        backend=args.backend,
        gpu_precision=args.gpu_precision,
        num_threads=args.num_threads,
        cache_dir=args.cache_dir,
        timeout_s=args.timeout,
        prompt=args.prompt,
        audio_file=(
            pathlib.Path(args.audio_file).expanduser().resolve()
            if args.audio_file
            else None
        ),
        generate_audio=args.generate_audio,
        width=args.width,
        height=args.height,
        steps=args.steps,
        check_cancel=args.check_cancel,
        extra_flags=args.extra_flag,
    )
  elif args.command == "index":
    results = verify_index(args.index)
  else:
    results = verify_plugin(
        runner_name=args.runner,
        model=args.model,
        base_url=args.base_url,
        prompt=args.prompt,
    )
  return _print_report(results, as_json=args.as_json)


if __name__ == "__main__":
  raise SystemExit(main())
