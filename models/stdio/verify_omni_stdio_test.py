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
"""Unit tests for `verify_omni_stdio.py`."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

import verify_omni_stdio as verifier

_MOCK_OMNI_STDIO = """#!{python}
import base64, json, sys

if "--list_models" in sys.argv:
  print("mock-chat")
  print("mock-tts")
  print("mock-asr")
  print("mock-t2i")
  raise SystemExit(0)

task = "chat"
for a in sys.argv:
  if a.startswith("--model_name=mock-"):
    task = a.split("mock-", 1)[1]

# Emit non-protocol stdout noise to confirm callers ignore it.
print("INFO: delegate initialized")
sys.stdout.flush()
print('@@ ' + json.dumps({{"ready": True, "version": 1}}), flush=True)

for line in sys.stdin:
  line = line.strip()
  if line == "cancel" or line.startswith('{{"cancel"'):
    continue
  try:
    req = json.loads(line)
  except Exception:
    print('@@ ' + json.dumps({{"id": 0, "error": "invalid json"}}), flush=True)
    continue
  if not isinstance(req, dict):
    print('@@ ' + json.dumps({{"id": 0, "error": "not an object"}}), flush=True)
    continue
  rid = req.get("id", 0)
  voice = req.get("voice", "")
  if any(bad in str(voice) for bad in ("/", "\\\\", "..")):
    print('@@ ' + json.dumps({{"id": rid, "error": "invalid voice"}}), flush=True)
    continue
  if task == "chat":
    msgs = req.get("messages")
    if not isinstance(msgs, list) or not msgs:
      print('@@ ' + json.dumps({{"id": rid, "error": "messages missing"}}), flush=True)
      continue
    content = msgs[-1].get("content", "")
    if isinstance(content, list):
      for p in content:
        url = (p.get("image_url") or {{}}).get("url", "")
        if url and not url.startswith("data:"):
          print('@@ ' + json.dumps({{"id": rid, "error": "data URL required"}}), flush=True)
          break
      else:
        print('@@ ' + json.dumps({{"id": rid, "text": "hello"}}), flush=True)
        print('@@ ' + json.dumps({{"id": rid, "finish": "stop"}}), flush=True)
      continue
    print('@@ ' + json.dumps({{"id": rid, "text": "hello world"}}), flush=True)
    if req.get("generate_audio"):
      pcm = base64.b64encode(b"\\x01\\x00\\x02\\x00").decode()
      print('@@ ' + json.dumps({{"id": rid, "audio": pcm, "sample_rate": 24000}}), flush=True)
    print('@@ ' + json.dumps({{"id": rid, "finish": "stop"}}), flush=True)
  elif task == "tts":
    if not req.get("text"):
      print('@@ ' + json.dumps({{"id": rid, "error": "text missing"}}), flush=True)
      continue
    pcm = base64.b64encode(b"\\x01\\x00\\x02\\x00").decode()
    print('@@ ' + json.dumps({{"id": rid, "audio": pcm, "sample_rate": 24000}}), flush=True)
    print('@@ ' + json.dumps({{"id": rid, "finish": "stop"}}), flush=True)
  elif task == "asr":
    raw = req.get("audio_file")
    if not isinstance(raw, str):
      print('@@ ' + json.dumps({{"id": rid, "error": "audio_file missing"}}), flush=True)
      continue
    try:
      base64.b64decode(raw, validate=True)
    except Exception:
      print('@@ ' + json.dumps({{"id": rid, "error": "bad base64"}}), flush=True)
      continue
    print('@@ ' + json.dumps({{"id": rid, "text": "transcribed"}}), flush=True)
    print('@@ ' + json.dumps({{"id": rid, "finish": "stop"}}), flush=True)
  elif task == "t2i":
    if not req.get("text"):
      print('@@ ' + json.dumps({{"id": rid, "error": "text missing"}}), flush=True)
      continue
    png = base64.b64encode(b"\\x89PNG\\r\\n\\x1a\\nfake").decode()
    print('@@ ' + json.dumps({{"id": rid, "image": png}}), flush=True)
    print('@@ ' + json.dumps({{"id": rid, "finish": "stop"}}), flush=True)
"""


class VerifyOmniStdioTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self._tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self._tmp.cleanup)
    self.root = pathlib.Path(self._tmp.name)
    self.binary = self.root / "mock_omni_stdio"
    self.binary.write_text(
        _MOCK_OMNI_STDIO.format(python=sys.executable), encoding="utf-8"
    )
    self.binary.chmod(0o755)
    self.model = self.root / "dummy.litertlm"
    self.model.write_bytes(b"dummy")

  def test_binary_all_tasks_pass(self):
    for task in ("chat", "tts", "asr", "t2i"):
      with self.subTest(task=task):
        results = verifier.verify_binary(
            binary=self.binary,
            model_path=self.model,
            model_name=f"mock-{task}",
            task=task,
            generate_audio=(task == "chat"),
            check_cancel=True,
        )
        failed = [r for r in results if not r.passed]
        self.assertEqual(failed, [], f"Failures for {task}: {failed}")

  def test_binary_catches_bad_handshake(self):
    bad = self.root / "bad_stdio"
    bad.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "if '--list_models' in sys.argv:\n"
        "  print('m'); raise SystemExit(0)\n"
        "print('@@ {\"ready\": true, \"version\": 99}', flush=True)\n",
        encoding="utf-8",
    )
    bad.chmod(0o755)
    results = verifier.verify_binary(
        binary=bad, model_path=self.model, model_name="m", task="chat"
    )
    by_name = {r.name: r for r in results}
    self.assertTrue(by_name["list_models"].passed)
    self.assertFalse(by_name["handshake"].passed)
    self.assertIn("version=1", by_name["handshake"].detail)

  def test_index_valid_and_invalid(self):
    whl = self.root / "demo-0.1.0-py3-none-any.whl"
    whl.write_bytes(b"PK-fake-wheel")
    digest = hashlib.sha256(whl.read_bytes()).hexdigest()
    idx = self.root / "index.json"
    idx.write_text(
        json.dumps({
            "schema": "0.1",
            "plugins": [{
                "id": "demo",
                "version": "0.1.0",
                "packages": [{
                    "platform": "any",
                    "arch": "any",
                    "url": whl.name,
                    "sha256": digest,
                }],
            }],
        }),
        encoding="utf-8",
    )
    res_ok = verifier.verify_index(str(idx))
    self.assertTrue(all(r.passed for r in res_ok), res_ok)

    # Corrupt digest + non-HTTPS URL must fail.
    bad_idx = self.root / "bad_index.json"
    bad_idx.write_text(
        json.dumps({
            "schema": "0.1",
            "plugins": [{
                "id": "demo",
                "version": "0.1.0",
                "packages": [{
                    "platform": "any",
                    "arch": "any",
                    "url": "http://example.com/a.whl",
                    "sha256": "not-hex",
                }],
            }],
        }),
        encoding="utf-8",
    )
    res_bad = verifier.verify_index(str(bad_idx))
    self.assertFalse(all(r.passed for r in res_bad))


if __name__ == "__main__":
  unittest.main()
