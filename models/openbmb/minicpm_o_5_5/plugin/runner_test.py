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
"""Unit tests for the MiniCPM-o 5.5 LiteRT CLI runner plugin and packager."""

from __future__ import annotations

import json
import os
import pathlib
from unittest import mock

from absl.testing import absltest
from litert_cli import runners

from models.openbmb.minicpm_o_5_5.examples.omni_client import program
from models.openbmb.minicpm_o_5_5.plugin import runner as plugin_mod

_FAKE_STDIO = r"""#!/bin/sh
printf '%s\n' "$*" >> "$0.log"
echo '@@ {"ready": true, "task": "chat", "model_name": "minicpm-o-5.5"}'
while read -r line; do
  printf '%s\n' "$line" >> "$0.log"
  case "$line" in
    *'"cancel"'*) echo '@@ {"id": 1, "finish": "cancelled"}'; continue ;;
    *'"generate_audio": true'*)
      echo '@@ {"id": 1, "text": "Spoken answer"}'
      echo '@@ {"id": 1, "audio": "AQACAAMABA==", "sample_rate": 24000}' ;;
    *get_hours*)
      printf '%s\n' '@@ {"id": 1, "text": "Let me look. <tool"}' \
        '@@ {"id": 1, "text": "_call>\n<function=get_hours>\n<parameter=st"}' \
        '@@ {"id": 1, "text": "ore>\n12\n</parameter>\n</function>\n"}' \
        '@@ {"id": 1, "text": "</tool_call>\n"}' ;;
    *'Say nothing'*) ;;
    *'Break down'*) broken=1 ;;
    *)
      if [ -z "$broken" ]; then echo '@@ {"id": 1, "text": "Text answer"}'; fi ;;
  esac
  echo '@@ {"id": 1, "finish": "stop"}'
done
"""


class MiniCpmO55PluginTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self.dir = pathlib.Path(self.create_tempdir().full_path)
    self.binary = self.dir / "minicpm_o_5_5_stdio"
    self.binary.write_text(_FAKE_STDIO, encoding="utf-8")
    self.binary.chmod(0o755)
    self.log = self.dir / "minicpm_o_5_5_stdio.log"
    self.bundle = self.dir / "minicpm_o_5_5.litertlm"
    self.bundle.write_bytes(b"LITERTLM-dummy")

  def _load(self, **settings) -> runners.Engine:
    options = {"binary_path": str(self.binary)}
    engine = plugin_mod.MiniCpmO55Runner().load(
        str(self.bundle), runners.Settings("cpu", options=options, **settings)
    )
    self.addCleanup(engine.close)
    return engine

  def test_match_aliases_and_local_bundle(self):
    runner = plugin_mod.MiniCpmO55Runner()
    parent_dir = self.dir / "minicpm_o_5_5"
    parent_dir.mkdir()
    nested_bundle = parent_dir / "model.litertlm"
    nested_bundle.write_bytes(b"LITERTLM-dummy")
    for ref in (
        "minicpm-o-5.5",
        "openbmb/MiniCPM-o-5_5",
        "openbmb/MiniCPM-o-5_5-int4",
        str(self.bundle),
        str(nested_bundle),
    ):
      with self.subTest(ref):
        info = runner.match(ref)
        self.assertIsNotNone(info)
        if hasattr(info, "served_name"):
          self.assertEqual(info.served_name, "minicpm-o-5.5")
        fields = info.apis[runners.CHAT_COMPLETIONS]
        for expected in (
            "image_url",
            "input_audio",
            "modalities",
            "audio",
            "tools",
        ):
          self.assertIn(expected, fields)
    self.assertIsNone(runner.match("litert-community/gemma-4-E2B-it-litert-lm"))

  def test_match_relative_path_in_bundle_folder(self):
    folder = self.dir / "minicpm_o_5_5"
    folder.mkdir()
    (folder / "model.litertlm").write_bytes(b"LITERTLM-dummy")
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(folder)
    runner = plugin_mod.MiniCpmO55Runner()
    self.assertIsNotNone(runner.match("model.litertlm"))
    self.assertIsNotNone(runner.match("./model.litertlm"))

  def test_uses_the_packaged_program_and_downloads_the_model(self):
    self.enter_context(
        mock.patch.object(
            program, "find_program", return_value=str(self.binary)
        )
    )
    download = self.enter_context(
        mock.patch.object(
            program, "download_model", return_value=str(self.bundle)
        )
    )

    runner = plugin_mod.MiniCpmO55Runner()
    engine = runner.load("minicpm-o-5.5", runners.Settings("cpu"))
    engine.close()

    download.assert_called_once_with()
    started = self.log.read_text(encoding="utf-8").splitlines()[0]
    self.assertIn(f"--model_path={self.bundle}", started)

  def test_what_is_missing_is_a_runner_error(self):
    runner = plugin_mod.MiniCpmO55Runner()
    with self.assertRaisesRegex(runners.Error, "binary_path"):
      runner.load(str(self.bundle), runners.Settings("cpu"))

    options = {"binary_path": str(self.binary)}
    self.enter_context(
        mock.patch.object(
            program, "download_model", side_effect=RuntimeError("no internet")
        )
    )
    with self.assertRaisesRegex(runners.Error, "no internet"):
      runner.load("minicpm-o-5.5", runners.Settings("cpu", options=options))

  def test_multiturn_multimodal_audio_chat(self):
    engine = self._load(context_window=16384)
    req = {
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "What color?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,iVBORw=="},
                    },
                    {
                        "type": "input_audio",
                        "input_audio": {"data": "UklGRg==", "format": "wav"},
                    },
                ],
            },
        ],
        "tools": [{"type": "function", "function": {"name": "get_hours"}}],
        "modalities": ["text", "audio"],
        "audio": {"format": "wav", "voice": "default"},
    }
    pieces = list(engine.chat_completions(req))
    self.assertEqual(pieces[0], {"content": "Spoken answer"})
    self.assertEqual(pieces[1]["sample_rate"], 24000)
    self.assertEqual(pieces[-1], {"finish_reason": "stop"})

    logged = self.log.read_text(encoding="utf-8").splitlines()
    self.assertIn("--model_name=minicpm-o-5.5", logged[0])
    self.assertIn("--minicpm_o_5_5_max_num_tokens=16384", logged[0])
    sent = json.loads(logged[-1])
    self.assertIn("Be concise.", sent["system"])
    self.assertIn("get_hours", sent["system"])
    self.assertTrue(sent["generate_audio"])
    self.assertEqual(
        sent["messages"],
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": req["messages"][-1]["content"][1:]},
        ],
    )

  def test_writes_down_a_recording(self):
    engine = self._load()

    pieces = list(engine.audio_transcriptions({"file": b"RIFF"}))

    self.assertNotEmpty("".join(piece["text"] for piece in pieces))
    request = json.loads(self.log.read_text(encoding="utf-8").splitlines()[1])
    sound, text = request["messages"][0]["content"]
    self.assertEqual("UklGRg==", sound["input_audio"]["data"])
    self.assertStartsWith(text["text"], "Write down exactly")
    self.assertIn("never answer", request["system"])

  def test_speaks_a_text_in_parts(self):
    engine = self._load()
    text = "The sea is wide. " * 20 + "你好。"

    pieces = list(engine.audio_speech({"input": text}))

    sent = [
        json.loads(line)["messages"][0]["content"][0]["text"]
        for line in self.log.read_text(encoding="utf-8").splitlines()[1:]
    ]
    self.assertLen(sent, 2)
    self.assertStartsWith(sent[0], "Repeat exactly this text: The sea is wide.")
    self.assertEndsWith(sent[1], "你好。")
    self.assertEqual(21, sum(s.count("。") + s.count(".") for s in sent))
    self.assertEqual([24000] * 2, [p["sample_rate"] for p in pieces])

  def test_splits_a_long_sentence_at_commas(self):
    engine = self._load()

    list(engine.audio_speech({"input": "\n\n" + "去北京看故宫，" * 30 + "去看海。"}))

    sent = self.log.read_text(encoding="utf-8").splitlines()[1:]
    self.assertLen(sent, 2)

  def test_stops_to_speak_when_nobody_listens(self):
    engine = self._load()

    for _ in engine.audio_speech({"input": "Hello."}):
      break
    engine.close()  # The program has read all requests then.

    self.assertIn('"cancel"', self.log.read_text(encoding="utf-8"))

  def test_a_model_that_only_gives_empty_answers_has_failed(self):
    engine = self._load()
    ask = lambda text: list(
        engine.chat_completions(
            {"messages": [{"role": "user", "content": text}]}
        )
    )

    self.assertEqual(
        ask("Say nothing"), [{"content": "", "finish_reason": "stop"}]
    )
    with self.assertRaisesRegex(runners.Error, "stopped working"):
      ask("Break down")

  def test_tool_calls_are_not_text(self):
    engine = self._load()
    tools = [{
        "type": "function",
        "function": {
            "name": "get_hours",
            "parameters": {"properties": {"store": {"type": "string"}}},
        },
    }]
    messages = [{"role": "user", "content": "When do you open?"}]
    pieces = list(
        engine.chat_completions({"messages": messages, "tools": tools})
    )
    call = {"function": {"name": "get_hours", "arguments": '{"store": "12"}'}}
    self.assertEqual(
        pieces,
        [
            {"content": "Let me look."},
            {"tool_calls": [call]},
            {"finish_reason": "stop"},
        ],
    )

    messages += [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "a", "content": "9 to 6"},
    ]
    list(engine.chat_completions({"messages": messages, "tools": tools}))
    sent = json.loads(self.log.read_text(encoding="utf-8").splitlines()[-1])
    self.assertEqual(
        [m["content"] for m in sent["messages"][1:]],
        [
            (
                "<tool_call>\n<function=get_hours>\n<parameter=store>\n12\n"
                "</parameter>\n</function>\n</tool_call>"
            ),
            [{
                "type": "text",
                "text": "<tool_response>\n9 to 6\n</tool_response>",
            }],
        ],
    )

  def test_tool_call_reader_keeps_text_that_is_no_call(self):
    for text in (
        "a < b and <b>bold</b> ",
        "ends with <tool",
        "<tool_call>not a call</tool_call>",
        "<tool_call>\n<function=f>\n<parameter=x>cut o",
    ):
      for size in (1, 4, len(text)):
        with self.subTest(text=text, size=size):
          reader = plugin_mod._ToolCallReader([])
          pieces = []
          for i in range(0, len(text), size):
            pieces += reader.read(text[i : i + size])
          pieces += reader.finish()
          got = "".join(p["content"] for p in pieces)
          self.assertEqual(got.rstrip(), text.rstrip())

  def test_tool_call_reader_finds_several_calls(self):
    call = "<tool_call><function=f></function></tool_call>"
    reader = plugin_mod._ToolCallReader([])
    pieces = [*reader.read(f"{call}\n{call}\n"), *reader.finish()]
    expected = {"tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}
    self.assertEqual(pieces, [expected, expected])

  def test_earlier_images_are_sent_again(self):
    def image(data):
      url = f"data:image/png;base64,{data}"
      return {"type": "image_url", "image_url": {"url": url}}

    def text(value):
      return {"type": "text", "text": value}

    engine = self._load()
    voice = {"type": "input_audio", "input_audio": {"data": "UklGRg=="}}
    messages = [
        {"role": "user", "content": [image("AAAA"), text("Look.")]},
        {"role": "assistant", "content": "A cat."},
        {"role": "user", "content": [voice]},
        {"role": "assistant", "content": "Yes."},
        {"role": "user", "content": [text("And this?"), image("BBBB")]},
    ]
    with self.assertRaisesRegex(ValueError, "At most one input_audio"):
      two = [{"role": "user", "content": [voice, voice]}]
      list(engine.chat_completions({"messages": two}))
    list(engine.chat_completions({"messages": messages}))
    sent = json.loads(self.log.read_text(encoding="utf-8").splitlines()[-1])
    self.assertEqual(
        [m["content"] for m in sent["messages"]],
        [
            "[image 1]\nLook.",
            "A cat.",
            "[voice message, no longer available]",
            "Yes.",
            [
                image("AAAA"),
                text(
                    "(Image 1 is from earlier in the conversation."
                    " Image 2 is new, in this message.)"
                ),
                text("And this?"),
                image("BBBB"),
            ],
        ],
    )


if __name__ == "__main__":
  absltest.main()
