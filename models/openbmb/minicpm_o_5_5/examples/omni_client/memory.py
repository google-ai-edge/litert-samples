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
"""Notes about the user that the model can look up."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import datetime
import html
import json
import pathlib
import re

from absl import logging

_TOKEN_RE = re.compile(r'[a-z0-9\u4e00-\u9fff]+')


@dataclasses.dataclass(frozen=True)
class MemoryNote:
  """One persisted personal recall memory record.

  Attributes:
    text: Plain-text content of the remembered note.
    tags: Optional categorization tags associated with the note.
    source: Provenance label (for example, 'user', 'vision', or 'audio').
    timestamp_utc: ISO-8601 UTC timestamp when the note was recorded.
  """

  text: str
  tags: tuple[str, ...] = ()
  source: str = 'user'
  timestamp_utc: str = ''


def escape_xml_tags(text: str) -> str:
  """Sanitizes untrusted text embedded inside XML-like prompt delimiters."""
  normalized = text.replace('\r', ' ').replace('\n', ' ')
  return html.escape(normalized, quote=True)


def format_recall_notes(notes: Sequence[MemoryNote]) -> str:
  """Formats recalled personal notes into an untrusted `<recall_notes>` block."""
  lines = [
      f'<note source="{escape_xml_tags(note.source)}">'
      f'{escape_xml_tags(note.text)}</note>'
      for note in notes
      if note.text
  ]
  if not lines:
    return ''
  joined = '\n'.join(lines)
  return f'<recall_notes>\n{joined}\n</recall_notes>'


def _tokenize_for_search(text: str) -> frozenset[str]:
  return frozenset(_TOKEN_RE.findall(text.lower()))


class PersonalMemoryStore:
  """JSONL-backed continuous personal memory store for the local Omni agent."""

  def __init__(self, path: pathlib.Path | None = None):
    """Initializes the memory store, loading existing notes from `path` if any.

    Args:
      path: Optional JSONL file path for persistence. Passing `None` keeps all
        notes strictly in memory.
    """
    self._path = path
    self._notes: list[MemoryNote] = []
    if self._path is not None and self._path.exists():
      self._load_from_disk()

  def _load_from_disk(self) -> None:
    """Loads persisted JSONL memory notes from `self._path`."""
    if self._path is None:
      return
    with self._path.open('r', encoding='utf-8') as f:
      for line in f:
        stripped = line.strip()
        if not stripped:
          continue
        try:
          record = json.loads(stripped)
        except ValueError:
          logging.warning('Skipping malformed memory line in %s', self._path)
          continue
        if isinstance(record, dict) and isinstance(record.get('text'), str):
          raw_tags = record.get('tags') or ()
          tags = tuple(str(t) for t in raw_tags if isinstance(t, str))
          self._notes.append(
              MemoryNote(
                  text=record['text'],
                  tags=tags,
                  source=str(record.get('source') or 'user'),
                  timestamp_utc=str(record.get('timestamp_utc') or ''),
              )
          )

  def remember(
      self,
      text: str,
      *,
      tags: Sequence[str] = (),
      source: str = 'user',
  ) -> MemoryNote:
    """Appends a new personal memory note and persists it if configured."""
    note = MemoryNote(
        text=text.strip(),
        tags=tuple(tags),
        source=source,
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
    self._notes.append(note)
    if self._path is not None:
      self._path.parent.mkdir(parents=True, exist_ok=True)
      with self._path.open('a', encoding='utf-8') as f:
        f.write(
            json.dumps({
                'text': note.text,
                'tags': list(note.tags),
                'source': note.source,
                'timestamp_utc': note.timestamp_utc,
            })
            + '\n'
        )
    return note

  def list_all(self) -> tuple[MemoryNote, ...]:
    """Returns all stored personal notes in insertion order."""
    return tuple(self._notes)

  def search(self, query: str, limit: int = 3) -> tuple[MemoryNote, ...]:
    """Returns up to `limit` notes ranked by lexical token overlap."""
    if limit <= 0 or not self._notes:
      return ()
    query_tokens = _tokenize_for_search(query)
    query_lower = query.lower().strip()
    scored: list[tuple[int, int, MemoryNote]] = []
    for idx, note in enumerate(self._notes):
      haystack = ' '.join((note.text, *note.tags))
      note_tokens = _tokenize_for_search(haystack)
      overlap = len(query_tokens & note_tokens)
      if query_lower and query_lower in haystack.lower():
        overlap += 2
      if overlap > 0:
        scored.append((overlap, idx, note))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return tuple(item[2] for item in scored[:limit])
