// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

import hljs from 'highlight.js/lib/core';
import javascript from 'highlight.js/lib/languages/javascript';
import { debugLogEvent, onDebugDef, onDebugStream, onPanelStream, onToolProgress, type ToolCallProgress } from '../game/debug';
import { vfsList, vfsRead } from '../ai/vfs';
import { autoDirectorEnabled, requestCustomEnemy, setAutoDirectorEnabled } from '../ai/enemy-generator';
import { cycleThinking, describeThinking, getLocalModel, onThinkingChange, setLocalModel } from '../ai/backend';
import { S } from '../game/state';
import { clamp } from '../game/utils';

// User-facing AI Director side panel (DOM): a live stream of everything the
// LLM is doing — requests, thoughts, tool calls, outcomes — plus a FILES tab
// for browsing the virtual filesystem its brain modules live in. Toggling
// the panel resizes the game viewport (canvas.ts subtracts its width).

let panelEl: HTMLElement | null = null;
let streamEl: HTMLElement | null = null;
let filesEl: HTMLElement | null = null;
let filesMode = false;
let viewingFile: string | null = null;

// only the brain modules' language — the full highlight.js bundle is ~1 MB
hljs.registerLanguage('javascript', javascript);

/** Stream nodes kept before the oldest are dropped. */
const MAX_STREAM_NODES = 250;

/** Add a node to the stream, drop the oldest past the cap, and follow the tail if the viewer was there. */
function pushStreamNode(el: HTMLElement, node: HTMLElement, followAlways: boolean): void {
  const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
  el.appendChild(node);
  while (el.childElementCount > MAX_STREAM_NODES) el.firstElementChild?.remove();
  if (followAlways || nearBottom) el.scrollTop = el.scrollHeight;
}

function streamNode(): HTMLElement | null {
  if (!streamEl) streamEl = document.getElementById('llm-panel-stream');
  return streamEl;
}

function append(kind: string, msg: string): void {
  const el = streamNode();
  if (!el) return;
  const line = document.createElement('div');
  line.className = kind;
  const time = document.createElement('span');
  time.className = 'time';
  time.textContent = new Date().toLocaleTimeString([], { hour12: false });
  line.appendChild(time);
  line.appendChild(document.createTextNode(msg));
  pushStreamNode(el, line, false);
}

// --- tool-call chips ---------------------------------------------------------

const runningChips = new Map<number, HTMLSpanElement>();

function toolChipLabel(name: string, args: Record<string, unknown>): string {
  const str = (k: string): string => (typeof args[k] === 'string' ? (args[k] as string) : '');
  if (name === 'design_enemy') return 'Design ' + (str('name') || 'enemy');
  if (name === 'set_theme') return 'Theme: ' + (str('title') || '?');
  return name;
}

function handleToolProgress(e: ToolCallProgress): void {
  const el = streamNode();
  if (!el) return;
  const label = toolChipLabel(e.name, e.arguments);
  if (e.status === 'started') {
    const row = document.createElement('div');
    row.className = 'chip-row';
    const chip = document.createElement('span');
    chip.className = 'chip chip-running';
    chip.textContent = label + ' …';
    row.appendChild(chip);
    pushStreamNode(el, row, true);
    runningChips.set(e.id, chip);
    return;
  }
  const chip = runningChips.get(e.id);
  if (!chip) return;
  runningChips.delete(e.id);
  chip.classList.remove('chip-running');
  if (e.status === 'completed') {
    chip.classList.add('chip-ok');
    chip.textContent = '✓ ' + label;
  } else {
    chip.classList.add('chip-err');
    chip.textContent = '✗ ' + label;
  }
  el.scrollTop = el.scrollHeight;
  // the FILES tab shows the VFS: refresh it once a tool that writes there lands
  if (e.status === 'completed' && VFS_WRITERS.has(e.name)) refreshFileBrowser();
}

// --- generation streaming bubble ---------------------------------------------


// --- files tab ----------------------------------------------------------------

/** Director tools that change the virtual filesystem (see enemy-generator.ts). */
const VFS_WRITERS = new Set(['design_enemy']);

/** Re-render the file browser if it is showing (keeps the viewer's scroll position). */
function refreshFileBrowser(): void {
  if (filesMode) renderFileBrowser();
}

function renderFileBrowser(): void {
  const el = filesEl;
  if (!el) return;
  const prevView = el.querySelector<HTMLElement>('.file-view');
  const viewScroll = prevView && viewingFile ? prevView.scrollTop : 0;
  el.textContent = '';
  const files = vfsList();

  // persistent file list column (scrolls; capped so the code keeps its room)
  const listWrap = document.createElement('div');
  listWrap.className = 'file-list';
  let selectedIndex = files.findIndex((f) => f.path === viewingFile);
  if (selectedIndex < 0) selectedIndex = 0;
  files.forEach((f, i) => {
    const row = document.createElement('div');
    row.className = 'file-row' + (i === selectedIndex ? ' active' : '');
    row.textContent = f.path;
    const bytes = document.createElement('span');
    bytes.className = 'bytes';
    bytes.textContent = f.bytes + 'b';
    row.appendChild(bytes);
    row.addEventListener('click', () => {
      viewingFile = f.path;
      renderFileBrowser();
    });
    listWrap.appendChild(row);
  });
  el.appendChild(listWrap);

  // code viewer for the selected file
  const view = document.createElement('div');
  view.className = 'file-view';
  const selected = files[selectedIndex];
  const sameFile = selected?.path === viewingFile;
  if (selected) {
    viewingFile = selected.path;
    const head = document.createElement('div');
    head.className = 'file-head';
    head.textContent = selected.path;
    const pre = document.createElement('pre');
    pre.className = 'file-src';
    const src = vfsRead(selected.path);
    if (src === null) {
      pre.textContent = '(file no longer exists)';
    } else {
      let html: string;
      try {
        html = hljs.highlight(src, { language: 'javascript' }).value;
      } catch {
        html = src.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      }
      pre.innerHTML = html;
    }
    view.appendChild(head);
    view.appendChild(pre);
  } else {
    view.textContent = '(no files)';
  }
  el.appendChild(view);
  if (sameFile) view.scrollTop = viewScroll;
  // keep the selected row visible inside the capped list
  const activeRow = listWrap.children[selectedIndex] as HTMLElement | undefined;
  activeRow?.scrollIntoView({ block: 'nearest' });
}

function moveFileSelection(delta: number): void {
  const files = vfsList();
  if (!files.length) return;
  const idx = Math.max(0, files.findIndex((f) => f.path === viewingFile));
  viewingFile = files[clamp(idx + delta, 0, files.length - 1)]!.path;
  renderFileBrowser();
}

function setTab(tab: 'log' | 'files'): void {
  filesMode = tab === 'files';
  panelEl?.classList.toggle('files-mode', filesMode);
  for (const b of panelEl?.querySelectorAll('.ptab') ?? []) {
    b.classList.toggle('active', (b as HTMLElement).dataset['tab'] === tab);
  }
  if (filesMode) {
    renderFileBrowser();
  }
}

export function initPanel(): void {
  panelEl = document.getElementById('llm-panel');
  streamEl = document.getElementById('llm-panel-stream');
  filesEl = document.getElementById('llm-panel-files');
  const toggle = document.getElementById('llm-toggle');
  if (!panelEl || !streamEl || !filesEl || !toggle) return;

  const autoToggle = document.getElementById('llm-auto-toggle');
  const syncAutoToggle = (): void => {
    if (!autoToggle) return;
    const on = autoDirectorEnabled();
    autoToggle.textContent = 'AUTO: ' + (on ? 'ON' : 'OFF');
    autoToggle.classList.toggle('off', !on);
  };
  syncAutoToggle();
  const thinkToggle = document.getElementById('llm-think-toggle');
  const renderThink = (): void => {
    if (!thinkToggle) return;
    thinkToggle.textContent = 'THINK: ' + describeThinking();
    thinkToggle.classList.toggle('off', /OFF/.test(describeThinking()));
  };
  renderThink();
  onThinkingChange(renderThink);
  thinkToggle?.addEventListener('click', cycleThinking);
  const backendToggle = document.getElementById('llm-backend-toggle');
  const renderBackend = (): void => {
    if (!backendToggle) return;
    backendToggle.textContent = 'MODEL: ' + getLocalModel().id.toUpperCase();
  };
  renderBackend();
  // Cycles between the on-device models (E4B <-> 26B). The engine loads one
  // model per page, so switching reloads the page at the menu (or takes
  // effect on the next reload mid-run).
  backendToggle?.addEventListener('click', () => {
    const next = getLocalModel().id === 'e4b' ? '26b' : 'e4b';
    setLocalModel(next);
    if (S.modelChosen) {
      debugLogEvent(null, `director model: on-device ${getLocalModel().label} (applies on reload)`);
      if (S.state === 'menu') location.reload();
    }
    renderBackend();
    renderThink();
  });
  autoToggle?.addEventListener('click', () => {
    setAutoDirectorEnabled(!autoDirectorEnabled());
    syncAutoToggle();
    debugLogEvent(null, 'auto director ' + (autoDirectorEnabled() ? 'enabled' : 'disabled'));
  });

  // the request box: Enter sends the text to the director as a player request
  const ask = document.getElementById('llm-ask') as HTMLInputElement | null;
  ask?.addEventListener('keydown', (e: KeyboardEvent) => {
    e.stopPropagation();
    if (e.key === 'Enter') {
      const text = ask.value.trim();
      if (!text) return;
      ask.value = '';
      debugLogEvent(null, `player request: ${text}`);
      requestCustomEnemy(text);
      ask.blur();
    } else if (e.key === 'Escape') ask.blur();
  });

  toggle.addEventListener('click', () => {
    const open = panelEl!.classList.toggle('open');
    document.body.classList.toggle('panel-open', open);
    // the game viewport must shrink/grow with the panel
    window.dispatchEvent(new Event('resize'));
  });
  for (const b of panelEl.querySelectorAll('.ptab')) {
    b.addEventListener('click', () => setTab((b as HTMLElement).dataset['tab'] === 'files' ? 'files' : 'log'));
  }
  // arrow keys move the file selection while the FILES tab is open
  window.addEventListener(
    'keydown',
    (e: KeyboardEvent) => {
      if (!filesMode || !panelEl?.classList.contains('open') || (e.target instanceof HTMLElement && e.target.tagName === 'INPUT')) return;
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        e.stopImmediatePropagation();
        moveFileSelection(1);
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        e.stopImmediatePropagation();
        moveFileSelection(-1);
      }
    },
    true,
  );

  onDebugStream((e) => {
    if (e.quiet) return; // engine diagnostics stay in the debug console and the session log
    if (e.msg.startsWith('thought: ')) append('thought', '💭 ' + e.msg.slice(9));
    else if (e.ok === true) append('ok', '✓ ' + e.msg);
    else if (e.ok === false) append('err', '✗ ' + e.msg);
    else append('neutral', '· ' + e.msg);
  });
  onDebugDef((d) => {
    append('def', `✎ wrote ${d.name}${d.description ? ' — "' + d.description + '"' : ''}`);
    refreshFileBrowser();
  });
  onToolProgress(handleToolProgress);

  // chat-style streaming bubbles, one per concurrent generation (slot):
  // thoughts and text accumulate as deltas arrive
  const gens = new Map<number, { text: Text; thought: HTMLElement; buf: string }>();
  onPanelStream((kind, text, slot) => {
    const el = streamNode();
    if (!el) return;
    if (kind === 'begin') {
      const wrap = document.createElement('div');
      wrap.className = 'gen';
      const head = document.createElement('div');
      head.className = 'genhead';
      head.textContent = slot > 0 || gens.size > 0 ? `— generating [slot ${slot + 1}] —` : '— generating —';
      const thought = document.createElement('div');
      thought.className = 'pthought';
      const body = document.createElement('div');
      body.className = 'pbody';
      const textNode = document.createTextNode('');
      body.appendChild(textNode);
      wrap.appendChild(head);
      wrap.appendChild(thought);
      wrap.appendChild(body);
      pushStreamNode(el, wrap, true);
      gens.set(slot, { text: textNode, thought, buf: '' });
      return;
    }
    const g = gens.get(slot);
    if (!g) return;
    if (kind === 'thought') {
      g.buf += text;
      g.thought.textContent = '💭 ' + g.buf;
    } else if (kind === 'chunk') {
      g.text.textContent += text;
    } else if (kind === 'end') {
      gens.delete(slot);
    }
    el.scrollTop = el.scrollHeight;
  });
}
