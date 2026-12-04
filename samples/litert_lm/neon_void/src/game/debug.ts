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

import { S, up } from './state';
import { clamp } from './utils';
import { missileCap, UPG } from './upgrades';
import type { UpgradeDef, UpgradeId } from './upgrades';
import { ctx } from '../render/canvas';
import { text, wrapText } from '../render/hud';

// In-game debug console (~). Freezes the game and shows three tabs:
// powerup counts with live adjust, a timeline of LLM build attempts
// (requests / successes / failures with reasons), and the raw code the
// model has written.

type Section = 0 | 1 | 2;

let section: Section = 0;
let sel = 0;
let evtScroll = 0;
let codeScroll = 0;

export interface DebugEvent {
  t: number;
  ok: boolean | null; // null = neutral (e.g. "requested")
  msg: string;
}

export interface DebugDef {
  t: number;
  name: string;
  description: string;
  code: string;
  outcome: string;
  ok: boolean;
}

const events: DebugEvent[] = [];
const defs: DebugDef[] = [];
const MAX_EVENTS = 60;
const MAX_DEFS = 12;

/**
 * Record a director/engine event. `quiet` keeps engine diagnostics (balance
 * notes, benching, watchdog bookkeeping) out of the AI LOG panel, which
 * is for what the model writes; the debug console (~) and the session log
 * on disk still get every line.
 */
export function debugLogEvent(ok: boolean | null, msg: string, quiet = false): void {
  events.push({ t: S.time, ok, msg });
  if (events.length > MAX_EVENTS) events.shift();
  evtScroll = 0;
  for (const cb of streamListeners) cb({ ok, msg, quiet });
}

export function debugLogDef(
  name: string,
  description: string,
  code: string,
  outcome: string,
  ok: boolean,
): void {
  defs.push({ t: S.time, name, description, code, outcome, ok });
  if (defs.length > MAX_DEFS) defs.shift();
  codeScroll = 0;
  for (const cb of defListeners) cb({ name, description });
}

// live stream for the user-facing side panel
export interface DebugStreamEntry {
  ok: boolean | null;
  msg: string;
  /** Engine diagnostics: shown in the debug console and the session log, not the AI LOG panel. */
  quiet: boolean;
}
const streamListeners = new Set<(e: DebugStreamEntry) => void>();
export function onDebugStream(cb: (e: DebugStreamEntry) => void): () => void {
  streamListeners.add(cb);
  return () => void streamListeners.delete(cb);
}

export interface DebugDefSummary {
  name: string;
  description: string;
}
const defListeners = new Set<(d: DebugDefSummary) => void>();
export function onDebugDef(cb: (d: DebugDefSummary) => void): () => void {
  defListeners.add(cb);
  return () => void defListeners.delete(cb);
}

// chat-style streaming for the side panel
export type PanelStreamKind = 'begin' | 'chunk' | 'thought' | 'end';
const panelListeners = new Set<(kind: PanelStreamKind, text: string, slot: number) => void>();
export function onPanelStream(cb: (kind: PanelStreamKind, text: string, slot: number) => void): () => void {
  panelListeners.add(cb);
  return () => void panelListeners.delete(cb);
}
/** `slot` tells concurrent generations apart (0 for the single on-device run). */
export function emitPanelStream(kind: PanelStreamKind, text: string, slot = 0): void {
  for (const cb of panelListeners) cb(kind, text, slot);
}

// tool-call progress for side-panel chips (structural subset of the
// engine's ToolProgressEvent — no litert import needed here)
export interface ToolCallProgress {
  id: number;
  name: string;
  status: 'started' | 'completed' | 'error';
  arguments: Record<string, unknown>;
  error?: string;
}
const toolListeners = new Set<(e: ToolCallProgress) => void>();
export function onToolProgress(cb: (e: ToolCallProgress) => void): () => void {
  toolListeners.add(cb);
  return () => void toolListeners.delete(cb);
}
export function emitToolProgress(e: ToolCallProgress): void {
  for (const cb of toolListeners) cb(e);
}

export function toggleDebug(): void {
  if (S.state === 'debug') {
    S.state = S.debugReturn;
  } else if (S.state === 'playing' || S.state === 'paused') {
    S.debugReturn = S.state;
    S.state = 'debug';
  }
}

function closeDebug(): void {
  if (S.state === 'debug') S.state = S.debugReturn;
}

// --- unlock rows ------------------------------------------------------------

let unlockScroll = 0;

function unlockList(): Array<{ id: UpgradeId; def: UpgradeDef }> {
  return (Object.keys(UPG) as UpgradeId[]).map((id) => ({ id, def: UPG[id] }));
}

function adjustUnlock(dir: number): void {
  const item = unlockList()[sel];
  if (!item) return;
  const cur = up(item.id);
  if (dir > 0 && cur < item.def.max) {
    const rank = cur + 1;
    S.owned[item.id] = rank;
    // fire the same on-unlock effects a real card pick would
    item.def.apply?.(rank);
    if (item.id === 'secondwind') S.secondWindUsed = false; // debug grant re-arms the revive
  } else if (dir < 0 && cur > 0) {
    S.owned[item.id] = cur - 1;
    // keep derived player state coherent with the lowered rank
    if (item.id === 'hull') {
      S.player.maxHp = Math.max(1, S.player.maxHp - 1);
      S.player.hp = Math.min(S.player.hp, S.player.maxHp);
    } else if (item.id === 'missiles') {
      S.player.missiles = Math.min(S.player.missiles, missileCap());
    }
  }
}

function unlockVisible(): number {
  return Math.max(1, Math.floor((S.H - 130) / 30));
}

// --- text helpers -----------------------------------------------------------

const MONO = 'bold 12px Consolas, "Courier New", monospace';

function wrapLine(txt: string, maxW: number): string[] {
  ctx.font = MONO;
  return wrapText(txt, maxW);
}

function clipLine(txt: string, maxW: number): string {
  ctx.font = MONO;
  if (ctx.measureText(txt).width <= maxW) return txt;
  let out = txt;
  while (out.length > 1 && ctx.measureText(out + '…').width > maxW) out = out.slice(0, -1);
  return out + '…';
}

interface Line {
  txt: string;
  color: string;
}

const NEUTRAL = 'rgba(210,230,255,0.85)';

function eventLines(): Line[] {
  const out: Line[] = [];
  if (!events.length) out.push({ txt: '(no llm events yet — press G during a run)', color: 'rgba(160,200,255,0.5)' });
  for (let i = events.length - 1; i >= 0; i--) {
    const e = events[i]!;
    const mark = e.ok === null ? '·' : e.ok ? 'OK ' : 'ERR';
    const color = e.ok === null ? NEUTRAL : e.ok ? '#5cff8f' : '#ff5cf4';
    for (const ln of wrapLine(`[${e.t.toFixed(0).padStart(4, ' ')}s] ${mark}  ${e.msg}`, S.W - 60)) {
      out.push({ txt: ln, color });
    }
  }
  return out;
}

function defLines(): Line[] {
  const out: Line[] = [];
  if (!defs.length) out.push({ txt: '(nothing written yet — press G during a run)', color: 'rgba(160,200,255,0.5)' });
  for (let i = defs.length - 1; i >= 0; i--) {
    const d = defs[i]!;
    out.push({
      txt: `── ${d.name} · ${d.ok ? 'accepted' : 'REJECTED'} · ${d.outcome} · t=${d.t.toFixed(0)}s`,
      color: d.ok ? '#19e6ff' : '#ff5cf4',
    });
    if (d.description) out.push({ txt: clipLine('   "' + d.description + '"', S.W - 60), color: 'rgba(255,210,77,0.85)' });
    for (const cl of d.code.split('\n')) {
      out.push({ txt: clipLine('   ' + cl, S.W - 60), color: NEUTRAL });
    }
    out.push({ txt: '', color: NEUTRAL });
  }
  return out;
}

function activeLines(): Line[] {
  return section === 1 ? eventLines() : defLines();
}

function scroll(d: number): void {
  const max = Math.max(0, activeLines().length - visibleLines());
  if (section === 1) evtScroll = clamp(evtScroll + d, 0, max);
  else codeScroll = clamp(codeScroll + d, 0, max);
}

function visibleLines(): number {
  return Math.max(1, Math.floor((S.H - 130) / 16));
}

// --- input ------------------------------------------------------------------

export function debugKeydown(e: KeyboardEvent): void {
  const code = e.code;
  if (code === 'Backquote' || code === 'Escape') {
    closeDebug();
    return;
  }
  if (code === 'Digit1') {
    section = 0;
    return;
  }
  if (code === 'Digit2') {
    section = 1;
    return;
  }
  if (code === 'Digit3') {
    section = 2;
    return;
  }
  if (code === 'Tab') {
    section = ((section + 1) % 3) as Section;
    return;
  }
  const upKey = code === 'ArrowUp' || code === 'KeyW';
  const downKey = code === 'ArrowDown' || code === 'KeyS';
  if (section === 0) {
    const count = unlockList().length;
    if (upKey) sel = clamp(sel - 1, 0, count - 1);
    else if (downKey) sel = clamp(sel + 1, 0, count - 1);
    else if (code === 'ArrowLeft' || code === 'Minus') adjustUnlock(-1);
    else if (code === 'ArrowRight' || code === 'Equal') adjustUnlock(1);
  } else {
    if (upKey) scroll(-1);
    else if (downKey) scroll(1);
    else if (code === 'PageUp') scroll(-visibleLines());
    else if (code === 'PageDown') scroll(visibleLines());
  }
}

export function debugWheel(deltaY: number): void {
  const d = deltaY > 0 ? 2 : -2;
  if (section === 0) {
    const max = Math.max(0, unlockList().length - unlockVisible());
    unlockScroll = clamp(unlockScroll + d, 0, max);
  } else scroll(d);
}

// --- drawing ----------------------------------------------------------------

export function drawDebug(): void {
  ctx.fillStyle = 'rgba(2,4,12,0.82)';
  ctx.fillRect(0, 0, S.W, S.H);
  text('DEBUG', 20, 36, 22, '#eaf6ff', 'left', 10);

  const tabs: Array<[string, boolean]> = [
    ['1 UNLOCKS', section === 0],
    [`2 EVENTS (${events.length})`, section === 1],
    [`3 LLM CODE (${defs.length})`, section === 2],
  ];
  let tx = 130;
  for (const [label, active] of tabs) {
    text(label, tx, 33, 14, active ? '#19e6ff' : 'rgba(160,200,255,0.45)', 'left', active ? 8 : 0);
    tx += 170;
  }

  const top = 74;
  const lineH = 16;
  const visible = visibleLines();

  if (section === 0) {
    const list = unlockList();
    const vis = unlockVisible();
    unlockScroll = clamp(unlockScroll, 0, Math.max(0, list.length - vis));
    if (sel < unlockScroll) unlockScroll = sel;
    if (sel >= unlockScroll + vis) unlockScroll = sel - vis + 1;
    for (let i = unlockScroll; i < list.length && i < unlockScroll + vis; i++) {
      const item = list[i]!;
      const y = top + 24 + (i - unlockScroll) * 30;
      const rank = up(item.id);
      const selected = i === sel;
      const maxed = rank >= item.def.max;
      if (selected) {
        ctx.fillStyle = 'rgba(25,230,255,0.08)';
        ctx.fillRect(20, y - 20, S.W - 40, 30);
      }
      text(item.def.glyph, 40, y, 14, item.def.color, 'left', selected ? 6 : 0);
      text(item.def.name, 76, y, 14, selected ? '#eaf6ff' : item.def.color, 'left');
      const val = maxed ? rank + ' / ' + item.def.max + '  MAXED' : rank + ' / ' + item.def.max;
      text(val, 390, y, 14, maxed ? 'rgba(160,200,255,0.45)' : '#eaf6ff', 'left');
      if (selected) text('< >', 560, y, 14, 'rgba(160,200,255,0.7)', 'left');
    }
  } else {
    const lines = activeLines();
    const max = Math.max(0, lines.length - visible);
    const off = clamp(section === 1 ? evtScroll : codeScroll, 0, max);
    if (section === 1) evtScroll = off;
    else codeScroll = off;
    for (let i = 0; i < visible && off + i < lines.length; i++) {
      const ln = lines[off + i]!;
      text(ln.txt, 24, top + 16 + i * lineH, 12, ln.color);
    }
    if (off > 0) text('▲ more', S.W - 90, top + 4, 10, 'rgba(160,200,255,0.6)');
    if (off < max) text('▼ more', S.W - 90, S.H - 50, 10, 'rgba(160,200,255,0.6)');
  }

  const hints =
    section === 0
      ? '↑/↓ SELECT · ←/→ RANK · 1/2/3 OR TAB SECTION · ~ CLOSE'
      : '↑/↓ SCROLL · PGUP/PGDN JUMP · 1/2/3 OR TAB SECTION · ~ CLOSE';
  text(hints, S.W / 2, S.H - 22, 11, 'rgba(160,200,255,0.6)', 'center');
}
