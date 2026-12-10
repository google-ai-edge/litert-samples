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

import { S } from '../game/state';
import { TAU, clamp, rgba } from '../game/utils';
import { ctx } from './canvas';
import { drawHUD, text, wrapText } from './hud';
import { shapePath } from './draw';
import { bestiaryEntries, setBestiarySpawnRect } from '../game/bestiary';
import { compositeExtent } from '../game/composite';
import { SNAKE_OVERLAP, Trail } from '../game/snake';
import { defByName } from '../ai/roster';
import type { BestiaryEntry } from '../game/bestiary';
import type { LlmEnemyDef, SnakeSpec } from '../game/types';
import { noseOffset } from '../game/shape';
import { UPG } from '../game/upgrades';
import type { UpgradeId } from '../game/upgrades';
import { gamepadConnected } from '../game/gamepad';
import { modelChoices, directorReady } from '../ai/backend';

function rr(x: number, y: number, w: number, h: number, r: number): void {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

export function drawUpgradeOverlay(): void {
  ctx.fillStyle = 'rgba(2,4,12,0.72)';
  ctx.fillRect(0, 0, S.W, S.H);
  text('UPGRADE UNLOCKED', S.W / 2, S.H * 0.22, 36, '#19e6ff', 'center', 18);
  text(
    'CHOOSE ONE — PERMANENT FOR THIS RUN' +
      (S.pendingUnlocks > 0 ? '  ·  ' + S.pendingUnlocks + ' MORE QUEUED' : ''),
    S.W / 2,
    S.H * 0.22 + 28,
    13,
    'rgba(160,200,255,0.8)',
    'center',
  );
  const n = S.choices.length;
  if (!n) return;
  const cardW = Math.min(250, (S.W - 80 - (n - 1) * 26) / n);
  const cardH = 310;
  const gap = 26;
  const total = n * cardW + (n - 1) * gap;
  const x0 = S.W / 2 - total / 2;
  const y0 = S.H / 2 - cardH / 2 + 10;
  S.cardRects = [];
  S.choices.forEach((id, i) => {
    const def = UPG[id as UpgradeId];
    const lvl = (S.owned[id] || 0) + 1;
    const cx = x0 + i * (cardW + gap);
    let cy = y0;
    // a card lifts when the gamepad has it focused, else when the mouse is over it
    const hovered =
      S.upgradeSel >= 0
        ? i === S.upgradeSel
        : S.mouse.x >= cx && S.mouse.x <= cx + cardW && S.mouse.y >= cy && S.mouse.y <= cy + cardH;
    if (hovered) cy -= 8;
    S.cardRects.push({ x: cx, y: cy, w: cardW, h: cardH });
    ctx.save();
    rr(cx, cy, cardW, cardH, 12);
    ctx.fillStyle = 'rgba(10,16,34,0.94)';
    ctx.fill();
    ctx.strokeStyle = def.color;
    ctx.lineWidth = hovered ? 2.5 : 1.5;
    ctx.shadowColor = def.color;
    ctx.shadowBlur = hovered ? 20 : 8;
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.textAlign = 'center';
    // glyph
    ctx.font = 'bold 52px Consolas, "Courier New", monospace';
    ctx.fillStyle = def.color;
    ctx.shadowColor = def.color;
    ctx.shadowBlur = 16;
    ctx.fillText(def.glyph, cx + cardW / 2, cy + 78);
    ctx.shadowBlur = 0;
    // name
    ctx.font = 'bold 18px Consolas, "Courier New", monospace';
    ctx.fillStyle = '#eaf6ff';
    ctx.fillText(def.name, cx + cardW / 2, cy + 118);
    // rank badge
    ctx.font = 'bold 12px Consolas, "Courier New", monospace';
    ctx.fillStyle = lvl === 1 ? '#ffd24d' : def.color;
    ctx.fillText(lvl === 1 ? '★ NEW' : 'RANK ' + (lvl - 1) + ' / ' + def.max, cx + cardW / 2, cy + 140);
    // description
    ctx.font = '12px Consolas, "Courier New", monospace';
    ctx.fillStyle = 'rgba(210,230,255,0.85)';
    const lines = wrapText(def.desc(lvl), cardW - 36);
    lines.forEach((ln, j) => ctx.fillText(ln, cx + cardW / 2, cy + 176 + j * 18));
    // key hint
    ctx.font = 'bold 13px Consolas, "Courier New", monospace';
    ctx.fillStyle = hovered ? '#eaf6ff' : 'rgba(160,200,255,0.6)';
    ctx.fillText('[' + (i + 1) + ']', cx + cardW / 2, cy + cardH - 20);
    ctx.restore();
  });
  const keys = modelChoices().map((_, i) => String(i + 1)).join(' / ');
  text(
    gamepadConnected() ? `CLICK A CARD, PRESS ${keys}, OR D-PAD + A` : `CLICK A CARD OR PRESS ${keys}`,
    S.W / 2,
    y0 + cardH + 36,
    13,
    'rgba(160,200,255,0.7)',
    'center',
  );
}

/**
 * Title-screen model chooser: three buttons, nothing loads until one is
 * picked. Mouse hover, keyboard/gamepad focus (S.modelSel) and the
 * remembered choice all highlight; rects are stored for click handling.
 */
function drawModelChooser(): void {
  text('AI DIRECTOR — CHOOSE A MODEL', S.W / 2, S.H * 0.645, 11, 'rgba(160,200,255,0.65)', 'center');
  // pill buttons in the style of the panel's header toggles: thin border,
  // fully rounded ends, small spaced uppercase text
  const n = modelChoices().length;
  const gap = 12;
  const bh = 26;
  ctx.font = 'bold 11px Consolas, "Courier New", monospace';
  const widths = modelChoices().map((c) => Math.ceil(ctx.measureText(`${c.title}`).width) + 34);
  const total = widths.reduce((sum, w) => sum + w, 0) + gap * (n - 1);
  let bx = S.W / 2 - total / 2;
  const by = S.H * 0.67;
  const rects: Array<{ x: number; y: number; w: number; h: number }> = [];
  modelChoices().forEach((c, i) => {
    const bw = widths[i]!;
    const hover = S.mouse.x >= bx && S.mouse.x <= bx + bw && S.mouse.y >= by && S.mouse.y <= by + bh;
    const focus = hover || S.modelSel === i;
    const color = '#19e6ff'; // one color for all: the highlight is the only difference
    ctx.save();
    ctx.strokeStyle = focus ? color : rgba(color, 0.4);
    ctx.fillStyle = focus ? rgba(color, 0.16) : 'rgba(0,0,0,0)';
    ctx.lineWidth = 1;
    ctx.shadowColor = color;
    ctx.shadowBlur = focus ? 12 : 0;
    ctx.beginPath();
    ctx.roundRect(bx, by, bw, bh, bh / 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
    ctx.save();
    ctx.font = 'bold 11px Consolas, "Courier New", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.letterSpacing = '1px';
    ctx.fillStyle = focus ? color : rgba(color, 0.55);
    ctx.fillText(c.title, bx + bw / 2, by + bh / 2 + 1);
    ctx.restore();
    rects.push({ x: bx, y: by, w: bw, h: bh });
    bx += bw + gap;
  });
  S.modelRects = rects;
  const pad = gamepadConnected();
  const keys = modelChoices().map((_, i) => String(i + 1)).join(' / ');
  text(
    pad ? `D-PAD + A, CLICK, OR PRESS ${keys}` : `CLICK, OR PRESS ${keys}`,
    S.W / 2,
    by + bh + 24,
    12,
    'rgba(160,200,255,0.7)',
    'center',
  );
}

/** Title-screen status of the on-device AI model (download/cache/compile). */
function drawMenuLlmPanel(): void {
  const phase = S.llmPhase;
  if (phase === 'idle') return;
  const labelY = S.H * 0.645;
  const barY = S.H * 0.67;
  const bw = 340;
  const bx = S.W / 2 - bw / 2;
  const mb = (n: number): string => (n / 1048576).toFixed(0);

  let label = '';
  let frac = 0;
  let color = '#19e6ff';
  if (phase === 'checking') {
    label = 'AI DIRECTOR: CHECKING CACHE';
  } else if (phase === 'downloading') {
    label = `AI DIRECTOR: DOWNLOADING ${mb(S.llmLoaded)} / ${mb(S.llmTotal)} MB`;
    frac = S.llmTotal > 0 ? S.llmLoaded / S.llmTotal : 0;
  } else if (phase === 'cached') {
    label = 'AI DIRECTOR: MODEL CACHED';
    frac = 1;
  } else if (phase === 'loading') {
    label = `AI DIRECTOR: LOADING MODEL ${mb(S.llmLoaded)} / ${mb(S.llmTotal)} MB`;
    frac = S.llmTotal > 0 ? S.llmLoaded / S.llmTotal : 0;
  } else if (phase === 'prefilling') {
    label = `AI DIRECTOR: PREPARING PROMPT${S.llmMessage ? '  ·  ' + S.llmMessage : ''}`;
    frac = 1;
    color = '#ffd24d';
  } else if (phase === 'ready') {
    label = 'AI DIRECTOR: ONLINE' + (S.llmMessage ? '  ·  ' + S.llmMessage.slice(0, 48) : '');
    frac = 1;
    color = '#5cff8f';
  } else {
    label = 'AI DIRECTOR OFFLINE — GAME RUNS WITHOUT IT';
    frac = 0;
    color = '#ff5cf4';
  }

  text('AI DIRECTOR', S.W / 2, labelY, 11, 'rgba(160,200,255,0.65)', 'center');
  ctx.fillStyle = 'rgba(140,240,255,0.12)';
  ctx.fillRect(bx, barY, bw, 6);
  ctx.fillStyle = color;
  ctx.shadowColor = color;
  ctx.shadowBlur = 8;
  ctx.fillRect(bx, barY, bw * Math.max(0, Math.min(1, frac)), 6);
  ctx.shadowBlur = 0;
  const statusColor =
    phase === 'error' ? 'rgba(255,140,235,0.85)' : phase === 'ready' ? 'rgba(92,255,143,0.9)' : 'rgba(160,200,255,0.75)';
  text(label + (phase === 'error' && S.llmMessage ? '  ·  ' + S.llmMessage.slice(0, 40) : ''), S.W / 2, barY + 22, 10, statusColor, 'center');
}

export function drawMenu(): void {
  ctx.fillStyle = 'rgba(2,4,12,0.35)';
  ctx.fillRect(0, 0, S.W, S.H);
  const pulse = 0.75 + 0.25 * Math.sin(S.time * 2.2);
  text('NEON VOID', S.W / 2, S.H * 0.28, 68, '#19e6ff', 'center', 8 + 30 * pulse);
  text(
    'S U R V I V E   T H E   S W A R M',
    S.W / 2,
    S.H * 0.28 + 34,
    15,
    'rgba(160,200,255,0.8)',
    'center',
  );
  const cy = S.H * 0.48;
  const pad = gamepadConnected();
  text(pad ? 'MOVE  —  LEFT STICK / WASD' : 'MOVE  —  WASD / ARROWS', S.W / 2, cy, 16, 'rgba(210,230,255,0.85)', 'center');
  text(pad ? 'AIM & SHOOT  —  RIGHT STICK / MOUSE' : 'AIM & SHOOT  —  MOUSE / SPACE', S.W / 2, cy + 26, 16, 'rgba(210,230,255,0.85)', 'center');
  text(pad ? 'PAUSE  —  START / P / ESC' : 'PAUSE  —  P / ESC', S.W / 2, cy + 52, 16, 'rgba(210,230,255,0.85)', 'center');
  if (!S.modelChosen) {
    drawModelChooser();
  } else {
    drawMenuLlmPanel();
    ctx.globalAlpha = pulse;
    if (directorReady()) {
      text(pad ? 'PRESS A OR CLICK TO START' : 'CLICK OR PRESS ENTER TO START', S.W / 2, S.H * 0.78, 20, '#eaf6ff', 'center', 10);
    } else {
      const blink = 0.55 + 0.45 * Math.abs(Math.sin(S.time * 2.5));
      text('WAITING FOR THE AI DIRECTOR...', S.W / 2, S.H * 0.78, 20, `rgba(255,210,77,${blink.toFixed(2)})`, 'center', 10);
    }
    ctx.globalAlpha = 1;
  }
  if (S.high > 0)
    text(
      'BEST ' + S.high.toLocaleString(),
      S.W / 2,
      S.H * 0.78 + 34,
      15,
      'rgba(160,200,255,0.7)',
      'center',
    );
}

export function drawGameOver(): void {
  ctx.fillStyle = 'rgba(2,4,12,0.55)';
  ctx.fillRect(0, 0, S.W, S.H);
  text('GAME OVER', S.W / 2, S.H * 0.32, 58, '#ff2d6f', 'center', 26);
  text('SCORE  ' + S.score.toLocaleString(), S.W / 2, S.H * 0.32 + 52, 26, '#eaf6ff', 'center', 8);
  text(
    'WAVE REACHED  ' + S.wave + '   ·   UPGRADES  ' + S.upgradeIdx,
    S.W / 2,
    S.H * 0.32 + 84,
    16,
    'rgba(160,200,255,0.85)',
    'center',
  );
  if (S.newBest) {
    ctx.globalAlpha = 0.7 + 0.3 * Math.sin(S.time * 5);
    text('★ NEW BEST ★', S.W / 2, S.H * 0.32 + 118, 20, '#ffd24d', 'center', 12);
    ctx.globalAlpha = 1;
  } else {
    text(
      'BEST  ' + S.high.toLocaleString(),
      S.W / 2,
      S.H * 0.32 + 118,
      16,
      'rgba(160,200,255,0.7)',
      'center',
    );
  }
  if (S.time - S.gameOverAt > 0.8) {
    ctx.globalAlpha = 0.7 + 0.3 * Math.sin(S.time * 4);
    text(gamepadConnected() ? 'PRESS A OR CLICK TO RETRY' : 'CLICK OR PRESS ENTER TO RETRY', S.W / 2, S.H * 0.75, 18, '#eaf6ff', 'center', 8);
    ctx.globalAlpha = 1;
  }
}

export function drawPaused(): void {
  drawHUD();
  ctx.fillStyle = 'rgba(2,4,12,0.5)';
  ctx.fillRect(0, 0, S.W, S.H);
  const entries = bestiaryEntries();
  const n = entries.length;
  S.bestiaryIndex = clamp(S.bestiaryIndex, 0, Math.max(0, n - 1));
  text('PAUSED - THREAT DATABASE', S.W / 2, S.H * 0.12, 28, '#eaf6ff', 'center', 14);
  const entry = entries[S.bestiaryIndex];
  if (!entry) {
    setBestiarySpawnRect(null);
    text('NOTHING TO SCAN YET', S.W / 2, S.H / 2, 18, 'rgba(160,200,255,0.8)', 'center');
    text('PRESS P OR ESC TO RESUME', S.W / 2, S.H / 2 + 32, 14, 'rgba(160,200,255,0.7)', 'center');
    return;
  }

  // rotating specimen graphic
  const gx = S.W / 2;
  const gy = S.H * 0.32;
  const gr = 58 + Math.sin(S.time * 2.2) * 3;
  ctx.save();
  ctx.shadowColor = entry.color;
  ctx.shadowBlur = 22;
  ctx.strokeStyle = entry.color;
  ctx.lineWidth = 2.5;
  if (entry.snakeSpec && snakePatternShapes(entry.snakeSpec).length) {
    drawSnakePreview(entry, gx, gy, gr);
  } else if (entry.sections && entry.sections.length) {
    // composite body: draw every section, scaled so the whole silhouette
    // fits the preview
    const scale = gr / Math.max(1, compositeExtent(entry.sections));
    const rot = S.time * 0.9;
    const cos = Math.cos(rot);
    const sin = Math.sin(rot);
    const ordered = [...entry.sections].sort((a, b) => b.depth - a.depth);
    for (const sec of ordered) {
      const sx = gx + (sec.dx * cos - sec.dy * sin) * scale;
      const sy = gy + (sec.dx * sin + sec.dy * cos) * scale;
      ctx.strokeStyle = sec.color;
      ctx.shadowColor = sec.color;
      ctx.fillStyle = rgba(sec.color, 0.12);
      shapePath(sx, sy, { ...sec, r: sec.r * scale }, rot + sec.rot);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = 'rgba(255,255,255,0.85)';
      ctx.beginPath();
      ctx.arc(sx, sy, 2 * scale, 0, TAU);
      ctx.fill();
    }
  } else {
    ctx.fillStyle = rgba(entry.color, 0.12);
    shapePath(
      gx, gy,
      { sides: entry.sides, r: gr / Math.max(1, entry.aspect), aspect: entry.aspect, aspectSymmetry: entry.aspectSymmetry, spikes: entry.spikes, vertexScales: entry.vertexScales, offset: entry.offset },
      S.time * 0.9,
    );
    ctx.fill();
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.fillStyle = 'rgba(255,255,255,0.85)';
    ctx.beginPath();
    ctx.arc(gx, gy, 5, 0, TAU);
    ctx.fill();
  }
  ctx.restore();

  // name + origin badge
  const badge = entry.kind === 'ai' ? 'AI-GENERATED' : 'BUILT-IN';
  const badgeColor = entry.kind === 'ai' ? '#ff4dd2' : 'rgba(160,200,255,0.6)';
  const classLabel = (entry.enemyClass ? entry.enemyClass.toUpperCase() + ' · ' : '') + (entry.snake ? 'SNAKE ' + entry.snake + ' · ' : '');
  text(entry.name, S.W / 2, S.H * 0.55, 26, entry.color, 'center', 12);
  text(classLabel + badge, S.W / 2, S.H * 0.55 + 22, 11, badgeColor, 'center');

  // description
  ctx.font = '13px Consolas, "Courier New", monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  ctx.fillStyle = 'rgba(210,230,255,0.9)';
  const lines = wrapText(entry.description || 'No scan data.', Math.min(560, S.W - 120));
  lines.forEach((ln, j) => ctx.fillText(ln, S.W / 2, S.H * 0.62 + j * 19));

  // stats + navigation
  let stats = 'HP ' + entry.maxHp + '  ·  SPEED ' + Math.round(entry.speed) + '  ·  ' + entry.points + ' PTS';
  if (entry.attackCooldown > 0) {
    stats += '  ·  FIRE ' + entry.attackCooldown.toFixed(1) + 's @ ' + Math.round(entry.bulletSpeed);
  }
  text(stats, S.W / 2, S.H * 0.72, 13, 'rgba(160,200,255,0.85)', 'center');
  text(S.bestiaryIndex + 1 + ' / ' + n, S.W / 2, S.H * 0.79, 15, '#eaf6ff', 'center', 6);
  // SPAWN button: click, Enter/E, or gamepad A drops this design into the arena
  const bw = 170;
  const bh = 30;
  const bx = S.W / 2 - bw / 2;
  const by = S.H * 0.79 + 14;
  const hover = S.mouse.x >= bx && S.mouse.x <= bx + bw && S.mouse.y >= by && S.mouse.y <= by + bh;
  ctx.save();
  ctx.strokeStyle = hover ? '#ffffff' : entry.color;
  ctx.fillStyle = rgba(entry.color, hover ? 0.28 : 0.14);
  ctx.lineWidth = 1.5;
  ctx.shadowColor = entry.color;
  ctx.shadowBlur = hover ? 14 : 6;
  ctx.beginPath();
  ctx.rect(bx, by, bw, bh);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
  text('SPAWN  [ENTER' + (gamepadConnected() ? ' / A' : '') + ']', S.W / 2, by + 20, 12, hover ? '#ffffff' : entry.color, 'center');
  setBestiarySpawnRect({ x: bx, y: by, w: bw, h: bh });
  text('W/S OR UP/DOWN TO BROWSE', S.W / 2, S.H * 0.85, 12, 'rgba(160,200,255,0.65)', 'center');
  text('P OR ESC TO RESUME', S.W / 2, S.H * 0.89, 12, 'rgba(160,200,255,0.65)', 'center');
}


/** The designs a snake's pattern names (unknown ones skipped). */
function snakePatternShapes(spec: SnakeSpec): LlmEnemyDef[] {
  return spec.pattern.map((ref) => defByName(ref)).filter((d): d is LlmEnemyDef => !!d);
}

/**
 * A snake on its card: the head at the right end of a slowly undulating
 * path with every segment strung along it, the whole thing scaled to the
 * card's width.
 */
function drawSnakePreview(entry: BestiaryEntry, gx: number, gy: number, gr: number): void {
  const spec = entry.snakeSpec!;
  const pattern = snakePatternShapes(spec);
  const length = Math.max(2, Math.min(120, Math.round(spec.length)));
  const headRadius = Math.max(4, entry.radius);
  // spacing along the path, in design px, like snake.ts
  const back: number[] = [];
  let prevR = headRadius;
  let total = 0;
  for (let i = 0; i < length; i++) {
    const d = pattern[i % pattern.length]!;
    total += (prevR + d.radius) * SNAKE_OVERLAP;
    back.push(total);
    prevR = d.radius;
  }
  // the head at half the card's usual size, unless the body needs it smaller to fit
  const width = S.W * 0.82;
  const scale = Math.min((gr * 0.5) / headRadius, width / Math.max(1, total));
  // the path: a slow sine wave the whole body slides along
  const trail = new Trail();
  const amp = Math.min(gr * 0.9, 40);
  const phase = S.time * 1.4;
  const steps = 160;
  const span = total * scale;
  const x0 = gx + span / 2;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps; // 0 = tail end, 1 = head
    const x = x0 - span * (1 - t);
    trail.push(x, gy + Math.sin(phase + t * 6) * amp);
  }
  const place = (b: number): { x: number; y: number; angle: number } => trail.sample(b);
  ctx.save();
  ctx.shadowBlur = 0;
  ctx.lineCap = 'round';
  // joints first, then the segments from the tail forward, the head last
  for (let i = 0; i < length; i++) {
    const p = place(back[i]! * scale);
    const q = place((i ? back[i - 1]! : 0) * scale);
    const d = pattern[i % pattern.length]!;
    ctx.strokeStyle = rgba(d.color, 0.45);
    ctx.lineWidth = Math.max(2, d.radius * scale * 0.5);
    ctx.beginPath();
    ctx.moveTo(q.x, q.y);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
  }
  ctx.lineWidth = 1.6;
  for (let i = length - 1; i >= 0; i--) {
    const p = place(back[i]! * scale);
    const d = pattern[i % pattern.length]!;
    ctx.strokeStyle = d.color;
    ctx.fillStyle = rgba(d.color, 0.14);
    shapePath(p.x, p.y, { sides: d.sides, r: d.radius * scale, aspect: d.aspect ?? 1, aspectSymmetry: d.aspectSymmetry ?? 2, spikes: d.spikes ?? 0, vertexScales: d.vertexScales, offset: noseOffset(d) }, p.angle);
    ctx.fill();
    ctx.stroke();
  }
  const h = place(0);
  ctx.shadowColor = entry.color;
  ctx.shadowBlur = 18;
  ctx.strokeStyle = entry.color;
  ctx.lineWidth = 2.5;
  ctx.fillStyle = rgba(entry.color, 0.12);
  shapePath(h.x, h.y, { sides: entry.sides, r: headRadius * scale, aspect: entry.aspect, aspectSymmetry: entry.aspectSymmetry, spikes: entry.spikes, vertexScales: entry.vertexScales, offset: entry.offset }, h.angle);
  ctx.fill();
  ctx.stroke();
  ctx.shadowBlur = 0;
  ctx.fillStyle = 'rgba(255,255,255,0.85)';
  ctx.beginPath();
  ctx.arc(h.x, h.y, 3.5, 0, TAU);
  ctx.fill();
  ctx.restore();
}
