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

import { S, up } from '../game/state';
import { TAU, rand, rgba } from '../game/utils';
import { ctx } from './canvas';
import { PU } from '../game/powerups';
import { laserColor, laserLength } from '../game/upgrades';
import { orbDrawPositions } from '../game/weapons';
import { dashWake } from '../game/player';
import { blinkTarget, blinkWindup, chargeHoldLeft, chargeProgress, isShielded } from '../game/llm-enemies';
import { sectionWorldPos } from '../game/composite';
import { snakePredecessor } from '../game/snake';
import { noseOffset, outlinePoints, type ShapeSpec } from '../game/shape';
import type { Enemy, EnemySection } from '../game/types';
import { glowDot, streakSprite } from './sprites';
import { drawShieldOutline } from './shield';

/**
 * Path of an enemy silhouette (polygon + arms + stellation) at (x, y)
 * rotated by rot, built on `g` (the main canvas unless given).
 */
export function shapePath(x: number, y: number, spec: ShapeSpec, rot: number, g: CanvasRenderingContext2D = ctx): void {
  // vertices, arm tips and stellated spikes all come from outlinePoints,
  // so mounts (edges, corners, tips, spikes) sit on what is drawn
  const pts = outlinePoints(spec, true);
  g.beginPath();
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i]!;
    const a = rot + p.angle;
    const px = x + Math.cos(a) * p.radius;
    const py = y + Math.sin(a) * p.radius;
    if (i) g.lineTo(px, py);
    else g.moveTo(px, py);
  }
  g.closePath();
}

/** The full silhouette spec of a plain (non-composite) body. */
function bodySpec(e: Enemy): ShapeSpec {
  const def = e.llm?.def;
  return { sides: e.sides, r: e.r, aspect: def?.aspect ?? 1, aspectSymmetry: def?.aspectSymmetry ?? 2, spikes: def?.spikes ?? 0, vertexScales: e.llm?.vertexScales, offset: def ? noseOffset(def) : 0 };
}

interface SectionDraw {
  sec: EnemySection;
  spec: ShapeSpec;
}

// Sections and their vertex wobble are fixed for the life of a runtime, so
// the draw order (deepest first, core on top) and the per-section specs are
// built once per body instead of sorted and spread every frame.
const sectionDrawCache = new WeakMap<EnemySection[], SectionDraw[]>();

function sectionDraws(e: Enemy, sections: EnemySection[]): SectionDraw[] {
  let list = sectionDrawCache.get(sections);
  if (!list) {
    list = [...sections]
      .sort((a, b) => b.depth - a.depth)
      .map((sec) => ({ sec, spec: { ...sec, vertexScales: sec.depth === 0 ? e.llm?.vertexScales : sec.vertexScales } }));
    sectionDrawCache.set(sections, list);
  }
  return list;
}

/**
 * Build every path of the body on `g` relative to the body center (the
 * origin of `g`), calling `paint` after each — the same paths drawEnemies
 * strokes, so an effect traced this way hugs exactly what is on screen.
 */
function traceBody(e: Enemy, g: CanvasRenderingContext2D, paint: () => void): void {
  const sections = e.llm?.sections;
  if (sections) {
    for (const { sec, spec } of sectionDraws(e, sections)) {
      const pos = sectionWorldPos(e, sec);
      shapePath(pos.x - e.x, pos.y - e.y, spec, e.rot + sec.rot, g);
      paint();
    }
  } else {
    shapePath(0, 0, bodySpec(e), e.rot, g);
    paint();
  }
}

/** Plain regular polygons for the non-enemy props (turrets, powerups). */
const TURRET_SPEC: ShapeSpec = { sides: 6, r: 7.5, aspect: 1, aspectSymmetry: 2, spikes: 0 };
const POWERUP_SPEC: ShapeSpec = { sides: 4, r: 13, aspect: 1, aspectSymmetry: 2, spikes: 0 };

export function drawParticles(): void {
  ctx.globalCompositeOperation = 'lighter';
  for (const p of S.particles) {
    ctx.globalAlpha = Math.max(0, p.life / p.maxLife);
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.s, 0, TAU);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = 'source-over';
}

// diagonal red hatch for blink destinations (built once)
let hatch: CanvasPattern | null = null;
function hatchPattern(): CanvasPattern | null {
  if (hatch) return hatch;
  const c = document.createElement('canvas');
  c.width = 10;
  c.height = 10;
  const g = c.getContext('2d');
  if (!g) return null;
  g.strokeStyle = 'rgba(255,64,90,0.55)';
  g.lineWidth = 2.2;
  g.beginPath();
  g.moveTo(-2, 12);
  g.lineTo(12, -2);
  g.moveTo(-2, 2);
  g.lineTo(2, -2);
  g.moveTo(8, 12);
  g.lineTo(12, 8);
  g.stroke();
  hatch = ctx.createPattern(c, 'repeat');
  return hatch;
}

/**
 * Blink telegraph: a second before an enemy warps, its full silhouette is
 * drawn at the destination as a red dotted outline with a diagonal red
 * hatch inside, pulsing faster as the jump nears.
 */
function drawBlinkWarning(e: Enemy): void {
  const to = blinkTarget(e);
  if (!to) return;
  const t = blinkWindup(e); // 0..1
  const pulse = 0.55 + 0.45 * Math.abs(Math.sin(S.time * (6 + 10 * t)));
  ctx.save();
  ctx.translate(to.x, to.y);
  ctx.globalAlpha = 0.45 + 0.55 * pulse;
  const pattern = hatchPattern();
  ctx.fillStyle = pattern ?? 'rgba(255,64,90,0.25)';
  ctx.strokeStyle = 'rgba(255,90,110,0.95)';
  ctx.lineWidth = 1.6;
  ctx.setLineDash([4, 4]);
  ctx.lineDashOffset = -S.time * 30; // the dots march around the outline
  traceBody(e, ctx, () => {
    ctx.fill();
    ctx.stroke();
  });
  // a snake jumps whole: every segment shows where it will land too
  const chain = e.llm?.chain;
  if (chain) {
    const dx = to.x - e.x;
    const dy = to.y - e.y;
    for (const seg of chain.segments) {
      if (seg.dead) continue;
      ctx.save();
      ctx.translate(seg.x + dx - to.x, seg.y + dy - to.y);
      traceBody(seg, ctx, () => {
        ctx.fill();
        ctx.stroke();
      });
      ctx.restore();
    }
  }
  ctx.setLineDash([]);
  ctx.restore();
}

/**
 * Charge wind-up: a dashed ring closes in on the body as the charge
 * fills, the halo brightens with it, and a completed charge wraps the
 * silhouette in a soft glowing outline until it is spent.
 */
function drawCharge(e: Enemy, ext: number, p: number): void {
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.strokeStyle = e.color;
  ctx.setLineDash([6, 5]);
  if (p >= 1) {
    // held: a soft glow hugging the silhouette, breathing slowly and
    // fading as the unspent charge nears fizzling
    const breathe = 0.7 + 0.3 * Math.sin(S.time * 5);
    const a = breathe * (0.3 + 0.7 * chargeHoldLeft(e));
    ctx.setLineDash([]);
    ctx.lineJoin = 'round';
    ctx.translate(e.x, e.y);
    for (const [w, k] of [[14, 0.12], [8, 0.2], [3, 0.55]] as const) {
      ctx.lineWidth = w;
      ctx.globalAlpha = a * k;
      traceBody(e, ctx, () => ctx.stroke());
    }
  } else {
    ctx.globalAlpha = 0.25 + 0.75 * p;
    ctx.lineWidth = 1.5 + p;
    ctx.lineDashOffset = -S.time * 40;
    ctx.beginPath();
    ctx.arc(e.x, e.y, ext * (2.3 - 1.05 * p) + 4, 0, TAU);
    ctx.stroke();
  }
  ctx.restore();
}

/** Snake joints: a short band between each carried segment and the body ahead of it. */
function drawSnakeLinks(): void {
  ctx.save();
  ctx.lineCap = 'round';
  for (const e of S.enemies) {
    if (e.dead || !e.llm?.link) continue;
    const prev = snakePredecessor(e);
    if (!prev) continue;
    ctx.strokeStyle = rgba(e.color, 0.55);
    ctx.lineWidth = Math.max(3, Math.min(e.r, prev.r) * 0.6);
    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(e.x, e.y);
    ctx.stroke();
  }
  ctx.restore();
}

export function drawEnemies(): void {
  drawSnakeLinks();
  for (const e of S.enemies) drawBlinkWarning(e);
  for (const e of S.enemies) {
    // additive halo sprite instead of live shadowBlur (see sprites.ts)
    const halo = glowDot(e.color);
    const ext = e.llm?.extent ?? e.r;
    const charge = chargeProgress(e);
    ctx.globalCompositeOperation = 'lighter';
    // carried snake segments overlap: thirty stacked halos would wash the
    // body out, so each gets a faint one and the head keeps the full glow
    ctx.globalAlpha = (0.5 + 0.5 * charge) * (e.llm?.link ? 0.12 : 1);
    const hs = 4.8 * (1 + 0.3 * charge);
    ctx.drawImage(halo, e.x - ext * hs * 0.5, e.y - ext * hs * 0.5, ext * hs, ext * hs);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    if (charge > 0) drawCharge(e, ext, charge);
    ctx.save();
    // blink wind-up: the body collapses toward its center and flickers
    // collapse only in the last third of the wind-up; the destination
    // outline carries the warning before that
    const windup = Math.max(0, (blinkWindup(e) - 0.66) / 0.34);
    if (windup > 0) {
      const k = 1 - windup * 0.75;
      ctx.translate(e.x, e.y);
      ctx.scale(k, k);
      ctx.translate(-e.x, -e.y);
      ctx.globalAlpha = 0.55 + 0.45 * Math.abs(Math.sin(S.time * 40));
    }
    ctx.strokeStyle = e.color;
    ctx.lineWidth = 2;
    const sections = e.llm?.sections;
    if (sections) {
      // composite body: every part in the color of the design it came
      // from, deepest first so the core sits on top
      for (const { sec, spec } of sectionDraws(e, sections)) {
        const pos = sectionWorldPos(e, sec);
        ctx.strokeStyle = sec.color;
        ctx.fillStyle = rgba(sec.color, 0.1);
        shapePath(pos.x, pos.y, spec, e.rot + sec.rot);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = 'rgba(255,255,255,0.85)';
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, sec.depth === 0 ? Math.max(1.5, sec.r * 0.18) : 2, 0, TAU);
        ctx.fill();
      }
    } else {
      ctx.fillStyle = rgba(e.color, 0.1);
      shapePath(e.x, e.y, bodySpec(e), e.rot);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = 'rgba(255,255,255,0.85)';
      ctx.beginPath();
      ctx.arc(e.x, e.y, Math.max(1.5, e.r * 0.18), 0, TAU);
      ctx.fill();
    }
    if (isShielded(e)) {
      // offset outline of the whole silhouette (see shield.ts)
      drawShieldOutline(e, ext, (g, paint) => traceBody(e, g, paint));
    }
    if (e.maxHp > 1 && e.hp < e.maxHp) {
      const w = ext * 1.6;
      ctx.fillStyle = 'rgba(255,255,255,0.15)';
      ctx.fillRect(e.x - w / 2, e.y - ext - 8, w, 2.5);
      ctx.fillStyle = e.color;
      ctx.fillRect(e.x - w / 2, e.y - ext - 8, w * (e.hp / e.maxHp), 2.5);
    }
    ctx.restore();
  }
}

export function drawBullets(): void {
  // glow baked into sprites (see sprites.ts) — live shadowBlur per bullet
  // saturates the GPU process once bullet counts climb. Sprites are rooted
  // at their BACK: the bullet position is the streak's tail, body forward.
  const shot = streakSprite('#c9fbff');
  const frag = streakSprite('#dbe6f5');
  for (const b of S.bullets) {
    const spr = b.frag ? frag : shot;
    ctx.save();
    ctx.translate(b.x, b.y);
    ctx.rotate(Math.atan2(b.vy, b.vx));
    if (b.frag) ctx.drawImage(spr, -6, -9, 42, 18);
    else ctx.drawImage(spr, -8, -12);
    ctx.restore();
  }
  // sentry bolts — heavy amber, distinct from everything else
  const bolt = streakSprite('#ffe3a3');
  for (const b of S.turretBullets) {
    ctx.save();
    ctx.translate(b.x, b.y);
    ctx.rotate(Math.atan2(b.vy, b.vx));
    ctx.drawImage(bolt, -8, -12);
    ctx.restore();
  }
  const eDot = glowDot('#ff5cf4');
  for (const b of S.eBullets) {
    const d = b.r * 4.8;
    ctx.drawImage(eDot, b.x - d / 2, b.y - d / 2, d, d);
    if (b.heavy) {
      // a heavy shot wears a ring that thins as point defense wears it down
      ctx.strokeStyle = 'rgba(255,150,250,0.9)';
      ctx.lineWidth = 1 + (b.hp ?? 1) * 0.6;
      ctx.beginPath();
      ctx.arc(b.x, b.y, b.r + 2, 0, TAU);
      ctx.stroke();
    }
  }
}

export function drawLightning(): void {
  ctx.save();
  for (const lf of S.lightningFx) {
    const a = lf.life / lf.maxLife;
    ctx.globalAlpha = a;
    ctx.strokeStyle = '#cfe6ff';
    ctx.shadowColor = '#8ef7ff';
    ctx.shadowBlur = 10;
    ctx.lineWidth = 1.6;
    const dx = lf.x2 - lf.x1,
      dy = lf.y2 - lf.y1,
      dl = Math.hypot(dx, dy) || 1;
    ctx.beginPath();
    ctx.moveTo(lf.x1, lf.y1);
    for (let i = 1; i < 5; i++) {
      const t = i / 5;
      const px = lf.x1 + dx * t,
        py = lf.y1 + dy * t;
      const off = (Math.random() * 2 - 1) * 10 * a;
      ctx.lineTo(px + (-dy / dl) * off, py + (dx / dl) * off);
    }
    ctx.lineTo(lf.x2, lf.y2);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.shadowBlur = 0;
  ctx.restore();
}

export function drawNovas(): void {
  ctx.save();
  for (const nv of S.novas) {
    const t = 1 - nv.life / nv.maxLife;
    const r = 12 + (nv.R - 12) * t;
    ctx.globalAlpha = (1 - t) * 0.8;
    ctx.strokeStyle = nv.color;
    ctx.lineWidth = 3 + 6 * (1 - t);
    ctx.shadowColor = nv.color;
    ctx.shadowBlur = 18;
    ctx.beginPath();
    ctx.arc(nv.x, nv.y, r, 0, TAU);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.shadowBlur = 0;
  ctx.restore();
}

export function drawLaser(): void {
  if (!S.laserActive || !S.player.alive) return;
  const lvl = up('laser');
  if (!lvl) return;
  const a = S.player.angle,
    len = laserLength();
  const nx = S.player.x + Math.cos(a) * 17,
    ny = S.player.y + Math.sin(a) * 17;
  const x2 = S.player.x + Math.cos(a) * len,
    y2 = S.player.y + Math.sin(a) * len;
  const col = laserColor();
  const w = ([0, 8, 13, 17][lvl] ?? 8) * (0.85 + 0.15 * Math.sin(S.time * 40));
  ctx.save();
  ctx.lineCap = 'round';
  ctx.shadowColor = col;
  ctx.shadowBlur = 22;
  ctx.strokeStyle = rgba(col, 0.35);
  ctx.lineWidth = w + 6;
  ctx.beginPath();
  ctx.moveTo(nx, ny);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.strokeStyle = rgba(col, 0.85);
  ctx.lineWidth = w * 0.55;
  ctx.beginPath();
  ctx.moveTo(nx, ny);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.shadowBlur = 8;
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = Math.max(2, w * 0.18);
  ctx.beginPath();
  ctx.moveTo(nx, ny);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.fillStyle = rgba(col, 0.9);
  ctx.beginPath();
  ctx.arc(nx, ny, w * 0.5, 0, TAU);
  ctx.fill();
  ctx.restore();
}

export function drawMissiles(): void {
  for (const m of S.missiles) {
    ctx.save();
    ctx.translate(m.x, m.y);
    ctx.rotate(m.angle);
    ctx.shadowColor = '#ff9d2d';
    ctx.shadowBlur = 12;
    ctx.fillStyle = '#ffe3c2';
    ctx.strokeStyle = '#ff9d2d';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(9, 0);
    ctx.lineTo(-5, 3.2);
    ctx.lineTo(-5, -3.2);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#ffd24d';
    ctx.globalAlpha = rand(0.5, 0.95);
    ctx.beginPath();
    ctx.moveTo(-5, 2.2);
    ctx.lineTo(-11 - rand(0, 6), 0);
    ctx.lineTo(-5, -2.2);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }
}

export function drawTurrets(): void {
  const n = up('sentry');
  if (!n || !S.player.alive) return;
  for (let i = 0; i < n; i++) {
    const a = S.turretAngle + (i * TAU) / n;
    const tx = S.player.x + Math.cos(a) * 46,
      ty = S.player.y + Math.sin(a) * 46;
    const aim = S.turretAim[i] ?? a;
    ctx.save();
    ctx.translate(tx, ty);
    ctx.shadowColor = '#ffc94d';
    ctx.shadowBlur = 12;
    ctx.strokeStyle = '#ffc94d';
    ctx.lineWidth = 1.6;
    ctx.fillStyle = 'rgba(255,201,77,0.15)';
    shapePath(0, 0, TURRET_SPEC, S.time * 0.8 + i);
    ctx.fill();
    ctx.stroke();
    ctx.shadowBlur = 4;
    ctx.rotate(aim);
    ctx.strokeStyle = '#ffe3a3';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(4, 0);
    ctx.lineTo(13, 0);
    ctx.stroke();
    ctx.restore();
  }
}

export function drawOrbs(): void {
  const n = up('orbs');
  if (!n || !S.player.alive) return;
  const pos = orbDrawPositions();
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  for (let i = 0; i < n; i++) {
    const o = pos[i];
    if (!o) continue;
    // a charging orb is a dim ember that swells as it fills; charged, it
    // burns at full size with a flicker
    const c = o.charge;
    const full = c >= 1;
    const R = 7 + 7 * c + (full ? 2 * Math.abs(Math.sin(S.time * 18)) : 0);
    const g = ctx.createRadialGradient(o.x, o.y, 0, o.x, o.y, R);
    g.addColorStop(0, `rgba(255,255,255,${0.35 + 0.55 * c})`);
    g.addColorStop(0.35, `rgba(77,255,219,${0.2 + 0.35 * c})`);
    g.addColorStop(1, 'rgba(77,255,219,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(o.x, o.y, R, 0, TAU);
    ctx.fill();
    ctx.fillStyle = full ? '#4dffdb' : `rgba(77,255,219,${0.4 + 0.6 * c})`;
    ctx.beginPath();
    ctx.arc(o.x, o.y, 2.5 + 2 * c, 0, TAU);
    ctx.fill();
  }
  ctx.restore();
}

export function drawPowerups(): void {
  for (const u of S.powerups) {
    const cfg = PU[u.type];
    const a = u.life < 3 ? 0.35 + 0.65 * Math.abs(Math.sin(u.life * 8)) : 1;
    ctx.save();
    ctx.globalAlpha = a;
    ctx.translate(u.x, u.y);
    ctx.rotate(u.phase);
    ctx.shadowColor = cfg.c;
    ctx.shadowBlur = 14;
    ctx.strokeStyle = cfg.c;
    ctx.lineWidth = 2;
    ctx.fillStyle = rgba(cfg.c, 0.13);
    shapePath(0, 0, POWERUP_SPEC, 0);
    ctx.fill();
    ctx.stroke();
    ctx.rotate(-u.phase);
    ctx.shadowBlur = 6;
    ctx.fillStyle = cfg.c;
    ctx.font = 'bold 13px Consolas, "Courier New", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(cfg.label, 0, 1);
    ctx.restore();
  }
}

/** Rank-2 dash wake: a fading cyan band along the path the ship dashed through. */
export function drawDashWake(): void {
  const segs = dashWake();
  if (!segs.length) return;
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  for (const w of segs) {
    const a = Math.max(0, w.life / w.maxLife);
    ctx.strokeStyle = `rgba(25,230,255,${0.32 * a})`;
    ctx.lineWidth = 52 * (0.55 + 0.45 * a);
    ctx.beginPath();
    ctx.moveTo(w.x1, w.y1);
    ctx.lineTo(w.x2, w.y2);
    ctx.stroke();
    ctx.strokeStyle = `rgba(200,250,255,${0.6 * a})`;
    ctx.lineWidth = 3;
    ctx.stroke();
  }
  ctx.restore();
}

export function drawPlayer(): void {
  const p = S.player;
  if (S.state === 'menu' || !p.alive) return;
  const blink = p.invuln > 0 && Math.floor(S.time * 18) % 2 === 0;
  ctx.save();
  ctx.translate(p.x, p.y);
  if (blink) ctx.globalAlpha = 0.3;
  ctx.rotate(p.angle);
  ctx.shadowColor = S.overdrive > 0 ? '#ff2d6f' : '#19e6ff';
  ctx.shadowBlur = 18 + (S.overdrive > 0 ? 10 * Math.sin(S.time * 20) : 0);
  ctx.strokeStyle = S.overdrive > 0 ? '#ffb3c8' : '#9ff7ff';
  ctx.lineWidth = 2;
  ctx.fillStyle = 'rgba(25,230,255,0.12)';
  ctx.beginPath();
  ctx.moveTo(18, 0);
  ctx.lineTo(-12, 11);
  ctx.lineTo(-6, 0);
  ctx.lineTo(-12, -11);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  if (p.thrusting) {
    ctx.globalAlpha = blink ? 0.3 : rand(0.5, 0.95);
    ctx.fillStyle = '#aef9ff';
    ctx.beginPath();
    ctx.moveTo(-8, 4);
    ctx.lineTo(-8 - rand(8, 18), 0);
    ctx.lineTo(-8, -4);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();
  if (p.shield) {
    ctx.save();
    ctx.strokeStyle = 'rgba(77,196,255,0.8)';
    ctx.shadowColor = '#4dc4ff';
    ctx.shadowBlur = 16;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 23 + Math.sin(S.time * 6) * 2, 0, TAU);
    ctx.stroke();
    ctx.fillStyle = 'rgba(77,196,255,0.07)';
    ctx.fill();
    ctx.restore();
  }
}

export function drawFloaters(): void {
  for (const f of S.floaters) {
    const a = f.life / f.maxLife;
    ctx.globalAlpha = Math.min(1, a * 1.5);
    ctx.fillStyle = f.color;
    ctx.font =
      'bold ' + Math.round(f.size * (1 + (1 - a) * 0.25)) + 'px Consolas, "Courier New", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(f.txt, f.x, f.y);
  }
  ctx.globalAlpha = 1;
}
