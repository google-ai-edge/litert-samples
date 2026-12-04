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
import { rand, randInt, segDist } from './utils';
import { damageEnemy, killEnemy } from './enemies';
import type { Enemy } from './types';
import { burst, flash, floatText } from './fx';
import { sfx } from './audio';
import { missileCap, shieldTime } from './upgrades';
import { doNova, launchMissile, shotPattern } from './weapons';
import { isShielded, terminateAllLlmEnemies } from './llm-enemies';
import { gamepadAim, gamepadDown, gamepadMove, gamepadOwnsAim, isFiring } from './gamepad';

let dashTime = 0; // seconds of phase-dash trail remaining
let dashNovaDue = false; // NOVA PULSE owned when the dash began: pulse where it lands
const DASH_SPEED = 1400;
const DASH_TIME_S = 0.22;

// PHASE DASH rank 2: the dash leaves a wake — a capsule around the path
// the ship took — that damages every enemy it sweeps through, once per
// dash. Segments are kept briefly for the renderer.
const WAKE_R = 26;
const WAKE_LIFE_S = 0.45;
const WAKE_DAMAGE = 2;
export interface WakeSegment { x1: number; y1: number; x2: number; y2: number; life: number; maxLife: number }
let wake: WakeSegment[] = [];
const wakeHit = new Set<Enemy>();
let wakeX = 0;
let wakeY = 0;

/** Live wake segments (rank-2 dash), newest last. */
export function dashWake(): readonly WakeSegment[] {
  return wake;
}

export function resetDashWake(): void {
  wake = [];
  wakeHit.clear();
}

/** Extend the wake from the last frame's position to the ship and damage what it sweeps. */
function sweepWake(p: { x: number; y: number }): void {
  const seg = { x1: wakeX, y1: wakeY, x2: p.x, y2: p.y, life: WAKE_LIFE_S, maxLife: WAKE_LIFE_S };
  wake.push(seg);
  for (const e of S.enemies.slice()) {
    if (e.dead || wakeHit.has(e) || isShielded(e)) continue;
    if (segDist(seg.x1, seg.y1, seg.x2, seg.y2, e.x, e.y) < WAKE_R + e.r) {
      wakeHit.add(e);
      damageEnemy(e, WAKE_DAMAGE);
      const d = Math.hypot(e.x - p.x, e.y - p.y) || 1;
      e.vx += ((e.x - p.x) / d) * 260;
      e.vy += ((e.y - p.y) / d) * 260;
      burst(e.x, e.y, '#19e6ff', 8, 220, 2.5, 0.35);
      if (e.hp <= 0) killEnemy(e, true);
    }
  }
}
const PAD_AIM_DIST = 140; // reticle distance from the ship while the stick aims

export function updatePlayer(dt: number): void {
  const p = S.player;
  let ax = 0,
    ay = 0;
  if (S.keys['KeyW'] || S.keys['ArrowUp']) ay -= 1;
  if (S.keys['KeyS'] || S.keys['ArrowDown']) ay += 1;
  if (S.keys['KeyA'] || S.keys['ArrowLeft']) ax -= 1;
  if (S.keys['KeyD'] || S.keys['ArrowRight']) ax += 1;
  if (ax || ay) {
    const l = Math.hypot(ax, ay);
    ax /= l;
    ay /= l;
  } else {
    // left stick: already deadzoned and magnitude-scaled, so keep it analog
    const gm = gamepadMove();
    ax = gm.x;
    ay = gm.y;
  }
  p.thrusting = !!(ax || ay);
  p.vx += ax * 2600 * dt;
  p.vy += ay * 2600 * dt;
  const damp = Math.exp(-3.4 * dt);
  p.vx *= damp;
  p.vy *= damp;
  const sp = Math.hypot(p.vx, p.vy);
  const cap = dashTime > 0 ? DASH_SPEED : 520; // let the dash impulse carry
  if (sp > cap) {
    p.vx *= cap / sp;
    p.vy *= cap / sp;
  }
  p.x += p.vx * dt;
  p.y += p.vy * dt;
  if (p.x < p.r) {
    p.x = p.r;
    p.vx = Math.abs(p.vx) * 0.4;
  }
  if (p.x > S.W - p.r) {
    p.x = S.W - p.r;
    p.vx = -Math.abs(p.vx) * 0.4;
  }
  if (p.y < p.r) {
    p.y = p.r;
    p.vy = Math.abs(p.vy) * 0.4;
  }
  if (p.y > S.H - p.r) {
    p.y = S.H - p.r;
    p.vy = -Math.abs(p.vy) * 0.4;
  }
  // right stick owns the reticle until the mouse moves again: park it a
  // fixed distance out along the stick direction so the aim angle, the
  // reticle drawing and card hover all keep reading S.mouse as before
  if (gamepadOwnsAim()) {
    const aim = gamepadAim();
    S.mouse.x = p.x + aim.x * PAD_AIM_DIST;
    S.mouse.y = p.y + aim.y * PAD_AIM_DIST;
  }
  p.angle = Math.atan2(S.mouse.y - p.y, S.mouse.x - p.x);
  p.invuln = Math.max(0, p.invuln - dt);
  p.fireCd -= dt;
  p.missileCd -= dt;
  p.triple = Math.max(0, p.triple - dt);
  p.rapid = Math.max(0, p.rapid - dt);
  S.dashCd = Math.max(0, S.dashCd - dt);
  dashTime = Math.max(0, dashTime - dt);
  for (const w of wake) w.life -= dt;
  if (wake.length && wake[0]!.life <= 0) wake = wake.filter((w) => w.life > 0);

  // KILL DRIVE overdrive
  if (up('overdrive') && S.combo >= 8) {
    if (S.overdrive <= 0) {
      floatText(p.x, p.y - 30, 'OVERDRIVE', '#ff2d6f', 16, 1);
      sfx.power();
    }
    S.overdrive = 3;
  } else S.overdrive = Math.max(0, S.overdrive - dt);

  // NANOREPAIR
  const rl = up('regen');
  if (rl && p.hp < p.maxHp) {
    S.regenTimer += dt;
    if (S.regenTimer >= (rl >= 2 ? 11 : 18)) {
      S.regenTimer = 0;
      p.hp++;
      floatText(p.x, p.y - 24, '+1 HULL', '#5cff8f', 14, 1);
    }
  } else S.regenTimer = 0;

  // AEGIS FIELD recharge
  if (up('aegis') && !p.shield) {
    p.shieldTimer += dt;
    if (p.shieldTimer >= shieldTime()) {
      p.shieldTimer = 0;
      p.shield = true;
      burst(p.x, p.y, '#4dc4ff', 14, 200, 2.5, 0.4);
      sfx.power();
    }
  }

  // SWARM POD missile regen
  const ml = up('missiles');
  if (ml && p.missiles < missileCap()) {
    p.missileRegenT += dt;
    if (p.missileRegenT >= ([0, 6, 5, 4][ml] ?? 6)) {
      p.missileRegenT = 0;
      p.missiles++;
    }
  }

  // PHASE DASH
  const dashHeld = S.keys['ShiftLeft'] || S.keys['ShiftRight'] || gamepadDown('lb') || gamepadDown('lt');
  if (dashHeld && up('dash') && S.dashCd <= 0 && p.alive) {
    S.dashCd = 2.2;
    let dx = ax,
      dy = ay;
    if (!dx && !dy) {
      dx = Math.cos(p.angle);
      dy = Math.sin(p.angle);
    }
    p.vx = dx * DASH_SPEED;
    p.vy = dy * DASH_SPEED;
    p.invuln = Math.max(p.invuln, 0.35);
    wakeHit.clear();
    wakeX = p.x;
    wakeY = p.y;
    for (let i = 0; i < 10; i++) {
      S.particles.push({
        x: p.x + rand(-6, 6),
        y: p.y + rand(-6, 6),
        vx: -dx * rand(60, 200),
        vy: -dy * rand(60, 200),
        life: rand(0.15, 0.35),
        maxLife: 0.35,
        color: '#19e6ff',
        s: rand(1.5, 3),
        drag: 4,
      });
    }
    sfx.dash();
    dashTime = DASH_TIME_S;
    dashNovaDue = up('nova') > 0;
  }
  // NOVA PULSE + PHASE DASH: the dash's landing point fires a small pulse
  if (dashNovaDue && dashTime <= 0) {
    dashNovaDue = false;
    doNova(p.x, p.y, 120, 1, true);
  }
  if (dashTime > 0 && up('dash') >= 2 && p.alive) sweepWake(p);
  wakeX = p.x;
  wakeY = p.y;

  // phase dash trail — afterimages shed behind the ship while dashing
  if (dashTime > 0) {
    const spd = Math.hypot(p.vx, p.vy);
    if (spd > 1) {
      const back = Math.atan2(p.vy, p.vx) + Math.PI;
      const cnt = 2 + ((Math.random() * 2) | 0);
      for (let i = 0; i < cnt; i++) {
        const a = back + rand(-0.45, 0.45);
        const mag = rand(40, 160);
        S.particles.push({
          x: p.x + rand(-4, 4),
          y: p.y + rand(-4, 4),
          vx: Math.cos(a) * mag,
          vy: Math.sin(a) * mag,
          life: rand(0.25, 0.5),
          maxLife: 0.5,
          color: ['#19e6ff', '#aef9ff', '#ffffff'][randInt(0, 2)] ?? '#19e6ff',
          s: rand(1.5, 3.5),
          drag: rand(2, 4),
        });
      }
    }
  }

  // engine trail
  if (p.thrusting) {
    for (let i = 0; i < 2; i++) {
      const back = p.angle + Math.PI + rand(-0.35, 0.35);
      S.particles.push({
        x: p.x + Math.cos(back) * 13,
        y: p.y + Math.sin(back) * 13,
        vx: Math.cos(back) * rand(60, 150) + p.vx * 0.3,
        vy: Math.sin(back) * rand(60, 150) + p.vy * 0.3,
        life: rand(0.12, 0.28),
        maxLife: 0.28,
        color: ['#19e6ff', '#aef9ff', '#ffffff'][randInt(0, 2)] ?? '#19e6ff',
        s: rand(1.5, 3.5),
        drag: 5,
      });
    }
  }

  // firing: bullets + missiles, with OVERCLOCK / SPLITTER / overdrive modifiers
  if (isFiring() && p.fireCd <= 0) {
    const base = p.rapid > 0 ? 0.075 : 0.15;
    let cd = base * (1 - 0.2 * up('fire'));
    if (S.overdrive > 0) cd *= 0.62;
    p.fireCd = Math.max(0.045, cd);

    // parallel streams sit side by side across the heading
    const sx = -Math.sin(p.angle);
    const sy = Math.cos(p.angle);
    for (const slot of shotPattern(up('spread'), p.triple > 0)) {
      const a = p.angle + slot.off + rand(-0.015, 0.015);
      S.bullets.push({
        // sprite is tail-rooted: the bullet position IS the back of the
        // streak, so spawning at the nose puts the tail at the ship's tip
        x: p.x + Math.cos(p.angle) * 18 + sx * slot.lateral,
        y: p.y + Math.sin(p.angle) * 18 + sy * slot.lateral,
        vx: Math.cos(a) * 950,
        vy: Math.sin(a) * 950,
        life: 1,
        r: 3.5,
        front: 44,
        dead: false,
      });
    }
    p.vx -= Math.cos(p.angle) * 16;
    p.vy -= Math.sin(p.angle) * 16;
    S.reticleKick = 4;
    flash(p.x + Math.cos(p.angle) * 19, p.y + Math.sin(p.angle) * 19, 7);
    sfx.shoot();

    if (p.missiles > 0 && p.missileCd <= 0) {
      p.missileCd = 0.5;
      p.missiles--;
      launchMissile(p);
    }
  }
}

export function damagePlayer(sx: number, sy: number): void {
  const p = S.player;
  if (!p.alive || p.invuln > 0) return;
  if (p.shield) {
    p.shield = false;
    p.invuln = 1;
    p.shieldTimer = 0;
    burst(p.x, p.y, '#4dc4ff', 26, 320, 4, 0.5);
    flash(p.x, p.y, 30);
    S.shake = Math.min(26, S.shake + 8);
    sfx.shieldBreak();
    // NOVA PULSE + AEGIS FIELD: a shield that pops emits a pulse
    if (up('nova')) doNova(p.x, p.y, 180, 2, true);
    return;
  }
  p.hp--;
  if (p.hp <= 0 && up('secondwind') && !S.secondWindUsed) {
    S.secondWindUsed = true;
    // HULL PLATING + PHOENIX CORE: revive with every plate, not one point
    p.hp = 1 + up('hull');
    p.invuln = 2.5;
    doNova(p.x, p.y, 240, 3, true);
    burst(p.x, p.y, '#ff9d2d', 40, 420, 4, 0.8);
    floatText(p.x, p.y - 40, 'PHOENIX CORE!', '#ff9d2d', 22, 1.6);
    return;
  }
  p.invuln = 1.6;
  S.redFlash = 0.45;
  S.shake = Math.min(30, S.shake + 13);
  const dx = p.x - sx,
    dy = p.y - sy,
    d = Math.hypot(dx, dy) || 1;
  p.vx += (dx / d) * 380;
  p.vy += (dy / d) * 380;
  burst(p.x, p.y, '#ff2d6f', 18, 300, 4, 0.5);
  sfx.hurt();
  if (p.hp <= 0) playerDie();
}

function playerDie(): void {
  const p = S.player;
  p.alive = false;
  burst(p.x, p.y, '#19e6ff', 60, 520, 5, 1.1);
  burst(p.x, p.y, '#ffffff', 30, 380, 3.5, 0.6);
  flash(p.x, p.y, 46);
  S.shake = 30;
  sfx.over();
  terminateAllLlmEnemies();
  S.newBest = S.score > S.high;
  if (S.newBest) {
    S.high = S.score;
    try {
      localStorage.setItem('neonvoid_high', String(S.high));
    } catch {
      /* storage unavailable */
    }
  }
  S.gameOverAt = S.time;
  S.state = 'gameover';
}
