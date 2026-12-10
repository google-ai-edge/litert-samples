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

import type { Enemy, Missile, Player } from './types';
import { S, up } from './state';
import { gamepadOwnsAim, isFiring } from './gamepad';
import { TAU, clamp, dist2, rand, segDist } from './utils';
import { burst, flash } from './fx';
import { sfx } from './audio';
import { damageEnemy, killEnemy, nearestEnemy } from './enemies';
import { laserColor, laserLength } from './upgrades';

/* ---- MISSILES: homing swarm ---- */
/** Half-angle of the cone ahead of the ship that pad-aimed missiles pick from. */
const MISSILE_CONE = 0.6;

/**
 * What a launched missile locks onto: with the mouse, whatever is closest
 * to the cursor; with the pad (the reticle is only 140 px out, so the
 * cursor means little), the closest enemy inside a cone off the nose; if
 * that finds nothing, the nearest enemy to the ship.
 */
function missileTarget(p: Player): Enemy | null {
  if (!gamepadOwnsAim()) return nearestEnemy(S.mouse.x, S.mouse.y);
  let best: Enemy | null = null;
  let bd = Infinity;
  for (const e of S.enemies) {
    if (e.dead) continue;
    const d2 = dist2(p.x, p.y, e.x, e.y);
    if (d2 >= bd) continue;
    let da = (Math.atan2(e.y - p.y, e.x - p.x) - p.angle) % TAU;
    if (da > Math.PI) da -= TAU;
    if (da < -Math.PI) da += TAU;
    if (Math.abs(da) <= MISSILE_CONE) {
      bd = d2;
      best = e;
    }
  }
  return best ?? nearestEnemy(p.x, p.y);
}

export function launchMissile(p: Player): void {
  const m: Missile = {
    x: p.x + Math.cos(p.angle) * 14,
    y: p.y + Math.sin(p.angle) * 14,
    angle: p.angle + rand(-0.3, 0.3),
    speed: 280,
    vx: 0,
    vy: 0,
    target: missileTarget(p),
    life: 3,
    r: 5,
    dead: false,
  };
  m.vx = Math.cos(m.angle) * m.speed;
  m.vy = Math.sin(m.angle) * m.speed;
  S.missiles.push(m);
  sfx.missileLaunch();
  flash(m.x, m.y, 9);
}

function missileExplode(m: Missile, scoring: boolean): void {
  if (m.dead) return;
  m.dead = true;
  const lvl = up('missiles');
  const R = lvl >= 3 ? 110 : 90;
  const dmg = lvl >= 3 ? 4 : 3;
  flash(m.x, m.y, 36);
  burst(m.x, m.y, '#ff9d2d', 30, 400, 4.5, 0.6);
  burst(m.x, m.y, '#ffd24d', 16, 320, 3, 0.4);
  burst(m.x, m.y, '#ffffff', 10, 300, 3, 0.3);
  S.shake = Math.min(26, S.shake + 6);
  // SHRAPNEL CORE + SWARM POD: the impact throws a fan of fragments onward
  const sl = up('shrapnel');
  if (sl) {
    const n = sl >= 2 ? 8 : 5;
    for (let i = 0; i < n; i++) {
      const a = m.angle + (i / (n - 1) - 0.5) * 1.0 + rand(-0.04, 0.04);
      const sp = rand(300, 440);
      S.bullets.push({ x: m.x, y: m.y, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, life: 0.32, r: 2.5, frag: true, front: 29, dead: false });
    }
  }
  sfx.missileBoom();
  // snapshot: sub-enemies spawned by death-splits (minis, shards) must not
  // be caught by the same blast
  for (const e of S.enemies.slice()) {
    if (e.dead) continue;
    const d2 = dist2(e.x, e.y, m.x, m.y);
    if (d2 < (R + e.r) * (R + e.r)) {
      damageEnemy(e, dmg);
      const d = Math.sqrt(d2) || 1;
      e.vx += (e.x - m.x) / d * 260;
      e.vy += (e.y - m.y) / d * 260;
      if (e.hp <= 0) killEnemy(e, scoring);
    }
  }
}

export function updateMissiles(dt: number, scoring: boolean): void {
  for (const m of S.missiles) {
    if (m.dead) continue;
    if (!m.target || m.target.dead) m.target = nearestEnemy(m.x, m.y);
    if (m.target) {
      const ta = Math.atan2(m.target.y - m.y, m.target.x - m.x);
      let da = ta - m.angle;
      while (da > Math.PI) da -= TAU;
      while (da < -Math.PI) da += TAU;
      const turn = 7 * dt;
      m.angle += clamp(da, -turn, turn);
    }
    m.speed = Math.min(760, m.speed + 950 * dt);
    m.vx = Math.cos(m.angle) * m.speed;
    m.vy = Math.sin(m.angle) * m.speed;
    m.x += m.vx * dt;
    m.y += m.vy * dt;
    m.life -= dt;
    if (S.particles.length < 800) {
      const bx = m.x - Math.cos(m.angle) * 8,
        by = m.y - Math.sin(m.angle) * 8;
      S.particles.push({
        x: bx,
        y: by,
        vx: rand(-25, 25) - m.vx * 0.04,
        vy: rand(-25, 25) - m.vy * 0.04,
        life: rand(0.2, 0.45),
        maxLife: 0.45,
        color: Math.random() < 0.55 ? '#8f9aab' : '#c7ced9',
        s: rand(1.5, 3),
        drag: 2,
      });
      if (Math.random() < 0.5) {
        S.particles.push({
          x: bx,
          y: by,
          vx: rand(-40, 40),
          vy: rand(-40, 40),
          life: rand(0.08, 0.18),
          maxLife: 0.18,
          color: Math.random() < 0.5 ? '#ff9d2d' : '#ffd24d',
          s: rand(1, 2.4),
          drag: 3,
        });
      }
    }
    for (const e of S.enemies) {
      if (e.dead) continue;
      const rr2 = e.r + 6;
      if (dist2(m.x, m.y, e.x, e.y) < rr2 * rr2) {
        missileExplode(m, scoring);
        break;
      }
    }
    if (!m.dead && m.life <= 0) {
      const off = m.x < -60 || m.x > S.W + 60 || m.y < -60 || m.y > S.H + 60;
      if (off) m.dead = true;
      else missileExplode(m, scoring);
    }
  }
  S.missiles = S.missiles.filter((m) => !m.dead);
}

/* ---- SHOT PATTERN: the ship's streams ---- */
// Seven spread slots a half-step (0.07 rad) apart, filled from the middle
// out. SPLITTER ARRAY ranks give 1 -> 3 -> 4 -> 6 streams, in slot order
// from -0.21 to +0.21:
//   rank 1  0 1 0 1 0 1 0   center and +-0.14
//   rank 2  0 1 0 2 0 1 0   a second stream beside the center shot
//   rank 3  0 1 1 2 1 1 0   the half-angles +-0.07 fill in
// The TRIPLE powerup adds the next pair outward of the widest angle in use
// (rank 3: 1 1 1 2 1 1 1), or doubles the least-doubled angles when the
// fan is already full.
const SPREAD_ANGLES = [0, 0.14, -0.14, 0.07, -0.07, 0.21, -0.21];
const SPREAD_RANK_COUNTS: number[][] = [
  [1, 0, 0, 0, 0, 0, 0],
  [1, 1, 1, 0, 0, 0, 0],
  [2, 1, 1, 0, 0, 0, 0],
  [2, 1, 1, 1, 1, 0, 0],
];
const PARALLEL_GAP = 7; // px between parallel streams

export interface ShotSlot {
  /** Angle offset from the ship's heading. */
  off: number;
  /** Sideways offset of the muzzle, for parallel streams. */
  lateral: number;
}

/** The streams a volley fires for a SPLITTER ARRAY rank, plus TRIPLE's two extra. */
export function shotPattern(spreadRank: number, triple: boolean): ShotSlot[] {
  const counts = [...(SPREAD_RANK_COUNTS[Math.max(0, Math.min(3, spreadRank))] ?? SPREAD_RANK_COUNTS[0]!)];
  if (triple) {
    // the next pair outward of the widest angle in use
    const widest = Math.max(...SPREAD_ANGLES.filter((_, i) => counts[i]! > 0).map(Math.abs));
    const outward = SPREAD_ANGLES.map((a, i) => [Math.abs(a), i] as const).filter(([m, i]) => m > widest + 1e-9 && counts[i] === 0).sort((x, y) => x[0] - y[0]);
    if (outward.length >= 2) {
      const ring = outward[0]![0];
      for (const [m, i] of outward) if (Math.abs(m - ring) < 1e-9) counts[i]! += 1;
    } else {
      for (let extra = 0; extra < 2; extra++) {
        const low = Math.min(...counts.filter((c) => c > 0));
        const pick = counts.findIndex((c) => c === low);
        counts[pick]! += 1;
      }
    }
  }
  const out: ShotSlot[] = [];
  counts.forEach((k, i) => {
    for (let j = 0; j < k; j++) out.push({ off: SPREAD_ANGLES[i]!, lateral: (j - (k - 1) / 2) * PARALLEL_GAP });
  });
  return out;
}

/** The distinct spread angles a rank uses (sentry drones fan their bolts over these). */
function spreadAngles(spreadRank: number): number[] {
  const counts = SPREAD_RANK_COUNTS[Math.max(0, Math.min(3, spreadRank))] ?? SPREAD_RANK_COUNTS[0]!;
  return SPREAD_ANGLES.filter((_, i) => counts[i]! > 0);
}

/* ---- SENTRY DRONES: slow amber turret bolts ---- */
export function updateTurrets(dt: number): void {
  const n = up('sentry');
  S.turretAngle += dt * 0.7;
  while (S.turretFire.length < n) S.turretFire.push(rand(0, 0.9));
  while (S.turretAim.length < n) S.turretAim.push(0);
  for (let i = 0; i < n; i++) {
    const fire = (S.turretFire[i] ?? 0) - dt;
    S.turretFire[i] = fire;
    const a = S.turretAngle + (i * TAU) / n;
    const tx = S.player.x + Math.cos(a) * 46,
      ty = S.player.y + Math.sin(a) * 46;
    const t = S.player.alive ? nearestEnemy(tx, ty, 840) : null;
    const aim = t ? Math.atan2(t.y - ty, t.x - tx) : a;
    S.turretAim[i] = aim;
    if (fire <= 0) {
      if (t) {
        S.turretFire[i] = 1.15 * (1 - 0.2 * up('fire')); // deliberately unhurried; OVERCLOCK speeds it like every weapon
        // spawn at the barrel muzzle so the tail-rooted sprite starts there
        const mx = tx + Math.cos(aim) * 13;
        const my = ty + Math.sin(aim) * 13;
        // the SPREAD upgrade fans sentry bolts over the ship's spread
        // angles; powerups (TRIPLE) do not reach the turrets
        for (const off of spreadAngles(up('spread'))) {
          const a2 = aim + off;
          S.turretBullets.push({
            x: mx,
            y: my,
            vx: Math.cos(a2) * 400,
            vy: Math.sin(a2) * 400,
            life: 3.4, // ~1400 px: a slow piercing bolt that all but crosses the arena
            r: 4,
            front: 44,
            pierce: true, // sentry bolts go through the line of enemies they hit
            dead: false,
          });
        }
        flash(mx, my, 6);
        sfx.turret();
      } else S.turretFire[i] = 0.3;
    }
  }
}

/* ---- POINT DEFENSE: zap incoming bullets ---- */
export function updatePointDefense(dt: number): void {
  const lvl = up('pdefense');
  if (!lvl || !S.player.alive) return;
  S.pdTimer -= dt;
  if (S.pdTimer > 0 || !S.eBullets.length) return;
  const R = lvl >= 2 ? 240 : 170;
  let hits = lvl >= 2 ? 2 : 1;
  S.pdTimer = 0.22;
  S.eBullets.sort(
    (a, b) => dist2(a.x, a.y, S.player.x, S.player.y) - dist2(b.x, b.y, S.player.x, S.player.y),
  );
  for (const b of S.eBullets) {
    if (hits <= 0) break;
    if (b.dead) continue;
    if (dist2(b.x, b.y, S.player.x, S.player.y) < R * R) {
      // a heavy shot takes several zaps
      b.hp = (b.hp ?? 1) - 1;
      if (b.hp <= 0) b.dead = true;
      hits--;
      S.lightningFx.push({
        x1: S.player.x,
        y1: S.player.y,
        x2: b.x,
        y2: b.y,
        life: 0.12,
        maxLife: 0.12,
      });
      burst(b.x, b.y, '#8ef7ff', 6, 160, 2, 0.3);
      flash(b.x, b.y, 6);
      sfx.pdef();
    }
  }
}

/* ---- LASER LANCE: piercing beam while firing ---- */
export function updateLaser(dt: number): void {
  const lvl = up('laser');
  S.laserActive = !!(lvl && S.player.alive && isFiring());
  if (!S.laserActive) return;
  S.laserTick -= dt;
  if (S.laserTick > 0) return;
  S.laserTick = [0, 0.09, 0.06, 0.045][lvl] ?? 0.09;
  const a = S.player.angle,
    maxLen = laserLength();
  const halfW = [0, 5, 9, 12][lvl] ?? 5;
  const x2 = S.player.x + Math.cos(a) * maxLen,
    y2 = S.player.y + Math.sin(a) * maxLen;
  // snapshot: enemies spawned by death-splits mid-beam are safe
  for (const e of S.enemies.slice()) {
    if (e.dead) continue;
    if (segDist(S.player.x, S.player.y, x2, y2, e.x, e.y) < e.r + halfW) {
      damageEnemy(e, 1);
      e.vx += Math.cos(a) * 14;
      e.vy += Math.sin(a) * 14;
      burst(e.x, e.y, laserColor(), 2, 140, 1.8, 0.2);
      if (e.hp <= 0) killEnemy(e, true);
      tryChain(e.x, e.y); // TESLA ROUNDS: burn ticks arc too (the chain's own cooldown paces it)
    }
  }
  for (const b of S.eBullets) {
    if (!b.dead && segDist(S.player.x, S.player.y, x2, y2, b.x, b.y) < b.r + halfW + 2) {
      b.hp = (b.hp ?? 1) - 1;
      if (b.hp <= 0) b.dead = true;
      burst(b.x, b.y, laserColor(), 3, 120, 1.5, 0.2);
    }
  }
}

/* ---- PLASMA ORBS: tethered, charge-then-strike contact damage ---- */
// An orb loiters on its anchor while it charges; once charged it hunts
// (seek, eased spring, punch-through) and its first contact deals
// ORB_DAMAGE, which spends the charge and sends it back to loitering. The
// charge time is ORB_DAMAGE times the old per-hit cooldown, so an orb's
// sustained dps is unchanged: it just lands it as one heavy strike.
const ORB_DAMAGE = 3;
const ORB_CHARGE_S = 0.55 * ORB_DAMAGE;
let orbState: Array<{ x: number; y: number; vx: number; vy: number; charge: number }> = [];

// Tuned so an enemy that warps in beside the player (160-200 px) is hit
// within about a third of a second by one orb: seek range covers most of
// the orbit and the spring is loose enough to reach 200 px. An attacking
// orb aims `through` px past its target with the spring eased to
// `springWhileSeeking`, so it punches about 10 px past the enemy's center
// before swinging back instead of stalling on it (measured in a replica
// of this integrator; the spring otherwise cancels the seek at contact).
const orbTuning = {
  anchorR: 80,
  seekRange: 200,
  seekAccel: 12000,
  through: 40,
  springWhileSeeking: 0.35,
  springK: 90,
  damp: 3,
  maxSpeed: 1600,
  leash: 230,
  parentCoupling: 10,
};

export function resetOrbs(): void {
  orbState = [];
}

function orbAnchor(i: number, n: number): { x: number; y: number } {
  const a = S.orbAngle + (i * TAU) / n;
  return { x: S.player.x + Math.cos(a) * orbTuning.anchorR, y: S.player.y + Math.sin(a) * orbTuning.anchorR };
}

/** Current orb positions and charge (0-1) for rendering (anchors fill any missing state). */
export function orbDrawPositions(): Array<{ x: number; y: number; charge: number }> {
  const n = up('orbs');
  const out: Array<{ x: number; y: number; charge: number }> = [];
  for (let i = 0; i < n; i++) {
    const st = orbState[i];
    out.push(st ? { x: st.x, y: st.y, charge: st.charge } : { ...orbAnchor(i, n), charge: 0 });
  }
  return out;
}

export function updateOrbs(dt: number): void {
  const n = up('orbs');
  if (!n || !S.player.alive) return;
  if (orbState.length > n) orbState.length = n;
  S.orbAngle += dt * 1.7;
  for (let i = 0; i < n; i++) {
    const p = S.player;
    const anchor = orbAnchor(i, n);
    let st = orbState[i];
    if (!st) {
      st = { x: anchor.x, y: anchor.y, vx: 0, vy: 0, charge: 0 };
      orbState[i] = st;
    }
    st.charge = Math.min(1, st.charge + dt / (ORB_CHARGE_S * (1 - 0.2 * up('fire')))); // OVERCLOCK charges orbs faster too
    const charged = st.charge >= 1;
    // PARENT: converge orb velocity to the ship's velocity, so strafes and
    // dashes carry the orbs along — seek/spring only correct the local offset
    st.vx += (p.vx - st.vx) * orbTuning.parentCoupling * dt;
    st.vy += (p.vy - st.vy) * orbTuning.parentCoupling * dt;
    // SEEK (only while charged): accelerate toward a point just beyond the
    // nearest enemy near the orb itself, so momentum carries it past
    const t = charged ? nearestEnemy(st.x, st.y, orbTuning.seekRange) : null;
    if (t) {
      const dx0 = t.x - st.x,
        dy0 = t.y - st.y;
      const d0 = Math.hypot(dx0, dy0) || 1;
      const dx = dx0 + (dx0 / d0) * orbTuning.through,
        dy = dy0 + (dy0 / d0) * orbTuning.through;
      const d = Math.hypot(dx, dy) || 1;
      st.vx += (dx / d) * orbTuning.seekAccel * dt;
      st.vy += (dy / d) * orbTuning.seekAccel * dt;
    }
    // SPRING toward the rotating anchor, eased while committed to a target
    const k = orbTuning.springK * (t ? orbTuning.springWhileSeeking : 1);
    st.vx += (anchor.x - st.x) * k * dt;
    st.vy += (anchor.y - st.y) * k * dt;
    const damp = Math.exp(-orbTuning.damp * dt);
    st.vx *= damp;
    st.vy *= damp;
    const sp = Math.hypot(st.vx, st.vy);
    if (sp > orbTuning.maxSpeed) {
      st.vx *= orbTuning.maxSpeed / sp;
      st.vy *= orbTuning.maxSpeed / sp;
    }
    st.x += st.vx * dt;
    st.y += st.vy * dt;
    // LEASH: never stray beyond orbTuning.leash from the anchor
    const ldx = st.x - anchor.x,
      ldy = st.y - anchor.y;
    const ld = Math.hypot(ldx, ldy);
    if (ld > orbTuning.leash) {
      st.x = anchor.x + (ldx / ld) * orbTuning.leash;
      st.y = anchor.y + (ldy / ld) * orbTuning.leash;
      const ux = ldx / ld,
        uy = ldy / ld;
      const along = st.vx * ux + st.vy * uy;
      if (along > 0) {
        st.vx -= along * ux;
        st.vy -= along * uy;
      }
    }
    if (Math.random() < dt * (6 + 14 * st.charge)) {
      S.particles.push({
        x: st.x,
        y: st.y,
        vx: rand(-20, 20),
        vy: rand(-20, 20),
        life: 0.3,
        maxLife: 0.3,
        color: '#4dffdb',
        s: rand(1, 2) * (0.5 + 0.5 * st.charge),
        drag: 3,
      });
    }
    if (!charged) continue;
    // strike: the first body a charged orb touches takes the whole charge
    // (snapshot: pieces released by a kill this frame are not hit by the same orb)
    for (const e of S.enemies.slice()) {
      if (e.dead || e.orbCd > 0) continue;
      if (dist2(e.x, e.y, st.x, st.y) < (e.r + 11) * (e.r + 11)) {
        e.orbCd = 0.15;
        st.charge = 0;
        damageEnemy(e, ORB_DAMAGE);
        const d = Math.hypot(e.x - st.x, e.y - st.y) || 1;
        e.vx += ((e.x - st.x) / d) * 260;
        e.vy += ((e.y - st.y) / d) * 260;
        burst(e.x, e.y, '#4dffdb', 12, 260, 2.6, 0.35);
        flash(e.x, e.y, 12);
        if (e.hp <= 0) killEnemy(e, true);
        tryChain(e.x, e.y); // TESLA ROUNDS: an orb strike arcs on like a bullet hit
        break;
      }
    }
  }
}

/* ---- TESLA ROUNDS: chain lightning on hit ---- */
export function tryChain(sx: number, sy: number): void {
  const lvl = up('chain');
  if (!lvl || S.chainCd > 0) return;
  const targets: Array<[number, Enemy]> = [];
  for (const e of S.enemies) {
    if (e.dead) continue;
    const d2v = dist2(e.x, e.y, sx, sy);
    if (d2v < 240 * 240) targets.push([d2v, e]);
  }
  if (!targets.length) return;
  targets.sort((a, b) => a[0] - b[0]);
  S.chainCd = 0.15;
  const n = Math.min(targets.length, lvl);
  for (const [, e] of targets.slice(0, n)) {
    S.lightningFx.push({ x1: sx, y1: sy, x2: e.x, y2: e.y, life: 0.14, maxLife: 0.14 });
    damageEnemy(e, 1);
    burst(e.x, e.y, '#aaddff', 4, 180, 2, 0.25);
    if (e.hp <= 0) killEnemy(e, true);
  }
  sfx.chain();
}

/* ---- NOVA PULSE / STATIC HULL / PHOENIX: shockwaves ---- */
export function doNova(x: number, y: number, R: number, dmg: number, scored: boolean): void {
  S.novas.push({ x, y, R, life: 0.45, maxLife: 0.45, color: '#9ff7ff' });
  // snapshot: freshly split sub-enemies are immune to this same shockwave
  for (const e of S.enemies.slice()) {
    if (e.dead) continue;
    const d2v = dist2(e.x, e.y, x, y);
    if (d2v < (R + e.r) * (R + e.r)) {
      damageEnemy(e, dmg);
      const d = Math.sqrt(d2v) || 1;
      e.vx += ((e.x - x) / d) * 380;
      e.vy += ((e.y - y) / d) * 380;
      burst(e.x, e.y, '#9ff7ff', 4, 200, 2, 0.3);
      if (e.hp <= 0) killEnemy(e, scored);
    }
  }
  for (const b of S.eBullets) {
    if (!b.dead && dist2(b.x, b.y, x, y) < R * R) {
      b.dead = true;
      burst(b.x, b.y, '#ff5cf4', 4, 140, 2, 0.25);
    }
  }
  S.shake = Math.min(26, S.shake + 4);
  sfx.nova();
}

export function updateNovaPulse(dt: number): void {
  const lvl = up('nova');
  if (!lvl || !S.player.alive) return;
  S.novaTimer -= dt;
  if (S.novaTimer <= 0) {
    S.novaTimer = lvl >= 2 ? 4.5 : 6;
    doNova(S.player.x, S.player.y, 200, 2, true);
  }
}
