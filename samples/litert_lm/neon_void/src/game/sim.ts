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

import type { Bullet } from './types';
import { S, up } from './state';
import { dist2 } from './utils';
import { damageEnemy, killEnemy } from './enemies';
import { tryChain } from './weapons';
import { damagePlayer } from './player';
import { applyPowerup, PU } from './powerups';
import { burst, flash, floatText } from './fx';
import { sfx } from './audio';
import { isShielded, updateLlmEnemy } from './llm-enemies';
import { enemyHit, surfaceAt } from './collide';

export function updateBullets(dt: number): void {
  for (const b of S.bullets) {
    b.x += b.vx * dt;
    b.y += b.vy * dt;
    b.life -= dt;
    if (b.life <= 0 || b.x < -40 || b.x > S.W + 40 || b.y < -40 || b.y > S.H + 40) b.dead = true;
  }
  for (const b of S.eBullets) {
    b.x += b.vx * dt;
    b.y += b.vy * dt;
    b.life -= dt;
    if (b.life <= 0 || b.x < -40 || b.x > S.W + 40 || b.y < -40 || b.y > S.H + 40) b.dead = true;
  }
  for (const b of S.turretBullets) {
    b.x += b.vx * dt;
    b.y += b.vy * dt;
    b.life -= dt;
    if (b.life <= 0 || b.x < -40 || b.x > S.W + 40 || b.y < -40 || b.y > S.H + 40) b.dead = true;
  }
}

export function updateEnemies(dt: number): void {
  const p = S.player;
  for (const e of S.enemies) {
    e.orbCd = Math.max(0, e.orbCd - dt);
    // every enemy is worker-brained; movement comes from its commands
    // (no-op if the worker was terminated)
    updateLlmEnemy(e, dt);
    if (e.dead) continue; // malfunctioned this frame: no contact, no second death
    // contact damage
    if (p.alive && p.invuln <= 0 && enemyHit(e, p.x, p.y, p.r)) {
      damagePlayer(e.x, e.y);
      const cls = e.llm?.def.enemyClass;
      if (cls === 'large' || cls === 'boss') {
        // big bodies don't pop on contact: the player bounces off
        // (damagePlayer knockback), the body recoils and takes ram damage
        const d = Math.sqrt(dist2(e.x, e.y, p.x, p.y)) || 1;
        if (e.llm) {
          e.llm.kbx += ((e.x - p.x) / d) * 140;
          e.llm.kby += ((e.y - p.y) / d) * 140;
        }
        damageEnemy(e, 1);
        if (e.hp <= 0) killEnemy(e, false);
      } else {
        killEnemy(e, false);
      }
    }
  }
  for (let i = 0; i < S.enemies.length; i++) {
    for (let j = i + 1; j < S.enemies.length; j++) {
      const a = S.enemies[i];
      const b = S.enemies[j];
      if (!a || !b || a.dead || b.dead) continue;
      if (a.llm?.link || b.llm?.link) continue; // carried snake segments are placed by their head
      const dx = b.x - a.x,
        dy = b.y - a.y,
        rr2 = a.r + b.r;
      const d2 = dx * dx + dy * dy;
      if (d2 > 0.01 && d2 < rr2 * rr2) {
        const d = Math.sqrt(d2),
          push = ((rr2 - d) / rr2) * 160 * dt * 8;
        const nx = dx / d,
          ny = dy / d;
        a.vx -= nx * push;
        a.vy -= ny * push;
        b.vx += nx * push;
        b.vy += ny * push;
      }
    }
  }
}

export function collideBullets(): void {
  const hitEnemy = (b: Bullet, knock: number): void => {
    // collide at the streak's front tip (the sprite is back-rooted)
    const sp = Math.hypot(b.vx, b.vy) || 1;
    const fx = b.x + (b.vx / sp) * (b.front ?? 0);
    const fy = b.y + (b.vy / sp) * (b.front ?? 0);
    for (const e of S.enemies) {
      if (e.dead) continue;
      if (b.pierce && b.hit?.includes(e)) continue; // already went through this one
      if (enemyHit(e, fx, fy, b.r)) {
        if (isShielded(e)) {
          // a shield is a mirror: reflect the bullet off the nearest edge
          // of the drawn silhouette (its outward normal) and push it
          // clear. It stays a player bullet, so it can go on to hit other
          // enemies (never the player).
          const s = surfaceAt(e, fx, fy);
          const nx = s.nx;
          const ny = s.ny;
          const dot = b.vx * nx + b.vy * ny;
          if (dot < 0) {
            b.vx -= 2 * dot * nx;
            b.vy -= 2 * dot * ny;
          }
          // re-root the streak so its tip sits just outside the shield ring
          const clear = 8 + b.r + 2;
          const tipX = s.x + nx * clear;
          const tipY = s.y + ny * clear;
          const sp2 = Math.hypot(b.vx, b.vy) || 1;
          b.x = tipX - (b.vx / sp2) * (b.front ?? 0);
          b.y = tipY - (b.vy / sp2) * (b.front ?? 0);
          burst(tipX, tipY, '#9ff7ff', 4, 200, 2, 0.25);
          flash(tipX, tipY, 6);
          return;
        }
        // a piercing bolt keeps going and can hit every body along its line
        if (b.pierce) (b.hit ??= []).push(e);
        else b.dead = true;
        damageEnemy(e, 1);
        e.vx += b.vx * knock;
        e.vy += b.vy * knock;
        burst(fx, fy, e.color, 5, 220, 2.5, 0.3);
        if (e.hp <= 0) killEnemy(e, true, b.frag);
        tryChain(fx, fy);
        if (!b.pierce) return;
      }
    }
  };
  for (const b of S.bullets) {
    if (!b.dead) hitEnemy(b, 0.04);
  }
  for (const b of S.turretBullets) {
    if (!b.dead) hitEnemy(b, 0.05);
  }
  const p = S.player;
  for (const b of S.eBullets) {
    if (b.dead || !p.alive) continue;
    const rr2 = b.r + p.r;
    if (dist2(b.x, b.y, p.x, p.y) < rr2 * rr2) {
      b.dead = true;
      damagePlayer(b.x, b.y);
    }
  }
}

export function updatePowerups(dt: number): void {
  const p = S.player;
  const mr = [110, 200, 320][up('magnet')] ?? 110;
  for (const u of S.powerups) {
    u.life -= dt;
    u.phase += dt * 2.4;
    if (u.life <= 0) {
      u.dead = true;
      continue;
    }
    const d2 = dist2(u.x, u.y, p.x, p.y);
    if (d2 < mr * mr) {
      const d = Math.sqrt(d2) || 1;
      u.x += ((p.x - u.x) / d) * 240 * dt;
      u.y += ((p.y - u.y) / d) * 240 * dt;
    }
    if (d2 < (p.r + 15) * (p.r + 15)) {
      u.dead = true;
      applyPowerup(u.type);
      floatText(u.x, u.y - 18, PU[u.type].name, PU[u.type].c, 15, 1.1);
      sfx.power();
    }
  }
}

export function updateParticles(dt: number): void {
  for (const pt of S.particles) {
    pt.life -= dt;
    if (pt.life <= 0) {
      pt.dead = true;
      continue;
    }
    const d = Math.exp(-(pt.drag || 0) * dt);
    pt.vx *= d;
    pt.vy *= d;
    pt.x += pt.vx * dt;
    pt.y += pt.vy * dt;
  }
  S.particles = S.particles.filter((pt) => !pt.dead);
}

export function updateFloaters(dt: number): void {
  for (const f of S.floaters) {
    f.y -= 42 * dt;
    f.life -= dt;
  }
  S.floaters = S.floaters.filter((f) => f.life > 0);
}

export function updateFxLists(dt: number): void {
  for (const nv of S.novas) nv.life -= dt;
  S.novas = S.novas.filter((nv) => nv.life > 0);
  for (const lf of S.lightningFx) lf.life -= dt;
  S.lightningFx = S.lightningFx.filter((lf) => lf.life > 0);
}
