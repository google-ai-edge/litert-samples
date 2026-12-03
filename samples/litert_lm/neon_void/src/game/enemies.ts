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

import type { Enemy, EnemyType } from './types';
import { S, up } from './state';
import { TAU, clamp, dist2, rand } from './utils';
import { burst, flash, floatText } from './fx';
import { sfx } from './audio';
import { dropPowerup } from './powerups';
import { disposeLlmRuntime, edgeSpawnAt, isShielded, scaleLlmEnemyToWave, spawnWorkerEnemy } from './llm-enemies';
import { sectionWorldPos } from './composite';
import { releaseSnake, snakeBelow } from './snake';
import { builtinDefFor } from '../ai/builtin-enemies';
import { recordLlmSpawn } from '../ai/enemy-catalog';
import { isCatalogDef } from '../ai/roster';
import { registerEnemyKill, registerEnemyDamage } from './stats';

/**
 * Every player damage source goes through here. A shielded brain
 * (api.shield) absorbs the hit; otherwise hp drops, the stat counters
 * move, and the brain is told about it on its next tick. Callers keep
 * their own knockback and the `hp <= 0` kill check.
 */
// Snake bodies share their hurt down the chain: a hit on a link (the
// head counts as the first) spreads SNAKE_SPREAD_SHARE of it evenly over
// every segment below, each taking at most SNAKE_SPREAD_CAP of the hit;
// whatever cannot be placed (a short tail) stays with the link that was
// hit. Nothing travels up the chain.
const SNAKE_SPREAD_SHARE = 0.75;
const SNAKE_SPREAD_CAP = 0.2;

export function damageEnemy(e: Enemy, amount: number, spreading = false): boolean {
  if (isShielded(e)) {
    // bullets bounce (sim.ts); everything else (laser, orbs, novas,
    // missiles, chain) is absorbed here
    burst(e.x, e.y, '#9ff7ff', 3, 160, 1.8, 0.2);
    return false;
  }
  let kept = amount;
  const below = spreading ? [] : snakeBelow(e).filter((s) => !s.dead);
  if (below.length) {
    const each = Math.min(SNAKE_SPREAD_CAP * amount, (SNAKE_SPREAD_SHARE * amount) / below.length);
    for (const seg of below) {
      kept -= each;
      damageEnemy(seg, each, true);
      // a segment this hit finishes off dies here; the caller only checks its own target
      if (seg.hp <= 0 && !seg.dead) killEnemy(seg, true);
    }
  }
  registerEnemyDamage(Math.min(kept, e.hp));
  e.hp -= kept;
  if (e.llm) e.llm.hitsSinceTick += kept;
  return true;
}

/**
 * Spawn a built-in enemy at a position. Every enemy is worker-brained now;
 * this wraps the worker spawn and applies the original wave scaling
 * (hp/speed grow with the wave counter).
 */
export function spawnEnemy(type: EnemyType, x: number, y: number): Enemy {
  const def = builtinDefFor(type);
  const e = spawnWorkerEnemy(def, { x, y });
  let hp = def.maxHp;
  if (S.wave >= 6 && type !== 'splitter' && type !== 'mini' && type !== 'swarm') hp++;
  if (S.wave >= 9 && type === 'splitter') hp++;
  e.hp = hp;
  e.maxHp = hp;
  e.speed = def.speed + Math.min(S.wave, 15) * 5;
  return e;
}

/** Random spawn point on the arena edge, away from the player (shared with the runtime). */
export const edgeSpawn = edgeSpawnAt;

export function nearestEnemy(x: number, y: number, range?: number): Enemy | null {
  let best: Enemy | null = null;
  let bd = range !== undefined ? range * range : Infinity;
  for (const e of S.enemies) {
    if (e.dead) continue;
    const d2 = dist2(x, y, e.x, e.y);
    if (d2 < bd) {
      bd = d2;
      best = e;
    }
  }
  return best;
}

export function killEnemy(e: Enemy, scored: boolean, noShrap?: boolean): void {
  registerEnemyKill();
  const def = e.llm?.def; // captured before dispose detaches the runtime
  const sections = e.llm?.sections ?? null;
  if (e.llm?.chain) releaseSnake(e); // a dead head frees its whole body
  if (e.llm) disposeLlmRuntime(e, { reason: 'killed in combat' });
  e.dead = true;
  burst(e.x, e.y, e.color, 14 + Math.floor(e.r), e.r * 12, e.r * 0.45, 0.7);
  burst(e.x, e.y, '#ffffff', 6, e.r * 10, 2.5, 0.3);
  flash(e.x, e.y, e.r * 1.7);
  S.shake = Math.min(26, S.shake + (e.r > 20 ? 9 : 4));
  sfx.boom(e.r > 20);
  if (scored) {
    S.combo++;
    S.comboTimer = 2.5;
    S.multiplier = Math.min(1 + Math.floor(S.combo / 4), 9);
    const pts = e.points * S.multiplier;
    S.score += pts;
    floatText(e.x, e.y - e.r, '+' + pts, e.color, 15);
    dropPowerup(e.x, e.y);
  }
  // SHRAPNEL CORE: dying foes burst into fragments
  const sl = up('shrapnel');
  if (sl && !noShrap) {
    const n = sl >= 2 ? 8 : 5;
    for (let i = 0; i < n; i++) {
      const a = rand(0, TAU),
        s = rand(300, 440);
      S.bullets.push({
        x: e.x,
        y: e.y,
        vx: Math.cos(a) * s,
        vy: Math.sin(a) * s,
        life: 0.32,
        r: 2.5,
        frag: true,
        front: 29,
        dead: false,
      });
    }
  }
  // composite bodies shatter into their parts: every mounted part breaks
  // off alive as the design it was built from, at the spot where it was
  // drawn (nested parts ride along inside their parent). This is the ONE
  // rule for what a body releases — a design that should split carries
  // what it splits into (SPLITTER is a pentagon with a MINI on every
  // edge). The pieces inherit 50% of the body's max health, split in
  // proportion to their own health, so a shatter doesn't evaporate to
  // chip damage.
  if (def && sections) {
    const pieces: Enemy[] = [];
    for (const sec of sections) {
      if (sec.depth !== 1 || !sec.detach) continue;
      const pos = sectionWorldPos(e, sec);
      const out = Math.atan2(pos.y - e.y, pos.x - e.x) || rand(0, TAU);
      const piece = spawnWorkerEnemy(sec.detach, pos, { x: Math.cos(out) * 160, y: Math.sin(out) * 160 });
      scaleLlmEnemyToWave(piece);
      if (isCatalogDef(sec.detach)) recordLlmSpawn(sec.detach);
      pieces.push(piece);
    }
    const budget = Math.round(e.maxHp * 0.5);
    const total = pieces.reduce((sum, p) => sum + p.maxHp, 0) || 1;
    for (const piece of pieces) {
      const share = Math.round((budget * piece.maxHp) / total);
      piece.maxHp += share;
      piece.hp += share;
    }
  }
  // declared death effects (brains are gone by the time the body dies)
  if (def?.deathEffect === 'ring') {
    // a small body's death ring is three bullets; bigger bodies get eight
    const cls = def.enemyClass ?? 'medium';
    const n = cls === 'small' || cls === 'tiny' ? 3 : 8;
    const speed = Math.max(120, Math.min(def.bulletSpeed, 300));
    for (let i = 0; i < n; i++) {
      const a = (i / n) * TAU + rand(-0.05, 0.05);
      S.eBullets.push({
        x: e.x,
        y: e.y,
        vx: Math.cos(a) * speed,
        vy: Math.sin(a) * speed,
        life: 4,
        r: clamp(def.bulletSize ?? 5, 2, 10),
        dead: false,
      });
    }
    flash(e.x, e.y, e.r * 2);
  }
}
