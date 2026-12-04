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

import type { EnemyType } from './types';
import { S } from './state';
import { edgeSpawn, spawnEnemy } from './enemies';
import { scaleLlmEnemyToWave, spawnWorkerEnemy } from './llm-enemies';
import { catalogOfClass, isCatalogDef, largeDef, pickForSet } from '../ai/roster';
import { builtinDefFor } from '../ai/builtin-enemies';
import { recordLlmSpawn } from '../ai/enemy-catalog';
import { beginWave, endWave, recordEnemySpawnHp } from './stats';
import { openUpgrade, upgradesRemaining } from './upgrades';
import { autoQueryAfterWave } from '../ai/enemy-generator';
import { floatText } from './fx';
import { sfx } from './audio';

function buildWave(n: number): EnemyType[] {
  const q: EnemyType[] = [];
  const add = (t: EnemyType, c: number) => {
    for (let i = 0; i < c; i++) q.push(t);
  };
  add('chaser', 3 + Math.round(n * 1.3));
  // a pack of swarm shards from wave 3: they trickle in from the edges,
  // gather in the middle and come at the player together
  if (n >= 3) add('swarm', Math.min(12, 3 + n));
  if (n >= 2) add('shooter', Math.min(4, Math.floor(n / 2)));
  if (n >= 4) add('splitter', Math.min(4, Math.floor(n / 3)));
  for (let i = q.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [q[i], q[j]] = [q[j]!, q[i]!];
  }
  return q;
}

// Seed the spawn-health anchor with synthetic wave 1-5 rosters built from
// the real wave composition — a stable baseline without simulating anything.
for (let w = 1; w <= 5; w++) {
  for (const type of buildWave(w)) {
    recordEnemySpawnHp(builtinDefFor(type).maxHp);
  }
}

/** Catalog designs of a class that can stand in for the roster (bosses aside). */
/** The class a roster wave slot stands for. */
const SLOT_CLASS: Partial<Record<EnemyType, 'tiny' | 'small' | 'medium' | 'large'>> = {
  chaser: 'small',
  mini: 'tiny',
  swarm: 'tiny',
  shooter: 'medium',
  splitter: 'medium',
  weaver: 'medium',
};

/**
 * Deterministic replacement: the greyscale roster is scaffolding, and a
 * roster slot is never spawned once the director has made a design of
 * that slot's class. Every CHASER becomes a catalog small, every SHOOTER
 * and SPLITTER a catalog medium — chosen from that class's pool with the
 * newest favored — from the very next spawn.
 */
function spawnWaveSlot(type: EnemyType, pos: { x: number; y: number }): void {
  const cls = SLOT_CLASS[type];
  // successful, unbenched catalog designs of the class, newest first
  const def = cls ? pickForSet(catalogOfClass(cls)) : null;
  if (!def) {
    spawnEnemy(type, pos.x, pos.y);
    return;
  }
  scaleLlmEnemyToWave(spawnWorkerEnemy(def, pos));
  recordLlmSpawn(def);
}

function startWave(): void {
  S.wave++;
  // every wave patches one hull
  if (S.player.alive && S.player.hp < S.player.maxHp) {
    S.player.hp++;
    floatText(S.player.x, S.player.y - 24, '+1 HULL', '#5cff8f', 14, 1.2);
  }
  S.spawnQueue = buildWave(S.wave);
  // the queue keeps roster types as CLASS slots; spawnWaveSlot swaps each
  // for a catalog design of that class the moment one exists, so designs
  // that finish generating mid-wave take over the rest of the wave
  S.spawnTimer = 0.4;
  S.wavePhase = 'spawning';
  S.waveBanner = { text: 'WAVE ' + S.wave, life: 2, maxLife: 2 };
  sfx.wave();
  // a composite joins from wave 6: a catalog large design when one exists
  if (S.wave >= 6 && Math.random() < 0.3) {
    const def = largeDef();
    scaleLlmEnemyToWave(spawnWorkerEnemy(def));
    if (isCatalogDef(def)) recordLlmSpawn(def);
  }
  beginWave();
  // queued unlocks open here — the upgrade screen also masks the hitch of
  // handing the wave's generation request to the model
  if (S.pendingUnlocks > 0 && upgradesRemaining() > 0) {
    S.pendingUnlocks--;
    openUpgrade();
  }
  // release one buffered director design (and the boss on boss waves:
  // every 5th from wave 10), then keep the buffer filling in the background
  autoQueryAfterWave();
}

export function updateWaves(dt: number): void {
  if (S.wavePhase === 'spawning') {
    S.spawnTimer -= dt;
    if (S.spawnTimer <= 0 && S.spawnQueue.length) {
      const pos = edgeSpawn();
      spawnWaveSlot(S.spawnQueue.pop() as EnemyType, pos);
      S.spawnTimer = Math.max(0.3, 1.05 - S.wave * 0.05);
    }
    if (!S.spawnQueue.length) S.wavePhase = 'clearing';
  } else if (S.wavePhase === 'clearing') {
    if (S.enemies.length === 0) {
      S.wavePhase = 'break';
      S.breakTimer = 2.0;
      endWave();
      const bonus = 150 * S.wave;
      S.score += bonus;
      floatText(S.W / 2, S.H / 2 - 70, 'WAVE CLEAR  +' + bonus, '#ffd24d', 20, 1.5);
      sfx.wave();
    }
  } else if (S.wavePhase === 'break') {
    S.breakTimer -= dt;
    if (S.breakTimer <= 0) startWave();
  }
}
