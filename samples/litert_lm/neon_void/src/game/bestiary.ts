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

import { isCatalogDef, rosterDefs } from '../ai/roster';
import { allEntries, recordLlmSpawn } from '../ai/enemy-catalog';
import { resolveComposite } from './composite';
import { noseOffset } from './shape';
import type { CardRect, EnemyClass, EnemySection, LlmEnemyDef, SnakeSpec } from './types';
import { S } from './state';
import { scaleLlmEnemyToWave, spawnWorkerEnemy } from './llm-enemies';
import { floatText } from './fx';
import { sfx } from './audio';

export type BestiaryKind = 'builtin' | 'ai';

export interface BestiaryEntry {
  name: string;
  description: string;
  sides: number;
  color: string;
  maxHp: number;
  speed: number;
  points: number;
  attackCooldown: number; // 0 = never shoots / not applicable
  bulletSpeed: number; // 0 = not applicable
  spikes: number; // stellated edge factor
  aspect: number;
  aspectSymmetry: number;
  vertexScales: number[] | undefined;
  offset: number;
  kind: BestiaryKind;
  enemyClass: EnemyClass | undefined;
  sections: EnemySection[] | null;
  /** Snake designs: the body pattern and length, for the card. */
  snake?: string | undefined;
  snakeSpec?: SnakeSpec | undefined;
  /** Design radius (the head's, for a snake). */
  radius: number;
  def: LlmEnemyDef;
}

/** Where the SPAWN button was drawn this frame (overlays.ts), for clicks. */
export let bestiarySpawnRect: CardRect | null = null;
export function setBestiarySpawnRect(r: CardRect | null): void {
  bestiarySpawnRect = r;
}

/**
 * The bestiary's SPAWN button: drop the selected design into the arena
 * (it acts once the game resumes). Bosses come in at boss stats;
 * everything else is wave-scaled like a normal spawn.
 */
export function spawnBestiaryEntry(): void {
  const entry = bestiaryEntries()[S.bestiaryIndex];
  if (!entry || S.state !== 'paused') return;
  const def = entry.def;
  const e = spawnWorkerEnemy(def);
  if (def.enemyClass !== 'boss') scaleLlmEnemyToWave(e);
  if (isCatalogDef(def)) recordLlmSpawn(def);
  floatText(e.x, e.y - e.r - 14, def.name, def.color, 16, 2);
  floatText(S.W / 2, S.H * 0.93, 'SPAWNED ' + def.name, def.color, 14, 1.2);
  sfx.wave();
}

function fromDef(def: LlmEnemyDef, kind: BestiaryKind): BestiaryEntry {
  return {
    name: def.name,
    description: def.description,
    sides: def.sides,
    color: def.color,
    maxHp: def.maxHp,
    speed: def.speed,
    points: def.points,
    attackCooldown: def.attackCooldown,
    bulletSpeed: def.bulletSpeed,
    spikes: def.spikes ?? 0,
    aspect: def.aspect ?? 1,
    aspectSymmetry: def.aspectSymmetry ?? 2,
    vertexScales: def.vertexScales,
    offset: noseOffset(def),
    kind,
    enemyClass: def.enemyClass,
    snake: def.snake ? `${def.snake.pattern.join(', ')} x${def.snake.length}` : undefined,
    snakeSpec: def.snake,
    radius: def.radius,
    sections: resolveComposite(def),
    def,
  };
}

/**
 * Everything that exists or can exist: the built-in roster, the composite
 * pair, the boss, and every AI design generated this session — shown even
 * if the player hasn't fought it yet (failed builds included, for
 * simplicity).
 */
export function bestiaryEntries(): BestiaryEntry[] {
  const list: BestiaryEntry[] = [];
  const seen = new Set<string>();
  const push = (e: BestiaryEntry): void => {
    const key = e.name.toUpperCase();
    if (!seen.has(key)) {
      seen.add(key);
      list.push(e);
    }
  };

  for (const def of rosterDefs()) push(fromDef(def, 'builtin'));

  for (const entry of allEntries()) {
    push(fromDef(entry.def, 'ai'));
  }

  return list;
}
