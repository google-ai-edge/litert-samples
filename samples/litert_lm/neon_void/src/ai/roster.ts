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

import type { LlmEnemyDef } from '../game/types';
import { BUILTIN_ENEMIES, WYRM_DEF } from './builtin-enemies';
import { BASTION_DEF, OVERSEER_DEF, SHARD_DEF } from './composite-enemy';
import { allEntries } from './enemy-catalog';
import { S } from '../game/state';
import { setOfWave } from './themes';

// Name → design lookup across everything that can exist: the built-in
// roster, the hand-built composites, and every catalog design generated
// this session. Used by api.spawn, death effects, and composite parts.

/** Every hand-built design, in bestiary order. */
export function rosterDefs(): LlmEnemyDef[] {
  return [...BUILTIN_ENEMIES, SHARD_DEF, BASTION_DEF, OVERSEER_DEF];
}

/** True for designs the director generated (catalog), false for the hand-built roster. */
export function isCatalogDef(def: LlmEnemyDef): boolean {
  return allEntries().some((e) => e.def.name === def.name);
}

/** Resolve a design by name: catalog first (newest wins), then the roster. */
export function defByName(name: string): LlmEnemyDef | null {
  const key = name.trim().toUpperCase().replace(/_/g, ' ');
  if (!key) return null;
  const entries = allEntries();
  for (let i = entries.length - 1; i >= 0; i--) {
    if (entries[i]!.def.name === key) return entries[i]!.def;
  }
  return rosterDefs().find((d) => d.name === key) ?? null;
}

/**
 * Recency-weighted pick: the newest design 40%, the second newest 20%,
 * and the remaining 40% spread over older designs with a geometric long
 * tail (each older one 60% as likely as the one before). With fewer than
 * three designs the weights renormalize (one: always; two: 2/3 and 1/3).
 * `newestFirst` must be sorted newest first.
 */
function pickByRecency<T>(newestFirst: T[]): T | null {
  const n = newestFirst.length;
  if (!n) return null;
  const weights: number[] = [];
  let tail = 0;
  for (let i = 2; i < n; i++) tail += Math.pow(0.6, i - 2);
  for (let i = 0; i < n; i++) {
    weights.push(i === 0 ? 0.4 : i === 1 ? 0.2 : (0.4 * Math.pow(0.6, i - 2)) / tail);
  }
  let roll = Math.random() * weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < n; i++) {
    roll -= weights[i]!;
    if (roll <= 0) return newestFirst[i]!;
  }
  return newestFirst[0]!;
}

/**
 * Set-aware pick: the current 10-wave set's designs 90% of the time (the
 * previous set's the other 10%), the previous set alone when the current
 * one has nothing yet, and only then anything older — so each set's theme
 * takes the arena over and the last set fades fast. Within a group, newest
 * first as usual.
 */
export function pickForSet<T extends { themeSet?: number | undefined }>(newestFirst: T[]): T | null {
  if (!newestFirst.length) return null;
  const current = setOfWave(S.wave);
  const cur = newestFirst.filter((d) => (d.themeSet ?? 0) === current);
  const prev = newestFirst.filter((d) => (d.themeSet ?? 0) === current - 1);
  if (cur.length && (!prev.length || Math.random() < 0.9)) return pickByRecency(cur);
  if (prev.length) return pickByRecency(prev);
  return pickByRecency(newestFirst);
}

/** Successful, unbenched catalog designs of a class, newest first. */
export function catalogOfClass(cls: 'tiny' | 'small' | 'medium' | 'large' | 'boss'): LlmEnemyDef[] {
  return allEntries()
    .filter((e) => e.success && !e.benched && e.def.enemyClass === cls)
    .sort((a, b) => b.createdAt - a.createdAt)
    .map((e) => e.def);
}

/**
 * The greyscale roster is scaffolding: as soon as the director has made
 * something that fills a role, that design stands in for the hand-built
 * one. Fodder (splits, summons): a small catalog design light enough to
 * come in fives, else MINI. Large: a random catalog large, else BASTION.
 * Boss: the newest catalog boss, else OVERSEER.
 */
export function fodderDef(): LlmEnemyDef {
  return (
    pickForSet(catalogOfClass('tiny')) ??
    pickForSet(catalogOfClass('small').filter((d) => d.maxHp <= 3 && !d.parts)) ??
    BUILTIN_ENEMIES.find((d) => d.name === 'MINI')!
  );
}

export function largeDef(): LlmEnemyDef {
  return pickForSet(catalogOfClass('large')) ?? (Math.random() < 0.35 ? WYRM_DEF : BASTION_DEF);
}

export function bossDef(): LlmEnemyDef {
  return catalogOfClass('boss')[0] ?? OVERSEER_DEF;
}

/**
 * Designs that may be glued onto a composite body as parts: anything that
 * is not a boss. Catalog designs come first so the director sees its own
 * work as building material.
 */
export function partCandidates(): LlmEnemyDef[] {
  const seen = new Set<string>();
  const out: LlmEnemyDef[] = [];
  const push = (d: LlmEnemyDef): void => {
    if (d.enemyClass === 'boss' || d.snake || seen.has(d.name)) return;
    seen.add(d.name);
    out.push(d);
  };
  for (const e of allEntries()) if (e.success) push(e.def);
  for (const d of rosterDefs()) push(d);
  return out;
}
