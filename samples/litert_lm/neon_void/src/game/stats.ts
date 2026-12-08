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

import { S } from './state';

// Per-round player performance tracking, fed to the LLM (prompt + brain
// runtime state) so designs can be calibrated to how dangerous the player
// actually is. Damage is clamped to the target's remaining HP so overkill
// doesn't inflate the average.

export function registerEnemyDamage(amount: number): void {
  S.stats.waveDamage += amount;
}

export function registerEnemyKill(): void {
  S.stats.waveKills += 1;
}

/** Rolling dps for the current round. */
export function currentWaveDps(): number {
  const dur = Math.max(1, S.time - S.stats.waveStart);
  return S.stats.waveDamage / dur;
}

/** Called when a wave starts: round counters reset. */
export function beginWave(): void {
  S.stats.waveDamage = 0;
  S.stats.waveKills = 0;
  S.stats.waveStart = S.time;
}

/** Called when a wave is cleared: snapshot the round for the next prompt. */
export function endWave(): void {
  S.stats.lastRoundDps = currentWaveDps();
  S.stats.lastRoundKills = S.stats.waveKills;
}

/** Reset all counters (new run). */
export function resetStats(): void {
  S.stats.waveDamage = 0;
  S.stats.waveKills = 0;
  S.stats.waveStart = S.time;
  S.stats.lastRoundDps = 0;
  S.stats.lastRoundKills = 0;
}

// --- spawn-health reality anchor --------------------------------------------
// Average max HP of the last 200 spawned enemies. Most spawns are built-in
// fodder, so this stays near 1-3 and grounds the LLM against absurd hp
// values. Seeded with synthetic wave 1-5 rosters (see waves.ts).

const SPAWN_HP_WINDOW = 200;
const spawnHpRing: number[] = [];

export function recordEnemySpawnHp(hp: number): void {
  spawnHpRing.push(hp);
  if (spawnHpRing.length > SPAWN_HP_WINDOW) spawnHpRing.shift();
}

export function averageSpawnHp(): number {
  if (!spawnHpRing.length) return 0;
  return spawnHpRing.reduce((sum, hp) => sum + hp, 0) / spawnHpRing.length;
}

// --- builtin survival anchor -------------------------------------------------
// How long built-in enemies survive while the player fires — a measured,
// dps-adjusted credibility band the LLM can calibrate its designs against.

const BUILTIN_SURVIVAL_WINDOW = 50;
const builtinSurvivalRing: number[] = [];

export function recordBuiltinDeath(fireTime: number): void {
  builtinSurvivalRing.push(fireTime);
  if (builtinSurvivalRing.length > BUILTIN_SURVIVAL_WINDOW) builtinSurvivalRing.shift();
}

export function averageBuiltinSurvival(): number {
  if (!builtinSurvivalRing.length) return 0;
  return builtinSurvivalRing.reduce((sum, v) => sum + v, 0) / builtinSurvivalRing.length;
}
