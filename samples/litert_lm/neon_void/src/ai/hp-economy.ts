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
import { currentWaveDps } from '../game/stats';
import type { EnemyClass, LlmEnemyDef } from '../game/types';
import { classOf } from './feature-budget';

// HP economy: the engine owns enemy health. A design's hp is the player's
// measured damage per second times the seconds a body of its class should
// survive under focused fire, times the design's own toughness (0.5-1.5).
// Because it is computed at every spawn from the current dps, a design's
// time-to-kill stays put as the player powers up — no per-wave hp growth —
// and a round of a dozen bodies keeps finishing in tens of seconds.
// Bosses are outside this: the boss chain sets their hp.

/** Seconds a single body of the class should last under focused fire. */
const SURVIVAL_S: Record<EnemyClass, number> = { tiny: 0.15, small: 0.35, medium: 0.8, large: 2.5, boss: 0 };

/** Absolute ceilings per class, whatever the dps says. */
const HP_CAP: Record<EnemyClass, number> = { tiny: 3, small: 12, medium: 40, large: 120, boss: Infinity };

/** Floor for the dps estimate: the base gun (one 1-damage bullet every 0.15 s) at full uptime. */
const DPS_FLOOR = 6;

/** The player's damage per second as the economy sees it (never below the base gun). */
export function measuredDps(): number {
  return Math.max(DPS_FLOOR, S.stats.lastRoundDps, currentWaveDps());
}

/** Hit points for a director design right now. Bosses keep their def hp. */
export function economyHp(def: LlmEnemyDef): number {
  const cls = classOf(def);
  if (cls === 'boss') return def.maxHp;
  const base = measuredDps() * SURVIVAL_S[cls] * (def.toughness ?? 1);
  return Math.max(1, Math.min(HP_CAP[cls], Math.round(base)));
}

/** Prompt text for the rule. */
export function hpEconomyText(): string {
  return [
    'HP: the engine computes hit points. Each class has a target time under',
    `focused fire — tiny ${SURVIVAL_S.tiny}s, small ${SURVIVAL_S.small}s, medium ${SURVIVAL_S.medium}s, large ${SURVIVAL_S.large}s —`,
    "times the player's measured dps (recomputed at every spawn, so a design",
    'keeps its time-to-kill as the player powers up), times your toughness',
    '(0.5-1.5, default 1). Set toughness for the role: fodder low, an anchor',
    'high. Do not set maxHp; it is ignored for regular designs. A round of a',
    'dozen bodies should be over in 20-30 seconds.',
  ].join('\n');
}
