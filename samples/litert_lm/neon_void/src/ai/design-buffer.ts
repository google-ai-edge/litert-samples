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

import type { LlmEnemyDef, SimFingerprint } from '../game/types';

// Finished designs waiting to enter the arena. Generation runs ahead of
// the waves: the director keeps regularTarget() regular designs and one
// boss ready, and a wave start releases one regular design (and the boss
// on boss waves). A fast model fills the buffer and idles; a slow one
// falls behind and the buffer simply runs dry until it catches up.

export interface StagedDesign {
  def: LlmEnemyDef;
  fingerprint: SimFingerprint | null;
}

// A shallow buffer: a deeper one means the model designs against stats
// that are several waves stale. One design ahead on the on-device model.
export const REGULAR_TARGET = 1;
export function regularTarget(): number {
  return REGULAR_TARGET;
}
/** Designs a wave start releases from the buffer. */
export function releasePerWave(): number {
  return 1;
}
/** Original (catalog + buffered) regular designs required before the first boss is designed. */
export const BOSS_MIN_TYPES = 3;

const regular: StagedDesign[] = [];
let boss: StagedDesign | null = null;

export function stageRegular(d: StagedDesign): void {
  regular.push(d);
}

export function stageBoss(d: StagedDesign): void {
  boss = d;
}

export function takeRegular(): StagedDesign | null {
  return regular.shift() ?? null;
}

export function takeBoss(): StagedDesign | null {
  const b = boss;
  boss = null;
  return b;
}

export function regularCount(): number {
  return regular.length;
}

export function hasBoss(): boolean {
  return boss !== null;
}

/** Buffered regular defs (for class scheduling and brief bookkeeping). */
export function bufferedDefs(): LlmEnemyDef[] {
  return regular.map((d) => d.def);
}
