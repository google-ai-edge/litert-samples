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
import type { LlmEnemyDef, SimFingerprint } from '../game/types';
import { debugLogEvent } from '../game/debug';

// Session-scoped memory of every LLM-created enemy attempt, so the generator
// can remix past successes and avoid repeating designs (or past mistakes).
// Deliberately not persisted: a fresh session starts with just the built-in
// roster of five.
export interface LlmCatalogEntry {
  def: LlmEnemyDef;
  success: boolean;
  ageSeconds: number;
  reason: string;
  /** Survival stats: seconds alive while the player was firing. */
  fireTimeTotal: number;
  spawnCount: number;
  lastSpawnAt: number;
  /** Game time when the design was first generated (recency weighting). */
  createdAt: number;
  /** Dry-run movement fingerprint (similarity gate); null for boss/legacy. */
  fingerprint: SimFingerprint | null;
  /** Benching metrics: seconds alive and seconds spent wall-hugging or fleeing, over all instances. */
  aliveTotal: number;
  evasiveTotal: number;
  /** Instances whose outcome has been recorded (the sample count behind the averages). */
  samples: number;
  /**
   * Dropped from spawn pools: it spent most of its time against the walls
   * or running from the player. Still in the bestiary and usable as a part.
   */
  benched: boolean;
}

/** Bench once this share of observed time was evasive... */
const BENCH_SHARE = 0.7;
/** ...over at least this much observed time (a few instances' worth). */
const BENCH_MIN_SECONDS = 12;

// the catalog is the session's whole roster: pools, parts by name, the
// buffer and the bestiary all read it, so it never forgets a design
// mid-run (a dropped entry would silently vanish from every composite
// carrying it). Prompt listings cap themselves to the most recent entries
// instead. Insertion order is creation order (newest last).
const entries: LlmCatalogEntry[] = [];

// one-time cleanup of the old persisted catalog (pre session-only change)
try {
  localStorage.removeItem('neonvoid_llm_enemies_v2');
} catch { /* storage unavailable */ }

export function allEntries(): LlmCatalogEntry[] {
  return entries;
}

/**
 * Samples needed before a design's stats are shown to the model. One
 * unlucky instance (a stray missile at spawn) is not a survival number;
 * the director tuned every following design against it.
 */
export function samplesNeeded(e: LlmCatalogEntry): number {
  const cls = e.def.enemyClass;
  return cls === 'boss' ? 1 : cls === 'large' ? 2 : 3;
}

/** True once a design has enough recorded instances for its averages to mean something. */
export function hasStats(e: LlmCatalogEntry): boolean {
  return e.samples >= samplesNeeded(e);
}

/** Attach the dry-run fingerprint to a design's entry (after its first spawn). */
export function recordLlmFingerprint(name: string, fingerprint: SimFingerprint | null): void {
  const e = entries.find((x) => x.def.name === name);
  if (e) e.fingerprint = fingerprint;
}

/** Called when a design enters the arena (director spawn or recurrence). */
export function recordLlmSpawn(def: LlmEnemyDef): void {
  const idx = entries.findIndex((e) => e.def.name === def.name);
  if (idx >= 0) {
    const e = entries[idx]!;
    e.spawnCount += 1;
    e.lastSpawnAt = S.time;
    e.success = true; // placeholder until the outcome lands
  } else {
    entries.push({
      def,
      success: true,
      ageSeconds: 0,
      reason: '',
      fireTimeTotal: 0,
      spawnCount: 1,
      lastSpawnAt: S.time,
      createdAt: S.time,
      fingerprint: null,
      aliveTotal: 0,
      evasiveTotal: 0,
      samples: 0,
      benched: false,
    });
  }
}

/** Called when an instance dies/is discarded: updates the design's stats. */
export function recordLlmOutcome(
  name: string,
  outcome: {
    success: boolean;
    ageSeconds: number;
    reason: string;
    fireTime: number;
    evasiveTime: number;
  },
): void {
  const idx = entries.findIndex((e) => e.def.name === name);
  if (idx < 0) return; // never spawned through the catalog (e.g. static defs)
  const e = entries[idx]!;
  e.success = outcome.success;
  e.ageSeconds = outcome.ageSeconds;
  e.reason = outcome.reason;
  e.fireTimeTotal += outcome.fireTime;
  e.aliveTotal += outcome.ageSeconds;
  e.evasiveTotal += outcome.evasiveTime;
  e.samples += 1;
  if (!e.benched && e.aliveTotal >= BENCH_MIN_SECONDS && e.evasiveTotal / e.aliveTotal >= BENCH_SHARE) {
    e.benched = true;
    debugLogEvent(
      false,
      `${e.def.name}: benched — ${Math.round((100 * e.evasiveTotal) / e.aliveTotal)}% of its time was spent on the walls or fleeing; ` +
        'it will not spawn on its own again (still a valid part)',
      true,
    );
  }
}
