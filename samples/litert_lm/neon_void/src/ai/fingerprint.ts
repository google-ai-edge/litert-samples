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

import type { SimFingerprint } from '../game/types';

// Movement fingerprints from the dry-run sim, compared so a new brain that
// moves like an existing design is sent back with a concrete reason. Each
// axis is normalized to roughly 0..1 before a weighted Euclidean distance.

/** Below this distance two designs play the same. Calibrated against the roster. */
const SIMILARITY_THRESHOLD = 0.16;

function axes(f: SimFingerprint): number[] {
  return [
    f.straightness, // 0 = orbiting/jittering, 1 = beeline
    Math.min(1.5, f.meanDist / 250), // hugs the player vs keeps range
    Math.min(1.5, f.turning * 2.5), // how much it changes heading
    Math.min(1, f.shots / 30), // fire volume (45 firing ticks in the run)
    Math.min(1, f.abilities / 2), // uses dash/blink/shield/spawn
  ];
}

const WEIGHTS = [1.2, 1, 1, 0.8, 0.9];

function fingerprintDistance(a: SimFingerprint, b: SimFingerprint): number {
  const va = axes(a);
  const vb = axes(b);
  let sum = 0;
  for (let i = 0; i < va.length; i++) {
    const d = (va[i]! - vb[i]!) * WEIGHTS[i]!;
    sum += d * d;
  }
  return Math.sqrt(sum) / Math.sqrt(WEIGHTS.reduce((s, w) => s + w * w, 0));
}

/** The closest known design, or null when the candidate is distinct enough. */
export function findSimilar(
  candidate: SimFingerprint,
  known: Array<{ name: string; fingerprint: SimFingerprint }>,
): { name: string; distance: number } | null {
  let best: { name: string; distance: number } | null = null;
  for (const k of known) {
    const distance = fingerprintDistance(candidate, k.fingerprint);
    if (!best || distance < best.distance) best = { name: k.name, distance };
  }
  return best && best.distance < SIMILARITY_THRESHOLD ? best : null;
}

/** One-line description of how a fingerprint moves, for rejection messages. */
export function describeFingerprint(f: SimFingerprint): string {
  const path = f.straightness > 0.7 ? 'beelines' : f.straightness > 0.35 ? 'weaves in' : 'circles/hovers';
  const range = f.meanDist < 150 ? 'close range' : f.meanDist < 300 ? 'mid range' : 'long range';
  const fire = f.shots === 0 ? 'no fire' : f.shots < 15 ? 'light fire' : 'heavy fire';
  return `${path} at ${range}, ${fire}${f.abilities ? ', uses abilities' : ''}`;
}
