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

// Bullet-pattern library — import into any brain module.
//
// Every helper returns an ARRAY OF ANGLES in radians. Fire them yourself:
//   import { cone, ring, aimed } from '/lib/patterns.js';
//   const base = Math.atan2(s.player.y - s.y, s.player.x - s.x);
//   for (const a of cone(base, 5, 0.7)) api.shoot(a);
//
// The engine fires at most 6 bullets per tick (a "volley") — keep counts
// <= 6 for a single volley or spread them across ticks with s.canShoot.

const TAU = Math.PI * 2;

/**
 * `count` angles evenly spread across `spread` radians, centered on `base`.
 * cone(aimAtPlayer, 5, 0.7) -> a 0.7-rad fan of 5 shots.
 */
export function cone(base, count, spread = 0.7) {
  const out = [];
  for (let i = 0; i < count; i++) {
    const t = count === 1 ? 0 : i / (count - 1) - 0.5;
    out.push(base + t * spread);
  }
  return out;
}

/**
 * `count` angles evenly spaced around the full circle.
 * ring(8) -> 8 shots, one every 45 degrees.
 */
export function ring(count, base = 0) {
  const out = [];
  for (let i = 0; i < count; i++) out.push(base + (i * TAU) / count);
  return out;
}

/** Alias of ring — a star of `count` points. */
export function star(count, base = 0) {
  return ring(count, base);
}

/** Angle from (x, y) toward the player. */
export function aimed(x, y, s) {
  return Math.atan2(s.player.y - y, s.player.x - x);
}

/** `count` angles fanned around the direction to the player. */
export function fanAt(s, count, spread = 0.5) {
  const base = Math.atan2(s.player.y - s.y, s.player.x - s.x);
  return cone(base, count, spread);
}
