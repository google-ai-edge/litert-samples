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

// Aiming helpers — angles and firing, built on /lib/patterns.js.
//
//   import { lead, fire } from '/lib/aim.js';
//   import { cone } from '/lib/patterns.js';
//   if (s.canShoot) fire(api, cone(lead(s, 300), 3, 0.5));

/** Angle straight at the player from (fromX, fromY) — defaults to this enemy. */
export function atPlayer(s, fromX = s.x, fromY = s.y) {
  return Math.atan2(s.player.y - fromY, s.player.x - fromX);
}

/**
 * Predictive angle: where the player will be when a bullet of
 * `bulletSpeed` arrives. Two refinement passes are plenty.
 */
export function lead(s, bulletSpeed, fromX = s.x, fromY = s.y) {
  let tx = s.player.x, ty = s.player.y;
  for (let i = 0; i < 2; i++) {
    const t = Math.hypot(tx - fromX, ty - fromY) / Math.max(60, bulletSpeed);
    tx = s.player.x + s.player.vx * t;
    ty = s.player.y + s.player.vy * t;
  }
  return Math.atan2(ty - fromY, tx - fromX);
}

/** A sweeping angle that advances with time: spiral(s, 4) turns 4 rad/s. */
export function spiral(s, rate = 4, offset = 0) {
  return s.time * rate + offset;
}

/** Angle away from the player (for backshots while retreating). */
export function awayFromPlayer(s) {
  return atPlayer(s) + Math.PI;
}

/** Fire every angle in `angles` from the body center. */
export function fire(api, angles, speed) {
  for (let i = 0; i < angles.length; i++) api.shoot(angles[i], speed);
}

/** Fire every angle in `angles` from composite part `i`. */
export function fireFrom(api, i, angles, speed) {
  for (let k = 0; k < angles.length; k++) api.shootFrom(i, angles[k], speed);
}

/** Indices of composite parts that are turrets: squares whose own design fires (shootFrom on them is free). */
export function turrets(s) {
  const out = [];
  for (let i = 0; i < s.parts.length; i++) {
    const p = s.parts[i];
    if (p.sides === 4 && p.fires !== false) out.push(p.i);
  }
  return out;
}
