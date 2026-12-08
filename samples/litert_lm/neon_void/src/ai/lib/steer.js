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

// Steering library — composable movement primitives for enemy brains.
//
// Every primitive returns a steering vector {x, y} (roughly unit length).
// Blend several with weights, then drive:
//   import { toPlayer, orbit, dodge, blend, drive } from '/lib/steer.js';
//   drive(api, blend([orbit(s, 220), 1], [dodge(s), 2]));
//
// Primitives never call the api themselves, so they can be mixed freely.

/** Distance from this enemy to the player. */
export function dist(s) {
  return Math.hypot(s.player.x - s.x, s.player.y - s.y);
}

/** Angle (radians) from this enemy toward a point. */
export function angleTo(s, tx, ty) {
  return Math.atan2(ty - s.y, tx - s.x);
}

/** Unit vector from this enemy toward a point. */
export function seek(s, tx, ty) {
  const dx = tx - s.x, dy = ty - s.y;
  const d = Math.hypot(dx, dy) || 1;
  return { x: dx / d, y: dy / d };
}

/** Unit vector away from a point. */
export function flee(s, tx, ty) {
  const v = seek(s, tx, ty);
  return { x: -v.x, y: -v.y };
}

/** Straight at the player. */
export function toPlayer(s) {
  return seek(s, s.player.x, s.player.y);
}

/**
 * Circle the player at `radius`. dir = 1 (clockwise) or -1. `gain` sets how
 * hard it corrects toward the ring; the tangent component is always 1.
 */
export function orbit(s, radius, dir = 1, gain = 1.5) {
  const v = toPlayer(s);
  const d = dist(s);
  const radial = ((d - radius) / Math.max(40, radius)) * gain; // + = too far, pull in
  return { x: v.x * radial - v.y * dir, y: v.y * radial + v.x * dir };
}

/** Radial push to stay between `min` and `max` px from the player (0 inside the band). */
export function holdBand(s, min, max) {
  const d = dist(s);
  const v = toPlayer(s);
  const k = d > max ? 1 : d < min ? -1 : 0;
  return { x: v.x * k, y: v.y * k };
}

/** Sideways relative to the player: dir = 1 or -1. */
export function strafe(s, dir = 1) {
  const v = toPlayer(s);
  return { x: -v.y * dir, y: v.x * dir };
}

/**
 * Away from nearby player bullets (s.threats), weighted by closeness.
 * Returns {0,0} when nothing is inside `radius`.
 */
export function dodge(s, radius = 90, weight = 1.5) {
  let x = 0, y = 0;
  for (let i = 0; i < s.threats.length; i++) {
    const t = s.threats[i];
    const ox = s.x - t.x, oy = s.y - t.y;
    const d = Math.hypot(ox, oy) || 1;
    if (d < radius) {
      const w = (1 - d / radius) * weight;
      x += (ox / d) * w;
      y += (oy / d) * w;
    }
  }
  return { x, y };
}

/** A slowly rotating heading — pass a per-instance `seed` so each drifts differently. */
export function wander(s, seed = 0, rate = 0.7) {
  const a = seed + Math.sin(s.time * rate + seed) * 2.5 + s.time * 0.3;
  return { x: Math.cos(a), y: Math.sin(a) };
}

/** Push back from the arena walls inside `margin` px. */
export function stayInArena(s, margin = 60) {
  let x = 0, y = 0;
  if (s.x < margin) x += 1 - s.x / margin;
  if (s.x > s.arena.w - margin) x -= 1 - (s.arena.w - s.x) / margin;
  if (s.y < margin) y += 1 - s.y / margin;
  if (s.y > s.arena.h - margin) y -= 1 - (s.arena.h - s.y) / margin;
  return { x, y };
}

/** Toward the middle of the arena — where a waiting design should wait. */
export function toCenter(s) {
  return seek(s, s.arena.w / 2, s.arena.h / 2);
}

/** True once inside the central zone (28% of the shorter arena side from the middle). */
export function nearCenter(s) {
  return Math.hypot(s.x - s.arena.w / 2, s.y - s.arena.h / 2) < 0.28 * Math.min(s.arena.w, s.arena.h);
}

/** Toward where the player will be, given this enemy's `speed` stat. */
export function intercept(s, speed) {
  const d = dist(s);
  const t = Math.min(1.5, d / Math.max(40, speed));
  return seek(s, s.player.x + s.player.vx * t, s.player.y + s.player.vy * t);
}

/** Keep a gap from allies: away from any ally closer than `spacing`. */
export function separate(s, spacing = 40) {
  let x = 0, y = 0;
  for (let i = 0; i < s.allies.length; i++) {
    const a = s.allies[i];
    const ox = s.x - a.x, oy = s.y - a.y;
    const d = Math.hypot(ox, oy) || 1;
    if (d < spacing) {
      x += (ox / d) * (1 - d / spacing);
      y += (oy / d) * (1 - d / spacing);
    }
  }
  return { x, y };
}

/**
 * Boids: fly as a flock with the nearby allies (s.allies, or a filtered
 * list such as kin(s)) — keep `spacing` apart, match their heading, drift
 * toward their center, and turn away from the arena walls. {0,0} with no allies, so blend it with
 * something (a seek, a wander) to give the flock a purpose:
 * blend([flock(s, 48, kin(s)), 1], [toPlayer(s), 0.6]).
 */
export function flock(s, spacing = 48, allies = s.allies) {
  let sx = 0, sy = 0, ax = 0, ay = 0, cx = 0, cy = 0, n = 0;
  for (let i = 0; i < allies.length; i++) {
    const a = allies[i];
    const ox = s.x - a.x, oy = s.y - a.y;
    const d = Math.hypot(ox, oy) || 1;
    n++;
    if (d < spacing) {
      const w = 1 - d / spacing;
      sx += (ox / d) * w;
      sy += (oy / d) * w;
    }
    const sp = Math.hypot(a.vx, a.vy);
    if (sp > 1) {
      ax += a.vx / sp;
      ay += a.vy / sp;
    }
    cx += a.x;
    cy += a.y;
  }
  if (!n) return { x: 0, y: 0 };
  // clamped, not normalized: a settled flock (everything spaced, drifting
  // together) should steer gently, so blending it with a seek still moves.
  // A flock turns away from the arena walls on its own, so cohesion never
  // piles it up along an edge
  const wall = stayInArena(s, 90);
  const x = sx * 1.6 + (ax / n) * 1 + seek(s, cx / n, cy / n).x * 0.8 + wall.x * 1.5;
  const y = sy * 1.6 + (ay / n) * 1 + seek(s, cx / n, cy / n).y * 0.8 + wall.y * 1.5;
  const m = Math.hypot(x, y);
  return m > 1 ? { x: x / m, y: y / m } : { x, y };
}

/** The allies of this body's own design (same name). */
export function kin(s) {
  return s.allies.filter((a) => a.name === s.name);
}

/** Toward a slot beside the nearest ally (formation flying); {0,0} with no allies. */
export function escort(s, side = 1, gap = 46) {
  const a = s.allies[0];
  if (!a) return { x: 0, y: 0 };
  const sp = Math.hypot(a.vx, a.vy);
  const hx = sp > 1 ? a.vx / sp : 1, hy = sp > 1 ? a.vy / sp : 0;
  return seek(s, a.x - hy * gap * side, a.y + hx * gap * side);
}

/** Weighted sum of [vector, weight] pairs (a bare vector counts as weight 1), normalized to unit length. */
export function blend(...pairs) {
  let x = 0, y = 0;
  for (let i = 0; i < pairs.length; i++) {
    const p = pairs[i];
    if (!p) continue;
    const v = Array.isArray(p) ? p[0] : p;
    const w = Array.isArray(p) && p[1] !== undefined ? p[1] : 1;
    if (!v || typeof v.x !== 'number' || typeof v.y !== 'number') continue;
    x += v.x * w;
    y += v.y * w;
  }
  const m = Math.hypot(x, y);
  return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
}

/** Feed a steering vector to api.acc, scaled by `power` (0-1). */
export function drive(api, v, power = 1) {
  api.acc(v.x * power, v.y * power);
}
