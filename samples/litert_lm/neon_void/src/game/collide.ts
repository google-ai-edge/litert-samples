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

import { noseOffset, outlinePoints } from './shape';
import type { Enemy, EnemySection, LlmEnemyDef, LlmEnemyRuntime } from './types';

// Enemy collision against the DRAWN silhouette. Each body (or each section
// of a composite) gets a collider: its outline polygon (vertices, arms,
// stellation, per-design deformation — exactly what the renderer draws) as
// a flat vertex array in the section's own frame, plus a bounding radius.
// A test is two circle rejects (body, then section) and, only when those
// pass, an exact circle-vs-concave-polygon test in the section frame. The
// player keeps its plain circle (that asymmetry is deliberate).
//
// Cost at 60 enemies x 15 spiked sections vs 600 bullets: about 1.5 ms per
// frame (measured); the old radial test had no broad phase and cost ~30 ms.

export interface Collider {
  dx: number;
  dy: number;
  rot: number;
  /** Flat [x0, y0, x1, y1, ...] in the section frame. */
  verts: Float64Array;
  /** Furthest vertex from the section center. */
  boundR: number;
}

function polygonOf(spec: Parameters<typeof outlinePoints>[0]): { verts: Float64Array; boundR: number } {
  const pts = outlinePoints(spec, true);
  const verts = new Float64Array(pts.length * 2);
  let boundR = 0;
  pts.forEach((p, i) => {
    verts[i * 2] = Math.cos(p.angle) * p.radius;
    verts[i * 2 + 1] = Math.sin(p.angle) * p.radius;
    boundR = Math.max(boundR, p.radius);
  });
  return { verts, boundR };
}

/** Colliders for a body: one per section, or one for a plain body. */
export function buildColliders(def: LlmEnemyDef, sections: EnemySection[] | null, vertexScales: number[]): Collider[] {
  if (!sections) {
    const { verts, boundR } = polygonOf({
      sides: def.sides, r: def.radius, aspect: def.aspect ?? 1, aspectSymmetry: def.aspectSymmetry ?? 2, spikes: def.spikes ?? 0, vertexScales, offset: noseOffset(def),
    });
    return [{ dx: 0, dy: 0, rot: 0, verts, boundR }];
  }
  return sections.map((sec) => {
    const { verts, boundR } = polygonOf({ ...sec, vertexScales: sec.depth === 0 ? vertexScales : sec.vertexScales });
    return { dx: sec.dx, dy: sec.dy, rot: sec.rot, verts, boundR };
  });
}

/** Bounding radius of a whole body from its colliders (drawn extent, spikes included). */
export function collidersExtent(colliders: Collider[]): number {
  let ext = 0;
  for (const c of colliders) ext = Math.max(ext, Math.hypot(c.dx, c.dy) + c.boundR);
  return ext;
}

/** Circle (lx, ly, r) vs a concave polygon in the same frame: inside, or within r of an edge. */
function circleHitsPolygon(verts: Float64Array, lx: number, ly: number, r: number): boolean {
  const n = verts.length / 2;
  let inside = false;
  const r2 = r * r;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const xi = verts[i * 2]!;
    const yi = verts[i * 2 + 1]!;
    const xj = verts[j * 2]!;
    const yj = verts[j * 2 + 1]!;
    // even-odd crossing test
    if (yi > ly !== yj > ly && lx < ((xj - xi) * (ly - yi)) / (yj - yi) + xi) inside = !inside;
    // distance from the point to this edge
    const ex = xj - xi;
    const ey = yj - yi;
    const len2 = ex * ex + ey * ey || 1;
    const t = Math.max(0, Math.min(1, ((lx - xi) * ex + (ly - yi) * ey) / len2));
    const px = xi + ex * t - lx;
    const py = yi + ey * t - ly;
    if (px * px + py * py < r2) return true;
  }
  return inside;
}

/** World point -> a collider's frame on enemy `e`. */
function toColliderFrame(e: Enemy, c: Collider, x: number, y: number): { lx: number; ly: number } {
  // world -> body frame
  const cos = Math.cos(-e.rot);
  const sin = Math.sin(-e.rot);
  const dx = x - e.x;
  const dy = y - e.y;
  const bx = dx * cos - dy * sin;
  const by = dx * sin + dy * cos;
  // body -> section frame
  const sx = bx - c.dx;
  const sy = by - c.dy;
  const c2 = Math.cos(-c.rot);
  const s2 = Math.sin(-c.rot);
  return { lx: sx * c2 - sy * s2, ly: sx * s2 + sy * c2 };
}

const NO_COLLIDERS: Collider[] = [];

function collidersOf(e: Enemy): { list: Collider[]; extent: number } {
  const rt: LlmEnemyRuntime | undefined = e.llm;
  if (!rt) return { list: NO_COLLIDERS, extent: e.r };
  return { list: rt.colliders, extent: rt.extent };
}

/**
 * Does a circle at (x, y) with radius r touch this enemy's drawn silhouette?
 * Bounding-circle rejects first (body, then section), then the exact test.
 */
export function enemyHit(e: Enemy, x: number, y: number, r: number): boolean {
  const { list, extent } = collidersOf(e);
  if (!list.length) {
    const rr = e.r + r;
    return (x - e.x) * (x - e.x) + (y - e.y) * (y - e.y) < rr * rr;
  }
  const rb = extent + r;
  if ((x - e.x) * (x - e.x) + (y - e.y) * (y - e.y) > rb * rb) return false;
  for (const c of list) {
    const { lx, ly } = toColliderFrame(e, c, x, y);
    const rc = c.boundR + r;
    if (lx * lx + ly * ly > rc * rc) continue;
    if (circleHitsPolygon(c.verts, lx, ly, r)) return true;
  }
  return false;
}

/**
 * The nearest point on the enemy's drawn surface to (x, y) and the outward
 * normal there, in world coordinates — for bouncing bullets off shields.
 */
export function surfaceAt(e: Enemy, x: number, y: number): { x: number; y: number; nx: number; ny: number } {
  const { list } = collidersOf(e);
  let best = { d2: Infinity, x: e.x, y: e.y, nx: 0, ny: 0 };
  if (!list.length) {
    const d = Math.hypot(x - e.x, y - e.y) || 1;
    const nx = (x - e.x) / d;
    const ny = (y - e.y) / d;
    return { x: e.x + nx * e.r, y: e.y + ny * e.r, nx, ny };
  }
  for (const c of list) {
    const { lx, ly } = toColliderFrame(e, c, x, y);
    const v = c.verts;
    const n = v.length / 2;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const xi = v[i * 2]!;
      const yi = v[i * 2 + 1]!;
      const xj = v[j * 2]!;
      const yj = v[j * 2 + 1]!;
      const ex = xj - xi;
      const ey = yj - yi;
      const len2 = ex * ex + ey * ey || 1;
      const t = Math.max(0, Math.min(1, ((lx - xi) * ex + (ly - yi) * ey) / len2));
      const px = xi + ex * t;
      const py = yi + ey * t;
      const d2 = (px - lx) * (px - lx) + (py - ly) * (py - ly);
      if (d2 < best.d2) {
        // outward normal: perpendicular to the edge, pointing away from the section center
        const len = Math.sqrt(len2);
        let nx = ey / len;
        let ny = -ex / len;
        if (nx * px + ny * py < 0) {
          nx = -nx;
          ny = -ny;
        }
        // section frame -> world (rotate by section rot, then body rot)
        const a = e.rot + c.rot;
        const cos = Math.cos(a);
        const sin = Math.sin(a);
        const cb = Math.cos(e.rot);
        const sb = Math.sin(e.rot);
        const wx = e.x + (c.dx * cb - c.dy * sb) + (px * cos - py * sin);
        const wy = e.y + (c.dx * sb + c.dy * cb) + (px * sin + py * cos);
        best = { d2, x: wx, y: wy, nx: nx * cos - ny * sin, ny: nx * sin + ny * cos };
      }
    }
  }
  return { x: best.x, y: best.y, nx: best.nx, ny: best.ny };
}
