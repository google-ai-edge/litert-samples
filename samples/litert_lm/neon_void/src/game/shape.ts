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

import { TAU } from './utils';

// Silhouette math shared by the renderer, the hit test and part mounting.
//
// A body is a polygon whose radius is modulated by ARMS: `aspect` (1 = a
// plain polygon, 3 = arms three times the base radius) stretched in
// `aspectSymmetry` directions. Two arms is ordinary elongation, one arm a
// teardrop that points where the body faces, five a starfish. Arm tips sit
// at angle k * TAU / aspectSymmetry in the body frame, with tip 0 on the
// facing axis, and can carry mounted parts ("tip0", "tip1", ...).

export interface ShapeSpec {
  sides: number;
  r: number;
  aspect: number;
  aspectSymmetry: number;
  spikes: number;
  vertexScales?: number[] | undefined;
  /**
   * Rotation of the polygon's vertices in the body frame (radians). The
   * nose axis stays at angle 0 (arms and facing), so an offset of
   * -PI/sides puts edge 0's midpoint — and its spike — on the nose.
   */
  offset?: number | undefined;
}

/** Body-frame angle of vertex i. */
export function vertexAngle(spec: { sides: number; offset?: number | undefined }, i: number): number {
  return (spec.offset ?? 0) + (i * TAU) / Math.max(3, Math.round(spec.sides));
}

/** The vertex offset a design asks for: nose "edge" leads with edge 0 (its spike), the default with vertex 0. */
export function noseOffset(def: { sides: number; nose?: string | undefined }): number {
  return def.nose === 'edge' ? -Math.PI / Math.max(3, Math.round(def.sides)) : 0;
}

export interface OutlinePoint {
  angle: number;
  radius: number;
}

/** Radius multiplier at body-frame angle theta: 1 between arms, `aspect` at a tip. */
export function radialMultiplier(theta: number, aspect: number, aspectSymmetry: number): number {
  if (aspect <= 1) return 1;
  const n = Math.max(1, Math.round(aspectSymmetry));
  const c = Math.max(0, Math.cos(n * theta));
  // a narrow lobe (cos^6): the arm itself is a spike, and the polygon
  // between arms stays at its base radius, so an armed body is concave
  // (a star, not a bulging blob)
  return 1 + (aspect - 1) * c ** 6;
}

/** Number of arm tips a shape exposes (0 for a plain polygon). */
export function tipCount(spec: { aspect: number; aspectSymmetry: number }): number {
  return spec.aspect > 1 ? Math.max(1, Math.round(spec.aspectSymmetry)) : 0;
}

/** Body-frame angle and radius of arm tip k. */
export function tipPoint(spec: { r: number; aspect: number; aspectSymmetry: number }, k: number): OutlinePoint {
  const n = tipCount(spec);
  const angle = n ? ((k % n) * TAU) / n : 0;
  return { angle, radius: spec.r * spec.aspect };
}

/**
 * Body-frame angle and radius of the stellated spike on edge k (between
 * vertices k and k+1): the far mount point of an edge. Radius matches the
 * renderer's spike geometry (mean of the neighboring vertex radii, pushed
 * out by the spikes factor); with spikes 0 it is just the edge midpoint.
 */
export function spikePoint(spec: ShapeSpec, k: number): OutlinePoint {
  const sides = Math.max(3, Math.round(spec.sides));
  const i = ((k % sides) + sides) % sides;
  const vr = (v: number): number => {
    const idx = ((v % sides) + sides) % sides;
    const angle = vertexAngle(spec, idx);
    const scale = spec.vertexScales ? (spec.vertexScales[idx % spec.vertexScales.length] ?? 1) : 1;
    return spec.r * scale * radialMultiplier(angle, spec.aspect, spec.aspectSymmetry);
  };
  const angle = vertexAngle(spec, i) + Math.PI / sides;
  const base = (vr(i) + vr(i + 1)) / 2;
  // stellation pushes the edge midpoint out by up to 1.6x the local radius: 0.3 is a visible serration, 1 is long thorns
  return { angle, radius: spec.spikes > 0 ? base * (1 + spec.spikes * 1.6) : outlineRadiusAt(spec, angle) };
}

/**
 * The outline as (angle, radius) points in the body frame, sorted by angle:
 * the polygon's vertices (with their irregularity scales) plus a point at
 * every arm tip so arms read even when no vertex lands on them.
 */
export function outlinePoints(spec: ShapeSpec, withSpikes = false): OutlinePoint[] {
  const sides = Math.max(3, Math.round(spec.sides));
  const pts: OutlinePoint[] = [];
  for (let i = 0; i < sides; i++) {
    const angle = vertexAngle(spec, i);
    const scale = spec.vertexScales ? (spec.vertexScales[i % spec.vertexScales.length] ?? 1) : 1;
    pts.push({ angle, radius: spec.r * scale * radialMultiplier(angle, spec.aspect, spec.aspectSymmetry) });
  }
  const tips = tipCount(spec);
  for (let k = 0; k < tips; k++) {
    const tip = tipPoint(spec, k);
    // skip a tip that coincides with a vertex (already at full arm radius)
    if (pts.some((p) => Math.abs(((p.angle - tip.angle + Math.PI) % TAU) - Math.PI) < 1e-3)) continue;
    pts.push(tip);
  }
  // stellation: one spike per polygon edge, at the edge's mid angle — the
  // renderer draws exactly these, and "spikeK" mounts sit on them, so a
  // part mounted on spike K lands on the drawn spike K (a tip that shares
  // the angle keeps the larger radius)
  if (withSpikes && spec.spikes > 0) {
    for (let k = 0; k < sides; k++) {
      const sp = spikePoint(spec, k);
      const same = pts.find((p) => Math.abs(((p.angle - sp.angle + Math.PI) % TAU) - Math.PI) < 1e-3);
      if (same) same.radius = Math.max(same.radius, sp.radius);
      else pts.push(sp);
    }
  }
  // angles into [0, TAU) so an offset never breaks the ordering the
  // renderer and the ray test rely on
  for (const p of pts) p.angle = ((p.angle % TAU) + TAU) % TAU;
  pts.sort((a, b) => a.angle - b.angle);
  return pts;
}

/**
 * Radius of the drawn outline (vertices, arm tips, no stellation) along
 * the body-frame ray at `theta`: where the ray crosses the polyline that
 * outlinePoints describes. This is where a mounted part actually meets
 * the silhouette, which matters when an arm tip falls mid-edge (an odd-
 * sided body with two arms): the chord midpoint would sit deep inside
 * the arm.
 */
export function outlineRadiusAt(spec: ShapeSpec, theta: number): number {
  const pts = outlinePoints(spec);
  const n = pts.length;
  const first = pts[0]!.angle;
  const t = first + ((((theta - first) % TAU) + TAU) % TAU);
  const dx = Math.cos(t);
  const dy = Math.sin(t);
  for (let i = 0; i < n; i++) {
    const a = pts[i]!;
    const b = pts[(i + 1) % n]!;
    const bAngle = i + 1 < n ? b.angle : b.angle + TAU;
    if (t < a.angle || t >= bAngle) continue;
    const ax = Math.cos(a.angle) * a.radius;
    const ay = Math.sin(a.angle) * a.radius;
    const bx = Math.cos(bAngle) * b.radius;
    const by = Math.sin(bAngle) * b.radius;
    // A + u(B - A) lies on the ray when its cross product with the ray is 0
    const den = (bx - ax) * dy - (by - ay) * dx;
    if (Math.abs(den) < 1e-9) return (a.radius + b.radius) / 2;
    const u = -(ax * dy - ay * dx) / den;
    return (ax + u * (bx - ax)) * dx + (ay + u * (by - ay)) * dy;
  }
  return spec.r;
}

/** Furthest point of the outline from the center. */
export function shapeExtent(spec: { r: number; aspect: number; aspectSymmetry: number }): number {
  return spec.r * Math.max(1, spec.aspect);
}
