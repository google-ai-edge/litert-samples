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

import { defByName } from '../ai/roster';
import { partFires } from '../ai/feature-budget';
import { isGreyscale, tintVariant } from '../ai/palette';
import { noseOffset, outlineRadiusAt, radialMultiplier, shapeExtent, spikePoint, tipCount, tipPoint, vertexAngle } from './shape';
import type { Enemy, EnemySection, LlmEnemyDef } from './types';

// Composite bodies are built from PARTS: named designs glued onto the
// edges of a core polygon. A part keeps the color, silhouette and brain of
// the design it refers to, and breaks off alive as that design when the
// body dies. A part may itself be a composite, so bodies nest (depth-
// limited). This module turns a def's parts into concrete sections; the
// runtime, renderer, collision and death code all read those sections.

export const MAX_COMPOSITE_DEPTH = 6;
/** A player-requested body (def.custom) may nest deeper: a serpent of segments, a tree of arms. */
export const CUSTOM_COMPOSITE_DEPTH = 8;
/** How much of a part's radius overlaps the core edge (glued, not floating). */
const PART_OVERLAP = 0.35;

/** A mount as a body-frame direction and the parent's outline radius along it. */
interface MountPoint {
  angle: number;
  radius: number;
}

export type ParsedMount =
  | { kind: 'edge'; k: number }
  | { kind: 'corner'; k: number }
  | { kind: 'tip'; k: number }
  | { kind: 'spike'; k: number }
  | { kind: 'all-edges' }
  | { kind: 'all-corners' }
  | { kind: 'all-tips' }
  | { kind: 'all-spikes' };

/**
 * Mount grammar: an edge index ("2"), "cornerK" (a vertex), "spikeK" (the
 * tip of the stellated spike on edge K — the far version of an edge
 * mount), "tipK" (an arm tip), or a whole group — "all" (every edge),
 * "corners", "spikes", "tips". Groups are how a body says "one of these
 * on each side": SPLITTER is a pentagon with a MINI on every edge.
 */
export function parseMount(mount: number | string): ParsedMount | null {
  if (typeof mount === 'number') return Number.isFinite(mount) ? { kind: 'edge', k: Math.round(mount) } : null;
  const m = mount.trim().toLowerCase();
  if (m === 'all' || m === 'edges') return { kind: 'all-edges' };
  if (m === 'corners' || m === 'vertices') return { kind: 'all-corners' };
  if (m === 'tips' || m === 'arms') return { kind: 'all-tips' };
  if (m === 'spikes') return { kind: 'all-spikes' };
  // the reference writes "tipK" for "tip<index>"; a literal K means every one
  if (m === 'tipk') return { kind: 'all-tips' };
  if (m === 'cornerk' || m === 'vertexk') return { kind: 'all-corners' };
  if (m === 'spikek') return { kind: 'all-spikes' };
  const tip = /^tip\s*(\d+)$/.exec(m);
  if (tip) return { kind: 'tip', k: Number(tip[1]) };
  const spike = /^spike\s*(\d+)$/.exec(m);
  if (spike) return { kind: 'spike', k: Number(spike[1]) };
  const corner = /^(?:corner|vertex)\s*(\d+)$/.exec(m);
  if (corner) return { kind: 'corner', k: Number(corner[1]) };
  const edge = /^(?:edge\s*)?(\d+)$/.exec(m);
  if (edge) return { kind: 'edge', k: Number(edge[1]) };
  return null;
}

/** Canonical string form of a parsed mount (what the def stores). */
export function mountKey(m: ParsedMount): string {
  switch (m.kind) {
    case 'edge': return String(m.k);
    case 'corner': return `corner${m.k}`;
    case 'tip': return `tip${m.k}`;
    case 'spike': return `spike${m.k}`;
    case 'all-edges': return 'all';
    case 'all-corners': return 'corners';
    case 'all-tips': return 'tips';
    case 'all-spikes': return 'spikes';
  }
}

/**
 * Where a part sits on its parent: edge midpoints, vertices or arm tips,
 * each at the parent's actual outline radius there — arms (aspect) and
 * per-instance wobble (vertexScales) included, so parts follow the
 * contour. Single mounts are replicated by the parent's rotational
 * symmetry; group mounts cover every position of their kind.
 */
function mountPoints(def: LlmEnemyDef, mount: number | string, coreR: number, vertexScales?: number[]): MountPoint[] {
  const sides = Math.max(3, Math.round(def.sides));
  const spec = {
    sides, r: coreR, aspect: def.aspect ?? 1, aspectSymmetry: def.aspectSymmetry ?? 2, spikes: def.spikes ?? 0, vertexScales, offset: noseOffset(def),
  };
  const vertexRadius = (i: number): number => {
    const k = ((i % sides) + sides) % sides;
    const angle = vertexAngle(spec, k);
    const wob = vertexScales ? (vertexScales[k % vertexScales.length] ?? 1) : 1;
    return coreR * wob * radialMultiplier(angle, spec.aspect, spec.aspectSymmetry);
  };
  const corner = (i: number): MountPoint => {
    const k = ((i % sides) + sides) % sides;
    return { angle: vertexAngle(spec, k), radius: vertexRadius(k) };
  };
  const edge = (i: number): MountPoint => {
    // midpoint of edge k (between vertices k and k+1), on the drawn outline
    const k = ((i % sides) + sides) % sides;
    const angle = vertexAngle(spec, k) + Math.PI / sides;
    return { angle, radius: outlineRadiusAt(spec, angle) };
  };
  const spike = (i: number): MountPoint => spikePoint(spec, i);
  const parsed = parseMount(mount);
  if (!parsed) return [];
  const tips = tipCount(spec);
  if (parsed.kind === 'all-edges') return Array.from({ length: sides }, (_, i) => edge(i));
  if (parsed.kind === 'all-corners') return Array.from({ length: sides }, (_, i) => corner(i));
  if (parsed.kind === 'all-spikes') return Array.from({ length: sides }, (_, i) => spike(i));
  if (parsed.kind === 'all-tips') return Array.from({ length: tips }, (_, k) => tipPoint(spec, k));
  // a single mount is replicated by the body's symmetry group: N-fold
  // rotation, and — with mirror — its reflection across the nose axis
  // (vertex 0). Edge/spike k reflects to sides-1-k, corner k to sides-k,
  // tip k to tips-k.
  const sym = Math.max(1, Math.round(def.symmetry ?? 1));
  const count = parsed.kind === 'tip' ? tips : sides;
  if (!count) return [];
  // with the nose on edge 0 (offset), the axis runs through an edge, so
  // edges reflect like corners did and corners like edges
  const edgeNose = spec.offset !== 0;
  const edgeLike = (parsed.kind === 'edge' || parsed.kind === 'spike') !== edgeNose;
  const reflect = (k: number): number => (parsed.kind === 'tip' ? count - k : edgeLike ? count - 1 - k : count - k) % count;
  const indices = new Set<number>();
  for (let j = 0; j < sym; j++) {
    const k = (((parsed.k + Math.round((j * count) / sym)) % count) + count) % count;
    indices.add(k);
    if (def.mirror) indices.add(((reflect(k) % count) + count) % count);
  }
  return [...indices].sort((x, y) => x - y).map((k) =>
    parsed.kind === 'tip' ? tipPoint(spec, k) : parsed.kind === 'corner' ? corner(k) : parsed.kind === 'spike' ? spike(k) : edge(k),
  );
}

/**
 * Resolve a composite def into sections. Index 0 is always the core (the
 * def's own polygon); depth-1 sections are mounted parts (they detach on
 * death); deeper sections belong to a nested composite part and ride
 * along with it. Returns null for plain (non-composite) designs.
 */
export function resolveComposite(
  def: LlmEnemyDef,
  scale = def.partScale ?? 1,
  depth = 0,
  vertexScales?: number[],
  maxDepth = def.custom ? CUSTOM_COMPOSITE_DEPTH : MAX_COMPOSITE_DEPTH,
): EnemySection[] | null {
  if (!def.parts || !def.parts.length) return null;
  const sides = Math.max(3, Math.round(def.sides));
  const coreR = def.radius * scale;
  const sections: EnemySection[] = [
    {
      dx: 0, dy: 0, rot: 0, sides, r: coreR, color: def.color, spikes: def.spikes ?? 0,
      aspect: def.aspect ?? 1, aspectSymmetry: def.aspectSymmetry ?? 2, vertexScales: def.vertexScales, offset: noseOffset(def), ref: '', depth: 0,
    },
  ];
  // parts that share a group mount ("MINI@all, SHARD@all") take turns
  // along its positions instead of stacking on every one
  const shares = new Map<string, number[]>();
  // positions a specific mount claims, by kind: a group mount of that
  // kind ("all", "corners"...) leaves them to the part that named them
  const claimed = new Map<string, Set<number>>();
  def.parts.forEach((p, i) => {
    const k = String(p.mount).toLowerCase();
    shares.set(k, [...(shares.get(k) ?? []), i]);
    const pm = parseMount(p.mount);
    if (pm && 'k' in pm) claimed.set(pm.kind, new Set([...(claimed.get(pm.kind) ?? []), pm.k]));
  });
  const groupKind = (m: number | string): string | null => {
    const pm = parseMount(m);
    return pm?.kind === 'all-edges' ? 'edge' : pm?.kind === 'all-corners' ? 'corner' : pm?.kind === 'all-tips' ? 'tip' : pm?.kind === 'all-spikes' ? 'spike' : null;
  };
  def.parts.forEach((part, partIndex) => {
    const named = defByName(part.ref);
    if (!named || named.enemyClass === 'boss' || named.name === def.name) return;
    // a part with children of its own is that design used as a hub: same
    // shape, color and brain, carrying the declared children instead of
    // (or in addition to) none — this is how a body plan's nodes are filled.
    // A generated (colored) body never carries grey roster parts: they
    // take a hue variant of the body's color, and the derived def is what
    // breaks off, so the released piece keeps that color too.
    let ref: LlmEnemyDef = part.parts?.length ? { ...named, parts: part.parts } : named;
    if (!isGreyscale(def.color) && isGreyscale(named.color)) ref = { ...ref, color: tintVariant(def.color, partIndex) };
    const group = shares.get(String(part.mount).toLowerCase()) ?? [partIndex];
    const turn = group.indexOf(partIndex);
    const gk = groupKind(part.mount);
    const taken = gk ? claimed.get(gk) : undefined;
    mountPoints(def, part.mount, coreR, vertexScales).forEach((mp, mi) => {
      if (taken?.has(mi)) return;
      if (group.length > 1 && mi % group.length !== turn) return;
      // the part sits just outside the parent's outline along the mount
      // direction, turned so its own facing axis (and tip 0) points outward
      const a = mp.angle;
      const pr = ref.radius * scale;
      const d = mp.radius + pr * (1 - PART_OVERLAP);
      const dx = Math.cos(a) * d;
      const dy = Math.sin(a) * d;
      sections.push({
        dx, dy, rot: a, sides: ref.sides, r: pr, color: ref.color, spikes: ref.spikes ?? 0,
        aspect: ref.aspect ?? 1, aspectSymmetry: ref.aspectSymmetry ?? 2, vertexScales: ref.vertexScales, offset: noseOffset(ref),
        ref: ref.name, detach: ref, depth: 1,
      });
      // a nested composite brings its own mounted parts, turned to face outward
      if (depth + 1 < maxDepth) {
        const sub = resolveComposite(ref, scale, depth + 1, undefined, maxDepth);
        if (sub) {
          const cos = Math.cos(a);
          const sin = Math.sin(a);
          for (const ss of sub.slice(1)) {
            sections.push({
              ...ss,
              dx: dx + ss.dx * cos - ss.dy * sin,
              dy: dy + ss.dx * sin + ss.dy * cos,
              rot: a + ss.rot,
              detach: undefined,
              depth: ss.depth + 1,
            });
          }
        }
      }
    });
  });
  return sections.length > 1 ? sections : null;
}

/** Furthest section edge from the body center (halo, health bar, previews). */
export function compositeExtent(sections: EnemySection[]): number {
  let extent = 0;
  for (const sec of sections) extent = Math.max(extent, Math.hypot(sec.dx, sec.dy) + shapeExtent(sec));
  return extent;
}

/** World position of a section (rotates with the body). */
export function sectionWorldPos(e: Enemy, sec: EnemySection): { x: number; y: number } {
  const cos = Math.cos(e.rot);
  const sin = Math.sin(e.rot);
  return { x: e.x + sec.dx * cos - sec.dy * sin, y: e.y + sec.dx * sin + sec.dy * cos };
}

/** Sections as a brain sees them (body-local offsets, index for api.shootFrom). */
export function partViews(
  sections: EnemySection[] | null | undefined,
): Array<{ i: number; dx: number; dy: number; sides: number; r: number; ref: string; fires: boolean }> {
  // fires: the part's own design shoots, so api.shootFrom on it is free
  return (sections ?? []).map((sec, i) => ({ i, dx: sec.dx, dy: sec.dy, sides: sec.sides, r: sec.r, ref: sec.ref, fires: sec.depth > 0 && partFires(sec.ref) }));
}
