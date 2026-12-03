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

import type { EnemyPart } from '../game/types';

// Body plans: the game decides the SHAPE of a composite body — a tree of
// nodes and leaves — and the model fills every slot with a design and a
// mount. Left to itself a model builds the same two-turret hull every
// time; with the tree fixed per request, bosses and compound enemies vary
// structurally, and nested nodes force real recursion (a part that is
// itself a composite, built from an existing design as its hub).

/** A node in the plan: leaves have no children. */
export interface BodyPlan {
  children: BodyPlan[];
}

const rnd = (lo: number, hi: number): number => lo + Math.floor(Math.random() * (hi - lo + 1));

function leaf(): BodyPlan {
  return { children: [] };
}

function node(count: number, childFn: () => BodyPlan): BodyPlan {
  return { children: Array.from({ length: count }, childFn) };
}

/**
 * Random plan for a class. Large: 1-4 parts, one may nest (a MEDIUM hub
 * carrying SMALL leaves). Boss: 2-4 parts, at least one nests (a LARGE or
 * MEDIUM hub), sometimes a second nests two levels (LARGE hub carrying a
 * MEDIUM hub carrying SMALL leaves) — the carry hierarchy fixes which
 * class fills each depth.
 */
export function drawBodyPlan(cls: 'large' | 'boss'): BodyPlan {
  if (cls === 'large') {
    const n = rnd(1, 4);
    const nestAt = Math.random() < 0.45 ? rnd(0, n - 1) : -1;
    return {
      children: Array.from({ length: n }, (_, i) => (i === nestAt ? node(rnd(2, 3), leaf) : leaf())),
    };
  }
  const n = rnd(2, 4);
  const nestAt = rnd(0, n - 1);
  const deepAt = Math.random() < 0.35 ? (nestAt + 1) % n : -1;
  return {
    children: Array.from({ length: n }, (_, i) => {
      if (i === nestAt) return node(rnd(2, 3), leaf);
      if (i === deepAt) return node(2, () => (Math.random() < 0.5 ? node(2, leaf) : leaf()));
      return leaf();
    }),
  };
}

/** Canonical shape string, order-insensitive, for comparing trees. */
function shapeKey(plan: BodyPlan): string {
  return '(' + plan.children.map(shapeKey).sort().join('') + ')';
}

function partsToPlan(parts: EnemyPart[] | undefined): BodyPlan {
  return { children: (parts ?? []).map((p) => partsToPlan(p.parts)) };
}

/** The highest class allowed at a depth below a root of class `root` (carry hierarchy). */
function classAtDepth(root: 'large' | 'boss', depth: number, isHub: boolean): string {
  const ladder = ['TINY', 'SMALL', 'MEDIUM', 'LARGE', 'BOSS'];
  const rootRank = root === 'boss' ? 4 : 3;
  const maxRank = rootRank - depth; // strictly lower than the carrier at each level
  if (isHub) {
    // a hub must be at least MEDIUM and must still have room for its children
    const hubRank = Math.max(2, maxRank);
    return hubRank === 2 ? 'MEDIUM' : `${ladder[hubRank]} or MEDIUM`;
  }
  return maxRank <= 0 ? 'TINY' : `TINY..${ladder[maxRank]}`;
}

function renderTree(plan: BodyPlan, prefix: string, label: (depth: number, i: number) => string, depth: number, root: 'large' | 'boss'): string[] {
  const lines: string[] = [];
  plan.children.forEach((child, i) => {
    const last = i === plan.children.length - 1;
    const branch = last ? '└─ ' : '├─ ';
    const isHub = child.children.length > 0;
    // a hub that carries another hub needs a class above MEDIUM (LARGE)
    const carriesHub = child.children.some((c) => c.children.length > 0);
    const cls = carriesHub ? 'LARGE' : classAtDepth(root, depth + 1, isHub);
    const kind = isHub
      ? `node with ${child.children.length} children (a ${cls} design as hub + its own parts)`
      : `leaf (a ${cls} design)`;
    lines.push(prefix + branch + label(depth, i) + ': ' + kind);
    lines.push(...renderTree(child, prefix + (last ? '   ' : '│  '), label, depth + 1, root));
  });
  return lines;
}

/** The skeleton to fill: JSON for backends that take objects, the text form (REF@MOUNT(...)) otherwise. */
function skeleton(plan: BodyPlan, textForm: boolean): string {
  if (textForm) {
    const one = (p: BodyPlan): string => (p.children.length ? `?@?(${p.children.map(one).join(', ')})` : '?@?');
    return plan.children.map(one).join(', ');
  }
  const one = (p: BodyPlan): string =>
    p.children.length
      ? `{"ref": "?", "mount": "?", "parts": [${p.children.map(one).join(', ')}]}`
      : '{"ref": "?", "mount": "?"}';
  return `[${plan.children.map(one).join(', ')}]`;
}

/** Prompt text: the tree, the skeleton to fill (JSON or text form), and the rules. */
export function planText(plan: BodyPlan, root: 'large' | 'boss', textForm = false): string {
  const tree = ['root: your core polygon (sides/radius from the spawn call)', ...renderTree(plan, '', (d, i) => `${'ABCD'[d] ?? 'X'}${i + 1}`, 0, root)];
  return [
    'BODY PLAN (required — the parts tree must match this shape exactly):',
    ...tree,
    'Fill this skeleton, replacing every "?" (mount: an edge index, cornerK, spikeK, tipK, or a group all / corners / spikes / tips; distinct within a node):',
    textForm ? `parts: ${skeleton(plan, true)}   (text form: REF@MOUNT, children in parentheses)` : `parts: ${skeleton(plan, false)}`,
    'A leaf is any existing design. A node is an existing design used as the hub with the listed children glued onto ITS edges; ' +
      'when the body shatters the node breaks off as that design carrying its children, and they shatter again later.',
  ].join('\n');
}

/**
 * Does the submitted parts tree match the plan? Compares shapes without
 * regard to order, and rejects duplicate mounts within a node (parts on
 * the same edge overlap). Returns an error the model can act on, or null.
 */
export function checkPlan(parts: EnemyPart[] | undefined, plan: BodyPlan, textForm = false): string | null {
  const got = partsToPlan(parts);
  if (shapeKey(got) !== shapeKey(plan)) {
    // compact shapes, not skeletons: "3 parts: node(leaf,leaf,leaf), node(leaf,leaf), leaf"
    return (
      `the parts tree does not match the BODY PLAN. Required: ${planSummary(plan)}. You sent: ${planSummary(got)}. ` +
      (textForm ? `Fill exactly this: ${skeleton(plan, true)} (children in parentheses make a node).` : 'A node is a part with its own "parts" array; match the tree exactly.')
    );
  }
  const dupes = findDuplicateMounts(parts ?? []);
  if (dupes) return dupes;
  return null;
}

function findDuplicateMounts(parts: EnemyPart[]): string | null {
  const seen = new Set<string>();
  const groups: Record<string, string> = { all: 'edge', corners: 'corner', tips: 'tip', spikes: 'spike' };
  const kindOf = (key: string): string =>
    groups[key] ? groups[key]! : key.startsWith('corner') ? 'corner' : key.startsWith('tip') ? 'tip' : key.startsWith('spike') ? 'spike' : 'edge';
  const groupKinds = new Set<string>();
  for (const p of parts) {
    const key = String(p.mount).toLowerCase();
    // several parts on one group mount take turns along it (composite.ts);
    // a single position can hold only one
    if (seen.has(key) && !groups[key]) return `two parts share mount ${key} — give each part in a node a distinct position`;
    seen.add(key);
    // a group mount fills the positions no specific mount of that kind
    // claims (composite.ts), so "MINI@all" beside "SHOOTER@2" is fine
    groupKinds.add(kindOf(key));
    if (p.parts) {
      const inner = findDuplicateMounts(p.parts);
      if (inner) return inner;
    }
  }
  return null;
}

/** Compact form for logs: e.g. "3 parts: leaf, node(2), leaf". */
export function planSummary(plan: BodyPlan): string {
  const one = (p: BodyPlan): string => (p.children.length ? `node(${p.children.map(one).join(',')})` : 'leaf');
  return `${plan.children.length} parts: ${plan.children.map(one).join(', ')}`;
}
