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

import { S } from './state';
import type { Enemy, LlmEnemyDef } from './types';
import { defByName } from '../ai/roster';
import { spawnWorkerEnemy, scaleLlmEnemyToWave } from './llm-enemies';
import { rand } from './utils';

// Snakes: a head design towing a chain of segment bodies that follow the
// path the head has travelled. Each segment is a full enemy of its own
// design (brain loaded, hp of its own) that is merely carried while
// attached: the head's trail places it every frame and its brain is not
// ticked. When a segment dies, everything behind it comes loose and those
// bodies start acting as the enemies they are. The head dying frees the
// whole body.
//
// The articulation is general (a chain of followers along a recorded
// path); "snake" is the one shape the director can ask for so far.

export const SNAKE_MIN_LENGTH = 12;
export const SNAKE_MAX_LENGTH = 40;
export const SNAKE_DEFAULT_LENGTH = 30;
/** A player-requested snake (def.custom) may be any length in this range; every segment is a worker, hence the cap. */
export const SNAKE_CUSTOM_MIN_LENGTH = 2;
export const SNAKE_CUSTOM_MAX_LENGTH = 120;
/** Share of a boss snake's segments that may be composite (multi-shape) designs. */
export const SNAKE_COMPOSITE_SHARE = 0.2;
/** Segment centers sit this fraction of (r_prev + r_this) apart: slightly overlapping, like scales. */
export const SNAKE_OVERLAP = 0.85;
/** Speed a segment keeps along the trail direction the moment it comes loose. */
const DETACH_SPEED = 120;

/** The path a head has travelled: points oldest to newest with their cumulative distance. */
export class Trail {
  private xs: number[] = [];
  private ys: number[] = [];
  private ds: number[] = [];

  /** Start the trail as a straight line `length` px long ending at (x, y), coming from `angle`. */
  seed(x: number, y: number, angle: number, length: number): void {
    this.xs = [];
    this.ys = [];
    this.ds = [];
    const steps = Math.max(2, Math.ceil(length / 8));
    for (let i = 0; i <= steps; i++) {
      const t = 1 - i / steps;
      this.push(x - Math.cos(angle) * length * t, y - Math.sin(angle) * length * t);
    }
  }

  push(x: number, y: number): void {
    const n = this.xs.length;
    if (n) {
      const d = Math.hypot(x - this.xs[n - 1]!, y - this.ys[n - 1]!);
      if (d < 0.5) return;
      this.ds.push(this.ds[n - 1]! + d);
    } else this.ds.push(0);
    this.xs.push(x);
    this.ys.push(y);
  }

  /** The point `back` px behind the newest point along the path, and the path's direction there. */
  sample(back: number): { x: number; y: number; angle: number } {
    const n = this.xs.length;
    if (n === 0) return { x: 0, y: 0, angle: 0 };
    if (n === 1) return { x: this.xs[0]!, y: this.ys[0]!, angle: 0 };
    const target = this.ds[n - 1]! - back;
    let i = n - 1;
    while (i > 0 && this.ds[i]! > target) i--;
    // i is the last point at or before the target; interpolate toward i + 1
    const j = Math.min(n - 1, i + 1);
    const x0 = this.xs[i]!;
    const y0 = this.ys[i]!;
    const x1 = this.xs[j]!;
    const y1 = this.ys[j]!;
    const span = this.ds[j]! - this.ds[i]! || 1;
    // before the trail's start, extend it backwards along its first leg
    const t = Math.max(-back / span, Math.min(1, (target - this.ds[i]!) / span));
    return { x: x0 + (x1 - x0) * t, y: y0 + (y1 - y0) * t, angle: Math.atan2(y1 - y0, x1 - x0) };
  }

  /** Move the whole path (the head teleported with its body). */
  translate(dx: number, dy: number): void {
    for (let i = 0; i < this.xs.length; i++) {
      this.xs[i]! += dx;
      this.ys[i]! += dy;
    }
  }

  /** Forget points further back than `maxBack` px (keeps the arrays bounded). */
  trim(maxBack: number): void {
    const n = this.xs.length;
    if (n < 2) return;
    const cut = this.ds[n - 1]! - maxBack;
    let k = 0;
    while (k < n - 2 && this.ds[k + 1]! < cut) k++;
    if (k > 0) {
      this.xs.splice(0, k);
      this.ys.splice(0, k);
      this.ds.splice(0, k);
    }
  }

  get length(): number {
    return this.xs.length ? this.ds[this.xs.length - 1]! - this.ds[0]! : 0;
  }
}

export interface SnakeChain {
  segments: Enemy[];
  /** How far behind the head each segment's center sits along the trail. */
  back: number[];
  trail: Trail;
}

/** The designs a snake's body cycles through, in order; unknown refs are skipped. */
function snakePatternDefs(def: LlmEnemyDef): LlmEnemyDef[] {
  return (def.snake?.pattern ?? []).map((ref) => defByName(ref)).filter((d): d is LlmEnemyDef => !!d && d.name !== def.name && !d.snake && d.enemyClass !== 'boss');
}

/** Build the body behind a freshly spawned snake head. */
export function buildSnake(head: Enemy): void {
  const rt = head.llm;
  const spec = rt?.def.snake;
  if (!rt || !spec) return;
  const pattern = snakePatternDefs(rt.def);
  if (!pattern.length) return;
  const lo = rt.def.custom ? SNAKE_CUSTOM_MIN_LENGTH : SNAKE_MIN_LENGTH;
  const hi = rt.def.custom ? SNAKE_CUSTOM_MAX_LENGTH : SNAKE_MAX_LENGTH;
  const length = Math.max(lo, Math.min(hi, Math.round(spec.length || SNAKE_DEFAULT_LENGTH)));
  // the body extends away from the arena's center, so a head spawned at
  // the edge drags it in behind itself
  const away = Math.atan2(head.y - S.H / 2, head.x - S.W / 2) + rand(-0.4, 0.4);
  const heading = away + Math.PI;
  const back: number[] = [];
  let prevR = head.r;
  let total = 0;
  for (let i = 0; i < length; i++) {
    const d = pattern[i % pattern.length]!;
    total += (prevR + d.radius) * SNAKE_OVERLAP;
    back.push(total);
    prevR = d.radius;
  }
  const trail = new Trail();
  trail.seed(head.x, head.y, heading, total + 40);
  const segments: Enemy[] = [];
  for (let i = 0; i < length; i++) {
    const d = pattern[i % pattern.length]!;
    const p = trail.sample(back[i]!);
    const seg = spawnWorkerEnemy(d, { x: p.x, y: p.y });
    scaleLlmEnemyToWave(seg);
    seg.rot = p.angle;
    if (seg.llm) {
      seg.llm.link = { head, index: i };
      seg.llm.recorded = true; // carried bodies do not count toward their design's stats
    }
    segments.push(seg);
  }
  rt.chain = { segments, back, trail };
  head.rot = heading;
}

/** Free segments from `from` on: they keep their heading and start acting on their own. */
function detachFrom(head: Enemy, from: number): void {
  const chain = head.llm?.chain;
  if (!chain) return;
  for (let i = from; i < chain.segments.length; i++) {
    const seg = chain.segments[i]!;
    if (!seg.llm?.link) continue;
    seg.llm.link = undefined;
    seg.llm.bornAt = S.time; // its own life starts now (grace period, idle drift)
    const a = seg.rot;
    seg.vx = Math.cos(a) * DETACH_SPEED;
    seg.vy = Math.sin(a) * DETACH_SPEED;
  }
  chain.segments.length = Math.max(0, from);
  chain.back.length = chain.segments.length;
}

/** The head jumped by (dx, dy): the body and the path it follows jump with it, intact. */
export function translateSnake(head: Enemy, dx: number, dy: number): void {
  const chain = head.llm?.chain;
  if (!chain) return;
  chain.trail.translate(dx, dy);
  for (const seg of chain.segments) {
    seg.x += dx;
    seg.y += dy;
  }
}

/** Called for a dying or crashed head: the whole body comes loose. */
export function releaseSnake(head: Enemy): void {
  detachFrom(head, 0);
}

/** Per frame, after the head has moved: tow the body and let the tail go where a segment died. */
export function updateSnake(head: Enemy, dt: number): void {
  const chain = head.llm?.chain;
  if (!chain) return;
  // a segment that died (any way) cuts the snake: it leaves the chain and
  // everything behind it comes loose
  const dead = chain.segments.findIndex((s) => s.dead || !s.llm?.link);
  if (dead >= 0) {
    detachFrom(head, dead + 1);
    chain.segments.splice(dead, 1);
    chain.back.splice(dead, 1);
    // close the gap: the segments behind slide up
    let prevR = dead > 0 ? chain.segments[dead - 1]!.r : head.r;
    let total = dead > 0 ? chain.back[dead - 1]! : 0;
    for (let i = dead; i < chain.segments.length; i++) {
      total += (prevR + chain.segments[i]!.r) * SNAKE_OVERLAP;
      chain.back[i] = total;
      prevR = chain.segments[i]!.r;
    }
  }
  chain.trail.push(head.x, head.y);
  for (let i = 0; i < chain.segments.length; i++) {
    const seg = chain.segments[i]!;
    const p = chain.trail.sample(chain.back[i]!);
    seg.vx = dt > 0 ? (p.x - seg.x) / dt : 0;
    seg.vy = dt > 0 ? (p.y - seg.y) / dt : 0;
    seg.x = p.x;
    seg.y = p.y;
    seg.rot = p.angle;
  }
  const last = chain.back[chain.back.length - 1] ?? 0;
  chain.trail.trim(last + 60);
}

/** Every segment below this link in its chain (the head counts as the first link); empty for anything else. */
export function snakeBelow(e: Enemy): Enemy[] {
  const chain = e.llm?.chain;
  if (chain) return chain.segments;
  const link = e.llm?.link;
  if (!link) return [];
  const segs = link.head.llm?.chain?.segments;
  if (!segs) return [];
  const i = segs.indexOf(e);
  return i < 0 ? [] : segs.slice(i + 1);
}

/** The body this segment follows: the previous segment, or the head. */
export function snakePredecessor(e: Enemy): Enemy | null {
  const link = e.llm?.link;
  if (!link) return null;
  const chain = link.head.llm?.chain;
  if (!chain) return null;
  const i = chain.segments.indexOf(e);
  return i > 0 ? chain.segments[i - 1]! : link.head;
}
