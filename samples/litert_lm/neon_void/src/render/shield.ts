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
import type { Enemy } from '../game/types';
import { ctx } from './canvas';

// Enemy shield: an outline that follows the body's real silhouette at a
// constant distance — the Minkowski sum of the silhouette with a small
// circle — instead of a circle around the center. It covers arms,
// stellated spikes and every section of a composite body.
//
// The offset shape is never computed geometrically. The union of a filled
// path and its stroke with lineWidth 2 * R, round joins and round caps IS
// the path swept by a disc of radius R, so the band between the offsets at
// R and R - w falls out of two passes on an offscreen layer:
//   1. source-over:      fill + stroke every section at lineWidth 2R
//   2. destination-out:  fill + stroke every section at lineWidth 2(R - w)
// leaving an opaque ring of width w. Overlaps between sections are painted
// opaque, so no seam accumulates alpha; the tint's alpha is applied once
// when the layer is blitted onto the main canvas with 'lighter'.

/** Tint of the ring (the alpha is applied at blit time). */
const SHIELD_RGB = 'rgb(159,247,255)';
const SHIELD_ALPHA = 0.85;
/** Distance between the silhouette and the ring, and how much it breathes. */
const OFFSET = 6;
const PULSE = 1.5;
/** Ring band width in pixels. */
const RING = 2;
/** Blur radius of the soft glow behind the ring (0 disables the glow). */
const GLOW = 3;
const GLOW_ALPHA = 0.55;
/** Padding around the body extent so the ring and its glow never clip. */
const MARGIN = OFFSET + PULSE + GLOW * 2 + 2;

/**
 * Builds every path of a body on `g`, positioned relative to the body's
 * center (which must be `g`'s origin), and calls `paint` after each one.
 */
export type BodyTracer = (g: CanvasRenderingContext2D, paint: () => void) => void;

// one shared layer, grown on demand and reused across frames and enemies
let layer: HTMLCanvasElement | null = null;
let lg: CanvasRenderingContext2D | null = null;
let canFilter = false;

function ensureLayer(side: number): CanvasRenderingContext2D {
  if (!layer || !lg) {
    layer = document.createElement('canvas');
    lg = layer.getContext('2d') as CanvasRenderingContext2D;
    canFilter = typeof lg.filter === 'string';
  }
  if (layer.width < side || layer.height < side) {
    layer.width = Math.max(layer.width, side);
    layer.height = Math.max(layer.height, side);
  }
  return lg;
}

/** Paint the sweep of a disc of `radius` along every body path. */
function sweep(g: CanvasRenderingContext2D, trace: BodyTracer, radius: number): void {
  g.lineWidth = radius * 2;
  trace(g, () => {
    g.fill();
    g.stroke();
  });
}

/**
 * Draw the shield ring for `e` on the main canvas. `extent` is the furthest
 * silhouette point from the body center; `trace` builds the body paths.
 */
export function drawShieldOutline(e: Enemy, extent: number, trace: BodyTracer): void {
  const offset = OFFSET + Math.sin(S.time * 9) * PULSE;
  const half = Math.ceil(extent + MARGIN);
  const side = half * 2;
  const g = ensureLayer(side);
  if (!layer) return;

  g.setTransform(1, 0, 0, 1, 0, 0);
  g.globalCompositeOperation = 'source-over';
  g.clearRect(0, 0, side, side);
  g.setTransform(1, 0, 0, 1, half, half);
  g.lineJoin = 'round';
  g.lineCap = 'round';
  g.fillStyle = SHIELD_RGB;
  g.strokeStyle = SHIELD_RGB;

  // 1. the silhouette grown by `offset`
  sweep(g, trace, offset);
  // 2. minus the silhouette grown by `offset - RING`: only the band remains
  g.globalCompositeOperation = 'destination-out';
  sweep(g, trace, Math.max(0.5, offset - RING));
  g.globalCompositeOperation = 'source-over';
  g.setTransform(1, 0, 0, 1, 0, 0);

  // blit: a blurred copy for the glow, then the crisp ring, both additive
  const baseAlpha = ctx.globalAlpha;
  ctx.globalCompositeOperation = 'lighter';
  const dx = e.x - half;
  const dy = e.y - half;
  if (canFilter && GLOW > 0) {
    ctx.filter = `blur(${GLOW}px)`;
    ctx.globalAlpha = baseAlpha * GLOW_ALPHA;
    ctx.drawImage(layer, 0, 0, side, side, dx, dy, side, side);
    ctx.filter = 'none';
  }
  ctx.globalAlpha = baseAlpha * SHIELD_ALPHA;
  ctx.drawImage(layer, 0, 0, side, side, dx, dy, side, side);
  ctx.globalAlpha = baseAlpha;
  ctx.globalCompositeOperation = 'source-over';
}
