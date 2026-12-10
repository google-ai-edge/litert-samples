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

// Pre-rendered glow sprites. ctx.shadowBlur forces a Gaussian-blur pass per
// draw call on the GPU process — with dozens of bullets on screen that
// saturates the GPU and halves the frame rate. Baking each glow once into an
// offscreen canvas and compositing with drawImage is ~an order of magnitude
// cheaper per entity.

import { rgba } from '../game/utils';

const cache = new Map<string, HTMLCanvasElement>();

function bake(key: string, size: number, draw: (g: CanvasRenderingContext2D) => void): HTMLCanvasElement {
  let c = cache.get(key);
  if (c) return c;
  c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  draw(c.getContext('2d') as CanvasRenderingContext2D);
  cache.set(key, c);
  return c;
}

/** Soft radial glow with a hot core — reads like shadowBlur behind a shape. */
export function glowDot(color: string): HTMLCanvasElement {
  return bake('dot:' + color, 48, (g) => {
    const half = 24;
    const grad = g.createRadialGradient(half, half, 0, half, half, half);
    grad.addColorStop(0, 'rgba(255,255,255,0.95)');
    grad.addColorStop(0.3, rgba(color, 0.9));
    grad.addColorStop(0.65, rgba(color, 0.35));
    grad.addColorStop(1, rgba(color, 0));
    g.fillStyle = grad;
    g.fillRect(0, 0, 48, 48);
  });
}

/**
 * Horizontal glowing streak, tail on the left, head near the right edge —
 * translate to the bullet and rotate to its velocity before drawing.
 */
export function streakSprite(color: string): HTMLCanvasElement {
  return bake('streak:' + color, 64, (g) => {
    g.lineCap = 'round';
    g.shadowColor = color;
    g.shadowBlur = 9;
    g.strokeStyle = rgba(color, 0.95);
    g.lineWidth = 4;
    g.beginPath();
    g.moveTo(8, 12);
    g.lineTo(52, 12);
    g.stroke();
    g.shadowBlur = 0;
    g.strokeStyle = 'rgba(255,255,255,0.9)';
    g.lineWidth = 1.6;
    g.beginPath();
    g.moveTo(14, 12);
    g.lineTo(52, 12);
    g.stroke();
  });
}
