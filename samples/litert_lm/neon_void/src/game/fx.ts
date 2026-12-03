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
import { TAU, rand } from './utils';

export function burst(
  x: number,
  y: number,
  color: string,
  count: number,
  speed: number,
  size: number,
  life: number,
  drag = 4,
): void {
  for (let i = 0; i < count; i++) {
    const a = rand(0, TAU),
      s = rand(speed * 0.2, speed);
    const l = rand(life * 0.4, life);
    S.particles.push({
      x,
      y,
      vx: Math.cos(a) * s,
      vy: Math.sin(a) * s,
      life: l,
      maxLife: l,
      color,
      s: Math.max(0.6, rand(size * 0.4, size)),
      drag,
    });
  }
  if (S.particles.length > 700) S.particles.splice(0, S.particles.length - 700);
}

export function flash(x: number, y: number, size: number): void {
  S.particles.push({
    x,
    y,
    vx: 0,
    vy: 0,
    life: 0.12,
    maxLife: 0.12,
    color: '#ffffff',
    s: size,
    drag: 0,
  });
}

export function floatText(
  x: number,
  y: number,
  txt: string,
  color: string,
  size = 16,
  life = 0.9,
): void {
  S.floaters.push({ x, y, txt, color, size, life, maxLife: life });
}
