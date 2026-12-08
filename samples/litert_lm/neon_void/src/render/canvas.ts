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
import { TAU, rand, randInt } from '../game/utils';

export const canvas = document.getElementById('game') as HTMLCanvasElement;
export const ctx = canvas.getContext('2d') as CanvasRenderingContext2D;

interface Star {
  x: number;
  y: number;
  r: number;
  speed: number;
  a: number;
  tw: number;
  tws: number;
}

let stars: Star[] = [];
let bg: HTMLCanvasElement | null = null;

function buildStars(): void {
  stars = [];
  const n = Math.floor((S.W * S.H) / 9000);
  for (let i = 0; i < n; i++) {
    const layer = randInt(0, 2);
    stars.push({
      x: rand(0, S.W),
      y: rand(0, S.H),
      r: ([0.8, 1.3, 2][layer] ?? 1) * rand(0.7, 1.3),
      speed: [6, 14, 26][layer] ?? 14,
      a: ([0.35, 0.55, 0.8][layer] ?? 0.5) * rand(0.6, 1.2),
      tw: rand(0, TAU),
      tws: rand(1, 3),
    });
  }
}

export function updateStars(dt: number): void {
  for (const s of stars) {
    s.x -= s.speed * dt;
    s.y += s.speed * 0.35 * dt;
    if (s.x < -3) s.x = S.W + 3;
    if (s.y > S.H + 3) s.y = -3;
  }
}

function drawStars(): void {
  ctx.fillStyle = '#cfe8ff';
  for (const s of stars) {
    ctx.globalAlpha = s.a * (0.7 + 0.3 * Math.sin(S.time * s.tws + s.tw));
    ctx.fillRect(s.x, s.y, s.r, s.r);
  }
  ctx.globalAlpha = 1;
}

function buildBackground(): void {
  bg = document.createElement('canvas');
  bg.width = S.W;
  bg.height = S.H;
  const g = bg.getContext('2d') as CanvasRenderingContext2D;
  g.fillStyle = '#04060f';
  g.fillRect(0, 0, S.W, S.H);
  g.strokeStyle = 'rgba(90,140,255,0.055)';
  g.lineWidth = 1;
  const step = 56;
  g.beginPath();
  for (let x = (S.W % step) / 2; x < S.W; x += step) {
    g.moveTo(x, 0);
    g.lineTo(x, S.H);
  }
  for (let y = (S.H % step) / 2; y < S.H; y += step) {
    g.moveTo(0, y);
    g.lineTo(S.W, y);
  }
  g.stroke();
  const v = g.createRadialGradient(
    S.W / 2,
    S.H / 2,
    Math.min(S.W, S.H) * 0.35,
    S.W / 2,
    S.H / 2,
    Math.max(S.W, S.H) * 0.72,
  );
  v.addColorStop(0, 'rgba(0,0,0,0)');
  v.addColorStop(1, 'rgba(0,0,0,0.55)');
  g.fillStyle = v;
  g.fillRect(0, 0, S.W, S.H);
}

export function resize(): void {
  // the AI Director side panel steals width from the game viewport
  const panelOpen = document.getElementById('llm-panel')?.classList.contains('open') ?? false;
  S.W = canvas.width = window.innerWidth - (panelOpen ? 360 : 0);
  S.H = canvas.height = window.innerHeight;
  buildStars();
  buildBackground();
}

export function drawBackground(): void {
  if (bg) ctx.drawImage(bg, 0, 0);
  drawStars();
}

window.addEventListener('resize', resize);
resize();
