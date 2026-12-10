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

import { allEntries } from './enemy-catalog';

// Engine-assigned colors for generated designs. The model used to pick its
// own hex color, and spent most of its novelty budget there (a new hue on
// an old brain). Now the engine hands each new design the hue furthest
// from everything already in the catalog, so color tracks identity instead
// of standing in for it. The built-in roster is greyscale, so every
// generated design pops against it by construction.

/** Parse #rrggbb into hue (deg), saturation and lightness (0-1); null for a bad string. */
function hexToHsl(hex: string): { h: number; s: number; l: number } | null {
  const m = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex);
  if (!m) return null;
  const r = parseInt(m[1]!, 16) / 255;
  const g = parseInt(m[2]!, 16) / 255;
  const b = parseInt(m[3]!, 16) / 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const d = max - min;
  const l = (max + min) / 2;
  const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1));
  let h = 0;
  if (d > 0) {
    if (max === r) h = ((g - b) / d) % 6;
    else if (max === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h = (h * 60 + 360) % 360;
  }
  return { h, s, l };
}

/** True for the roster's greys (and any color too desaturated to read as a hue). */
export function isGreyscale(hex: string): boolean {
  const hsl = hexToHsl(hex);
  return !hsl || hsl.s < 0.25;
}

/**
 * A distinguishable variant of `base` for part `index` of a generated
 * composite: the same family, hue-shifted a step per part and slightly
 * lighter, so a colored body never carries grey roster parts and its
 * released pieces stay recognizably its own.
 */
export function tintVariant(base: string, index: number): string {
  const hsl = hexToHsl(base);
  if (!hsl || hsl.s < 0.25) return pickDesignColor();
  const h = (hsl.h + 28 * (index + 1)) % 360;
  const l = Math.min(0.72, hsl.l + 0.05 * ((index % 2) + 1));
  return hslToHex(h, Math.max(0.75, hsl.s), l);
}

/** Hue of a color, or null when it is greyscale (no hue to avoid). */
function hexToHue(hex: string): number | null {
  const hsl = hexToHsl(hex);
  return hsl && hsl.s >= 0.08 ? hsl.h : null;
}

function hslToHex(h: number, s: number, l: number): string {
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  let r = 0;
  let g = 0;
  let b = 0;
  if (h < 60) [r, g, b] = [c, x, 0];
  else if (h < 120) [r, g, b] = [x, c, 0];
  else if (h < 180) [r, g, b] = [0, c, x];
  else if (h < 240) [r, g, b] = [0, x, c];
  else if (h < 300) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  const to = (v: number): string => Math.round((v + m) * 255).toString(16).padStart(2, '0');
  return `#${to(r)}${to(g)}${to(b)}`;
}

function hueDistance(a: number, b: number): number {
  const d = Math.abs(a - b) % 360;
  return d > 180 ? 360 - d : d;
}

/** Colour words the model may use instead of hex. */
const NAMED: Record<string, string> = {
  red: '#ff3b3b', crimson: '#e0203c', scarlet: '#ff2e2e', orange: '#ff9d2d', amber: '#ffb830', gold: '#ffd24d', yellow: '#ffe14d',
  lime: '#9dff3b', green: '#5cff8f', emerald: '#2ee06a', teal: '#4dffdb', cyan: '#19e6ff', blue: '#4a7dff', cobalt: '#3358ff',
  indigo: '#6a4dff', violet: '#9b5cff', purple: '#b56bff', magenta: '#ff5cf4', pink: '#ff7ad9', rose: '#ff5c8a',
};

/**
 * A colour the model asked for — "#ff3b3b" or a name — as a hex, or null
 * when it cannot be used: not a colour, greyscale, or (when `mustBeFree`)
 * within 25 degrees of a hue a catalog design already wears.
 */
export function requestedColor(input: string, mustBeFree: boolean): string | null {
  const t = input.trim().toLowerCase();
  let hex: string | null = null;
  if (/^#[0-9a-f]{6}$/.test(t)) hex = t;
  else if (/^#[0-9a-f]{3}$/.test(t)) hex = '#' + t[1]! + t[1]! + t[2]! + t[2]! + t[3]! + t[3]!;
  else hex = NAMED[t] ?? NAMED[t.replace(/\s+/g, '')] ?? null;
  if (!hex || isGreyscale(hex)) return null;
  const h = hexToHue(hex);
  if (h === null) return null;
  if (mustBeFree && usedHues().some((u) => hueDistance(u, h) < 25)) return null;
  return hex;
}

/** Hues already on screen: every catalog design (bosses included). */
function usedHues(): number[] {
  const hues: number[] = [];
  for (const e of allEntries()) {
    const h = hexToHue(e.def.color);
    if (h !== null) hues.push(h);
  }
  return hues;
}

/**
 * The hue furthest from every hue in use, as a bright saturated hex color.
 * Bosses get a deeper, more saturated tone of the same pick.
 */
export function pickDesignColor(boss = false): string {
  const used = usedHues();
  let bestHue = Math.random() * 360;
  if (used.length) {
    let bestScore = -1;
    // 36 candidates with a random phase so ties don't always land on 0°
    const phase = Math.random() * 10;
    for (let i = 0; i < 36; i++) {
      const h = (phase + i * 10) % 360;
      const score = Math.min(...used.map((u) => hueDistance(h, u)));
      if (score > bestScore) {
        bestScore = score;
        bestHue = h;
      }
    }
  }
  return boss ? hslToHex(bestHue, 0.95, 0.5) : hslToHex(bestHue, 0.9, 0.62);
}
