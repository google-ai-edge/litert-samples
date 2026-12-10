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

import { S, up } from './state';
import { burst, floatText } from './fx';
import { sfx } from './audio';
import { randInt, SHIP_LENGTH } from './utils';
import { gamepadConnected } from './gamepad';

export interface UpgradeDef {
  name: string;
  glyph: string;
  max: number;
  color: string;
  desc: (lvl: number) => string;
  apply?: (lvl: number) => void;
}

export const UPG = {
  fire: {
    name: 'OVERCLOCK',
    glyph: '⚡',
    max: 3,
    color: '#ff6b6b',
    desc: (l: number) => `All weapons cycle 20% faster per rank (rank ${l}).`,
  },
  spread: {
    name: 'SPLITTER ARRAY',
    glyph: '≡',
    max: 3,
    color: '#ffd24d',
    desc: (l: number) => `Streams 1 -> 3 -> 4 -> 6: a three-way split, a second center stream, then the half-angles between. Rank ${l}: ${[1, 3, 4, 6][l] ?? 1} streams.`,
  },
  missiles: {
    name: 'SWARM POD',
    glyph: '🚀',
    max: 3,
    color: '#ff9d2d',
    desc: () => 'Homing missiles with self-reloading racks. +ammo & faster reload per rank.',
    apply: () => {
      S.player.missiles = Math.max(S.player.missiles, missileCap());
    },
  },
  laser: {
    name: 'LASER LANCE',
    glyph: '▬',
    max: 3,
    color: '#ff3b3b',
    desc: (l: number) =>
      l === 1
        ? 'Sustained red cutting beam, 6 ship lengths long. Melts everything in line.'
        : l === 2
          ? 'Purple beam: 8 ship lengths, wider, +50% burn ticks.'
          : 'Pink beam: 10 ship lengths, wider still, burns twice as fast.',
  },
  pdefense: {
    name: 'POINT DEFENSE',
    glyph: '⊙',
    max: 2,
    color: '#8ef7ff',
    desc: (l: number) =>
      l === 1
        ? 'Auto-zaps incoming enemy fire near your hull.'
        : 'Intercepts 2 shots at once, longer reach.',
  },
  sentry: {
    name: 'SENTRY DRONE',
    glyph: '⬡',
    max: 3,
    color: '#ffc94d',
    desc: (l: number) =>
      `Autonomous drone orbits you and fires heavy amber bolts. Rank ${l}: ${l} drone${l > 1 ? 's' : ''}.`,
  },
  orbs: {
    name: 'PLASMA ORBS',
    glyph: '◍',
    max: 4,
    color: '#4dffdb',
    desc: (l: number) =>
      `Plasma orbs orbit your ship; each charges up, then hunts down a foe for a 3-damage strike. Rank ${l}: ${l} orb${l > 1 ? 's' : ''}.`,
  },
  chain: {
    name: 'TESLA ROUNDS',
    glyph: '↯',
    max: 2,
    color: '#aaddff',
    desc: (l: number) =>
      l === 1 ? 'Your hits arc lightning to the nearest foe.' : 'Every hit arcs to 2 nearby foes.',
  },
  shrapnel: {
    name: 'SHRAPNEL CORE',
    glyph: '✳',
    max: 2,
    color: '#dbe6f5',
    desc: (l: number) => `Slain foes burst into ${l >= 2 ? 8 : 5} ricocheting fragments.`,
  },
  nova: {
    name: 'NOVA PULSE',
    glyph: '◎',
    max: 2,
    color: '#9ff7ff',
    desc: (l: number) =>
      `Shockwave every ${l >= 2 ? 4.5 : 6}s — damages, knocks back and erases bullets.`,
  },
  hull: {
    name: 'HULL PLATING',
    glyph: '✚',
    max: 3,
    color: '#5cff8f',
    desc: () => '+1 max hull, patched immediately.',
    apply: () => {
      S.player.maxHp = Math.min(6, S.player.maxHp + 1);
      S.player.hp = Math.min(S.player.maxHp, S.player.hp + 1);
    },
  },
  regen: {
    name: 'NANOREPAIR',
    glyph: '♻',
    max: 2,
    color: '#5cff8f',
    desc: (l: number) => `Nanobots patch 1 hull every ${l >= 2 ? 11 : 18}s.`,
  },
  aegis: {
    name: 'AEGIS FIELD',
    glyph: '◈',
    max: 2,
    color: '#4dc4ff',
    desc: (l: number) => `Energy shield reforms ${l >= 2 ? 5 : 8}s after breaking.`,
    apply: () => {
      S.player.shieldTimer = shieldTime() * 0.4;
    },
  },
  magnet: {
    name: 'TRACTOR BEAM',
    glyph: '⊛',
    max: 2,
    color: '#ffd24d',
    desc: (l: number) => `Pickups fly to you from ${l >= 2 ? 'very' : 'much'} further away.`,
  },
  dash: {
    name: 'PHASE DASH',
    glyph: '»',
    max: 2,
    color: '#19e6ff',
    desc: (l: number) =>
      l === 1 ? 'Press SHIFT to phase-dash with brief invulnerability.' : 'Your dash leaves a scorching wake: everything along its path takes damage.',
  },
  secondwind: {
    name: 'PHOENIX CORE',
    glyph: '✵',
    max: 1,
    color: '#ff9d2d',
    desc: () => 'Cheat death once per run — revive in a firestorm.',
  },
  overdrive: {
    name: 'KILL DRIVE',
    glyph: '▲',
    max: 1,
    color: '#ff2d6f',
    desc: () => 'At combo x3+, weapons enter a frantic overdrive surge.',
  },
} satisfies Record<string, UpgradeDef>;

export type UpgradeId = keyof typeof UPG;

/** Score at which unlock `i` (0-based) is earned. */
function thresholdAt(i: number): number {
  // quadratic base + small exponential falloff: each unlock costs
  // progressively more score at an increasing rate
  return Math.round(((1000 * (i + 1) * (i + 4)) / 2) * Math.pow(1.1, i));
}

export function nextThreshold(): number {
  return thresholdAt(S.upgradeIdx);
}

/** Score the last unlock was earned at (0 before the first) — the HUD bar's floor. */
export function prevThreshold(): number {
  return S.upgradeIdx > 0 ? thresholdAt(S.upgradeIdx - 1) : 0;
}

/** Unclaimed upgrade ranks left across the whole roster. */
export function upgradesRemaining(): number {
  return (Object.keys(UPG) as UpgradeId[]).reduce(
    (sum, id) => sum + Math.max(0, UPG[id].max - up(id)),
    0,
  );
}
export function missileCap(): number {
  // a flat rack: 5, plus 5 per SWARM POD rank — the same cap whether ammo
  // came from the rack's own reload or a MISSILE AMMO pickup
  return 5 + 5 * up('missiles');
}
export function shieldTime(): number {
  return up('aegis') >= 2 ? 5 : 8;
}

const LASER_RED = '#ff3b3b';
const LASER_PURPLE = '#a64dff';
const LASER_PINK = '#ff5cc8';

/** Beam reach: 6 ship lengths at rank 1, 8 at rank 2. */
export function laserLength(): number {
  return ([0, 6, 8, 10][up('laser')] ?? 6) * SHIP_LENGTH;
}

/** Beam (and spark) color: red at rank 1, purple at rank 2, pink at rank 3. */
export function laserColor(): string {
  const l = up('laser');
  return l >= 3 ? LASER_PINK : l >= 2 ? LASER_PURPLE : LASER_RED;
}

export function openUpgrade(): void {
  const avail = (Object.keys(UPG) as UpgradeId[]).filter((id) => up(id) < UPG[id].max);
  if (!avail.length) {
    S.score += 1000;
    floatText(S.W / 2, S.H * 0.4, 'FULLY UPGRADED  +1000', '#ffd24d', 22, 1.8);
    return;
  }
  for (let i = avail.length - 1; i > 0; i--) {
    const j = randInt(0, i);
    [avail[i], avail[j]] = [avail[j]!, avail[i]!];
  }
  S.choices = avail.slice(0, 3);
  // pad players get a focused card straight away so A works without a nudge
  S.upgradeSel = gamepadConnected() ? 0 : -1;
  S.state = 'upgrade';
  sfx.upgradeOpen();
}

export function pickUpgrade(i: number): void {
  const id = S.choices[i] as UpgradeId | undefined;
  if (!id) return;
  const rank = (S.owned[id] || 0) + 1;
  S.owned[id] = rank;
  const def: UpgradeDef = UPG[id];
  if (def.apply) def.apply(rank);
  sfx.upgradePick();
  floatText(S.player.x, S.player.y - 46, def.name + '!', def.color, 18, 1.5);
  burst(S.player.x, S.player.y, def.color, 24, 300, 3.5, 0.6);
  S.choices = [];
  S.cardRects = [];
  S.upgradeSel = -1;
  S.state = 'playing';
  S.player.invuln = Math.max(S.player.invuln, 1.2);
  // every unlock queued during the round is spent now, one picker after another
  if (S.pendingUnlocks > 0 && upgradesRemaining() > 0) {
    S.pendingUnlocks--;
    openUpgrade();
  }
}
