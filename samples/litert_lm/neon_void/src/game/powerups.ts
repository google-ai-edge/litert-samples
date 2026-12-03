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

import type { PowerupType } from './types';
import { S } from './state';
import { missileCap } from './upgrades';
import { rand, TAU } from './utils';

export interface PowerupDef {
  c: string;
  label: string;
  name: string;
}

export const PU: Record<PowerupType, PowerupDef> = {
  TRIPLE: { c: '#ffd24d', label: 'T', name: 'TRIPLE SHOT' },
  RAPID: { c: '#ff6b6b', label: 'R', name: 'RAPID FIRE' },
  SHIELD: { c: '#4dc4ff', label: 'S', name: 'SHIELD' },
  MISSILE: { c: '#ff9d2d', label: 'M', name: 'MISSILE AMMO' },
  HEALTH: { c: '#5cff8f', label: 'H', name: '+1 HULL' },
};

export function dropPowerup(x: number, y: number): void {
  if (Math.random() > 0.13) return;
  const r = Math.random();
  let type: PowerupType =
    r < 0.24
      ? 'TRIPLE'
      : r < 0.48
        ? 'RAPID'
        : r < 0.66
          ? 'SHIELD'
          : r < 0.88
            ? 'MISSILE'
            : 'HEALTH';
  if (type === 'HEALTH' && S.player.hp >= S.player.maxHp) type = 'MISSILE';
  S.powerups.push({ x, y, type, life: 11, phase: rand(0, TAU), dead: false });
}

export function applyPowerup(type: PowerupType): void {
  const p = S.player;
  if (type === 'TRIPLE') p.triple = 10;
  else if (type === 'RAPID') p.rapid = 10;
  else if (type === 'SHIELD') {
    p.shield = true;
    p.shieldTimer = 0;
  } else if (type === 'MISSILE') p.missiles = Math.min(missileCap(), p.missiles + 5);
  else if (type === 'HEALTH') p.hp = Math.min(p.maxHp, p.hp + 1);
}
