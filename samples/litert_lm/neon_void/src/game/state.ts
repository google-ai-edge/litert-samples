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

import type {
  Bullet,
  CardRect,
  Enemy,
  EnemyType,
  Floater,
  GamePhase,
  Lightning,
  LlmLoadPhase,
  Missile,
  Nova,
  Particle,
  Player,
  Powerup,
  RunStats,
  WaveBanner,
  WavePhase,
} from './types';

export interface GameState {
  state: GamePhase;
  W: number;
  H: number;
  time: number;
  score: number;
  high: number;
  newBest: boolean;
  gameOverAt: number;
  wave: number;
  spawnQueue: EnemyType[];
  spawnTimer: number;
  wavePhase: WavePhase;
  breakTimer: number;
  shake: number;
  redFlash: number;
  reticleKick: number;
  combo: number;
  comboTimer: number;
  multiplier: number;
  enemies: Enemy[];
  bullets: Bullet[];
  eBullets: Bullet[];
  particles: Particle[];
  powerups: Powerup[];
  floaters: Floater[];
  missiles: Missile[];
  waveBanner: WaveBanner | null;
  owned: Record<string, number>;
  upgradeIdx: number;
  choices: string[];
  cardRects: CardRect[];
  upgradeSel: number; // card focused by gamepad, -1 = none (mouse hover)
  turretAngle: number;
  turretFire: number[];
  turretAim: number[];
  orbAngle: number;
  turretBullets: Bullet[];
  novas: Nova[];
  lightningFx: Lightning[];
  chainCd: number;
  novaTimer: number;
  pdTimer: number;
  regenTimer: number;
  overdrive: number;
  dashCd: number;
  secondWindUsed: boolean;
  laserActive: boolean;
  laserTick: number;
  bestiaryIndex: number;
  /** Title screen: has the player picked the director model yet? Nothing loads before that. */
  modelChosen: boolean;
  /** Title screen model chooser: keyboard/gamepad focus (-1 = none; hover only) and the drawn button rects. */
  modelSel: number;
  modelRects: CardRect[];
  debugReturn: GamePhase;
  pendingUnlocks: number;
  stats: RunStats;
  llmPhase: LlmLoadPhase;
  llmLoaded: number;
  llmTotal: number;
  llmMessage: string;
  keys: Record<string, boolean>;
  mouse: { x: number; y: number; down: boolean };
  player: Player;
}

let storedHigh = 0;
try {
  storedHigh = Number(localStorage.getItem('neonvoid_high')) || 0;
} catch {
  storedHigh = 0;
}

export function newPlayer(w: number, h: number): Player {
  return {
    x: w / 2,
    y: h / 2,
    vx: 0,
    vy: 0,
    r: 12,
    angle: 0,
    hp: 3,
    maxHp: 3,
    invuln: 2,
    fireCd: 0,
    triple: 0,
    rapid: 0,
    shield: false,
    shieldTimer: 0,
    missiles: 0,
    missileCd: 0,
    missileRegenT: 0,
    alive: true,
    thrusting: false,
  };
}

export const S: GameState = {
  state: 'menu',
  W: 0,
  H: 0,
  time: 0,
  score: 0,
  high: storedHigh,
  newBest: false,
  gameOverAt: 0,
  wave: 0,
  spawnQueue: [],
  spawnTimer: 0,
  wavePhase: 'break',
  breakTimer: 1,
  shake: 0,
  redFlash: 0,
  reticleKick: 0,
  combo: 0,
  comboTimer: 0,
  multiplier: 1,
  enemies: [],
  bullets: [],
  eBullets: [],
  particles: [],
  powerups: [],
  floaters: [],
  missiles: [],
  waveBanner: null,
  owned: {},
  upgradeIdx: 0,
  choices: [],
  cardRects: [],
  upgradeSel: -1,
  turretAngle: 0,
  turretFire: [],
  turretAim: [],
  orbAngle: 0,
  turretBullets: [],
  novas: [],
  lightningFx: [],
  chainCd: 0,
  novaTimer: 0,
  pdTimer: 0,
  regenTimer: 0,
  overdrive: 0,
  dashCd: 0,
  secondWindUsed: false,
  laserActive: false,
  laserTick: 0,
  bestiaryIndex: 0,
  modelChosen: false,
  modelSel: -1,
  modelRects: [],
  debugReturn: 'playing',
  pendingUnlocks: 0,
  stats: {
    waveDamage: 0,
    waveKills: 0,
    waveStart: 0,
    lastRoundDps: 0,
    lastRoundKills: 0,
  },
  llmPhase: 'idle',
  llmLoaded: 0,
  llmTotal: 0,
  llmMessage: '',
  keys: {},
  mouse: { x: window.innerWidth / 2, y: window.innerHeight / 2, down: false },
  player: newPlayer(window.innerWidth, window.innerHeight),
};

/** Upgrade rank lookup — `owned.x | 0` in the original single-file version. */
export const up = (id: string): number => S.owned[id] || 0;
