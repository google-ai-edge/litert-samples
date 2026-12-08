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

import type { LlmEnemyDef } from '../game/types';
import bastionSrc from './enemies/bastion.js?raw';
import shardSrc from './enemies/shard.js?raw';
import overseerSrc from './enemies/overseer.js?raw';
import bastionBundle from './enemies/bastion.js?brain';
import shardBundle from './enemies/shard.js?brain';
import overseerBundle from './enemies/overseer.js?brain';

// Hand-built composite enemies (large + boss classes) whose brains live as
// real ES modules in ./enemies/*.js. They run through the same sandbox as
// every other brain, and their bodies are declared the same way the LLM
// declares its own: named parts mounted on the core's edges (composite.ts
// resolves them). Engine-side behaviors that brains cannot express (the
// splitter's death-split, wave stat scaling, part detachment) stay in the
// main thread.

export const BASTION_DEF: LlmEnemyDef = {
  name: 'BASTION',
  enemyClass: 'large',
  description: 'A composite fortress: elongated pentagon hull with a SHARD turret on each arm tip.',
  sides: 5,
  color: '#9a9aa6',
  radius: 18,
  maxHp: 10,
  speed: 55,
  points: 500,
  attackCooldown: 1.6,
  bulletSpeed: 240,
  irregularity: 0,
  aspect: 1.7,
  aspectSymmetry: 2,
  facing: 'player',
  parts: [
    { ref: 'SHARD', mount: 'tip0' }, // turret on the bow arm...
    { ref: 'SHARD', mount: 'tip1' }, // ...and the stern arm
  ],
  brief: { movement: 'chase', attack: 'aimed', gimmick: 'enrage' },
  code: bastionSrc,
  bundle: bastionBundle,
};

/** A detached square turret — what a composite's square sections become. */
export const SHARD_DEF: LlmEnemyDef = {
  name: 'SHARD',
  enemyClass: 'medium', // fires and dashes (budget 3) — a turret, not fodder
  features: ['fire', 'dash'],
  description: 'A live square turret torn free of a composite body.',
  sides: 4,
  color: '#bdbdc8',
  radius: 9,
  maxHp: 1,
  speed: 150,
  points: 80,
  attackCooldown: 1.2,
  bulletSpeed: 260,
  irregularity: 0,
  brief: { movement: 'orbit', attack: 'aimed', gimmick: 'lurk-dash' },
  code: shardSrc,
  bundle: shardBundle,
};

/**
 * BOSS — a wide, symmetrical war-platform: hexagonal hull with two SHARD
 * hull turrets and a BASTION mounted on each flank (a composite part, so
 * the body nests two levels deep). When the hull dies the flank BASTIONs
 * and the turrets detach as full enemies — a multi-phase fight. The brain
 * finds its turrets through s.parts rather than fixed indices.
 */
export const OVERSEER_DEF: LlmEnemyDef = {
  name: 'OVERSEER',
  enemyClass: 'boss',
  features: ['shield', 'blink'], // its turrets are SHARDs, so their fire is free
  description: 'Colossal war-platform. Twin BASTION flanks detach when the hull fails.',
  sides: 6,
  color: '#d0d0da',
  radius: 30,
  maxHp: 60,
  speed: 45,
  points: 1500,
  attackCooldown: 0.9,
  bulletSpeed: 300,
  irregularity: 0,
  partScale: 1.15,
  parts: [
    { ref: 'BASTION', mount: 0 }, // flank fortress...
    { ref: 'BASTION', mount: 3 }, // ...and its mirror
    { ref: 'SHARD', mount: 1 }, // hull turret
    { ref: 'SHARD', mount: 4 }, // hull turret
  ],
  facing: 'player',
  brief: { movement: 'strafe-band', attack: 'lead', gimmick: 'phase' },
  code: overseerSrc,
  bundle: overseerBundle,
};
