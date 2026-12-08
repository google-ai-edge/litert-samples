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

import type { EnemyType, LlmEnemyDef } from '../game/types';
import chaserSrc from './enemies/chaser.js?raw';
import splitterSrc from './enemies/splitter.js?raw';
import miniSrc from './enemies/mini.js?raw';
import shooterSrc from './enemies/shooter.js?raw';
import weaverSrc from './enemies/weaver.js?raw';
import chaserBundle from './enemies/chaser.js?brain';
import splitterBundle from './enemies/splitter.js?brain';
import miniBundle from './enemies/mini.js?brain';
import shooterBundle from './enemies/shooter.js?brain';
import weaverBundle from './enemies/weaver.js?brain';
import phaserSrc from './enemies/phaser.js?raw';
import phaserBundle from './enemies/phaser.js?brain';
import swarmSrc from './enemies/swarm.js?raw';
import swarmBundle from './enemies/swarm.js?brain';
import wyrmSrc from './enemies/wyrm.js?raw';
import wyrmBundle from './enemies/wyrm.js?brain';

// The curated starting roster: five worker-brained enemies whose brains live
// as real ES modules in ./enemies/*.js, identical in format to what the LLM
// writes. Each one demonstrates a different technique (see its header) so
// the few-shot roster spans the design space instead of repeating one idea.
// ?raw seeds the virtual filesystem; ?brain is the same file bundled with
// its /lib imports for the worker. They run through the same sandbox as
// every other brain.
// Greyscale palette: the originals read as "old tech" so LLM-designed
// newcomers (engine-assigned hues) pop on screen. The hand-built
// composites (composite-enemy.ts) are greyscale for the same reason.
// Engine-side behaviors that brains cannot express (the splitter's
// death-split, wave stat scaling) stay in the main thread.

export const BUILTIN_ENEMIES: LlmEnemyDef[] = [
  {
    name: 'CHASER',
    builtinType: 'chaser',
    enemyClass: 'small',
    description: 'Relentless hunter. Wobbles as it closes in and detonates on contact.',
    sides: 3,
    color: '#e8e8ee',
    radius: 13,
    maxHp: 1,
    speed: 120,
    points: 100,
    attackCooldown: 0,
    bulletSpeed: 200,
    irregularity: 0,
    aspect: 1.6,
    aspectSymmetry: 1,
    facing: 'heading',
    brief: { movement: 'chase', attack: 'none', gimmick: 'none' },
    code: chaserSrc,
    bundle: chaserBundle,
  },
  {
    name: 'SPLITTER',
    builtinType: 'splitter',
    enemyClass: 'medium',
    description: 'Slow pentagon tank carrying a MINI on every edge. Shatters into all five.',
    sides: 5,
    color: '#6f6f7c',
    radius: 16,
    maxHp: 3,
    speed: 75,
    points: 250,
    attackCooldown: 0,
    bulletSpeed: 200,
    irregularity: 0,
    parts: [{ ref: 'MINI', mount: 'all' }], // one shard on every edge — the split IS the body
    brief: { movement: 'chase', attack: 'none', gimmick: 'enrage' },
    code: splitterSrc,
    bundle: splitterBundle,
  },
  {
    name: 'MINI',
    builtinType: 'mini',
    enemyClass: 'tiny',
    description: 'A fast, fragile shard — the piece a SPLITTER is built from.',
    sides: 3,
    color: '#c7c7d1',
    radius: 8,
    maxHp: 1,
    speed: 175,
    points: 50,
    attackCooldown: 0,
    bulletSpeed: 200,
    irregularity: 0,
    brief: { movement: 'swarm', attack: 'none', gimmick: 'none' },
    code: miniSrc,
    bundle: miniBundle,
  },
  {
    name: 'SWARM',
    builtinType: 'swarm',
    enemyClass: 'tiny',
    description: 'A shard that gathers with its own kind in the middle, then the whole pack attacks as one wave.',
    sides: 3,
    color: '#d6d6de',
    radius: 7,
    maxHp: 1,
    speed: 160,
    points: 40,
    attackCooldown: 0,
    bulletSpeed: 200,
    irregularity: 0,
    aspect: 1.5,
    aspectSymmetry: 1,
    facing: 'heading',
    brief: { movement: 'swarm', attack: 'none', gimmick: 'none' },
    code: swarmSrc,
    bundle: swarmBundle,
  },
  {
    name: 'SHOOTER',
    builtinType: 'shooter',
    enemyClass: 'medium',
    features: ['fire'],
    description: 'Keeps its distance and snipes magenta bolts.',
    sides: 4,
    color: '#a3a3b0',
    radius: 15,
    maxHp: 2,
    speed: 105,
    points: 200,
    attackCooldown: 1.8,
    bulletSpeed: 300,
    irregularity: 0,
    aspect: 1.5,
    aspectSymmetry: 2,
    facing: 'player',
    brief: { movement: 'strafe-band', attack: 'aimed', gimmick: 'none' },
    code: shooterSrc,
    bundle: shooterBundle,
  },
  {
    name: 'WEAVER',
    builtinType: 'weaver',
    enemyClass: 'medium',
    features: ['fire'],
    description: 'A regular diamond flown point-first; weaves toward you while sidestepping fire.',
    sides: 4,
    color: '#8b8b98',
    radius: 13,
    maxHp: 3,
    speed: 170,
    points: 250,
    attackCooldown: 1.5,
    bulletSpeed: 280,
    irregularity: 0,
    brief: { movement: 'chase', attack: 'aimed', gimmick: 'dodge' },
    facing: 'heading',
    code: weaverSrc,
    bundle: weaverBundle,
  },
  {
    name: 'PHASER',
    enemyClass: 'medium',
    features: ['fire', 'blink'],
    description: 'A restless diamond that blinks to your flank and fires a tight burst.',
    sides: 4,
    color: '#b5b5c2',
    radius: 12,
    maxHp: 2,
    speed: 130,
    points: 220,
    attackCooldown: 1.4,
    bulletSpeed: 300,
    irregularity: 0,
    aspect: 1.4,
    aspectSymmetry: 2,
    facing: 'player',
    brief: { movement: 'blink', attack: 'burst', gimmick: 'none' },
    code: phaserSrc,
    bundle: phaserBundle,
  },
  {
    name: 'WYRM',
    enemyClass: 'large',
    description: 'A serpent: a wedge head towing a chain of MINIs and CHASERs in sweeping curves. Cut a segment and the tail scatters alive.',
    sides: 3,
    color: '#9a9aa6',
    radius: 18,
    maxHp: 8,
    speed: 130,
    points: 400,
    attackCooldown: 0,
    bulletSpeed: 200,
    irregularity: 0,
    aspect: 1.6,
    aspectSymmetry: 1,
    facing: 'heading',
    snake: { pattern: ['MINI', 'MINI', 'CHASER'], length: 18 },
    brief: { movement: 'spiral', attack: 'none', gimmick: 'none' },
    code: wyrmSrc,
    bundle: wyrmBundle,
  },
];

/** The roster snake: stands in for a catalog large snake until the director makes one. */
export const WYRM_DEF = BUILTIN_ENEMIES.find((d) => d.name === 'WYRM')!;

export function builtinDefFor(type: EnemyType): LlmEnemyDef {
  const def = BUILTIN_ENEMIES.find((d) => d.builtinType === type);
  if (!def) throw new Error(`no builtin brain for type ${type}`);
  return def;
}
