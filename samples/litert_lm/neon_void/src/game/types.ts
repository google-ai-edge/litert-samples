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

import type { Collider } from './collide';
import type { SnakeChain } from './snake';
export type GamePhase = 'menu' | 'playing' | 'paused' | 'upgrade' | 'gameover' | 'debug';
export type LlmLoadPhase = 'idle' | 'checking' | 'downloading' | 'cached' | 'loading' | 'prefilling' | 'ready' | 'error';
export type WavePhase = 'break' | 'spawning' | 'clearing';
export type EnemyType = 'chaser' | 'mini' | 'swarm' | 'splitter' | 'shooter' | 'weaver' | 'llm';
// 'llm' marks director-made designs on Enemy.type (spawnWorkerEnemy); it is never queued.
export type PowerupType = 'TRIPLE' | 'RAPID' | 'SHIELD' | 'MISSILE' | 'HEALTH';

export interface Player {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  angle: number;
  hp: number;
  maxHp: number;
  invuln: number;
  fireCd: number;
  triple: number;
  rapid: number;
  shield: boolean;
  shieldTimer: number;
  missiles: number;
  missileCd: number;
  missileRegenT: number;
  alive: boolean;
  thrusting: boolean;
}

export interface Enemy {
  type: EnemyType;
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  hp: number;
  maxHp: number;
  speed: number;
  points: number;
  color: string;
  sides: number;
  rot: number;
  dead: boolean;
  orbCd: number;
  llm?: LlmEnemyRuntime | undefined;
}

export interface Bullet {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  r: number;
  frag?: boolean;
  owner?: Enemy | undefined;
  /** Distance from position (the streak's back) to its damaging front tip. */
  front?: number | undefined;
  /** Passes through enemies (sentry bolts); `hit` remembers who it has already damaged. */
  pierce?: boolean | undefined;
  hit?: Enemy[] | undefined;
  /** Enemy heavy shot: bigger, slower, and point defense needs `hp` zaps to clear it. */
  heavy?: boolean | undefined;
  hp?: number | undefined;
  dead: boolean;
}

export interface Missile {
  x: number;
  y: number;
  angle: number;
  speed: number;
  vx: number;
  vy: number;
  target: Enemy | null;
  life: number;
  r: number;
  dead: boolean;
}

export interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
  color: string;
  s: number;
  drag: number;
  dead?: boolean;
}

export interface Powerup {
  x: number;
  y: number;
  type: PowerupType;
  life: number;
  phase: number;
  dead: boolean;
}

export interface Floater {
  x: number;
  y: number;
  txt: string;
  color: string;
  size: number;
  life: number;
  maxLife: number;
}

export interface Nova {
  x: number;
  y: number;
  R: number;
  life: number;
  maxLife: number;
  color: string;
}

export interface Lightning {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  life: number;
  maxLife: number;
}

export interface RunStats {
  waveDamage: number;
  waveKills: number;
  waveStart: number;
  lastRoundDps: number;
  lastRoundKills: number;
}

export interface WaveBanner {
  text: string;
  life: number;
  maxLife: number;
}

export interface CardRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export type EnemyClass = 'tiny' | 'small' | 'medium' | 'large' | 'boss';

/** What a generated design was asked to do: one id from each brief menu. */
export interface DesignBrief {
  movement: string;
  attack: string;
  gimmick: string;
}

/** How a body orients itself: spin slowly, face the player, or face its heading. */
export type Facing = 'spin' | 'player' | 'heading';

/** Engine-side effect when the body is destroyed (brains are gone by then). */
export type DeathEffect = 'none' | 'ring';

/**
 * A part of a composite body as the LLM (or the roster) declares it: an
 * existing design glued onto one edge of the core polygon, or all edges.
 */
export interface EnemyPart {
  /** Name of a roster or catalog design (never a boss). */
  ref: string;
  /**
   * Where on the parent it sits: edge index 0..sides-1 (replicated by the
   * parent's symmetry), 'all' for every edge, or 'tipK' for arm tip K when
   * the parent has arms (aspect > 1).
   */
  mount: number | 'all' | string;
  /**
   * Children glued onto THIS part's edges: the referenced design becomes a
   * hub carrying them (a nested composite built from an existing design).
   */
  parts?: EnemyPart[] | undefined;
}

/**
 * One resolved shape of a composite body (see composite.ts). Index 0 is the
 * core; depth 1 = a mounted part that detaches on death; depth 2+ = a shape
 * belonging to a nested composite part (rides along with it).
 */
export interface EnemySection {
  dx: number;
  dy: number;
  /** Extra rotation so nested parts face outward from their mount. */
  rot: number;
  sides: number;
  r: number;
  color: string;
  spikes: number;
  aspect: number;
  aspectSymmetry: number;
  /** The design's own deformation (per-vertex radius multipliers), so a mounted part keeps its silhouette. */
  vertexScales?: number[] | undefined;
  /** Vertex offset in the section frame (shape.ts noseOffset). */
  offset?: number | undefined;
  /** Name of the design this section was built from ('' for the core). */
  ref: string;
  depth: number;
  /** The design that breaks off here when the body dies (depth-1 parts only). */
  detach?: LlmEnemyDef | undefined;
}

export interface LlmEnemyDef {
  name: string;
  builtinType?: EnemyType | undefined;
  enemyClass?: EnemyClass | undefined;
  description: string;
  sides: number;
  color: string;
  radius: number;
  maxHp: number;
  speed: number;
  points: number;
  attackCooldown: number;
  bulletSpeed: number;
  /** 0 = regular polygon, 1 = wildly lopsided vertices (default 0.25). */
  irregularity?: number | undefined;
  /** Stellated edges: 0 = clean polygon edges, 1 = long spikes on every edge. */
  spikes?: number | undefined;
  /** Arm length as a multiple of radius: 1 = plain polygon, up to 3 (default 1). */
  aspect?: number | undefined;
  /** Number of arms the aspect stretches into: 2 = elongated, 1 = teardrop, 3+ = star (default 2). */
  aspectSymmetry?: number | undefined;
  /** Orientation: 'spin' (default), 'player' (nose tracks the player), 'heading' (nose follows velocity). */
  facing?: Facing | undefined;
  /** What leads on the nose axis: 'corner' (vertex 0, default) or 'edge' (edge 0's midpoint — its spike, when stellated). */
  nose?: 'corner' | 'edge' | undefined;
  /** HP economy: multiplier on the class's engine-computed hp, 0.5-1.5 (director designs). */
  toughness?: number | undefined;
  /** Per-design outline deformation (one draw at design time, shared by every instance). */
  vertexScales?: number[] | undefined;
  /** FST style: the validated behavior program the brain was compiled from. */
  program?: unknown;
  /** The 10-wave set this design was made for (themes.ts); spawn pools favor the current set. */
  themeSet?: number | undefined;
  /** Asked for by the player in the director panel: no class window, budget, hp economy or wave scaling. */
  custom?: boolean | undefined;
  /** Declared api verbs (feature budget): fire, dash, blink, shield, summon. */
  features?: Array<'fire' | 'dash' | 'blink' | 'shield' | 'summon'> | undefined;
  /** Rotational symmetry of the pattern/body: 1 = as drawn, 2-5 = replicated N-fold. */
  symmetry?: number | undefined;
  /** Mirror symmetry across the nose axis: the irregular outline and single mounts are reflected. */
  mirror?: boolean | undefined;
  /** Projectile radius override, px (default 5). */
  bulletSize?: number | undefined;
  /** Composite body: named designs mounted on the core's edges. */
  parts?: EnemyPart[] | undefined;
  /** Snake body (large/boss): this design is the head; `pattern` designs repeat behind it, `length` segments long. */
  snake?: SnakeSpec | undefined;
  /** Scale applied to mounted parts and the core when resolving (bosses > 1). */
  partScale?: number | undefined;
  /** The brief this design was generated against (engine-assigned). */
  brief?: DesignBrief | undefined;
  /** Engine-side death effect: a bullet ring. (Releasing enemies is a composite body's job — what a body releases, it carries.) */
  deathEffect?: DeathEffect | undefined;
  /** Transient: blob URL of the bundled brain (file-based designs). */
  bundleUrl?: string | undefined;
  /** Build-time bundle text (roster brains that import /lib helpers). */
  bundle?: string | undefined;
  code: string;
}

export type LlmCommand =
  | { c: 'acc'; ax: number; ay: number }
  | { c: 'vel'; vx: number; vy: number }
  | { c: 'shoot'; angle: number; speed?: number }
  | { c: 'shootFrom'; idx: number; angle: number; speed?: number }
  | { c: 'shootHeavy'; angle: number; speed?: number }
  | { c: 'burst'; angle: number; count: number; speed?: number }
  | { c: 'charge'; seconds: number }
  | { c: 'dash'; angle: number; power: number }
  | { c: 'blink'; x: number; y: number }
  | { c: 'shield'; seconds: number }
  | { c: 'spawn'; name: string }
  | { c: 'fireRate'; seconds: number };

/** Movement fingerprint from the dry-run sim (used by the similarity gate). */
export interface SimFingerprint {
  /** Net displacement over path length: 1 = straight line, ~0 = orbiting/jittering. */
  straightness: number;
  /** Mean distance to the scripted target over the run. */
  meanDist: number;
  /** Mean heading change per step, radians. */
  turning: number;
  shots: number;
  /** Ability verbs used (dash/blink/shield/spawn), total. */
  abilities: number;
}

/** Another enemy as seen by a brain (nearest few, for formations and escorts). */
export interface LlmAllyView {
  x: number;
  y: number;
  vx: number;
  vy: number;
  name: string;
  r: number;
}

export interface LlmTickState {
  x: number;
  y: number;
  vx: number;
  vy: number;
  hp: number;
  maxHp: number;
  age: number;
  time: number;
  wave: number;
  canShoot: boolean;
  player: { x: number; y: number; vx: number; vy: number; hp: number; maxHp: number; alive: boolean };
  arena: { w: number; h: number };
  threats: Array<{ x: number; y: number; vx: number; vy: number }>;
  /** This body's design name (allies carry theirs, so a brain can pick out its own kind). */
  name: string;
  /** Up to 6 nearest other enemies within 400 px. */
  allies: LlmAllyView[];
  /** How many other enemies are within 400 px (not capped), and how many of those are the same design. */
  nearby: number;
  kin: number;
  /** Damage this instance absorbed since the previous tick. */
  hitsTaken: number;
  /** Ability readiness: engine cooldowns for the api verbs. */
  canDash: boolean;
  canBlink: boolean;
  canShield: boolean;
  canSpawn: boolean;
  /** api.charge progress: 0 idle, rising while charging, 1 = charged and waiting to be spent. */
  charge: number;
  /** Player facing angle (radians) — for "attack from behind" logic. */
  playerAngle: number;
  /** Composite sections in body-local coordinates (index for api.shootFrom). */
  parts: Array<{ i: number; dx: number; dy: number; sides: number; r: number; ref: string; fires: boolean }>;
  stats: { dps: number; kills: number };
  avgSpawnHp: number;
  upgradeCount: number;
}

export interface SnakeSpec {
  pattern: string[];
  length: number;
}

export interface LlmEnemyRuntime {
  worker: Worker;
  /** Snake head: the segments it tows (snake.ts). */
  chain?: SnakeChain | undefined;
  /** Snake segment: the head it follows while attached. */
  link?: { head: Enemy; index: number } | undefined;
  def: LlmEnemyDef;
  cmds: LlmCommand[];
  /** Per-vertex radius multipliers for non-regular silhouettes. */
  vertexScales: number[];
  /** Resolved composite sections (null for plain bodies). */
  sections: EnemySection[] | null;
  /** Collision polygons of the drawn silhouette, one per section (collide.ts). */
  colliders: Collider[];
  /** Furthest drawn point from the center (spikes, arms and every section included). */
  extent: number;
  /** Seconds alive while the player was firing (survival stats). */
  fireTime: number;
  /** Seconds spent hugging a wall or running away from the player (benching metrics). */
  evasiveTime: number;
  /** Decaying knockback velocity from ram bounces (ignores speed clamp). */
  kbx: number;
  kby: number;
  ready: boolean;
  lastAck: number;
  lastTickSent: number;
  bornPerf: number;
  bornAt: number;
  shootTimer: number;
  recorded: boolean;
  /** Ability state: dash burst velocity (ignores the speed clamp, decays at dashDecay). */
  dvx: number;
  dvy: number;
  dashDecay: number;
  /** Seconds of afterimage trail left on a charged dash. */
  dashTrail: number;
  dashCd: number;
  blinkCd: number;
  shieldCd: number;
  /** Game time until which player fire is absorbed. */
  shieldUntil: number;
  /** Summoning bank, in seconds of summon time: a spawn costs its class's cooldown; time not spent summoning is saved up (to SPAWN_BANK_MAX_S). */
  spawnBank: number;
  /** The body that summoned this one (api.spawn), for the live-minion cap. */
  summoner: Enemy | null;
  /** Damage taken since the last tick was sent. */
  hitsSinceTick: number;
  /** Pending blink: wind-up telegraph, then the jump lands at blinkAt (after blinkWindup seconds). */
  blinkAt: number;
  blinkWindup: number;
  blinkTo: { x: number; y: number } | null;
  /** api.charge: when it began and completes (0 = idle); `charged` once complete until spent. */
  chargeStart: number;
  chargeUntil: number;
  charged: boolean;
  /** When the charge completed; unspent it dissipates after CHARGE_HOLD_S. */
  chargedAt: number;
  /** Fire tokens banked by charging, on top of the class cap. */
  fireBank: number;
  /** A burst in progress: shots still to fire along `angle`, next due at `next`. */
  burst: { angle: number; left: number; next: number; speed: number | undefined } | null;
  /** Brain-chosen volley cooldown (api.setFireRate), null = the design's attackCooldown. */
  fireCooldown: number | null;
  /** Undeclared verbs the brain tried (logged once each). */
  blockedVerbs: Set<string>;
  /** Fire-rate token bucket: bullets available now (refills at the class cap per second). */
  fireTokens: number;
  /** Seconds the body has been (nearly) stationary — drives the edge-idle drift. */
  idleTime: number;
  /** Whether the edge-idle drift has been logged for this instance. */
  driftLogged: boolean;
}
