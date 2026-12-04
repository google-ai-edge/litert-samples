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
import { BUILTIN_ENEMIES } from './builtin-enemies';
import type { DesignBrief, EnemyClass } from '../game/types';
import { CLASS_BUDGET, FEATURE_COST } from './feature-budget';
import { bufferedDefs } from './design-buffer';

// The game, not the model, decides what a new design must do. A small
// on-device model is far better at satisfying a specific brief than at
// inventing one — left to itself it re-derives the roster with new hues.
// Each request draws one entry per menu that this session has not used
// yet (falling back to least-used), and the tuple is stored on the design
// so later requests can list it as taken.

interface MenuEntry {
  id: string;
  /** What the brain must do, in the model's terms. */
  brief: string;
  /** Classes this entry makes sense for (omit = any). */
  classes?: EnemyClass[];
  /** Feature-budget cost of what the entry asks for (0 = free steering/timing). */
  cost?: number;
}

const MOVEMENT_MENU: MenuEntry[] = [
  { id: 'orbit', brief: 'ORBIT: circle the player at a fixed radius, reversing direction every few seconds' },
  { id: 'lurk-dash', brief: 'LURK-DASH: hang back near the arena edge, then api.dash straight at the player and retreat', cost: FEATURE_COST.dash },
  { id: 'strafe-band', brief: 'STRAFE BAND: hold a distance band from the player and strafe sideways along it' },
  { id: 'ambush', brief: 'AMBUSH: sit almost still until the player is within 260px, then charge at full speed' },
  { id: 'spiral', brief: 'SPIRAL: approach on a tightening spiral (tangent + a small inward pull)' },
  { id: 'retreat-hurt', brief: 'RETREAT WHEN HURT: approach while hp is high; below 50% hp flee to the far side of the arena' },
  { id: 'escort', brief: 'ESCORT: fly in formation beside the nearest ally from s.allies; charge only when no ally is near' },
  { id: 'zigzag', brief: 'ZIGZAG: advance in hard 90-degree switchbacks, changing direction on a timer' },
  { id: 'bounce', brief: 'BOUNCE: fly in a straight line and reflect off arena walls like a billiard ball, never steering toward the player' },
  { id: 'blink', brief: 'BLINK: every few seconds api.blink to a point beside the player, then drift away', cost: FEATURE_COST.blink },
  { id: 'cross-arena', brief: 'CROSS: pick a point on the opposite wall, cross the arena through the player, repeat' },
  { id: 'drift-wander', brief: 'WANDER: drift on random headings, turning toward the player only when the player faces away' },
  { id: 'swarm', brief: 'SWARM: flock with its own kind (boids, kin) and gather in the middle; once kin>4 are near, the whole pack attacks as one wave', classes: ['tiny', 'small'] },
  { id: 'charge-lunge', brief: 'CHARGE-LUNGE: hold a band from the player, charge up (enter charge), then dash at the player once charged — a ~450 px lunge', cost: FEATURE_COST.dash },
  { id: 'escape-blink', brief: 'ESCAPE BLINK: press the player, and blink away the moment a bullet comes close (threatened); return after a beat', cost: FEATURE_COST.blink },
  { id: 'wall-runner', brief: 'WALL RUNNER: fly along the arena walls (bounce), cutting inward at the player only when unwatched' },
];

const ATTACK_MENU: MenuEntry[] = [
  { id: 'none', brief: 'no shooting (attackCooldown 0) — pressure comes from movement alone', cost: 0 },
  { id: 'aimed', brief: 'AIMED: single shots straight at the player', cost: FEATURE_COST.fire },
  { id: 'lead', brief: 'LEAD: predictive shots aimed where the player will be (api.aimAtPlayer(bulletSpeed))', cost: FEATURE_COST.fire },
  { id: 'ring', brief: 'RING: a full ring of bullets in every direction', cost: FEATURE_COST.fire },
  { id: 'spiral', brief: 'SPIRAL: one shot per volley at an angle that advances every tick, sweeping the arena', cost: FEATURE_COST.fire },
  { id: 'burst', brief: 'BURST: a 3-shot fan, then a long pause', cost: FEATURE_COST.fire },
  { id: 'panic', brief: 'PANIC FIRE: never shoots until hp drops below half, then fires a ring every volley', cost: FEATURE_COST.fire },
  { id: 'backshot', brief: 'BACKSHOT: fires away from the player while retreating, dropping bullets in its wake', cost: FEATURE_COST.fire },
  { id: 'mine', brief: 'MINES: drop slow bullets (bulletSpeed 80, fire aimed) that linger where the player will pass', cost: FEATURE_COST.fire },
  { id: 'turrets', brief: 'TURRETS: no fire of its own — its shooting parts fire via api.shootFrom (free); use turrets(s) from /lib/aim.js', classes: ['large', 'boss'], cost: 0 },
  { id: 'charged-burst', brief: 'CHARGED BURST: charge up (enter charge ~1.5 s) while keeping distance, then release one long burst (fire burst count 6) and back off', cost: FEATURE_COST.fire },
  { id: 'heavy', brief: 'HEAVY SHOT: charge up, then fire one heavy shot (fire heavy) that point defense must zap three times; slow, deliberate', cost: FEATURE_COST.fire, classes: ['medium', 'large', 'boss'] },
  { id: 'fan-close', brief: 'CLOSE FAN: no fire at range; inside 200 px a wide 5-shot fan every volley', cost: FEATURE_COST.fire },
];

const GIMMICK_MENU: MenuEntry[] = [
  { id: 'dodge', brief: 'DODGE: sidestep incoming bullets from s.threats' },
  { id: 'enrage', brief: 'ENRAGE: move and fire faster as hp drops' },
  { id: 'shield-pulse', brief: 'SHIELD PULSE: api.shield for a moment whenever a threat is close', cost: FEATURE_COST.shield },
  { id: 'summon', brief: 'SUMMON: api.spawn a lower-class ally every few seconds while alive', cost: FEATURE_COST.summon },
  { id: 'ring-death', brief: 'RING ON DEATH: set deathEffect "ring" — a bullet ring when destroyed', cost: FEATURE_COST.death },
  { id: 'phase', brief: 'PHASES: alternate a calm phase and an aggressive phase on a timer, changing both movement and fire' },
  { id: 'coward', brief: 'COWARD: flee when the player looks at it (player angle toward it), attack from behind' },
  { id: 'facing-freeze', brief: 'FREEZE: stop dead whenever the player is facing it (watched); move only while unwatched' },
  { id: 'pack-courage', brief: 'PACK COURAGE: timid alone (keep distance) but bold once kin>2 are near (close in); count its own kind' },
  { id: 'charged-shield', brief: 'CHARGED SHIELD: charge up, then raise a long shield (charged shields last twice as long) and advance behind it', cost: FEATURE_COST.shield },
  { id: 'low-hull-hunter', brief: 'HUNTER: hang back while the player hull is high; when playerHp is below half, close in relentlessly' },
  { id: 'none', brief: 'no gimmick — do the movement and attack cleanly' },
];

const MENUS: Record<keyof DesignBrief, MenuEntry[]> = {
  movement: MOVEMENT_MENU,
  attack: ATTACK_MENU,
  gimmick: GIMMICK_MENU,
};

/** Every brief used this session (catalog designs + the roster's implicit ones). */
function usedBriefs(): DesignBrief[] {
  const out: DesignBrief[] = [];
  for (const def of BUILTIN_ENEMIES) if (def.brief) out.push(def.brief);
  for (const e of allEntries()) if (e.def.brief) out.push(e.def.brief);
  for (const d of bufferedDefs()) if (d.brief) out.push(d.brief);
  return out;
}

function pick(key: keyof DesignBrief, cls: EnemyClass | undefined, used: DesignBrief[], budget: number): MenuEntry {
  const menu = MENUS[key].filter((m) => (!m.classes || !cls || m.classes.includes(cls)) && (m.cost ?? 0) <= budget);
  const counts = new Map<string, number>();
  for (const b of used) counts.set(b[key], (counts.get(b[key]) ?? 0) + 1);
  const least = Math.min(...menu.map((m) => counts.get(m.id) ?? 0));
  const pool = menu.filter((m) => (counts.get(m.id) ?? 0) === least);
  return pool[Math.floor(Math.random() * pool.length)]!;
}

/**
 * Draw a fresh brief within the class's feature budget: the least-used
 * affordable entry of each menu, ties broken at random. Large and boss
 * bodies pay for their parts first; the attack is drawn before the
 * movement and gimmick so a fire-heavy brief spends its budget there.
 */
export function drawBrief(cls: EnemyClass | undefined): DesignBrief {
  const used = usedBriefs();
  const klass: EnemyClass = cls ?? 'medium';
  let budget = CLASS_BUDGET[klass] - (klass === 'large' || klass === 'boss' ? FEATURE_COST.parts : 0);
  const attack = pick('attack', cls, used, budget);
  budget -= attack.cost ?? 0;
  const movement = pick('movement', cls, used, budget);
  budget -= movement.cost ?? 0;
  const gimmick = pick('gimmick', cls, used, budget);
  const brief: DesignBrief = { movement: movement.id, attack: attack.id, gimmick: gimmick.id };
  // never hand out an exact tuple twice in a session
  if (used.some((u) => sameBrief(u, brief))) brief.gimmick = pick('gimmick', cls, [...used, brief], budget).id;
  return brief;
}

function sameBrief(a: DesignBrief, b: DesignBrief): boolean {
  return a.movement === b.movement && a.attack === b.attack && a.gimmick === b.gimmick;
}

function entryText(key: keyof DesignBrief, id: string): string {
  return MENUS[key].find((m) => m.id === id)?.brief ?? id;
}

/** The brief as prompt text: what the design must do. */
export function briefText(b: DesignBrief): string {
  return [
    'DESIGN BRIEF (required — the brain must visibly do all three):',
    `- movement: ${entryText('movement', b.movement)}`,
    `- attack: ${entryText('attack', b.attack)}`,
    `- gimmick: ${entryText('gimmick', b.gimmick)}`,
  ].join('\n');
}

/** One-line summary of a brief for catalog listings. */
export function briefSummary(b: DesignBrief): string {
  return `${b.movement} / ${b.attack} / ${b.gimmick}`;
}
