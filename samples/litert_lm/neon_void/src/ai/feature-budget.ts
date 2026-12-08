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

import type { EnemyClass, EnemyPart, LlmEnemyDef } from '../game/types';
import { defByName, partCandidates } from './roster';
import { SNAKE_COMPOSITE_SHARE, SNAKE_DEFAULT_LENGTH, SNAKE_MAX_LENGTH, SNAKE_MIN_LENGTH } from '../game/snake';

// Feature budgets: what a design of each class is allowed to do. A design
// DECLARES its verbs (features: ["fire", "dash", ...]); carrying parts and
// a death effect are read off the def. Each feature has a cost, each class
// a budget, and the total must fit. The dry run rejects a brain that uses
// an undeclared verb, and the runtime ignores undeclared verbs, so the
// declaration is the contract — it is what makes a "small" small.

export type Feature = 'fire' | 'dash' | 'blink' | 'shield' | 'summon';
export const FEATURES: Feature[] = ['fire', 'dash', 'blink', 'shield', 'summon'];

export const FEATURE_COST: Record<Feature | 'parts' | 'death', number> = {
  fire: 2,
  summon: 2,
  dash: 1,
  blink: 1,
  shield: 1,
  parts: 2,
  death: 1,
};

export const CLASS_BUDGET: Record<EnemyClass, number> = { tiny: 0, small: 1, medium: 3, large: 5, boss: 7 };

/**
 * Sustained fire caps in bullets per second per instance, turrets and
 * bursts included: a token bucket that refills at this rate and holds at
 * most one second's worth, so a burst can never exceed the cap. Tiny and
 * small cannot afford "fire" at all; the entries keep the record total.
 */
export const FIRE_RATE_CAP: Record<EnemyClass, number> = { tiny: 0, small: 1, medium: 2, large: 4, boss: 8 };

/** Classes that MUST carry parts. */
const MUST_CARRY: EnemyClass[] = ['large', 'boss'];

const RANK: Record<EnemyClass, number> = { tiny: 0, small: 1, medium: 2, large: 3, boss: 4 };

/** Class of a design; hand-built defs without one count as medium. */
export function classOf(def: LlmEnemyDef): EnemyClass {
  return def.enemyClass ?? 'medium';
}

/** Itemized cost of a def's declared and derived features. */
function featureCosts(def: LlmEnemyDef): Array<{ item: string; cost: number }> {
  const items: Array<{ item: string; cost: number }> = [];
  // carrying is carrying: a snake body, head parts, or both cost 2 once
  if (def.snake) items.push({ item: def.parts?.length ? 'snake body + head parts' : 'snake body', cost: FEATURE_COST.parts });
  else if (def.parts?.length) items.push({ item: 'carry parts', cost: FEATURE_COST.parts });
  for (const f of def.features ?? []) items.push({ item: f, cost: FEATURE_COST[f] });
  if (def.deathEffect && def.deathEffect !== 'none') items.push({ item: `deathEffect ${def.deathEffect}`, cost: FEATURE_COST.death });
  return items;
}

/** Prompt text for the rules, once, in the system prompt. */
export function budgetRulesText(): string {
  return [
    'FEATURE BUDGET: every design declares features — the api verbs its',
    'brain will call: "fire" (api.shoot / shootAtPlayer / shootFrom on the',
    'core or on a part that does not itself shoot), "summon" (api.spawn),',
    '"dash", "blink", "shield". Costs: fire 2, summon 2, dash 1, blink 1,',
    'shield 1; carrying parts costs 2; a deathEffect costs 1. Budgets:',
    `TINY ${CLASS_BUDGET.tiny} (pure movement — fodder), SMALL ${CLASS_BUDGET.small}, MEDIUM ${CLASS_BUDGET.medium}, LARGE ${CLASS_BUDGET.large} (must carry parts), BOSS ${CLASS_BUDGET.boss} (must carry parts).`,
    `FIRE RATE CAPS (bullets/s per body, turrets and bursts included): MEDIUM ${FIRE_RATE_CAP.medium}, LARGE ${FIRE_RATE_CAP.large}, BOSS ${FIRE_RATE_CAP.boss}.`,
    'The cap is a refilling budget holding one second of shots: a 3-shot',
    'fan every 1.5 s fits a MEDIUM; a 6-shot ring does not (3 are dropped).',
    'Charging (api.charge / enter charge) banks one second of the cap per',
    'second charged (up to 3 s), so a MEDIUM that charges 2 s can release a',
    '6-shot burst; a heavy shot costs 3 of the cap.',
    'Parts that shoot fire for FREE through api.shootFrom(i): a hull with',
    'SHOOTER turrets needs no "fire". api.setFireRate is free. Verbs you do',
    'not declare are ignored at runtime, and the dry run rejects a brain',
    'that calls one. Carrying: a body carries only LOWER classes (medium',
    'carries tiny/small; large carries up to medium; boss up to large),',
    'and a node’s hub must be at least medium. api.spawn likewise summons',
    'only lower classes, though a BOSS may summon a LARGE snake.',
  ].join('\n');
}

/** Budget check for a validated def: null when it fits, else an itemized error. */
export function checkBudget(def: LlmEnemyDef, cls: EnemyClass): string | null {
  const budget = CLASS_BUDGET[cls];
  const items = featureCosts(def);
  const total = items.reduce((n, i) => n + i.cost, 0);
  if (MUST_CARRY.includes(cls) && !def.parts?.length && !def.snake) {
    return `${cls.toUpperCase()} designs must carry parts (cost 2 of their ${budget}) or be a snake (snake: PATTERN x LENGTH); pass parts or snake in the spawn call`;
  }
  if (total > budget) {
    const list = items.map((i) => `${i.item} ${i.cost}`).join(', ');
    const over = total - budget;
    // the cheapest things that would close the gap (parts stay when the class must carry)
    const droppable = items.filter((i) => !((i.item === 'carry parts' || i.item.startsWith('snake body')) && MUST_CARRY.includes(cls))).sort((a, b) => a.cost - b.cost);
    const drop: string[] = [];
    let freed = 0;
    for (const i of droppable) {
      if (freed >= over) break;
      drop.push(i.item);
      freed += i.cost;
    }
    return (
      `feature budget exceeded: ${list} = ${total}, but a ${cls.toUpperCase()} has ${budget} — over by ${over}. ` +
      `Drop at least ${over} point${over > 1 ? 's' : ''}: for example ${drop.join(' and ')} (or swap fire for turrets: parts that shoot fire for free via api.shootFrom).`
    );
  }
  return null;
}

/**
 * Carry hierarchy: every part must be a lower class than its carrier, and a
 * node's hub (a part with children) must be at least medium. Recurses.
 */
export function checkPartClasses(parts: EnemyPart[] | undefined, carrier: EnemyClass, carrierName: string): string | null {
  for (const p of parts ?? []) {
    const ref = defByName(p.ref);
    if (!ref) continue; // parseParts already rejected unknown refs
    const refClass = classOf(ref);
    if (RANK[refClass] >= RANK[carrier]) {
      const allowed = partCandidates()
        .filter((d) => RANK[classOf(d)] < RANK[carrier])
        .map((d) => `${d.name} (${classOf(d)})`)
        .slice(-14);
      return (
        `${carrierName} (${carrier.toUpperCase()}) cannot carry ${ref.name} (${refClass.toUpperCase()}): a body carries only lower classes ` +
        `(${carrier === 'boss' ? 'up to large' : carrier === 'large' ? 'tiny, small or medium' : carrier === 'medium' ? 'tiny or small' : 'nothing'}). ` +
        (allowed.length ? `Parts ${carrierName} may carry: ${allowed.join(', ')}.` : '')
      );
    }
    if (p.parts?.length) {
      if (refClass === 'small' || refClass === 'tiny') return `${ref.name} is ${refClass.toUpperCase()} and cannot be a node hub carrying children — use a medium or large design as the hub`;
      const inner = checkPartClasses(p.parts, refClass, ref.name);
      if (inner) return inner;
    }
  }
  return null;
}

/**
 * Bend a parts tree to the carry hierarchy instead of rejecting it: a part
 * of the carrier's class or above becomes a random lower-class design (the
 * highest class allowed), a small hub becomes a medium/large one when the
 * carrier can hold it and otherwise loses its children, and a part nothing
 * can stand in for is dropped. Notes describe every change; returns
 * whether the tree lost a part (the body plan no longer applies then).
 */
export function repairPartClasses(parts: EnemyPart[] | undefined, carrier: EnemyClass, notes: string[]): boolean {
  if (!parts) return false;
  let dropped = false;
  for (let i = parts.length - 1; i >= 0; i--) {
    const p = parts[i]!;
    let ref = defByName(p.ref);
    if (!ref) continue;
    const hub = !!p.parts?.length;
    const tooHigh = RANK[classOf(ref)] >= RANK[carrier];
    const tooSmall = hub && RANK[classOf(ref)] < RANK.medium;
    if (tooHigh || tooSmall) {
      const pool = partCandidates().filter((d) => RANK[classOf(d)] < RANK[carrier] && (!hub || RANK[classOf(d)] >= RANK.medium));
      const top = pool.reduce((m, d) => Math.max(m, RANK[classOf(d)]), -1);
      const picks = pool.filter((d) => RANK[classOf(d)] === top);
      const pick = picks[Math.floor(Math.random() * picks.length)];
      if (pick) {
        notes.push(`part ${ref.name} (${classOf(ref)}) -> ${pick.name} (${classOf(pick)}): a ${carrier.toUpperCase()} carries only lower classes${hub ? ' and a hub is at least medium' : ''}`);
        p.ref = pick.name;
        ref = pick;
      } else if (tooSmall && !tooHigh) {
        notes.push(`part ${ref.name} loses its children: a ${carrier.toUpperCase()} cannot carry a medium hub`);
        delete p.parts;
        dropped = true;
      } else {
        notes.push(`part ${ref.name} (${classOf(ref)}) dropped: a ${carrier.toUpperCase()} carries only lower classes and nothing lower exists`);
        parts.splice(i, 1);
        dropped = true;
        continue;
      }
    }
    if (p.parts?.length && repairPartClasses(p.parts, classOf(ref), notes)) dropped = true;
  }
  return dropped;
}

/**
 * A boss snake with too many composite segments keeps its pattern but the
 * composites beyond the allowance become single-shape designs from the
 * same pattern (or MINI); returns a note for the model, or null.
 */
export function tidySnakeComposites(def: LlmEnemyDef, cls: EnemyClass): string | null {
  const spec = def.snake;
  if (!spec || (cls !== 'boss' && cls !== 'large')) return null;
  const length = Math.round(spec.length);
  const isComposite = (ref: string): boolean => !!defByName(ref)?.parts?.length;
  const allowance = cls === 'boss' ? Math.floor(SNAKE_COMPOSITE_SHARE * length) : 0;
  let composites = 0;
  for (let i = 0; i < length; i++) if (isComposite(spec.pattern[i % spec.pattern.length]!)) composites++;
  if (composites <= allowance) return null;
  const plain = spec.pattern.find((r) => defByName(r) && !isComposite(r)) ?? 'MINI';
  const swapped: string[] = [];
  // walk the body; once the allowance is spent, later composite entries of the pattern turn plain
  let seen = 0;
  const pattern = [...spec.pattern];
  for (let i = 0; i < length; i++) {
    const k = i % pattern.length;
    if (!isComposite(pattern[k]!)) continue;
    seen++;
    if (seen > allowance) {
      swapped.push(pattern[k]!);
      pattern[k] = plain;
    }
  }
  spec.pattern = pattern;
  return `snake: ${composites} of ${length} segments were composite designs (at most ${allowance} may be) — ${swapped.length} pattern entr${swapped.length > 1 ? 'ies' : 'y'} (${[...new Set(swapped)].join(', ')}) now use ${plain}`;
}

/**
 * Snake rules: the pattern names existing lower-class designs (never a
 * boss, a snake, or the head itself); a LARGE snake's segments are single
 * shapes; a BOSS snake may include composite segments for up to
 * SNAKE_COMPOSITE_SHARE of its length.
 */
export function checkSnake(def: LlmEnemyDef, cls: EnemyClass): string | null {
  const spec = def.snake;
  if (!spec) return null;
  if (cls !== 'large' && cls !== 'boss') return `only LARGE and BOSS designs can be snakes; a ${cls.toUpperCase()} is a single body`;
  if (!spec.pattern.length || spec.pattern.length > SNAKE_MAX_LENGTH) return `snake: the pattern is 1-${SNAKE_MAX_LENGTH} design names that REPEAT down the body, e.g. "MINI, MINI, SHOOTER x 24"`;
  const length = Math.round(spec.length);
  if (length < SNAKE_MIN_LENGTH || length > SNAKE_MAX_LENGTH) return `snake: "x ${spec.length}" — the number after x is the TOTAL number of segments (the pattern repeats to fill it), ${SNAKE_MIN_LENGTH}-${SNAKE_MAX_LENGTH}, about ${SNAKE_DEFAULT_LENGTH} typical: write "x ${SNAKE_DEFAULT_LENGTH}"`;
  let composites = 0;
  for (let i = 0; i < length; i++) {
    const ref = spec.pattern[i % spec.pattern.length]!;
    const d = defByName(ref);
    if (!d) return `snake: unknown design "${ref}" — the pattern names existing designs (see PARTS AVAILABLE)`;
    if (d.name === def.name) return 'snake: the head cannot be one of its own segments';
    if (d.enemyClass === 'boss' || d.snake) return `snake: ${d.name} cannot be a segment (bosses and snakes are not segments)`;
    if (RANK[classOf(d)] >= RANK[cls]) {
      return `snake: ${d.name} (${classOf(d).toUpperCase()}) is too big a segment for a ${cls.toUpperCase()} snake — segments are lower classes (${cls === 'boss' ? 'up to large' : 'tiny, small or medium'})`;
    }
    if (d.parts?.length) {
      if (cls === 'large') return `snake: ${d.name} is a composite (multi-shape) design — a LARGE snake's segments are single shapes; only a BOSS snake may carry composite segments (at most ${Math.round(SNAKE_COMPOSITE_SHARE * 100)}% of its length)`;
      composites++;
    }
  }
  if (composites > SNAKE_COMPOSITE_SHARE * length) {
    return `snake: ${composites} of ${length} segments are composite designs — at most ${Math.round(SNAKE_COMPOSITE_SHARE * 100)}% (${Math.floor(SNAKE_COMPOSITE_SHARE * length)}) may be; use single-shape designs for the rest of the pattern`;
  }
  return null;
}

/**
 * Does a part design fire on its own (so shootFrom on it is free)? A design
 * that declares features must declare "fire" — attackCooldown alone is not
 * enough, since sanitizeDef defaults it to 1.5 s and the runtime blocks an
 * undeclared shot anyway. Hand-built defs without a declaration keep the
 * cooldown rule.
 */
export function partFires(refName: string): boolean {
  const ref = defByName(refName);
  if (!ref || ref.attackCooldown <= 0) return false;
  return !ref.features || ref.features.includes('fire');
}

/**
 * Cross-check the dry run: every verb the brain actually called must be
 * declared. `shootFromRefs` are the part refs it fired from (the core is '').
 */
export function checkUsedVerbs(
  def: LlmEnemyDef,
  used: { shoot: boolean; shootFrom: string[]; dash: boolean; blink: boolean; shield: boolean; spawn: boolean },
): string | null {
  const declared = new Set<string>(def.features ?? []);
  const missing: string[] = [];
  const firedBody = used.shoot || used.shootFrom.some((ref) => ref === '' || !partFires(ref));
  if (firedBody && !declared.has('fire')) missing.push('fire');
  if (used.dash && !declared.has('dash')) missing.push('dash');
  if (used.blink && !declared.has('blink')) missing.push('blink');
  if (used.shield && !declared.has('shield')) missing.push('shield');
  if (used.spawn && !declared.has('summon')) missing.push('summon');
  if (!missing.length) return null;
  return (
    `the brain calls ${missing.map((m) => (m === 'summon' ? 'api.spawn' : m === 'fire' ? 'api.shoot' : 'api.' + m)).join(', ')} ` +
    `but features does not declare ${missing.map((m) => `"${m}"`).join(', ')} — declare it (if the budget allows) or remove the call`
  );
}
