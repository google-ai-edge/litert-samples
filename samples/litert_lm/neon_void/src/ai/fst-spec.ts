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

import type { JsonValue } from '@litert-lm/core';
import type { Feature } from './feature-budget';
import * as programGrammar from './fst.peggy?peggy';
import * as partsGrammar from './parts.peggy?peggy';

// The FST director style: instead of a JavaScript brain, the model submits a
// behavior program — a chain of states with a movement, a fire pattern,
// entry actions and transitions — interpreted by /lib/fst.js. This module
// validates a submitted program (with errors the model can act on), derives
// the feature declaration from it, compiles it to the one-line brain module
// the rest of the pipeline expects, and provides the roster as few-shot
// programs plus the language reference for the prompt.

export interface FstMove {
  kind: string;
  radius?: number;
  min?: number;
  max?: number;
  dir?: number;
  speed?: number;
  weave?: number;
  dodge?: boolean;
  power?: number;
  spacing?: number;
  /** boids: flock only with allies of the same design. */
  kin?: boolean;
}
export interface FstFire {
  kind: string;
  count?: number;
  spread?: number;
  rate?: number;
  range?: number;
  every?: number;
  lead?: number;
}
export interface FstAction {
  action: string;
  toward?: string;
  to?: string;
  power?: number;
  seconds?: number;
  name?: string;
  distance?: number;
}
export interface FstTransition {
  when: string;
  goto: string;
}
export interface FstState {
  name: string;
  /** The state's move (the first one when several are given). */
  move: FstMove;
  /** Several moves, averaged each tick (boids + seek: a flock drifting at the player). */
  moves?: FstMove[];
  fire?: FstFire;
  enter?: FstAction[];
  next?: FstTransition[];
}
export interface FstSpec {
  start: string;
  states: FstState[];
  /** What the validator changed to make the program whole (reported back to the model, not stored). */
  notes?: string[];
}

const MOVES = ['seek', 'flee', 'intercept', 'orbit', 'band', 'strafe', 'wander', 'center', 'hold', 'bounce', 'escort', 'boids'];
const MAX_MOVES = 3;
/** 1-8 states is the advice; the sugar states a transition target adds push real programs past it. */
const MAX_STATES = 12;
const FIRES = ['none', 'aimed', 'lead', 'ring', 'fan', 'spiral', 'backshot', 'turrets', 'burst', 'heavy'];
const ACTIONS = ['dash', 'blink', 'shield', 'spawn', 'fireRate', 'charge'];
const WHEN_LIST = 'dist<N, dist>N, hp<F, hp>F, playerHp<F, playerHp>F, allies<N, allies>N, kin<N, kin>N, wave<N, wave>N, after:S, chance:P, watched, unwatched, hit, threatened, charged, nearCenter, farFromCenter, canDash, canBlink, canShield, canSpawn, always';
const WHEN_ONE_RE = /^(!\s*|not\s+)?((dist|hp|playerHp)\s*(<=|>=|<|>|=)\s*\d+(\.\d+)?|(allies|kin|wave)\s*(<=|>=|<|>|=)\s*\d+|after\s*:\s*\d+(\.\d+)?|chance\s*:\s*\d+(\.\d+)?|watched|unwatched|hit|threatened|charged|nearCenter|farFromCenter|canDash|canBlink|canShield|canSpawn|always)$/;

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
// the server backend hands every argument value over as a string ("0.3", "true")
const numOr = (v: unknown, d: number | undefined): number | undefined => {
  const n = typeof v === 'number' ? v : typeof v === 'string' && v.trim() !== '' ? Number(v) : NaN;
  return Number.isFinite(n) ? n : d;
};
const flag = (v: unknown): boolean => v === true || v === 'true';

// --- text form -----------------------------------------------------------------
// The on-device model's tool-call syntax has its own string delimiters, and a
// string full of JSON quotes drives it into escaping them (thousands of
// unparseable calls in one session). The text form has no quotes, braces
// or brackets at all: one state per line, clauses separated by "|".
//
//   start approach
//   approach: move seek weave 0.4 | fire aimed range 400 | next dist<180 -> lunge
//   lunge: move seek power 1 | enter dash player | next after:0.8 -> approach
//
// Clause values are bare words and numbers; true/false for flags.

/** The argument a lone number after a kind means: "move orbit 220", "fire ring 6". */
const MOVE_MAIN: Record<string, string> = {
  orbit: 'radius', intercept: 'speed', boids: 'spacing', band: 'min', strafe: 'dir', seek: 'power', flee: 'power', wander: 'power', bounce: 'power',
  // aliases (MOVE_ALIASES) take their main argument too: "move weave 0.4", "move circle 220"
  weave: 'weave', zigzag: 'weave', zig: 'weave', circle: 'radius', drift: 'power', charge: 'power', lunge: 'power', dash: 'power', chase: 'power', hunt: 'power', retreat: 'power',
};
const FIRE_MAIN: Record<string, string> = { ring: 'count', fan: 'count', burst: 'count', spiral: 'rate', lead: 'lead', aimed: 'range', heavy: 'range' };
/** A condition, or several joined with && / || (no mixing of the two in one condition). */
const WHEN_RE = {
  test(when: string): boolean {
    const parts = when.includes('||') ? when.split(/\s*\|\|\s*/) : when.split(/\s*&&\s*/);
    return parts.every((p) => WHEN_ONE_RE.test(p.trim()));
  },
};
const NUMERIC_KEYS = new Set(['radius', 'min', 'max', 'dir', 'speed', 'weave', 'power', 'spacing', 'count', 'spread', 'rate', 'range', 'every', 'lead', 'seconds', 'distance']);

/** A peggy syntax error as a message the model can act on: position, expectation, the offending line. */
function syntaxMessage(err: unknown, text: string, what: string): string {
  const e = err as { location?: { start: { line: number; column: number } }; message?: string };
  if (!e.location) return `${what}: ${String(e.message ?? err)}`;
  const { line, column } = e.location.start;
  const src = text.split(/\r?\n/)[line - 1] ?? '';
  const msg = String(e.message ?? '').replace(/\s+/g, ' ');
  return `${what} line ${line}, column ${column}: ${msg}\n  ${src}\n  ${' '.repeat(Math.max(0, column - 1))}^`;
}

/** When the parser stopped at a bare word, say what a clause may start with. */
function unknownWordHint(err: unknown, text: string): string {
  const e = err as { location?: { start: { line: number; column: number } } };
  if (!e.location) return '';
  const src = text.split(/\r?\n/)[e.location.start.line - 1] ?? '';
  const rest = src.slice(e.location.start.column - 1);
  const body = src.replace(/^[^:]*:\s*/, '');
  // a next clause with a made-up sense ("next playerAngle>150 -> hide"):
  // name the condition, since the parser only reports where it gave up
  for (const clause of body.split('|')) {
    const m = /^\s*next\s+(.+?)\s*(?:->|=>|\bgoto\b)/i.exec(clause);
    if (!m) continue;
    const when = (m[1] ?? '').replace(/%$/, '');
    if (WHEN_RE.test(when.replace(/\s+/g, ''))) continue;
    return `\n"${m[1]}" is not a condition. Conditions: ${WHEN_LIST}; !COND negates one. ` +
      'There is no facing, angle or speed sense: use watched/unwatched for where the player looks.';
  }
  // a sentence where clauses should be ("circle player, switch direction periodically")
  if (rest.startsWith(',') || (!/\|/.test(body) && body.split(/\s+/).length > 3)) {
    return '\nA state body is CLAUSES separated by |, not a sentence: move KIND args | fire KIND args | enter ACTION args | next COND -> STATE. ' +
      `For example "orbit: move orbit radius 220 dir 1 | next after:3 -> reverse". Move kinds: ${MOVES.join(', ')}; conditions: dist<N, hp<F, after:S, watched, allies>N, kin>N...`;
  }
  const m = /^([A-Za-z_][A-Za-z0-9_-]*)/.exec(rest);
  if (!m) return '';
  return `\n"${m[1]}" is not a clause. A clause starts with move, fire, enter or next; move kinds: ${MOVES.join(', ')}; fire kinds: ${FIRES.join(', ')}; actions: ${ACTIONS.join(', ')}.`;
}

type ParsedLine =
  | { type: 'start'; name: string; line: number }
  | { type: 'state'; name: string; clauses: ParsedClause[]; line: number }
  | { type: 'cont'; clauses: ParsedClause[]; line: number };
type ParsedClause =
  | { type: 'move' | 'fire'; kind: string; tokens: Array<string | number> }
  | { type: 'enter'; action: string; tokens: Array<string | number> }
  | { type: 'next'; when: string; goto: string; inline?: ParsedClause[] }
  | { type: 'next-action'; when: string; action: string; tokens: Array<string | number> }
  | { type: 'next-move'; when: string; kind: string; tokens: Array<string | number> }
  | { type: 'next-fire'; when: string; kind: string; tokens: Array<string | number> };

/** Pair up "key value key value" tokens; a leading odd token is positional. */
/** "spawn HARMONIC EDGE count 2": a spawn's leading words are the design name, however many. */
const SPAWN_KEYS = new Set(['name', 'count', 'seconds', 'toward', 'to']);
function spawnTokens(action: string, tokens: Array<string | number>): Array<string | number> {
  if (action !== 'spawn') return tokens;
  let n = 0;
  while (n < tokens.length && typeof tokens[n] === 'string' && !SPAWN_KEYS.has(String(tokens[n]).toLowerCase())) n++;
  return n > 1 ? [tokens.slice(0, n).join(' '), ...tokens.slice(n)] : tokens;
}

function pairs(tokens: Array<string | number>): { positional: string | number | undefined; kv: Record<string, unknown> } {
  const rest = [...tokens];
  const positional = rest.length % 2 === 1 ? rest.shift() : undefined;
  const out: Record<string, unknown> = {};
  for (let i = 0; i + 1 < rest.length; i += 2) {
    const k = String(rest[i]);
    const v = rest[i + 1]!;
    out[k] = v === 'true' ? true : v === 'false' ? false : typeof v === 'number' || !NUMERIC_KEYS.has(k) ? v : Number(v);
  }
  return { positional, kv: out };
}

/** Parse the text form (peggy grammar in fst.peggy) into the raw object shape parseFstSpec validates. */
function parseFstText(text: string): Record<string, unknown> | string {
  // "# name: move ..." on every line: the few-shot's comment marker taken
  // for a line marker; a program that is nothing but such comments is
  // read with the markers removed
  if (/^\s*#\s*[A-Za-z_][\w-]*\s*:\s*(move|fire|enter|next|start)\b/m.test(text) && !/^\s*[A-Za-z_][\w-]*\s*:/m.test(text)) {
    text = text.replace(/^(\s*)#\s*/gm, '$1');
  }
  let lines: ParsedLine[];
  try {
    lines = (programGrammar.parse(text, { grammarSource: 'program' }) as Array<ParsedLine | null>).filter((l): l is ParsedLine => l !== null);
    // a line repeated verbatim (a model looping on itself) counts once
    const seenLines = new Set<string>();
    lines = lines.filter((l) => {
      const key = JSON.stringify({ ...l, line: 0 });
      if (seenLines.has(key)) return false;
      seenLines.add(key);
      return true;
    });
  } catch (err) {
    return syntaxMessage(err, text, 'behavior program') + unknownWordHint(err, text);
  }
  const states: Array<Record<string, unknown>> = [];
  const enters = new Map<string, unknown[]>();
  const nexts = new Map<string, unknown[]>();
  // "next COND -> ACTION args" sugar: a one-shot state made after the pass,
  // with the source state's move and fire, that runs the action and returns
  const sugar: Array<{ from: string; when: string; action: Record<string, unknown>; bare: boolean; slot: { when: string; goto: string } }> = [];
  let start: string | undefined;
  let current: Record<string, unknown> | null = null;
  // "next hit -> shield_pulse", "-> retreat_flee", "-> panic_fire" with no
  // such state: the action, move or fire a word of the name means
  const declared = new Set(lines.flatMap((ln) => (ln.type === 'state' ? [ln.name] : [])));
  for (const ln of lines) {
    if (ln.type === 'start') continue;
    ln.clauses = ln.clauses.map((c) => {
      if (c.type !== 'next' || c.inline || declared.has(c.goto)) return c;
      const norm = (n: string): string => n.toLowerCase().replace(/[^a-z0-9]/g, '');
      if ([...declared].some((d) => norm(d) === norm(c.goto))) return c; // resolveStateName's job
      for (const word of c.goto.toLowerCase().split(/[^a-z]+/)) {
        if (['dash', 'blink', 'shield', 'spawn', 'charge'].includes(word)) return { type: 'next-action' as const, when: c.when, action: word, tokens: [] };
        if (MOVES.includes(word) || MOVE_ALIASES[word]) return { type: 'next-move' as const, when: c.when, kind: word, tokens: [] };
        if (['fire', 'shoot', 'shot'].includes(word)) return { type: 'next-fire' as const, when: c.when, kind: 'aimed', tokens: [] };
      }
      return c;
    });
  }
  // "next watched -> hide: move hold": the target defined inline becomes a
  // state of its own, placed right after the line that names it
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i]!;
    if (ln.type === 'start') continue;
    for (const c of ln.clauses) {
      if (c.type !== 'next' || !c.inline) continue;
      lines.splice(++i, 0, { type: 'state', name: c.goto, clauses: c.inline, line: ln.line });
      delete c.inline;
    }
  }
  for (const ln of lines) {
    if (ln.type === 'start') {
      start = ln.name;
      continue;
    }
    if (ln.type === 'state') {
      // a repeated name continues that state (models split a state's clauses over lines)
      const existing = states.find((st) => st['name'] === ln.name);
      if (existing) current = existing;
      else {
        current = { name: ln.name };
        states.push(current);
        enters.set(ln.name, []);
        nexts.set(ln.name, []);
      }
    } else if (!current) {
      return `behavior program line ${ln.line}: a clause before any state — start with "NAME: move ..."`;
    }
    const state = current!;
    const name = state['name'] as string;
    for (const c of ln.clauses) {
      if (c.type === 'next-move') {
        // "-> seek player": a state that seeks for a while, then comes back
        const { positional, kv } = pairs(c.tokens);
        const main = MOVE_MAIN[c.kind];
        if (typeof positional === 'number' && main) kv[main] = positional;
        const slot = { when: c.when, goto: '' };
        nexts.get(name)!.push(slot);
        sugar.push({ from: name, when: c.when, action: { move: { kind: c.kind, ...kv } }, bare: c.tokens.length === 0, slot });
        continue;
      }
      if (c.type === 'next-fire') {
        // "-> fire heavy": a state with the source's move that fires this, then comes back
        const { positional, kv } = pairs(c.tokens);
        const main = FIRE_MAIN[c.kind] ?? 'count';
        if (typeof positional === 'number') kv[main] = positional;
        const slot = { when: c.when, goto: '' };
        nexts.get(name)!.push(slot);
        sugar.push({ from: name, when: c.when, action: { fire: { kind: c.kind, ...kv } }, bare: false, slot });
        continue;
      }
      if (c.type === 'next-action') {
        const { positional, kv } = pairs(spawnTokens(c.action, c.tokens));
        const pos: Record<string, unknown> = {};
        if (positional !== undefined) {
          if (c.action === 'dash') pos['toward'] = String(positional);
          else if (c.action === 'blink') pos['to'] = String(positional);
          else if (c.action === 'spawn') pos['name'] = String(positional);
          else pos['seconds'] = Number(positional);
        }
        // the transition keeps its place in the list; the target is filled in after the pass
        const slot = { when: c.when, goto: '' };
        nexts.get(name)!.push(slot);
        sugar.push({ from: name, when: c.when, action: { action: c.action, ...pos, ...kv }, bare: c.tokens.length === 0, slot });
        continue;
      }
      if (c.type === 'move' || c.type === 'fire') {
        const { positional, kv } = pairs(c.tokens);
        if (positional !== undefined) {
          // "fire ring 6", "move orbit 220": a lone number is the kind's main
          // argument; a lone word ("move escort allies") is noise
          const main = (c.type === 'move' ? MOVE_MAIN : FIRE_MAIN)[c.kind] ?? (c.type === 'move' ? 'power' : 'count');
          if (typeof positional === 'number') kv[main] = positional;
        }
        // a second move clause joins the first: the state averages them
        if (c.type === 'move' && state['move']) (state['moves'] as unknown[]) = [...((state['moves'] as unknown[] | undefined) ?? [state['move']]), { kind: c.kind, ...kv }];
        else state[c.type] = { kind: c.kind, ...kv };
      } else if (c.type === 'enter') {
        const { positional, kv } = pairs(spawnTokens(c.action, c.tokens));
        // positional shorthand: "enter dash player", "enter blink beside", "enter shield 1", "enter spawn MINI"
        const pos: Record<string, unknown> = {};
        if (positional !== undefined) {
          if (c.action === 'dash') pos['toward'] = String(positional);
          else if (c.action === 'blink') pos['to'] = String(positional);
          else if (c.action === 'spawn') pos['name'] = String(positional);
          else pos['seconds'] = Number(positional);
        }
        enters.get(name)!.push({ action: c.action, ...pos, ...kv });
      } else if (c.type === 'next') nexts.get(name)!.push({ when: c.when, goto: c.goto });
    }
  }
  for (const sg of sugar) {
    const from = states.find((st) => st['name'] === sg.from)!;
    if (sg.action['move']) {
      // a move target: that move for a while, then back to the source state
      const mv = sg.action['move'] as Record<string, unknown>;
      const kind = String(mv['kind']);
      if (sg.bare && states.some((st) => st['name'] === kind)) {
        sg.slot.goto = kind;
        continue;
      }
      let gen = `${sg.from}_${kind}`;
      for (let i = 2; states.some((st) => st['name'] === gen); i++) gen = `${sg.from}_${kind}${i}`;
      sg.slot.goto = gen;
      const st: Record<string, unknown> = { name: gen, move: mv };
      if (from['fire']) st['fire'] = from['fire'];
      states.push(st);
      enters.set(gen, []);
      nexts.set(gen, [{ when: 'after:1.5', goto: sg.from }]);
      continue;
    }
    if (sg.action['fire']) {
      let gen = `${sg.from}_fire`;
      for (let i = 2; states.some((st) => st['name'] === gen); i++) gen = `${sg.from}_fire${i}`;
      sg.slot.goto = gen;
      states.push({ name: gen, move: from['move'] ?? { kind: 'hold' }, fire: sg.action['fire'] });
      enters.set(gen, []);
      nexts.set(gen, [{ when: 'after:1.5', goto: sg.from }]);
      continue;
    }
    const action = String(sg.action['action']);
    // "-> charge" with a state called charge is a plain transition after all
    if (sg.bare && states.some((st) => st['name'] === action)) {
      sg.slot.goto = action;
      continue;
    }
    let gen = `${sg.from}_${action}`;
    for (let i = 2; states.some((st) => st['name'] === gen); i++) gen = `${sg.from}_${action}${i}`;
    sg.slot.goto = gen;
    const back = action === 'charge' ? 'charged' : 'after:0.5';
    const st: Record<string, unknown> = { name: gen, move: from['move'] ?? { kind: 'hold' } };
    if (from['moves']) st['moves'] = from['moves'];
    if (from['fire']) st['fire'] = from['fire'];
    states.push(st);
    enters.set(gen, [sg.action]);
    nexts.set(gen, [{ when: back, goto: sg.from }]);
  }
  for (const st of states) {
    if (!st['move']) st['move'] = { kind: 'hold' };
    const enter = enters.get(st['name'] as string)!;
    const next = nexts.get(st['name'] as string)!;
    if (enter.length) st['enter'] = enter;
    if (next.length) st['next'] = next;
  }
  if (!states.length) return 'the program has no states — one "NAME: move KIND ..." line per state';
  return { start: start ?? (states[0]!['name'] as string), states };
}

/** Very short plans and program comments for the roster few-shot (the model imitates these). */
export const FST_ROSTER_NOTES: Record<string, { plan: string; comment: string }> = {
  CHASER: { plan: 'Fodder that just chases with a wobble.', comment: 'one state: chase' },
  MINI: { plan: 'Tiny swarm piece; chase with a tighter wobble.', comment: 'one state: swarm' },
  SWARM: { plan: 'Boids that gather in the middle, then attack as one wave once enough kin are near (or after 5 s, so leftovers never stall).', comment: 'gather (boids+center) -> wave at kin>4 or after 5s; wave commits' },
  SPLITTER: { plan: 'Slow tank; drifts in, then beelines once hurt.', comment: 'drift -> beeline at half hp' },
  SHOOTER: { plan: 'Holds a band and snipes.', comment: 'one state: band + aimed' },
  WEAVER: { plan: 'Weaves in while dodging, fires up close.', comment: 'one state: weave + dodge' },
  PHASER: { plan: 'Hangs back, blinks beside the player, bursts, retreats.', comment: 'hang -> jump -> burst -> retreat' },
  SHARD: { plan: 'Circles and fires, then lunges.', comment: 'circle -> lunge, loop' },
  BASTION: { plan: 'Slow hull; its turrets do the shooting.', comment: 'one state: advance, turrets fire' },
  WYRM: { plan: 'Snake head: sweeps at the player in wide curves so the towed body whips across the arena; never stops.', comment: 'hunt (weave) <-> circle, always moving' },
};

/** The text form of a program (for the few-shot on backends that need it); `comment` becomes a # line. */
export function formatFstText(spec: FstSpec, comment?: string): string {
  const pairs = (o: Record<string, unknown>, skip: string[]): string =>
    Object.entries(o)
      .filter(([k, v]) => !skip.includes(k) && v !== undefined)
      .map(([k, v]) => `${k} ${String(v)}`)
      .join(' ');
  const lines = [...(comment ? [`# ${comment}`] : []), `start ${spec.start}`];
  for (const st of spec.states) {
    const clauses: string[] = [];
    for (const mv of st.moves ?? [st.move]) clauses.push(`move ${mv.kind} ${pairs(mv as unknown as Record<string, unknown>, ['kind'])}`.trim());
    if (st.fire) clauses.push(`fire ${st.fire.kind} ${pairs(st.fire as unknown as Record<string, unknown>, ['kind'])}`.trim());
    for (const a of st.enter ?? []) clauses.push(`enter ${a.action} ${pairs(a as unknown as Record<string, unknown>, ['action'])}`.trim());
    for (const t of st.next ?? []) clauses.push(`next ${t.when} -> ${t.goto}`);
    lines.push(`${st.name}: ${clauses.join(' | ')}`);
  }
  return lines.join('\n');
}

/** Text form of a parts tree (peggy grammar in parts.peggy): REF@MOUNT, REF@MOUNT(CHILD@MOUNT, ...). */
export function parsePartsText(text: string): unknown[] | string {
  try {
    return partsGrammar.parse(text, { grammarSource: 'parts' }) as unknown[];
  } catch (err) {
    return syntaxMessage(err, text, 'parts');
  }
}

export function formatPartsText(parts: Array<{ ref: string; mount: number | string; parts?: unknown }>): string {
  return parts
    .map((p) => `${p.ref}@${p.mount}` + (Array.isArray(p.parts) && p.parts.length ? `(${formatPartsText(p.parts as Array<{ ref: string; mount: number | string; parts?: unknown }>)})` : ''))
    .join(', ');
}

/** Snake text form: "MINI, MINI, SHOOTER x 24" (pattern, then x and the length). */
export function parseSnakeText(text: string): { pattern: string[]; length: number } | string {
  const t = text.trim();
  if (!t) return 'snake: empty — write the pattern and the length, e.g. "MINI, MINI, SHOOTER x 24"';
  const m = /^(.*?)(?:\s*[x×*]\s*(\d+))?\s*$/i.exec(t);
  const patternText = (m?.[1] ?? t).trim();
  const length = m?.[2] ? Number(m[2]) : 30;
  const pattern = patternText.split(/[,|]/).map((s) => s.trim().toUpperCase()).filter(Boolean);
  if (!pattern.length) return 'snake: no pattern — name the designs the body repeats, e.g. "MINI, MINI, SHOOTER x 24"';
  if (pattern.some((p) => !/^[A-Z0-9 _-]+$/.test(p))) return `snake: "${patternText}" — the pattern is design names separated by commas, then "x LENGTH"`;
  return { pattern, length };
}

export function formatSnakeText(snake: { pattern: string[]; length: number }): string {
  return `${snake.pattern.join(', ')} x ${snake.length}`;
}

/** Validate and normalize a submitted program (object, JSON string, or text form); returns the spec or an error. */
export function parseFstSpec(raw: unknown): FstSpec | string {
  if (typeof raw === 'string') {
    const t = raw.trim();
    if (t.startsWith('{')) {
      try {
        raw = JSON.parse(t);
      } catch {
        return 'behavior looks like JSON but does not parse — use the line form instead (start NAME / NAME: move ... | next ... -> ...)';
      }
    } else {
      const parsed = parseFstText(t);
      if (typeof parsed === 'string') return parsed;
      raw = parsed;
    }
  }
  if (!isObj(raw)) return 'behavior must be an object {start, states: [...]}';
  const statesRaw = raw['states'];
  if (!Array.isArray(statesRaw) || statesRaw.length < 1) return 'behavior.states must be an array of 1-8 states';
  if (statesRaw.length > MAX_STATES) return `behavior has ${statesRaw.length} states (transition targets written as moves, fires or actions count too) — at most ${MAX_STATES}; merge some`;
  const states: FstState[] = [];
  const names = new Set<string>();
  for (const sr of statesRaw) {
    if (!isObj(sr) || typeof sr['name'] !== 'string' || !sr['name'].trim()) return 'every state needs a string name';
    const name = sr['name'].trim();
    if (names.has(name)) return `duplicate state name "${name}"`;
    names.add(name);
    // one move, or several (move: [...] / moves: [...]) that the state averages
    const movesRaw: unknown[] = Array.isArray(sr['moves']) ? sr['moves'] : Array.isArray(sr['move']) ? sr['move'] : [sr['move']];
    if (movesRaw.length > MAX_MOVES) return `state "${name}": at most ${MAX_MOVES} move clauses per state`;
    const moves: FstMove[] = [];
    for (const raw of movesRaw) {
      const mv = parseMove(raw, name);
      if (typeof mv === 'string') return mv;
      moves.push(mv);
    }
    const state: FstState = { name, move: moves[0] ?? { kind: 'hold' } };
    if (moves.length > 1) state.moves = moves;
    if (isObj(sr['fire'])) {
      const fr = sr['fire'];
      let fk = typeof fr['kind'] === 'string' ? fr['kind'].toLowerCase() : 'none';
      fk = FIRE_ALIASES[fk] ?? fk;
      if (!FIRES.includes(fk)) return `state "${name}": unknown fire kind "${fk}" — use one of ${FIRES.join(', ')}`;
      const fire: FstFire = { kind: fk };
      const c = numOr(fr['count'], undefined); if (c !== undefined) fire.count = Math.max(1, Math.min(8, Math.round(c)));
      const spd = numOr(fr['spread'], undefined); if (spd !== undefined) fire.spread = Math.max(0, Math.min(Math.PI, spd));
      const rt = numOr(fr['rate'], undefined); if (rt !== undefined) fire.rate = rt;
      const rg = numOr(fr['range'], undefined); if (rg !== undefined) fire.range = rg;
      const ev = numOr(fr['every'], undefined); if (ev !== undefined) fire.every = Math.max(0.25, Math.min(3, ev));
      const ld = numOr(fr['lead'], undefined); if (ld !== undefined) fire.lead = ld;
      state.fire = fire;
    }
    if (sr['enter'] !== undefined) {
      if (!Array.isArray(sr['enter'])) return `state "${name}": enter must be an array of actions`;
      const enter: FstAction[] = [];
      for (const ar of sr['enter']) {
        if (!isObj(ar) || typeof ar['action'] !== 'string') return `state "${name}": every enter entry needs an action`;
        const action = ar['action'];
        if (!ACTIONS.includes(action)) return `state "${name}": unknown action "${action}" — use one of ${ACTIONS.join(', ')}`;
        const a: FstAction = { action };
        if (typeof ar['toward'] === 'string') a.toward = ar['toward'];
        if (typeof ar['to'] === 'string') a.to = ar['to'];
        const p = numOr(ar['power'], undefined); if (p !== undefined) a.power = p;
        const sec = numOr(ar['seconds'], undefined); if (sec !== undefined) a.seconds = sec;
        if (typeof ar['name'] === 'string') a.name = ar['name'].toUpperCase();
        const dd = numOr(ar['distance'], undefined); if (dd !== undefined) a.distance = dd;
        enter.push(a);
      }
      state.enter = enter;
    }
    if (sr['next'] !== undefined) {
      if (!Array.isArray(sr['next'])) return `state "${name}": next must be an array of {when, goto}`;
      const next: FstTransition[] = [];
      for (const tr of sr['next']) {
        if (!isObj(tr) || typeof tr['when'] !== 'string' || typeof tr['goto'] !== 'string') {
          return `state "${name}": every next entry is {when: "<condition>", goto: "<state>"}`;
        }
        const when = tr['when'].trim();
        if (!WHEN_RE.test(when)) {
          return `state "${name}": bad condition "${when}" — use dist<N, dist>N, hp<F, hp>F, playerHp<F, playerHp>F, allies<N, allies>N, kin<N, kin>N, wave<N, wave>N, after:S, chance:P, watched, unwatched, hit, threatened, charged, nearCenter, farFromCenter, canDash, canBlink, canShield, canSpawn, always`;
        }
        next.push({ when, goto: tr['goto'].trim() });
      }
      state.next = next;
    }
    states.push(state);
  }
  for (const st of states) {
    for (const t of st.next ?? []) {
      if (names.has(t.goto)) continue;
      // "-> summon" for a state called summonPhase: a unique near-match is the state meant
      const match = resolveStateName(t.goto, names);
      if (match) t.goto = match;
      else return `state "${st.name}": goto "${t.goto}" is not a state (states: ${[...names].join(', ')})`;
    }
  }
  const start = typeof raw['start'] === 'string' && names.has(raw['start'].trim()) ? raw['start'].trim() : states[0]!.name;
  for (const st of states) {
    // a charging state leaves only through `charged` (the interpreter locks
    // its other transitions), so it must have one
    if ((st.enter ?? []).some((a) => a.action === 'charge') && !(st.next ?? []).some((t) => t.when === 'charged' && t.goto !== st.name)) {
      // the way out the model meant: its first transition elsewhere, else the state after it
      const idx = states.indexOf(st);
      const out = (st.next ?? []).find((t) => t.goto !== st.name)?.goto ?? states[idx + 1]?.name ?? states.find((o) => o !== st)?.name;
      if (out) {
        st.next = [{ when: 'charged', goto: out }, ...(st.next ?? [])];
        continue;
      }
      return `state "${st.name}" charges but has no "next charged -> STATE" — finishing the charge is the only way out of a charging state, so give it that transition`;
    }
    const leaves = (st.next ?? []).some((t) => t.goto !== st.name);
    if ((st.moves ?? [st.move]).every((m) => m.kind === 'hold') && !leaves) {
      // a pause the model forgot to end: it returns to the start state after a couple of seconds
      const back = start !== st.name ? start : states.find((o) => o !== st)?.name;
      if (back) {
        st.next = [...(st.next ?? []), { when: 'after:2', goto: back }];
        continue;
      }
      return `state "${st.name}" holds still and never leaves — a body cannot stop for good or "die" by program (the program runs while it is alive; death effects are stats). Give it a move or a transition out`;
    }
  }
  // every state must be reachable from the start: one the model forgot to
  // wire in is entered from the start state after a moment, and the model
  // is told so
  const notes: string[] = [];
  const reachable = (): Set<string> => {
    const seen = new Set<string>([start]);
    const queue = [start];
    while (queue.length) {
      const st = states.find((o) => o.name === queue.pop());
      for (const t of st?.next ?? []) if (!seen.has(t.goto)) { seen.add(t.goto); queue.push(t.goto); }
    }
    return seen;
  };
  for (let guard = 0; guard < states.length; guard++) {
    const seen = reachable();
    const lost = states.find((o) => !seen.has(o.name));
    if (!lost) break;
    const from = states.find((o) => o.name === start)!;
    from.next = [...(from.next ?? []), { when: 'after:2.5', goto: lost.name }];
    notes.push(`note: no transition led to state "${lost.name}", so the start state "${start}" now also goes there after 2.5 s. The design is accepted as it is — do not resend it. In future designs, give every state a way in.`);
  }
  return notes.length ? { start, states, notes } : { start, states };
}

/** Words models reach for that mean an existing fire pattern. */
const FIRE_ALIASES: Record<string, string> = {
  mine: 'aimed', mines: 'aimed', shoot: 'aimed', shootatplayer: 'aimed', shootfrom: 'turrets', shot: 'aimed', shots: 'aimed', bullet: 'aimed', bullets: 'aimed', single: 'aimed', direct: 'aimed', snipe: 'lead', laser: 'lead', beam: 'lead',
  volley: 'burst', salvo: 'burst', rapid: 'burst', scatter: 'fan', spray: 'fan', spread: 'fan', shotgun: 'fan', cone: 'fan', nova: 'ring', circle: 'ring', radial: 'ring', omni: 'ring',
  cannon: 'heavy', big: 'heavy', slug: 'heavy', rear: 'backshot', back: 'backshot', behind: 'backshot', turret: 'turrets', off: 'none', no: 'none', hold: 'none',
};

/** Words models reach for that mean an existing move (plus the argument they imply). */
const MOVE_ALIASES: Record<string, [string, Record<string, unknown>]> = {
  chase: ['seek', {}], hunt: ['seek', {}], approach: ['seek', {}], pursue: ['seek', {}], charge: ['seek', { power: 1 }], lunge: ['seek', { power: 1 }],
  retreat: ['flee', {}], circle: ['orbit', {}], drift: ['wander', { power: 0.5 }], roam: ['wander', {}], patrol: ['wander', {}],
  zigzag: ['seek', { weave: 1 }], zig: ['seek', { weave: 1 }], weave: ['seek', { weave: 0.6 }], dodge: ['seek', { dodge: true }], cross: ['bounce', {}],
  swarm: ['boids', {}], flock: ['boids', {}], idle: ['hold', {}], wait: ['hold', {}], stop: ['hold', {}], freeze: ['hold', {}], pause: ['hold', {}], still: ['hold', {}],
  calm: ['wander', { power: 0.5 }], aggressive: ['seek', { power: 1 }], dash: ['seek', { power: 1 }], attack: ['seek', {}], evade: ['flee', { dodge: true }], guard: ['band', {}], kite: ['band', {}],
};

/** One move clause: kind plus its clamped arguments, or an error. */
function parseMove(raw: unknown, name: string): FstMove | string {
  let mr = isObj(raw) ? raw : { kind: 'hold' };
  let kind = typeof mr['kind'] === 'string' ? mr['kind'].toLowerCase() : 'hold';
  const alias = MOVE_ALIASES[kind];
  if (alias && !MOVES.includes(kind)) {
    kind = alias[0];
    mr = { ...alias[1], ...mr, kind };
  }
  if (!MOVES.includes(kind)) return `state "${name}": unknown move kind "${kind}" — use one of ${MOVES.join(', ')}`;
  const move: FstMove = { kind };
  const r = numOr(mr['radius'], undefined); if (r !== undefined) move.radius = Math.max(60, Math.min(500, r));
  const mn = numOr(mr['min'], undefined); if (mn !== undefined) move.min = Math.max(40, Math.min(600, mn));
  const mx = numOr(mr['max'], undefined); if (mx !== undefined) move.max = Math.max(60, Math.min(700, mx));
  const dir = numOr(mr['dir'], undefined); if (dir === -1 || dir === 1) move.dir = dir;
  const sp = numOr(mr['speed'], undefined); if (sp !== undefined) move.speed = sp;
  const wv = numOr(mr['weave'], undefined); if (wv !== undefined) move.weave = Math.max(0, Math.min(1, wv));
  if (flag(mr['dodge'])) move.dodge = true;
  const pw = numOr(mr['power'], undefined); if (pw !== undefined) move.power = Math.max(0.2, Math.min(1, pw));
  const sg = numOr(mr['spacing'], undefined); if (sg !== undefined) move.spacing = Math.max(20, Math.min(160, sg));
  if (flag(mr['kin'])) move.kin = true;
  return move;
}

/** The one state a misspelt goto can only mean: same letters ignoring case and punctuation, else a unique prefix or substring. */
function resolveStateName(goto: string, names: Set<string>): string | null {
  const norm = (n: string): string => n.toLowerCase().replace(/[^a-z0-9]/g, '');
  const want = norm(goto);
  if (!want) return null;
  const all = [...names];
  const exact = all.filter((n) => norm(n) === want);
  if (exact.length === 1) return exact[0]!;
  const prefix = all.filter((n) => norm(n).startsWith(want) || want.startsWith(norm(n)));
  if (prefix.length === 1) return prefix[0]!;
  const within = all.filter((n) => norm(n).includes(want) || want.includes(norm(n)));
  return within.length === 1 ? within[0]! : null;
}

/**
 * Strip the cheapest verbs from a program until its features fit the
 * class budget (used once a design has failed the budget twice: small
 * models rewrite everything else and never close the gap). `fixed` is
 * the cost of what the program does not control (parts, death effect);
 * returns what was dropped.
 */
export function trimFstToBudget(spec: FstSpec, budget: number, fixed: number): Feature[] {
  const cost: Record<Feature, number> = { dash: 1, blink: 1, shield: 1, fire: 2, summon: 2 };
  const dropped: Feature[] = [];
  const total = (): number => fixed + fstFeatures(spec).reduce((n, f) => n + cost[f], 0);
  while (total() > budget) {
    const have = fstFeatures(spec).sort((a, b) => cost[a] - cost[b]);
    const f = have[0];
    if (!f) break;
    for (const st of spec.states) {
      if (f === 'fire') delete st.fire;
      else if (st.enter) st.enter = st.enter.filter((a) => a.action !== (f === 'summon' ? 'spawn' : f));
    }
    dropped.push(f);
  }
  return dropped;
}

/** The feature declaration a program implies (budget is checked downstream). */
export function fstFeatures(spec: FstSpec): Feature[] {
  const f = new Set<Feature>();
  for (const st of spec.states) {
    if (st.fire && st.fire.kind !== 'none' && st.fire.kind !== 'turrets') f.add('fire');
    for (const a of st.enter ?? []) {
      if (a.action === 'dash') f.add('dash');
      else if (a.action === 'blink') f.add('blink');
      else if (a.action === 'shield') f.add('shield');
      else if (a.action === 'spawn') f.add('summon');
    }
  }
  return [...f];
}

/** The brain module the rest of the pipeline expects: one import, one export. */
export function compileFst(spec: FstSpec, name: string, description: string): string {
  // one comment line: a line break in the model's text would end the comment early
  const oneLine = (t: string): string => t.replace(/[\r\n\u2028\u2029]+/g, ' ');
  return (
    `// ${oneLine(name)} — ${oneLine(description)}\n` +
    '// Behavior program interpreted by /lib/fst.js (the FST director style).\n' +
    "import { runFst } from '/lib/fst.js';\n" +
    `const SPEC = ${JSON.stringify(spec, null, 2)};\n` +
    'export const update = runFst(SPEC);\n'
  );
}

/** The line form of the language reference (on-device backend: no quotes or braces in the tool call). */
export const FST_TEXT_REFERENCE = [
  'BEHAVIOR LANGUAGE: a design is a chain of STATES. Each tick the current',
  "state's transitions are checked in order (the first true one switches",
  'state, running its enter actions once), then its move steers and its fire',
  'pattern fires when the cooldown allows. Write the program as TEXT, one',
  'state per line, clauses separated by "|", no quotes, braces or brackets,',
  'and pass it as the `behavior` string of design_enemy:',
  '  start approach',
  '  approach: move seek weave 0.4 | fire aimed range 400 | next dist<180 -> lunge',
  '  lunge: move seek power 1 | enter dash player | next after:0.8 -> approach',
  'move KIND: seek (at the player) | flee | intercept (lead the player) |',
  '  orbit radius N dir 1/-1 | band min N max N dir 1/-1 (hold a distance',
  '  band and strafe) | strafe dir 1/-1 | wander | center (go to the middle,',
  '  then idle) | hold | bounce (straight line, reflect off walls) | escort |',
  '  boids (flock with nearby allies: spacing N, kin true = only its own',
  '  design; alone it wanders).',
  '  Any move takes weave 0-1, dodge true, power 0.2-1. Two move clauses in',
  '  one state are averaged: "move boids | move seek power 0.6" is a flock',
  '  that drifts at the player.',
  'fire KIND: none | aimed | lead lead BULLETSPEED | ring count N | fan',
  '  count N spread R | spiral rate R | backshot | turrets (fire from every',
  '  square part — free) | burst count N (N shots down one line in quick',
  '  succession) | heavy (one big slow shot that takes 3 point-defense zaps;',
  '  costs 3 shots of the cap, so charge first). Add range N (fire only',
  '  within) and every S.',
  'enter ACTION (runs once on entering the state): dash player|away|center',
  '  [power P] | blink beside|away|center (away = an escape: it lands in',
  '  half the time) | shield SECONDS | spawn NAME |',
  '  fireRate SECONDS | charge SECONDS (a visible wind-up, 0.4-3 s: banks',
  '  one second of the fire cap per second charged, so the next burst or',
  '  heavy can exceed the cap; and the next dash becomes a lunge, blink',
  '  lands sooner, shield lasts twice as long, spawn brings three —',
  '  whichever comes first spends it). A dash carries ~150 px, a charged',
  '  dash ~450 px: charge within that range of the player, or the lunge',
  '  falls short. A full charge nothing spends within 4 s dissipates, so',
  '  the state after "charged" must fire or use an ability, not wait.',
  '  Several enter clauses are fine.',
  'next COND -> STATE: dist<N, dist>N, hp<F (fraction, or points if > 1),',
  '  hp>F, playerHp<F, playerHp>F (the player hull, same rule), allies<N,',
  '  allies>N (other enemies within 400 px), kin<N, kin>N (of those, the',
  '  same design as this body), wave<N, wave>N (all of these also take',
  '  <=, >= and =), after:S, chance:P,',
  '  watched, unwatched, hit (took damage in the last tick — NOT death; the',
  '  program runs only while the body is alive), threatened (a player',
  '  bullet within 120 px), charged (the charge is full), nearCenter,',
  '  farFromCenter, canDash, canBlink,',
  '  canShield, canSpawn, always; !COND or "not COND" negates one',
  '  (next !threatened -> hunt). There are no other senses (no facing,',
  '  angle or speed): use watched/unwatched for where the player looks.',
  '  Several next clauses, checked in order. Every state must be reached',
  '  from the start state through transitions, or it never runs.',
  '  A next back to the SAME state re-enters it: its enter actions run',
  '  again and its timer resets — "nest: move hold | enter spawn MINI |',
  '  next after:2 -> nest" spawns a MINI every two seconds.',
  'A state that charges leaves ONLY through its "next charged -> STATE"',
  'transition (its other transitions wait): finishing the charge is the',
  'only way out. Charge then release, as states:',
  '  wind: move band min 260 max 340 dir 1 | enter charge 1.5 | next charged -> release',
  '  release: move strafe dir 1 | fire burst count 6 | next after:0.7 -> wind',
  'parts (large/boss) are text too: SHOOTER@0, SHARD@tip1, BASTION@3(SHARD@1, MINI@all)',
  '  — REF@MOUNT, children in parentheses.',
  'snake (large/boss): snake: MINI, MINI, SHOOTER x 24 — this design is the head,',
  '  the named designs repeat behind it; ~30 segments typical.',
  'Features are read off the program: any fire but none/turrets costs',
  '"fire", dash/blink/shield/spawn actions cost theirs. 1-8 states.',
  'A swarm that gathers, then attacks as one wave once enough of it is near',
  '(with a timeout, so leftovers that never fill a pack still attack):',
  '  gather: move boids kin true | move center power 0.4 | next kin>4 -> wave | next after:5 -> wave',
  '  wave: move boids kin true | move seek power 1',
  'Lines starting with # are comments — use them to note the idea behind a state.',
  'GRAMMAR (EBNF):',
  '  program  = { line } ;   line = "start" NAME | NAME ":" clauses | clauses ;',
  '  clauses  = clause { "|" clause } ;',
  '  clause   = "move" KIND {key value} | "fire" KIND {key value}',
  '           | "enter" ACTION [value] {key value} | "next" cond "->" NAME ;',
  '  cond     = ("dist"|"hp"|"playerHp"|"allies"|"kin"|"wave") ("<"|">") NUMBER',
  '           | ("after"|"chance") ":" NUMBER',
  '           | "watched" | "unwatched" | "hit" | "threatened" | "charged"',
  '           | "nearCenter" | "farFromCenter"',
  '           | "canDash" | "canBlink" | "canShield" | "canSpawn" | "always" ;',
  '  parts    = part { "," part } ;   part = NAME "@" MOUNT [ "(" parts ")" ] ;',
].join('\n');

/** Language reference for the system prompt (JSON form, for backends that take real objects). */
export const FST_REFERENCE = [
  'BEHAVIOR LANGUAGE: a design is a chain of STATES. Each tick the current',
  "state's transitions are checked in order (the first true one switches",
  'state, running its enter actions once), then its move steers and its fire',
  'pattern fires when the cooldown allows. Submit it as the `behavior`',
  'argument of design_enemy:',
  '  behavior: { start: "approach", states: [',
  '    { name: "approach", move: {kind: "seek", weave: 0.4}, fire: {kind: "aimed", range: 400},',
  '      next: [{when: "dist<180", goto: "lunge"}] },',
  '    { name: "lunge", move: {kind: "seek", power: 1}, enter: [{action: "dash", toward: "player"}],',
  '      next: [{when: "after:0.8", goto: "approach"}] } ] }',
  'move.kind: seek (at the player) | flee | intercept (lead the player) |',
  '  orbit {radius, dir} | band {min, max, dir} (hold a distance band and',
  '  strafe) | strafe {dir} | wander | center (go to the middle, then idle) |',
  '  hold (stand still) | bounce (straight line, reflect off walls) | escort',
  '  (formation beside the nearest ally) | boids {spacing, kin: true}',
  '  (flock with nearby allies, or only its own design; alone it wanders).',
  '  Any move takes weave 0-1 (sine',
  '  sway), dodge true (sidestep bullets), power 0.2-1. moves: [m1, m2]',
  '  averages two moves (boids + seek: a flock drifting at the player).',
  'fire.kind: none | aimed | lead {lead: bulletSpeed} | ring {count} | fan',
  '  {count, spread} | spiral {rate} | backshot (away from the player) |',
  '  turrets (fire from every square part — free, no "fire" feature) |',
  '  burst {count} (N shots down one line in quick succession) | heavy',
  '  (one big slow shot that takes 3 point-defense zaps; costs 3 shots of',
  '  the cap, so charge first).',
  '  range: only fire within N px. every: seconds between volleys.',
  'enter: actions run once on entering the state: {action: "dash", toward:',
  '  "player"|"away"|"center", power} | {action: "blink", to: "beside"|',
  '  "away"|"center"} (away = an escape: it lands in half the time) |',
  '  {action: "shield", seconds} | {action: "spawn",',
  '  name} | {action: "fireRate", seconds} | {action: "charge", seconds}',
  '  (a visible wind-up, 0.4-3 s: banks one second of the fire cap per',
  '  second charged, so the next burst or heavy can exceed the cap; and',
  '  the next dash becomes a lunge, blink lands sooner, shield lasts twice',
  '  as long, spawn brings three — whichever comes first spends it). A dash',
  '  carries ~150 px, a charged dash ~450 px: charge within that range of',
  '  the player, or the lunge falls short. A full charge nothing spends',
  '  within 4 s dissipates, so the state after "charged" must fire or use',
  '  an ability, not wait.',
  'next[].when: dist<N, dist>N, hp<F (fraction), hp>F, playerHp<F, playerHp>F',
  '  (the player hull, same rule), allies<N, allies>N (other enemies within',
  '  400 px), kin<N, kin>N (of those, the same design as this body), wave<N, wave>N (all of these also take <=, >= and =), after:S (seconds in',
  '  state), chance:P (per tick), watched (the player faces you),',
  '  unwatched, hit (took damage in the last tick — NOT death; the program runs while the body is alive),',
  '  threatened (a player bullet within 120 px), charged (the charge is full), nearCenter, farFromCenter,',
  '  canDash, canBlink, canShield, canSpawn, always. A next back to the SAME',
  '  state re-enters it (enter actions run again, timer resets): {name: "nest",',
  '  enter: [{action: "spawn", name: "MINI"}], next: [{when: "after:2", goto: "nest"}]} spawns every 2 s.',
  'A state that charges leaves ONLY through its {when: "charged"} transition (its other transitions wait): finishing the charge is the only way out.',
  'Charge then release, as states: {name: "wind", move: {kind: "band", min: 260, max: 340},',
  '  enter: [{action: "charge", seconds: 1.5}], next: [{when: "charged", goto: "release"}]},',
  '  {name: "release", move: {kind: "strafe"}, fire: {kind: "burst", count: 6}, next: [{when: "after:0.7", goto: "wind"}]}',
  'A swarm that gathers, then attacks as one wave once enough of it is near (with a timeout, so leftovers that never fill a pack still attack):',
  '  {name: "gather", moves: [{kind: "boids", kin: true}, {kind: "center", power: 0.4}], next: [{when: "kin>4", goto: "wave"}, {when: "after:5", goto: "wave"}]},',
  '  {name: "wave", moves: [{kind: "boids", kin: true}, {kind: "seek", power: 1}]}',
  'Features are read off the program: any fire but none/turrets costs',
  '"fire", dash/blink/shield/spawn actions cost theirs. Do not declare',
  'features yourself. 1-8 states; a state with no next is terminal.',
].join('\n');

/** Roster designs as programs, for the few-shot history in FST mode. */
export const FST_ROSTER: Record<string, FstSpec> = {
  CHASER: { start: 'hunt', states: [{ name: 'hunt', move: { kind: 'seek', weave: 0.5 } }] },
  MINI: { start: 'swarm', states: [{ name: 'swarm', move: { kind: 'seek', weave: 0.35 } }] },
  SWARM: {
    start: 'gather',
    states: [
      { name: 'gather', move: { kind: 'boids', spacing: 40, kin: true }, moves: [{ kind: 'boids', spacing: 40, kin: true }, { kind: 'center', power: 0.5 }], next: [{ when: 'kin>4', goto: 'wave' }, { when: 'after:5', goto: 'wave' }] },
      { name: 'wave', move: { kind: 'boids', spacing: 40, kin: true }, moves: [{ kind: 'boids', spacing: 40, kin: true }, { kind: 'seek', power: 1 }] },
    ],
  },
  SPLITTER: {
    start: 'drift',
    states: [
      { name: 'drift', move: { kind: 'seek', weave: 0.3, power: 0.9 }, next: [{ when: 'hp<0.5', goto: 'beeline' }] },
      { name: 'beeline', move: { kind: 'intercept', speed: 75 } },
    ],
  },
  SHOOTER: {
    start: 'snipe',
    states: [{ name: 'snipe', move: { kind: 'band', min: 250, max: 340, dir: 1 }, fire: { kind: 'aimed', range: 560 } }],
  },
  WEAVER: {
    start: 'weave',
    states: [{ name: 'weave', move: { kind: 'seek', weave: 0.8, dodge: true }, fire: { kind: 'aimed', range: 380 } }],
  },
  PHASER: {
    start: 'hang',
    states: [
      { name: 'hang', move: { kind: 'band', min: 300, max: 380, dir: 1 }, next: [{ when: 'after:1.6', goto: 'jump' }] },
      { name: 'jump', move: { kind: 'hold' }, enter: [{ action: 'blink', to: 'beside' }, { action: 'fireRate', seconds: 0.25 }], next: [{ when: 'always', goto: 'burst' }] },
      { name: 'burst', move: { kind: 'strafe', dir: 1 }, fire: { kind: 'fan', count: 3, spread: 0.35 }, next: [{ when: 'after:0.8', goto: 'retreat' }] },
      { name: 'retreat', move: { kind: 'flee', power: 0.8 }, enter: [{ action: 'fireRate', seconds: 1.4 }], next: [{ when: 'after:1.4', goto: 'hang' }] },
    ],
  },
  SHARD: {
    start: 'circle',
    states: [
      { name: 'circle', move: { kind: 'orbit', radius: 230, dir: 1 }, fire: { kind: 'aimed', range: 460 }, next: [{ when: 'after:3', goto: 'lunge' }] },
      { name: 'lunge', move: { kind: 'seek', power: 0.6 }, enter: [{ action: 'dash', toward: 'player' }], next: [{ when: 'after:0.8', goto: 'circle' }] },
    ],
  },
  BASTION: {
    start: 'advance',
    states: [{ name: 'advance', move: { kind: 'seek', weave: 0.35, power: 0.5 }, fire: { kind: 'turrets', range: 520 } }],
  },
  WYRM: {
    start: 'hunt',
    states: [
      { name: 'hunt', move: { kind: 'seek', weave: 0.9, power: 0.8 }, next: [{ when: 'after:4', goto: 'circle' }] },
      { name: 'circle', move: { kind: 'orbit', radius: 260, dir: 1 }, next: [{ when: 'after:4', goto: 'hunt' }] },
    ],
  },
};

/** Tool-argument form of a roster program (JsonValue for the synthesized history). */
export function fstRosterArg(name: string): JsonValue | null {
  const spec = FST_ROSTER[name];
  return spec ? (JSON.parse(JSON.stringify(spec)) as JsonValue) : null;
}
