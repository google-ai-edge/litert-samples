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

// FST interpreter — runs a declarative behavior program (a chain of states
// with movement, fire, entry actions and transitions) as an enemy brain.
// The director's "FST" style has the model describe an enemy in this small
// language instead of writing JavaScript; the engine turns the spec into
// `import { runFst } from '/lib/fst.js'; export const update = runFst(SPEC)`.
//
// SPEC = { start: "name", states: [ { name, move, fire?, enter?, next } ] }
//   move:  { kind, ...args }  kinds: seek | flee | intercept | orbit | band |
//          strafe | wander | center | hold | bounce | escort | boids
//          args: radius (orbit), min/max (band), dir (1|-1, orbit/band/strafe),
//          weave (0-1 sine sway), dodge (true: sidestep bullets), power (0.2-1),
//          spacing and kin true (boids: flock only with its own design)
//   moves: [ move, move ]  optional: several moves averaged (boids + seek =
//          a flock that drifts toward the player)
//   fire:  { kind, ...args }  kinds: none | aimed | lead | ring | fan | spiral |
//          backshot | turrets | burst | heavy
//          args: count (ring/fan/burst), spread (fan, radians),
//          rate (spiral, rad/s), range (only fire within this distance),
//          every (seconds between volleys via api.setFireRate)
//          burst: `count` shots down one line in quick succession (api.burst);
//          heavy: one big slow shot that point defense must zap three times
//          (api.shootHeavy, costs 3 fire tokens — charge first)
//   enter: [ { action, ...args } ]  once, on entering the state:
//          dash {toward: player|away|center, power} | blink {to: beside|away|center}
//          (a blink away from the player lands in half the wind-up)
//          | shield {seconds} | spawn {name} | fireRate {seconds}
//          | charge {seconds}: a visible wind-up that banks fire (the next
//          volley may exceed the class cap) and boosts the next ability
//   next:  [ { when, goto } ]  evaluated in order every tick (goto the same
//          state re-enters it: enter actions run again, the timer resets —
//          how a state repeats a spawn or dash every N seconds); `when` is one of
//          dist<N  dist>N  hp<F  hp>F  playerHp<F  playerHp>F  allies<N
//          allies>N (enemies within 400 px)  kin<N  kin>N (same design within
//          400 px — a swarm that attacks once enough of it has gathered)
//          wave<N  wave>N  after:S  watched  unwatched  hit
//          threatened (a player bullet within 120 px)  charged (the charge is
//          full)  nearCenter  farFromCenter  canDash  canBlink  canShield
//          canSpawn  chance:P (per-tick probability)  always
//          A state that charges (enter charge) leaves only through its
//          `charged` transition while the charge is in progress or waiting:
//          the only way out of a charging state is to finish charging.
import {
  toPlayer, flee, intercept, orbit, holdBand, strafe, wander, toCenter, nearCenter,
  dodge, blend, drive, dist, escort, flock, kin,
} from '/lib/steer.js';
import { cone, ring } from '/lib/patterns.js';
import { spiral, turrets, fireFrom } from '/lib/aim.js';

const TAU = Math.PI * 2;

function parseWhen(when) {
  const w = String(when).trim();
  let m;
  // numeric senses compared with < > <= >= = ; hp and playerHp read a
  // fraction of max when the number is 1 or less, hit points above that
  // "dist<200 && !threatened" / "hit || watched": all of / any of several
  if (w.includes('||') || w.includes('&&')) {
    const any = w.includes('||');
    const tests = w.split(any ? /\s*\|\|\s*/ : /\s*&&\s*/).map((p) => parseWhen(p));
    if (tests.some((t) => !t)) return null;
    return any ? (s, ctx) => tests.some((t) => t(s, ctx)) : (s, ctx) => tests.every((t) => t(s, ctx));
  }
  // "!threatened" / "not hit": the negation of any condition
  if ((m = /^(?:!|not\s+)\s*(.+)$/i.exec(w))) {
    const inner = parseWhen(m[1].trim());
    return inner ? (s, ctx) => !inner(s, ctx) : null;
  }
  if ((m = /^(dist|hp|playerHp|allies|kin|wave)\s*(<=|>=|<|>|==|=)\s*(\d+(?:\.\d+)?)$/i.exec(w))) {
    const key = m[1].toLowerCase();
    const op = m[2];
    const n = +m[3];
    const read = SENSES[key];
    const cmp = op === '<' ? (v) => v < n : op === '>' ? (v) => v > n : op === '<=' ? (v) => v <= n : op === '>=' ? (v) => v >= n : (v) => v === n;
    return (s) => cmp(read(s, n));
  }
  if ((m = /^after\s*:\s*(\d+(?:\.\d+)?)$/.exec(w))) { const t = +m[1]; return (s, ctx) => s.time - ctx.enteredAt >= t; }
  if ((m = /^chance\s*:\s*(\d+(?:\.\d+)?)$/.exec(w))) { const p = +m[1]; return () => Math.random() < p; }
  switch (w) {
    case 'watched': return (s) => watched(s);
    case 'unwatched': return (s) => !watched(s);
    case 'hit': return (s) => s.hitsTaken > 0;
    case 'threatened': return (s) => threatened(s);
    case 'charged': return (s) => s.charge >= 1;
    case 'nearCenter': return (s) => nearCenter(s);
    case 'farFromCenter': return (s) => !nearCenter(s);
    case 'canDash': return (s) => s.canDash;
    case 'canBlink': return (s) => s.canBlink;
    case 'canShield': return (s) => s.canShield;
    case 'canSpawn': return (s) => s.canSpawn;
    case 'always': return () => true;
    default: return null;
  }
}

/** Enemies within 400 px: the uncapped count when the engine sends one, else the ally list. */
function nearby(s) {
  return typeof s.nearby === 'number' ? s.nearby : s.allies.length;
}

/** What each numeric condition reads (n is the number it is compared with, for the hp fraction rule). */
const SENSES = {
  dist: (s) => dist(s),
  hp: (s, n) => (n > 1 ? s.hp : s.hp / s.maxHp),
  playerhp: (s, n) => (n > 1 ? s.player.hp : s.player.hp / s.player.maxHp),
  allies: (s) => nearby(s),
  kin: (s) => s.kin || 0,
  wave: (s) => s.wave,
};

/** Is a player bullet within 120 px? */
function threatened(s) {
  for (let i = 0; i < s.threats.length; i++) {
    const t = s.threats[i];
    if (Math.hypot(t.x - s.x, t.y - s.y) < 120) return true;
  }
  return false;
}

/** Is the player's nose within ~35 degrees of pointing at this body? */
function watched(s) {
  const toMe = Math.atan2(s.y - s.player.y, s.x - s.player.x);
  let d = (s.playerAngle - toMe) % TAU;
  if (d > Math.PI) d -= TAU;
  if (d < -Math.PI) d += TAU;
  return Math.abs(d) < 0.6;
}

function moveVector(s, mv, ctx) {
  const dir = mv.dir === -1 ? -1 : 1;
  let v;
  switch (mv.kind) {
    case 'seek': v = toPlayer(s); break;
    case 'flee': v = flee(s, s.player.x, s.player.y); break;
    case 'intercept': v = intercept(s, mv.speed || 150); break;
    case 'orbit': v = orbit(s, mv.radius || 220, dir); break;
    case 'band': v = blend([holdBand(s, mv.min || 240, mv.max || 320), 1], [strafe(s, dir), 0.8]); break;
    case 'strafe': v = strafe(s, dir); break;
    case 'wander': v = wander(s, ctx.seed); break;
    case 'center': v = nearCenter(s) ? { x: 0, y: 0 } : toCenter(s); break;
    case 'escort': v = s.allies.length ? escort(s, dir) : toPlayer(s); break;
    case 'boids': {
      // flock with the allies in range; alone, it wanders (a lone boid
      // sitting still would be a dud at the arena edge)
      const f = flock(s, mv.spacing || 48, mv.kin ? kin(s) : s.allies);
      v = f.x || f.y ? f : wander(s, ctx.seed);
      break;
    }
    case 'bounce': {
      // straight line, reflecting off the arena walls like a billiard ball
      if (s.x < 30 && Math.cos(ctx.heading) < 0) ctx.heading = Math.PI - ctx.heading;
      if (s.x > s.arena.w - 30 && Math.cos(ctx.heading) > 0) ctx.heading = Math.PI - ctx.heading;
      if (s.y < 30 && Math.sin(ctx.heading) < 0) ctx.heading = -ctx.heading;
      if (s.y > s.arena.h - 30 && Math.sin(ctx.heading) > 0) ctx.heading = -ctx.heading;
      v = { x: Math.cos(ctx.heading), y: Math.sin(ctx.heading) };
      break;
    }
    case 'hold':
    default:
      v = { x: 0, y: 0 };
  }
  if (mv.weave) {
    const w = Math.sin(s.time * 3 + ctx.seed) * Math.min(1, mv.weave);
    v = { x: v.x - v.y * w, y: v.y + v.x * w };
  }
  if (mv.dodge) v = blend([v, 1], [dodge(s, 90, 1.5), 1.2]);
  return v;
}

function fireVolley(s, api, fr) {
  if (!fr || fr.kind === 'none' || !s.canShoot || !s.player.alive) return;
  if (fr.range && dist(s) > fr.range) return;
  const at = api.aimAtPlayer(fr.kind === 'lead' ? fr.lead || 300 : 0);
  switch (fr.kind) {
    case 'aimed':
    case 'lead': api.shoot(at); break;
    case 'ring': for (const a of ring(fr.count || 6)) api.shoot(a); break;
    case 'fan': for (const a of cone(at, fr.count || 3, fr.spread || 0.5)) api.shoot(a); break;
    case 'spiral': api.shoot(spiral(s, fr.rate || 4)); break;
    case 'backshot': api.shoot(at + Math.PI); break;
    case 'burst': api.burst(at, fr.count || 4); break;
    case 'heavy': api.shootHeavy(at); break;
    case 'turrets': {
      const guns = turrets(s).filter((i) => i !== 0);
      for (const i of guns) {
        const p = s.parts[i];
        fireFrom(api, i, [api.aimAtPlayer(0, s.x + p.dx, s.y + p.dy)]);
      }
      break;
    }
    default: break;
  }
}

function runEnter(s, api, actions) {
  for (const a of actions || []) {
    switch (a.action) {
      case 'dash': {
        const at = api.aimAtPlayer();
        const angle = a.toward === 'away' ? at + Math.PI : a.toward === 'center' ? Math.atan2(s.arena.h / 2 - s.y, s.arena.w / 2 - s.x) : at;
        api.dash(angle, a.power || 1);
        break;
      }
      case 'blink': {
        let x, y;
        if (a.to === 'center') { x = s.arena.w / 2; y = s.arena.h / 2; }
        else if (a.to === 'away') { const at = api.aimAtPlayer() + Math.PI; x = s.x + Math.cos(at) * 320; y = s.y + Math.sin(at) * 320; }
        else { const ang = Math.random() * TAU; x = s.player.x + Math.cos(ang) * (a.distance || 160); y = s.player.y + Math.sin(ang) * (a.distance || 160); }
        api.blink(x, y);
        break;
      }
      case 'shield': api.shield(a.seconds || 1); break;
      case 'charge': api.charge(a.seconds || 1); break;
      case 'spawn': api.spawn(a.name || ''); break;
      case 'fireRate': api.setFireRate(a.seconds || 1); break;
      default: break;
    }
  }
}

/** Build a brain update(s, api) from a spec. Per-instance state lives in the closure. */
export function runFst(spec) {
  const states = new Map();
  for (const st of spec.states || []) states.set(st.name, st);
  const compiled = new Map();
  for (const st of states.values()) {
    compiled.set(st.name, (st.next || []).map((t) => ({ test: parseWhen(t.when) || (() => false), goto: t.goto, when: String(t.when).trim() })));
  }
  const ctx = { current: spec.start, enteredAt: null, seed: Math.random() * TAU, heading: Math.random() * TAU, fresh: true };
  // trace: seconds spent per state and the order of transitions, read by
  // the dry run so a failure can say which state the body was stuck in
  const trace = { time: {}, path: [], last: null };
  const update = function update(s, api) {
    let st = states.get(ctx.current) || states.values().next().value;
    if (!st) return;
    if (trace.last !== null) trace.time[ctx.current] = (trace.time[ctx.current] || 0) + (s.time - trace.last);
    trace.last = s.time;
    if (!trace.path.length || trace.path[trace.path.length - 1] !== ctx.current) trace.path.push(ctx.current);
    if (ctx.fresh) {
      ctx.fresh = false;
      ctx.enteredAt = s.time;
      if (st.fire && st.fire.every) api.setFireRate(st.fire.every);
      runEnter(s, api, st.enter);
    }
    // transitions first, so a state can hand off before acting. A state
    // that started a charge leaves only through `charged` until the charge
    // is spent (finishing it is the only way out)
    const locked = s.charge > 0 && charges(st);
    for (const t of compiled.get(st.name) || []) {
      if (locked && t.when !== 'charged') continue;
      if (t.test(s, ctx) && states.has(t.goto)) {
        // a transition to the state itself re-enters it: the timer resets
        // and the enter actions run again ("next after:2 -> nest" in nest
        // spawns every two seconds)
        ctx.current = t.goto;
        ctx.enteredAt = s.time;
        st = states.get(t.goto);
        if (st.fire && st.fire.every) api.setFireRate(st.fire.every);
        runEnter(s, api, st.enter);
        break;
      }
    }
    const mvs = movesOf(st);
    let v;
    let power = 0;
    if (mvs.length === 1) {
      v = moveVector(s, mvs[0], ctx);
      power = mvs[0].power || 1;
    } else {
      // several moves: the average of their steering, at their mean power
      v = blend(...mvs.map((m) => [moveVector(s, m, ctx), 1]));
      for (const m of mvs) power += (m.power || 1) / mvs.length;
    }
    drive(api, v, power);
    fireVolley(s, api, st.fire);
  };
  update.trace = trace;
  update.moves = Object.fromEntries([...states.values()].map((st) => [st.name, movesOf(st).map((m) => m.kind).join('+')]));
  return update;
}

/** Does this state start a charge on entry? */
function charges(st) {
  return (st.enter || []).some((a) => a.action === 'charge');
}

/** The move list of a state: `moves` when given, else the single `move`. */
function movesOf(st) {
  if (Array.isArray(st.moves) && st.moves.length) return st.moves;
  return [st.move || { kind: 'hold' }];
}

/** Kinds and condition words the validator accepts (kept next to the interpreter). */
export const FST_MOVES = ['seek', 'flee', 'intercept', 'orbit', 'band', 'strafe', 'wander', 'center', 'hold', 'bounce', 'escort', 'boids'];
export const FST_FIRES = ['none', 'aimed', 'lead', 'ring', 'fan', 'spiral', 'backshot', 'turrets', 'burst', 'heavy'];
export const FST_ACTIONS = ['dash', 'blink', 'shield', 'spawn', 'fireRate', 'charge'];
export const FST_WHEN = ['dist<N', 'dist>N', 'hp<F', 'hp>F', 'playerHp<F', 'playerHp>F', 'allies<N', 'allies>N', 'kin<N', 'kin>N', 'wave<N', 'wave>N', 'after:S', 'chance:P', 'watched', 'unwatched', 'hit', 'threatened', 'charged', 'nearCenter', 'farFromCenter', 'canDash', 'canBlink', 'canShield', 'canSpawn', 'always'];
