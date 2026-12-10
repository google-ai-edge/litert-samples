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

// Bootstrap source for LLM enemy brains, loaded as a Blob-URL Web Worker.
// The LLM-authored code arrives via postMessage ('init') and is evaluated
// inside the worker only — a crash or hang here can never touch the page,
// and the main thread terminates misbehaving workers.
//
// Kept as a plain string (no backticks / ${} inside) so it can be embedded
// safely and bundled without a worker plugin.
export const ENEMY_WORKER_SOURCE = `
'use strict';
let updateFn = null;
// Brain code runs in this same global, so it could call postMessage and
// hand the page a forged sim result. The real replies go through this
// reference captured before any brain loads, and carry a nonce the page
// sent before any brain loaded and keeps checking.
const post = self.postMessage.bind(self);
let nonce = null;

// The api object handed to update(): every verb records a command; the
// main thread applies them (with cooldowns and budgets) after the tick.
function makeApi(cmds, state) {
  // angle from this body (or a point) to the player; lead > 0 aims ahead
  // using the player's velocity and a bullet speed of lead px/s
  function aimAtPlayer(lead, fromX, fromY) {
    const fx = Number.isFinite(fromX) ? +fromX : state.x;
    const fy = Number.isFinite(fromY) ? +fromY : state.y;
    let tx = state.player.x, ty = state.player.y;
    if (Number.isFinite(lead) && lead > 0) {
      for (let i = 0; i < 2; i++) {
        const t = Math.hypot(tx - fx, ty - fy) / Math.max(60, +lead);
        tx = state.player.x + state.player.vx * t;
        ty = state.player.y + state.player.vy * t;
      }
    }
    return Math.atan2(ty - fy, tx - fx);
  }
  return {
    aimAtPlayer: aimAtPlayer,
    shootAtPlayer: function (offset, speed) {
      cmds.push({ c: 'shoot', angle: aimAtPlayer(0) + (Number.isFinite(offset) ? +offset : 0), speed: speed == null ? undefined : +speed });
    },
    acc: function (ax, ay) {
      if (Number.isFinite(ax) && Number.isFinite(ay)) cmds.push({ c: 'acc', ax: +ax, ay: +ay });
    },
    vel: function (vx, vy) {
      if (Number.isFinite(vx) && Number.isFinite(vy)) cmds.push({ c: 'vel', vx: +vx, vy: +vy });
    },
    shoot: function (angle, speed) {
      if (Number.isFinite(angle)) cmds.push({ c: 'shoot', angle: +angle, speed: speed == null ? undefined : +speed });
    },
    shootFrom: function (idx, angle, speed) {
      if (Number.isFinite(idx) && Number.isFinite(angle)) cmds.push({ c: 'shootFrom', idx: +idx, angle: +angle, speed: speed == null ? undefined : +speed });
    },
    dash: function (angle, power) {
      if (Number.isFinite(angle)) cmds.push({ c: 'dash', angle: +angle, power: Number.isFinite(power) ? +power : 1 });
    },
    blink: function (x, y) {
      if (Number.isFinite(x) && Number.isFinite(y)) cmds.push({ c: 'blink', x: +x, y: +y });
    },
    shield: function (seconds) {
      cmds.push({ c: 'shield', seconds: Number.isFinite(seconds) ? +seconds : 1 });
    },
    spawn: function (name) {
      cmds.push({ c: 'spawn', name: typeof name === 'string' ? name : '' });
    },
    shootHeavy: function (angle, speed) {
      if (Number.isFinite(angle)) cmds.push({ c: 'shootHeavy', angle: +angle, speed: speed == null ? undefined : +speed });
    },
    burst: function (angle, count, speed) {
      if (Number.isFinite(angle)) cmds.push({ c: 'burst', angle: +angle, count: Number.isFinite(count) ? +count : 4, speed: speed == null ? undefined : +speed });
    },
    charge: function (seconds) {
      cmds.push({ c: 'charge', seconds: Number.isFinite(seconds) ? +seconds : 1 });
    },
    setFireRate: function (seconds) {
      if (Number.isFinite(seconds)) cmds.push({ c: 'fireRate', seconds: +seconds });
    }
  };
}

let fstRunner = null;

function loadFst(fstUrl, spec) {
  if (!fstRunner) {
    self.__enemyBrain = undefined;
    importScripts(fstUrl);
    const b = self.__enemyBrain;
    if (!b || typeof b.runFst !== 'function') throw new Error('fst runtime did not export runFst');
    fstRunner = b.runFst;
  }
  return fstRunner(spec);
}

function loadBundled(url) {
  // bundled roster brains arrive as a build-time IIFE blob that assigns
  // __enemyBrain on the worker global (esbuild globalName); cleared first
  // so a bundle that fails to assign cannot inherit the previous sim's brain
  self.__enemyBrain = undefined;
  importScripts(url);
  const b = self.__enemyBrain;
  const fn = b && typeof b.update === 'function' ? b.update : null;
  if (!fn) throw new Error('bundled brain did not export an update function');
  return fn;
}

self.onmessage = function (e) {
  const msg = e.data;
  try {
    if (msg.type === 'nonce') {
      if (nonce === null) nonce = msg.nonce;
      return;
    }
    if (msg.type === 'init-fst') {
      updateFn = loadFst(msg.fstUrl, msg.spec);
      self.postMessage({ type: 'ready' });
      return;
    }
    if (msg.type === 'init-bundled') {
      updateFn = loadBundled(msg.url);
      self.postMessage({ type: 'ready' });
      return;
    }
    if (msg.type === 'tick') {
      if (!updateFn) return;
      const cmds = [];
      updateFn(msg.state, makeApi(cmds, msg.state));
      self.postMessage({ type: 'ok', cmds: cmds });
      return;
    }
    if (msg.type === 'sim-fst' || msg.type === 'sim-bundled') {
      const fn = msg.type === 'sim-fst' ? loadFst(msg.fstUrl, msg.spec) : loadBundled(msg.url);
      const res = runSimulation(fn, msg.speed || 120, msg.steps || 30, msg.parts || []);
      res.type = 'simResult';
      res.nonce = nonce;
      post(res);
      return;
    }
  } catch (err) {
    post({ type: 'fatal', nonce: nonce, error: String((err && err.stack) || err) });
  }
};

// Dry run: the brain chases a scripted target for ~6 s in a synthetic arena
// with bullets flying past and two allies nearby, so dodge/escort logic is
// exercised too. Returns a movement fingerprint (see fingerprint fields).
function runSimulation(simFn, speed, steps, parts) {
  const arena = { w: 1280, h: 800 };
  // the body starts near the left edge, like a real spawn: a design that
  // heads for the middle first (center, lurk) must actually travel
  let sx = arena.w * 0.08, sy = arena.h * 0.55;
  let svx = 0, svy = 0, dvx = 0, dvy = 0;
  const startX = sx, startY = sy;
  let pathLen = 0, shots = 0, t = 0;
  const abilities = { dash: 0, blink: 0, shield: 0, spawn: 0 };
  const dt = 1 / 15;
  let distSum = 0, turnSum = 0, lastHeading = null, spread = 0, aimSum = 0, aimN = 0;
  const used = { shoot: false, shootFrom: {}, dash: false, blink: false, shield: false, spawn: false };
  let canDash = true, canBlink = true, canShield = true, canSpawn = true;
  // api.charge in the dry run: progress runs to 1, and any fire or ability spends it
  let chargeStart = -1, chargeSecs = 1, charged = false;
  function chargeNow() {
    if (chargeStart < 0) return 0;
    if (charged) return 1;
    return Math.min(1, (t - chargeStart) / chargeSecs);
  }
  function spendCharge() { chargeStart = -1; charged = false; }
  for (let i = 0; i < steps; i++) {
    t += dt;
    // the target wanders at ~80 px/s — slower than any enemy, so range-
    // holding, orbiting and strafing styles actually show up in the path
    let tx = arena.w * 0.5 + Math.cos(t * 0.35) * 220;
    let ty = arena.h * 0.5 + Math.sin(t * 0.6) * 150;
    const pvx = -Math.sin(t * 0.35) * 77, pvy = Math.cos(t * 0.6) * 90;
    // in the middle third the target swings out to the body's spawn point,
    // so an ambusher that waits for dist<N gets its moment
    if (i >= steps / 3 && i < (2 * steps) / 3) {
      const k = Math.sin(((i - steps / 3) / (steps / 3)) * Math.PI);
      tx += (startX + 140 - tx) * k;
      ty += (startY - ty) * k;
    }
    // three bullets streaming from the target toward the brain
    const threats = [];
    for (let k = 0; k < 3; k++) {
      const f = ((t * 2 + k / 3) % 1);
      threats.push({
        x: tx + (sx - tx) * f, y: ty + (sy - ty) * f,
        vx: (sx - tx) * 2, vy: (sy - ty) * 2
      });
    }
    const allies = [
      { x: sx + 60, y: sy - 40, vx: svx, vy: svy, name: 'CHASER', r: 13 },
      { x: sx - 70, y: sy + 30, vx: svx, vy: svy, name: 'SHOOTER', r: 15 }
    ];
    const state = {
      x: sx, y: sy, vx: svx, vy: svy, hp: 3, maxHp: 3,
      age: t, time: t, wave: 5, canShoot: i % 2 === 0,
      player: { x: tx, y: ty, vx: pvx, vy: pvy, hp: 4, maxHp: 5, alive: true },
      // the player's facing runs through three phases so watch-dependent
      // brains (freeze when watched, attack from behind) get both cases:
      // first third looking straight at the brain, second third looking
      // away from it, last third along its own heading
      playerAngle: i < steps / 3
        ? Math.atan2(sy - ty, sx - tx)
        : i < (2 * steps) / 3
          ? Math.atan2(ty - sy, tx - sx)
          : Math.atan2(pvy, pvx),
      arena: arena,
      threats: threats,
      name: 'SELF',
      allies: allies,
      nearby: allies.length,
      kin: 0,
      // a synthetic hit now and then (from tick 20 on, every ~25 ticks) so
      // hit-driven logic runs — never on the first tick
      hitsTaken: i >= 20 && (i - 20) % 25 === 0 ? 1 : 0,
      canDash: canDash, canBlink: canBlink, canShield: canShield, canSpawn: canSpawn,
      charge: chargeNow(),
      parts: parts,
      stats: { dps: 6, kills: 10 }, avgSpawnHp: 2, upgradeCount: 3
    };
    const cmds = [];
    const api = makeApi(cmds, state);
    simFn(state, api);
    for (let c = 0; c < cmds.length; c++) {
      const cmd = cmds[c];
      if (cmd.c === 'acc') {
        svx += Math.max(-1, Math.min(1, cmd.ax)) * 900 * dt;
        svy += Math.max(-1, Math.min(1, cmd.ay)) * 900 * dt;
      } else if (cmd.c === 'vel') {
        const m = Math.min(1, speed / (Math.hypot(cmd.vx, cmd.vy) || 1));
        svx = cmd.vx * m;
        svy = cmd.vy * m;
      } else if (cmd.c === 'shoot' || cmd.c === 'shootFrom' || cmd.c === 'shootHeavy' || cmd.c === 'burst') {
        if (cmd.c === 'shootFrom') {
          const pv = parts[cmd.idx];
          used.shootFrom[pv ? pv.ref : ''] = true;
        } else used.shoot = true;
        if (state.canShoot) {
          shots += cmd.c === 'burst' ? Math.max(1, Math.min(8, Math.round(cmd.count))) : 1;
          // how well the shot points at the target (1 = dead on, -1 = away)
          aimSum += Math.cos(cmd.angle - Math.atan2(ty - sy, tx - sx));
          aimN++;
          spendCharge();
        }
      } else if (cmd.c === 'charge') {
        if (chargeStart < 0) { chargeStart = t; chargeSecs = Math.max(0.4, Math.min(3, cmd.seconds)); }
      } else if (cmd.c === 'dash') {
        used.dash = true;
        if (canDash) {
          spendCharge();
          canDash = false;
          abilities.dash++;
          const pw = Math.max(0.2, Math.min(1, cmd.power));
          dvx += Math.cos(cmd.angle) * 520 * pw;
          dvy += Math.sin(cmd.angle) * 520 * pw;
        }
      } else if (cmd.c === 'blink') {
        used.blink = true;
        if (canBlink) {
          spendCharge();
          canBlink = false;
          abilities.blink++;
          const bx = Math.max(16, Math.min(arena.w - 16, cmd.x));
          const by = Math.max(16, Math.min(arena.h - 16, cmd.y));
          pathLen += Math.hypot(bx - sx, by - sy);
          sx = bx; sy = by;
        }
      } else if (cmd.c === 'shield') {
        used.shield = true;
        if (canShield) { canShield = false; abilities.shield++; spendCharge(); }
      } else if (cmd.c === 'spawn') {
        used.spawn = true;
        if (canSpawn) { canSpawn = false; abilities.spawn++; spendCharge(); }
      }
    }
    if (chargeStart >= 0 && !charged && t - chargeStart >= chargeSecs) charged = true;
    // cooldowns come back once so a design can show it uses them twice
    if (i === 20) { canDash = true; canBlink = true; canShield = true; canSpawn = true; }
    const damp = Math.exp(-0.6 * dt);
    svx *= damp; svy *= damp;
    const sp = Math.hypot(svx, svy);
    if (sp > speed) { svx *= speed / sp; svy *= speed / sp; }
    const dd = Math.exp(-3.5 * dt);
    dvx *= dd; dvy *= dd;
    const ox = sx, oy = sy;
    sx += (svx + dvx) * dt; sy += (svy + dvy) * dt;
    if ((sx < 16 && svx < 0) || (sx > arena.w - 16 && svx > 0)) svx *= -0.6;
    if ((sy < 16 && svy < 0) || (sy > arena.h - 16 && svy > 0)) svy *= -0.6;
    sx = Math.max(16, Math.min(arena.w - 16, sx));
    sy = Math.max(16, Math.min(arena.h - 16, sy));
    const step = Math.hypot(sx - ox, sy - oy);
    pathLen += step;
    spread = Math.max(spread, Math.hypot(sx - startX, sy - startY));
    distSum += Math.hypot(tx - sx, ty - sy);
    if (step > 0.5) {
      const heading = Math.atan2(sy - oy, sx - ox);
      if (lastHeading !== null) {
        const dh = Math.abs(heading - lastHeading) % (Math.PI * 2);
        turnSum += dh > Math.PI ? Math.PI * 2 - dh : dh;
      }
      lastHeading = heading;
    }
  }
  return {
    type: 'simResult',
    moved: Math.hypot(sx - startX, sy - startY),
    pathLen: pathLen,
    spread: spread,
    shots: shots,
    aimAlign: aimN ? aimSum / aimN : 0,
    // program brains expose which states they sat in (see /lib/fst.js)
    stateTrace: simFn.trace ? { time: simFn.trace.time, path: simFn.trace.path, moves: simFn.moves || {} } : null,
    used: { shoot: used.shoot, shootFrom: Object.keys(used.shootFrom), dash: used.dash, blink: used.blink, shield: used.shield, spawn: used.spawn },
    abilities: abilities,
    // fingerprint: how the design moves, independent of where it started
    fingerprint: {
      straightness: pathLen > 0 ? Math.hypot(sx - startX, sy - startY) / pathLen : 0,
      meanDist: distSum / steps,
      turning: turnSum / steps,
      shots: shots,
      abilities: abilities.dash + abilities.blink + abilities.shield + abilities.spawn
    }
  };
}
`;
