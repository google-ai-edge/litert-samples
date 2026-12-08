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

import { allEntries, recordLlmOutcome, recordLlmSpawn } from '../ai/enemy-catalog';
import { ENEMY_WORKER_SOURCE } from '../ai/enemy-worker-source';
import fstBundle from '../ai/lib/fst.js?brain';
import { S } from './state';
import { isFiring } from './gamepad';
import { TAU, clamp, dist2, rand, randInt } from './utils';
import { burst, flash, floatText } from './fx';
import { sfx } from './audio';
import { currentWaveDps, averageSpawnHp, recordEnemySpawnHp, recordBuiltinDeath } from './stats';
import { debugLogEvent } from './debug';
import { UPG } from './upgrades';
import type { Enemy, EnemyClass, LlmAllyView, LlmCommand, LlmEnemyDef, LlmEnemyRuntime, LlmTickState, SimFingerprint } from './types';
import { defByName, fodderDef, isCatalogDef, rosterDefs } from '../ai/roster';
import { FIRE_RATE_CAP, classOf, partFires } from '../ai/feature-budget';
import { economyHp } from '../ai/hp-economy';
import { partViews, resolveComposite, sectionWorldPos } from './composite';
import { buildColliders, collidersExtent } from './collide';
import { buildSnake, releaseSnake, translateSnake, updateSnake } from './snake';

// --- tuning ---------------------------------------------------------------
const TICK_MS = 66; // worker brains tick ~15x per second
const ACK_TIMEOUT_MS = 900; // no 'ok' within this window => hung brain
const INIT_TIMEOUT_MS = 3000; // worker must report 'ready' within this
const LLM_ACCEL = 900; // px/s^2 per unit of api.acc()
const MAX_OWNED_BULLETS = 16; // composite multi-turret bodies need the headroom

// --- ability verbs (engine-enforced cooldowns and budgets) ------------------
const DASH_CD_S = 1.6;
const DASH_SPEED = 520; // px/s burst, decays at DASH_DECAY: carries ~150 px
const DASH_DECAY = 3.5;
const BLINK_CD_S = 3.5;
const BLINK_WINDUP_S = 1.0; // telegraph before the jump lands: the destination outline shows for this long
const BLINK_FLEE_MARGIN = 40; // a jump this much farther from the player counts as fleeing (half wind-up)
const FIRE_RATE_MIN_S = 0.25;
const FIRE_RATE_MAX_S = 3;
const BLINK_MIN_PLAYER_DIST = 70; // never land on the player
const SHIELD_CD_S = 5;
const SHIELD_MAX_S = 2;
// summoning is continual but paced by what is summoned (below), and each
// summoner keeps at most SPAWN_LIVE_CAP of its minions alive at once
// the summon cooldown follows what is summoned, halving a rung at a time
// down the classes: a boss laying a LARGE snake waits SPAWN_BASE_CD_S,
// a medium half that, a small a quarter, a tiny an eighth
const SPAWN_BASE_CD_S = 4;
const SPAWN_CD_BY_MINION: Record<EnemyClass, number> = {
  large: SPAWN_BASE_CD_S,
  medium: SPAWN_BASE_CD_S / 2,
  small: SPAWN_BASE_CD_S / 4,
  tiny: SPAWN_BASE_CD_S / 8,
  boss: SPAWN_BASE_CD_S, // never summoned; keeps the record total
};
// summon time is banked: a body that has not summoned for a while can
// release a whole clutch when its program next asks (one spawn command
// releases as many as the bank affords). Starts with one base cooldown
// so the first summon lands at once; holds two.
const SPAWN_BANK_MAX_S = SPAWN_BASE_CD_S * 2;
const SPAWN_BANK_START_S = SPAWN_BASE_CD_S;
const SPAWN_LIVE_CAP: Record<EnemyClass, number> = { tiny: 0, small: 0, medium: 3, large: 6, boss: 10 };
const SPAWN_ARENA_CAP = 60; // no summoning into an already packed arena
// a carried snake segment keeps its brain and its verbs (fire, shield,
// summon, charge) but at this fraction of the normal rate — there are
// thirty of them; movement verbs are the head's business
const CARRIED_RATE = 0.1;

// --- charge ---------------------------------------------------------------
// api.charge(seconds): a visible wind-up (draw.ts drawCharge) that BANKS
// fire — while charging, the fire-token bucket may fill past the class cap
// by one cap per second charged (up to CHARGE_BANK_MAX_S seconds) — and,
// once complete, makes the next ability bigger: a dash becomes a lunge, a
// blink lands sooner, a shield lasts twice as long, a spawn brings three.
// Whatever fires or triggers first spends the charge.
const CHARGE_MIN_S = 0.4;
const CHARGE_MAX_S = 3;
const CHARGE_BANK_MAX_S = 3;
// a completed charge that nothing spends dissipates after this long, so a
// body cannot sit glowing "charged" for good (from the logs: a mine that
// charged, then held still waiting for a player who never came in range)
const CHARGE_HOLD_S = 4;
// a charged dash is a lunge: faster and it decays at half the rate, so it
// carries ~450 px (three dashes' worth) and sheds afterimages on the way
const CHARGED_DASH_MULT = 1.5;
const CHARGED_DASH_DECAY = DASH_DECAY * 0.5;
const CHARGED_DASH_TRAIL_S = 0.7;
const CHARGED_BLINK_WINDUP_S = 0.5;
const CHARGED_SHIELD_MULT = 2;
const CHARGED_SPAWN_COUNT = 3;
// burst: shots along one line at BURST_GAP_S intervals (api.burst), each
// spending a fire token, so its length is bounded by the bucket
const BURST_GAP_S = 0.08;
const BURST_MAX = 8;
// a heavy shot (api.shootHeavy) spends this many tokens: bigger, slower,
// and point defense needs HEAVY_HP zaps to clear it
const HEAVY_TOKENS = 3;
const HEAVY_HP = 3;
const HEAVY_SIZE_MULT = 2.2;
const HEAVY_SPEED_MULT = 0.75;

// --- edge-idle drift ----------------------------------------------------------
// A brain that only reacts when the player is near (ambush, freeze, escort)
// spawns at the arena edge and sits there. Sitting in the MIDDLE is fine;
// sitting at the edge is a dud. After IDLE_AFTER_S stationary while in the
// outer band, the engine walks the body toward the center at DRIFT_SPEED
// until it is inside the central zone; any movement of its own cancels it.
const IDLE_SPEED = 12; // px/s: below this the body counts as stationary
const IDLE_AFTER_S = 2;
const DRIFT_SPEED = 45; // px/s
const CENTER_ZONE = 0.28; // fraction of the shorter arena side: inside this radius idling is allowed

interface WorkerOutbound {
  type: 'ready' | 'fatal' | 'ok';
  error?: string;
  cmds?: LlmCommand[];
}

let cachedWorkerUrl: string | null = null;
let cachedFstUrl: string | null = null;

// roster brains ship a build-time bundle (they import /lib helpers); the
// blob URL for each is created once and shared by every instance
const bundleUrls = new Map<string, string>();

/** Blob URL of the build-time bundled FST interpreter (/lib/fst.js). */
function fstLibUrl(): string {
  if (!cachedFstUrl) {
    cachedFstUrl = URL.createObjectURL(new Blob([fstBundle], { type: 'text/javascript' }));
  }
  return cachedFstUrl;
}

/** Blob URL of a def's bundled brain, or null for FST program brains. */
function brainBundleUrl(def: LlmEnemyDef): string | null {
  if (def.bundleUrl) return def.bundleUrl;
  if (!def.bundle) return null;
  let url = bundleUrls.get(def.bundle);
  if (!url) {
    url = URL.createObjectURL(new Blob([def.bundle], { type: 'text/javascript' }));
    bundleUrls.set(def.bundle, url);
  }
  return url;
}

function workerUrl(): string {
  if (!cachedWorkerUrl) {
    cachedWorkerUrl = URL.createObjectURL(new Blob([ENEMY_WORKER_SOURCE], { type: 'text/javascript' }));
  }
  return cachedWorkerUrl;
}

export function edgeSpawnAt(): { x: number; y: number } {
  const m = 30;
  let x = m;
  let y = m;
  for (let i = 0; i < 8; i++) {
    const side = randInt(0, 3);
    if (side === 0) { x = rand(m, S.W - m); y = m; }
    else if (side === 1) { x = rand(m, S.W - m); y = S.H - m; }
    else if (side === 2) { x = m; y = rand(m, S.H - m); }
    else { x = S.W - m; y = rand(m, S.H - m); }
    if (dist2(x, y, S.player.x, S.player.y) > 300 * 300) break;
  }
  return { x, y };
}

// --- brain dry-run ----------------------------------------------------------
// New brains are simulated for ~6s against a scripted moving target before
// they are allowed into the arena. The sim runs on a shared worker using the
// same sandbox, so a hanging brain is terminated without touching the page.

export interface LlmSimResult {
  ok: boolean;
  reason: string;
  moved: number;
  pathLen: number;
  shots: number;
  fingerprint: SimFingerprint | null;
  /** Mean cos(shot angle − direction to target) over the run; -1 = every shot fired away. */
  aimAlign: number;
  /** Verbs the brain called during the run (feature-budget cross-check). */
  used: SimUsedVerbs;
  /** Program brains: seconds per state, transition order, move kind per state. */
  stateTrace: SimStateTrace | null;
}

export interface SimStateTrace {
  time: Record<string, number>;
  path: string[];
  moves: Record<string, string>;
}

export interface SimUsedVerbs {
  shoot: boolean;
  /** Part refs fired from via shootFrom ('' = the core). */
  shootFrom: string[];
  dash: boolean;
  blink: boolean;
  shield: boolean;
  spawn: boolean;
}

const NO_VERBS: SimUsedVerbs = { shoot: false, shootFrom: [], dash: false, blink: false, shield: false, spawn: false };

const SIM_STEPS = 90; // ~6s of ticks at 15 Hz — long enough for orbits and bands to show
const SIM_TIMEOUT_MS = 2500;
const SIM_MIN_PATH_PX = 150; // total distance travelled over the run
const SIM_MIN_SPREAD_PX = 40; // furthest point reached from spawn (orbits end near home, jitter never leaves)

let simWorker: Worker | null = null;
let simPending: ((r: LlmSimResult) => void) | null = null;
let simChain: Promise<unknown> = Promise.resolve();

/** The nonce the current sim worker's genuine replies carry. */
let simNonce = '';

function killSimWorker(): void {
  if (simWorker) {
    simWorker.terminate();
    simWorker = null;
  }
}

function failSim(reason: string): LlmSimResult {
  return { ok: false, reason, moved: 0, pathLen: 0, shots: 0, fingerprint: null, aimAlign: 0, used: NO_VERBS, stateTrace: null };
}

function simulateInner(def: LlmEnemyDef): Promise<LlmSimResult> {
  return new Promise((resolve) => {
    if (!simWorker) {
      simWorker = new Worker(workerUrl());
      // the sandbox's own replies carry this; a brain posting from inside the worker cannot know it
      const nonce = `${Math.random().toString(36).slice(2)}${Math.random().toString(36).slice(2)}`;
      simNonce = nonce;
      simWorker.postMessage({ type: 'nonce', nonce });
      simWorker.onmessage = (ev: MessageEvent) => {
        const msg = ev.data as {
          type: string;
          nonce?: string;
          moved?: number;
          pathLen?: number;
          spread?: number;
          shots?: number;
          fingerprint?: SimFingerprint;
          aimAlign?: number;
          used?: SimUsedVerbs;
          stateTrace?: SimStateTrace | null;
          error?: string;
        };
        // only the sandbox's own replies settle a sim: a brain that calls
        // postMessage itself (any type, any fields) is ignored
        if ((msg.type !== 'fatal' && msg.type !== 'simResult') || msg.nonce !== simNonce) return;
        const done = simPending;
        simPending = null;
        if (!done) return;
        if (msg.type === 'fatal') {
          killSimWorker();
          done(failSim(String(msg.error ?? 'crashed').slice(0, 140)));
          return;
        }
        const moved = msg.moved ?? 0;
        const pathLen = msg.pathLen ?? 0;
        const spread = msg.spread ?? 0;
        if (pathLen < SIM_MIN_PATH_PX || spread < SIM_MIN_SPREAD_PX) {
          done({
            ok: false,
            reason: 'barely moved (path ' + Math.round(pathLen) + 'px, never further than ' + Math.round(spread) + 'px from spawn in 6s)',
            moved,
            pathLen,
            shots: msg.shots ?? 0,
            fingerprint: msg.fingerprint ?? null,
            aimAlign: msg.aimAlign ?? 0,
            used: msg.used ?? NO_VERBS,
            stateTrace: msg.stateTrace ?? null,
          });
        } else {
          done({
            ok: true, reason: '', moved, pathLen, shots: msg.shots ?? 0,
            fingerprint: msg.fingerprint ?? null, aimAlign: msg.aimAlign ?? 0, used: msg.used ?? NO_VERBS,
            stateTrace: msg.stateTrace ?? null,
          });
        }
      };
      simWorker.onerror = () => {
        killSimWorker();
        const done = simPending;
        simPending = null;
        done?.(failSim('worker script error'));
      };
    }
    const timer = setTimeout(() => {
      killSimWorker();
      const done = simPending;
      simPending = null;
      done?.(failSim('sim timed out (infinite loop?)'));
    }, SIM_TIMEOUT_MS);
    simPending = (r) => {
      clearTimeout(timer);
      resolve(r);
    };
    const parts = partViews(resolveComposite(def));
    if (def.program) {
      simWorker.postMessage({ type: 'sim-fst', fstUrl: fstLibUrl(), spec: def.program, speed: def.speed, steps: SIM_STEPS, parts });
    } else {
      const url = brainBundleUrl(def);
      if (!url) {
        clearTimeout(timer);
        simPending = null;
        resolve(failSim('missing brain bundle or FST program'));
        return;
      }
      simWorker.postMessage({ type: 'sim-bundled', url, speed: def.speed, steps: SIM_STEPS, parts });
    }
  });
}

/** Dry-run a brain; sims are serialized because they share one worker. */
export function simulateLlmBrain(def: LlmEnemyDef): Promise<LlmSimResult> {
  const run = simChain.then(() => simulateInner(def));
  simChain = run.then(
    () => undefined,
    () => undefined,
  );
  return run;
}

// Movement fingerprints of the hand-built roster, simulated once so new
// designs can be compared against them (catalog designs keep theirs on
// their catalog entry).
const rosterFingerprints = new Map<string, SimFingerprint>();
let rosterFingerprintRun: Promise<void> | null = null;

export function ensureRosterFingerprints(): Promise<void> {
  if (!rosterFingerprintRun) {
    rosterFingerprintRun = (async () => {
      for (const def of rosterDefs()) {
        if (def.enemyClass === 'boss') continue;
        const sim = await simulateLlmBrain(def);
        if (sim.fingerprint) rosterFingerprints.set(def.name, sim.fingerprint);
        else debugLogEvent(false, `${def.name}: roster fingerprint failed (${sim.reason})`);
      }
    })().catch((err: unknown) => {
      rosterFingerprintRun = null;
      debugLogEvent(false, 'roster fingerprints failed: ' + String(err).slice(0, 100));
    });
  }
  return rosterFingerprintRun;
}

/** Every known fingerprint (roster + catalog) except `excludeName`. */
export function knownFingerprints(excludeName: string, cls?: EnemyClass): Array<{ name: string; fingerprint: SimFingerprint }> {
  const out: Array<{ name: string; fingerprint: SimFingerprint }> = [];
  const sameClass = (def: LlmEnemyDef): boolean => !cls || classOf(def) === cls;
  for (const def of rosterDefs()) {
    const fingerprint = rosterFingerprints.get(def.name);
    if (fingerprint && def.name !== excludeName && sameClass(def)) out.push({ name: def.name, fingerprint });
  }
  for (const e of allEntries()) {
    if (e.success && e.fingerprint && e.def.name !== excludeName && sameClass(e.def)) out.push({ name: e.def.name, fingerprint: e.fingerprint });
  }
  return out;
}

/**
 * Per-vertex radius multipliers for an irregular silhouette: a random
 * pattern with the design's rotational symmetry (period sides/symmetry),
 * mirrored across the nose axis when asked. Vertices range from
 * 1 - 0.65*irregularity to 1 + irregularity, so even irregularity 1 keeps
 * every vertex well clear of the center.
 */
export function makeVertexScales(def: LlmEnemyDef): number[] {
  const sym = Math.max(1, Math.round(def.symmetry ?? 1));
  const period = Math.max(1, Math.round(def.sides / sym));
  const irr = def.irregularity ?? 0.25;
  const pattern = Array.from({ length: period }, () => {
    const r = Math.random() * 2 - 1;
    return r < 0 ? 1 + r * 0.65 * irr : 1 + r * irr;
  });
  if (def.mirror) {
    // reflect across the nose axis: vertex i and vertex -i match
    for (let i = 1; i < period; i++) {
      const j = period - i;
      if (j > i) {
        const m = (pattern[i]! + pattern[j]!) / 2;
        pattern[i] = m;
        pattern[j] = m;
      }
    }
  }
  return Array.from({ length: def.sides }, (_, i) => pattern[i % period]!);
}

function createWorkerEnemy(def: LlmEnemyDef, at: { x: number; y: number }): Enemy {
  // silhouette: per-vertex radius multipliers tiled with the design's
  // rotational symmetry (mean ~1); parts mount on this actual outline
  // director designs carry their deformation (drawn once at design time, so
  // every instance is the same recognizable shape); roster bodies draw one
  const vertexScales = def.vertexScales ?? makeVertexScales(def);
  const sections = resolveComposite(def, undefined, 0, vertexScales);
  // collision against the drawn silhouette (collide.ts): built once per instance
  const colliders = buildColliders(def, sections, vertexScales);
  const e: Enemy = {
    type: def.builtinType ?? 'llm',
    x: at.x,
    y: at.y,
    vx: 0,
    vy: 0,
    r: def.radius,
    hp: def.maxHp,
    maxHp: def.maxHp,
    speed: def.speed,
    points: def.points,
    color: def.color,
    sides: def.sides,
    rot: 0,
    dead: false,
    orbCd: 0,
  };
  const rt: LlmEnemyRuntime = {
    worker: new Worker(workerUrl()),
    def,
    cmds: [],
    vertexScales,
    sections,
    extent: collidersExtent(colliders),
    colliders,
    fireTime: 0,
    evasiveTime: 0,
    kbx: 0,
    kby: 0,
    ready: false,
    lastAck: performance.now(),
    lastTickSent: 0,
    bornPerf: performance.now(),
    bornAt: S.time,
    shootTimer: 1.2,
    recorded: false,
    dvx: 0,
    dvy: 0,
    dashDecay: DASH_DECAY,
    dashTrail: 0,
    dashCd: 0,
    blinkCd: 0,
    shieldCd: 0,
    shieldUntil: 0,
    spawnBank: SPAWN_BANK_START_S,
    summoner: null,
    hitsSinceTick: 0,
    blinkAt: 0,
    blinkWindup: BLINK_WINDUP_S,
    blinkTo: null,
    chargeStart: 0,
    chargeUntil: 0,
    charged: false,
    chargedAt: 0,
    fireBank: 0,
    burst: null,
    fireCooldown: null,
    blockedVerbs: new Set(),
    fireTokens: FIRE_RATE_CAP[classOf(def)],
    idleTime: 0,
    driftLogged: false,
  };
  e.llm = rt;
  rt.worker.onmessage = (ev: MessageEvent) => {
    if (e.llm !== rt) return; // disposed: a reply already in flight must not act on a dead body
    const msg = ev.data as WorkerOutbound;
    if (msg.type === 'ready') {
      rt.ready = true;
      rt.lastAck = performance.now();
    } else if (msg.type === 'fatal') {
      crashLlmEnemy(e, String(msg.error ?? 'unknown').slice(0, 140));
    } else if (msg.type === 'ok') {
      rt.lastAck = performance.now();
      const keep: LlmCommand[] = [];
      let fired = 0;
      for (const cmd of sanitizeCommands(msg.cmds)) {
        if (!verbAllowed(rt, cmd)) continue;
        if (rt.link && (cmd.c === 'acc' || cmd.c === 'vel' || cmd.c === 'dash' || cmd.c === 'blink')) continue; // carried: the head moves it
        // shoot/shootFrom are edge-triggered per batch: consecutive calls
        // within one tick form a volley (fans/spreads), then the cooldown
        // applies. shootFrom fires from a composite section's center.
        // every bullet, from the core or a turret, spends one fire token;
        // the bucket refills at the class cap (bullets/s), so bursts are
        // bounded by one second of fire
        if (cmd.c === 'shoot') {
          if (rt.shootTimer <= 0 && fired < 6 && rt.fireTokens >= 1 && fireLlmBullet(e, cmd.angle, cmd.speed)) {
            rt.fireTokens -= 1;
            fired++;
          }
        } else if (cmd.c === 'shootHeavy') {
          if (rt.shootTimer <= 0 && fired < 6 && rt.fireTokens >= HEAVY_TOKENS && fireLlmBullet(e, cmd.angle, cmd.speed, undefined, true)) {
            rt.fireTokens -= HEAVY_TOKENS;
            fired++;
          }
        } else if (cmd.c === 'burst') {
          // the first shot now, the rest on a timer (updateLlmEnemy)
          if (rt.shootTimer <= 0 && !rt.burst && fired === 0 && rt.fireTokens >= 1 && fireLlmBullet(e, cmd.angle, cmd.speed)) {
            rt.fireTokens -= 1;
            fired++;
            const left = clamp(Math.round(cmd.count), 1, BURST_MAX) - 1;
            if (left > 0) rt.burst = { angle: cmd.angle, left, next: S.time + BURST_GAP_S, speed: cmd.speed };
          }
        } else if (cmd.c === 'charge') {
          if (!rt.chargeUntil) {
            rt.chargeStart = S.time;
            rt.chargeUntil = S.time + clamp(cmd.seconds, CHARGE_MIN_S, CHARGE_MAX_S);
            rt.charged = false;
          }
        } else if (cmd.c === 'shootFrom') {
          if (rt.shootTimer <= 0 && fired < 6 && rt.fireTokens >= 1) {
            const sec = rt.sections?.[cmd.idx];
            if (sec && fireLlmBullet(e, cmd.angle, cmd.speed, sectionWorldPos(e, sec))) {
              rt.fireTokens -= 1;
              fired++;
            }
          }
        } else if (cmd.c === 'dash') {
          if (rt.dashCd <= 0) {
            rt.dashCd = DASH_CD_S;
            const charged = spendCharge(rt);
            const pw = clamp(cmd.power, 0.2, 1) * (charged ? CHARGED_DASH_MULT : 1);
            rt.dvx += Math.cos(cmd.angle) * DASH_SPEED * pw;
            rt.dvy += Math.sin(cmd.angle) * DASH_SPEED * pw;
            rt.dashDecay = charged ? CHARGED_DASH_DECAY : DASH_DECAY;
            rt.dashTrail = charged ? CHARGED_DASH_TRAIL_S : 0;
            burst(e.x, e.y, e.color, charged ? 16 : 8, charged ? 260 : 160, 2, 0.35);
          }
        } else if (cmd.c === 'blink') {
          if (rt.blinkCd <= 0 && !rt.blinkTo) beginBlink(e, cmd.x, cmd.y, spendCharge(rt) ? CHARGED_BLINK_WINDUP_S : BLINK_WINDUP_S);
        } else if (cmd.c === 'fireRate') {
          rt.fireCooldown = clamp(cmd.seconds, FIRE_RATE_MIN_S, FIRE_RATE_MAX_S);
        } else if (cmd.c === 'shield') {
          if (rt.shieldCd <= 0) {
            rt.shieldCd = SHIELD_CD_S;
            const max = SHIELD_MAX_S * (spendCharge(rt) ? CHARGED_SHIELD_MULT : 1);
            rt.shieldUntil = S.time + clamp(cmd.seconds, 0.3, max);
            flash(e.x, e.y, e.r * 1.2);
          }
        } else if (cmd.c === 'spawn') {
          // release what the bank affords (a charged spawn adds a clutch of three)
          let free = spendCharge(rt) ? CHARGED_SPAWN_COUNT : 0;
          for (let k = 0; k < 12 && canSummon(e); k++) {
            const probe = spawnCost(cmd.name, e);
            if (free <= 0 && rt.spawnBank < probe) break;
            const minion = spawnByName(cmd.name, e, e);
            if (!minion) break;
            if (free > 0) free--;
            else rt.spawnBank -= SPAWN_CD_BY_MINION[classOf(minion.llm!.def)];
          }
        } else keep.push(cmd);
      }
      if (fired > 0) {
        // a burst plays out before the cooldown starts counting
        rt.shootTimer = Math.max(FIRE_RATE_MIN_S, rt.fireCooldown ?? rt.def.attackCooldown) + (rt.burst ? rt.burst.left * BURST_GAP_S : 0);
        sfx.enemyShoot(); // one sound per volley, however many bullets it holds
        spendCharge(rt); // the banked tokens stay in the bucket; the ceiling drops back
      }
      rt.cmds = keep;
    }
  };
  rt.worker.onerror = () => crashLlmEnemy(e, 'worker script error');
  if (def.program) {
    rt.worker.postMessage({ type: 'init-fst', fstUrl: fstLibUrl(), spec: def.program });
  } else {
    const url = brainBundleUrl(def);
    if (url) rt.worker.postMessage({ type: 'init-bundled', url });
    else crashLlmEnemy(e, 'missing brain bundle or FST program');
  }
  return e;
}

/**
 * A brain runs with postMessage in scope and could forge an 'ok' message;
 * whatever arrives is validated field by field and anything malformed is
 * dropped, so the worst a forged message can do is nothing.
 */
function sanitizeCommands(raw: unknown): LlmCommand[] {
  if (!Array.isArray(raw)) return [];
  const out: LlmCommand[] = [];
  const fin = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
  for (const c of raw.slice(0, 64)) {
    if (!c || typeof c !== 'object') continue;
    const cmd = c as Record<string, unknown>;
    switch (cmd['c']) {
      case 'acc':
        if (fin(cmd['ax']) && fin(cmd['ay'])) out.push({ c: 'acc', ax: cmd['ax'], ay: cmd['ay'] });
        break;
      case 'vel':
        if (fin(cmd['vx']) && fin(cmd['vy'])) out.push({ c: 'vel', vx: cmd['vx'], vy: cmd['vy'] });
        break;
      case 'shoot':
        if (fin(cmd['angle'])) out.push({ c: 'shoot', angle: cmd['angle'], ...(fin(cmd['speed']) ? { speed: cmd['speed'] } : {}) });
        break;
      case 'shootFrom':
        if (fin(cmd['idx']) && fin(cmd['angle'])) {
          out.push({ c: 'shootFrom', idx: Math.round(cmd['idx']), angle: cmd['angle'], ...(fin(cmd['speed']) ? { speed: cmd['speed'] } : {}) });
        }
        break;
      case 'shootHeavy':
        if (fin(cmd['angle'])) out.push({ c: 'shootHeavy', angle: cmd['angle'], ...(fin(cmd['speed']) ? { speed: cmd['speed'] } : {}) });
        break;
      case 'burst':
        if (fin(cmd['angle'])) out.push({ c: 'burst', angle: cmd['angle'], count: fin(cmd['count']) ? cmd['count'] : 4, ...(fin(cmd['speed']) ? { speed: cmd['speed'] } : {}) });
        break;
      case 'charge':
        out.push({ c: 'charge', seconds: fin(cmd['seconds']) ? cmd['seconds'] : 1 });
        break;
      case 'dash':
        if (fin(cmd['angle'])) out.push({ c: 'dash', angle: cmd['angle'], power: fin(cmd['power']) ? cmd['power'] : 1 });
        break;
      case 'blink':
        if (fin(cmd['x']) && fin(cmd['y'])) out.push({ c: 'blink', x: cmd['x'], y: cmd['y'] });
        break;
      case 'shield':
        out.push({ c: 'shield', seconds: fin(cmd['seconds']) ? cmd['seconds'] : 1 });
        break;
      case 'spawn':
        out.push({ c: 'spawn', name: typeof cmd['name'] === 'string' ? cmd['name'].slice(0, 40) : '' });
        break;
      case 'fireRate':
        if (fin(cmd['seconds'])) out.push({ c: 'fireRate', seconds: cmd['seconds'] });
        break;
      default:
        break;
    }
  }
  return out;
}

/**
 * Feature-budget enforcement: a verb the design did not declare is
 * dropped (logged once per instance). Firing from a part that shoots on
 * its own is always allowed — that is the part's feature, not the body's.
 */
function verbAllowed(rt: LlmEnemyRuntime, cmd: LlmCommand): boolean {
  const features = rt.def.features ?? [];
  let need: string | null = null;
  if (cmd.c === 'shoot' || cmd.c === 'shootHeavy' || cmd.c === 'burst') need = 'fire';
  else if (cmd.c === 'shootFrom') {
    const sec = rt.sections?.[cmd.idx];
    need = sec && sec.depth > 0 && partFires(sec.ref) ? null : 'fire';
  } else if (cmd.c === 'dash' || cmd.c === 'blink' || cmd.c === 'shield') need = cmd.c;
  else if (cmd.c === 'spawn') need = 'summon';
  if (!need || (features as string[]).includes(need)) return true;
  if (!rt.blockedVerbs.has(need)) {
    rt.blockedVerbs.add(need);
    debugLogEvent(false, `${rt.def.name}: ignored ${need} — not in its declared features`);
  }
  return false;
}

/** Rotate `from` toward `to` by at most `step` radians (shortest way). */
function turnToward(from: number, to: number, step: number): number {
  let d = (to - from) % TAU;
  if (d > Math.PI) d -= TAU;
  if (d < -Math.PI) d += TAU;
  return from + clamp(d, -step, step);
}

/**
 * api.blink: a teleport that reads as one. The body charges for a short
 * wind-up (drawn collapsing, held still), then jumps: an implosion ring at
 * the origin, a streak to the destination, an expanding ring where it
 * lands, and a sound — so it never looks like a dropped frame.
 */
function beginBlink(e: Enemy, x: number, y: number, windup: number): void {
  const rt = e.llm!;
  let tx = clamp(x, e.r, S.W - e.r);
  let ty = clamp(y, e.r, S.H - e.r);
  const p = S.player;
  const d = Math.hypot(tx - p.x, ty - p.y);
  if (d < BLINK_MIN_PLAYER_DIST) {
    const a = d > 0.5 ? Math.atan2(ty - p.y, tx - p.x) : rand(0, TAU);
    tx = clamp(p.x + Math.cos(a) * BLINK_MIN_PLAYER_DIST, e.r, S.W - e.r);
    ty = clamp(p.y + Math.sin(a) * BLINK_MIN_PLAYER_DIST, e.r, S.H - e.r);
  }
  // a jump that takes the body farther from the player is an escape: it
  // lands in half the time (the destination warning still shows)
  const fleeing = Math.hypot(tx - p.x, ty - p.y) > Math.hypot(e.x - p.x, e.y - p.y) + BLINK_FLEE_MARGIN;
  if (fleeing) windup *= 0.5;
  rt.blinkCd = BLINK_CD_S;
  rt.blinkTo = { x: tx, y: ty };
  rt.blinkWindup = windup;
  rt.blinkAt = S.time + windup;
  // the destination is drawn as a red hatched outline of the body for the
  // whole wind-up (draw.ts drawBlinkWarning); the body itself collapses
  // only in the last third
  flash(e.x, e.y, e.r * 0.8);
}

function landBlink(e: Enemy): void {
  const rt = e.llm!;
  const to = rt.blinkTo;
  if (!to) return;
  rt.blinkTo = null;
  const from = { x: e.x, y: e.y };
  burst(from.x, from.y, e.color, 14, 240, 2.4, 0.4);
  S.lightningFx.push({ x1: from.x, y1: from.y, x2: to.x, y2: to.y, life: 0.16, maxLife: 0.16 });
  e.x = to.x;
  e.y = to.y;
  if (rt.chain) translateSnake(e, to.x - from.x, to.y - from.y); // a snake teleports whole
  e.vx = 0;
  e.vy = 0;
  rt.dvx = 0;
  rt.dvy = 0;
  rt.kbx = 0;
  rt.kby = 0;
  S.novas.push({ x: e.x, y: e.y, R: e.r * 2.6, life: 0.35, maxLife: 0.35, color: e.color });
  flash(e.x, e.y, e.r * 1.4);
  sfx.dash();
}

/** Where a pending blink will land, or null. */
export function blinkTarget(e: Enemy): { x: number; y: number } | null {
  return e.llm?.blinkTo ?? null;
}

/** 0..1 progress of a pending blink wind-up (0 when none) — the renderer collapses the body near the end. */
export function blinkWindup(e: Enemy): number {
  const rt = e.llm;
  if (!rt?.blinkTo) return 0;
  return clamp(1 - (rt.blinkAt - S.time) / rt.blinkWindup, 0, 1);
}

/** api.charge progress for the tick state and the renderer: 0 idle, 0-1 charging, 1 charged and waiting. */
export function chargeProgress(e: Enemy): number {
  const rt = e.llm;
  if (!rt || !rt.chargeUntil) return 0;
  if (rt.charged) return 1;
  return clamp((S.time - rt.chargeStart) / (rt.chargeUntil - rt.chargeStart), 0, 0.999);
}

/** How much of a completed charge's hold time is left (1 fresh, 0 about to fizzle); 1 while still charging. */
export function chargeHoldLeft(e: Enemy): number {
  const rt = e.llm;
  if (!rt?.charged) return 1;
  return clamp(1 - (S.time - rt.chargedAt) / CHARGE_HOLD_S, 0, 1);
}

/** Spend a completed charge: true when there was one (the caller applies its bonus). */
function spendCharge(rt: LlmEnemyRuntime): boolean {
  const had = rt.charged;
  rt.charged = false;
  rt.chargeStart = 0;
  rt.chargeUntil = 0;
  rt.fireBank = 0;
  return had;
}

/**
 * Spawn a named design next to `near` as its minion (api.spawn, death
 * effects). Only small/medium designs qualify — a summoner must not fork
 * bosses or composites — and unknown names fall back to MINI.
 */
/** The design a summon of `name` by `near` actually produces: the carry hierarchy, else fodder. */
function summonDef(name: string, near: { llm?: LlmEnemyRuntime | undefined }): LlmEnemyDef {
  let def = defByName(name);
  // summons follow the carry hierarchy: only lower classes, never
  // composites — except that a BOSS may summon a LARGE snake (its body is
  // built by spawnWorkerEnemy like any snake)
  const rank: Record<string, number> = { tiny: 0, small: 1, medium: 2, large: 3, boss: 4 };
  const summonerRank = near.llm ? rank[classOf(near.llm.def)]! : 4;
  const bossSnake = !!def?.snake && def.enemyClass === 'large' && summonerRank === 4;
  if (!def || def.enemyClass === 'boss' || (def.enemyClass === 'large' && !bossSnake) || (def.parts && !bossSnake) || rank[classOf(def)]! >= summonerRank) {
    def = fodderDef();
  }
  return def;
}

function spawnByName(name: string, near: { x: number; y: number; r: number; llm?: LlmEnemyRuntime | undefined }, summoner: Enemy | null = null): Enemy | null {
  const def = summonDef(name, near);
  const a = rand(0, TAU);
  const dist = near.r + def.radius + 6;
  const pos = {
    x: clamp(near.x + Math.cos(a) * dist, def.radius, S.W - def.radius),
    y: clamp(near.y + Math.sin(a) * dist, def.radius, S.H - def.radius),
  };
  const minion = spawnWorkerEnemy(def, pos, { x: Math.cos(a) * 160, y: Math.sin(a) * 160 });
  if (minion.llm) minion.llm.summoner = summoner;
  scaleLlmEnemyToWave(minion);
  if (isCatalogDef(def)) recordLlmSpawn(def);
  flash(pos.x, pos.y, def.radius);
  return minion;
}

/** Live minions this body has summoned. */
function liveMinions(e: Enemy): number {
  let n = 0;
  for (const o of S.enemies) if (!o.dead && o.llm?.summoner === e) n++;
  return n;
}

/** Seconds of summon time a spawn of `name` would cost this body (what spawnByName would actually spawn). */
function spawnCost(name: string, summoner: Enemy): number {
  const def = summonDef(name, summoner);
  return SPAWN_CD_BY_MINION[classOf(def)];
}

/** Room for one more minion: under this body's live cap and the arena cap. */
function canSummon(e: Enemy): boolean {
  return !!e.llm && liveMinions(e) < SPAWN_LIVE_CAP[classOf(e.llm.def)] && S.enemies.length < SPAWN_ARENA_CAP;
}

/** True while api.shield is absorbing player fire. */
export function isShielded(e: Enemy): boolean {
  const rt = e.llm;
  if (!rt) return false;
  if (rt.shieldUntil > S.time) return true;
  // a snake's shield covers the whole body: a carried segment is shielded while its head is
  const head = rt.link?.head;
  return !!head && !head.dead && !!head.llm && head.llm.shieldUntil > S.time;
}

/** Low-level spawn used by the wave system (silent, optional position/velocity). */
export function spawnWorkerEnemy(
  def: LlmEnemyDef,
  pos?: { x: number; y: number },
  vel?: { x: number; y: number },
): Enemy {
  const e = createWorkerEnemy(def, pos ?? edgeSpawnAt());
  if (vel) {
    e.vx = vel.x;
    e.vy = vel.y;
  }
  // hp economy: director designs get their hp from the player's measured
  // dps at every spawn (bosses keep the chain's number)
  if (def.toughness !== undefined && def.enemyClass !== 'boss') {
    e.maxHp = economyHp(def);
    e.hp = e.maxHp;
  }
  S.enemies.push(e);
  recordEnemySpawnHp(e.maxHp);
  if (def.snake) buildSnake(e);
  return e;
}

/**
 * Late-round LLM designs must stay relevant: HP scales ~6%/wave (cap ~2.2x
 * at wave 20), mirroring the built-in roster's growth.
 */
export function scaleLlmEnemyToWave(e: Enemy): void {
  if (e.llm?.def.toughness !== undefined) return; // the hp economy already tracks the player's dps
  if (e.llm?.def.custom) return; // the player asked for these stats as written
  const m = 1 + Math.min(S.wave, 20) * 0.06;
  e.maxHp = Math.max(1, Math.round(e.maxHp * m));
  e.hp = e.maxHp;
}

/** Featured spawn used by the AI Director and prototypes (announced). */
export function spawnLlmEnemy(def: LlmEnemyDef): Enemy {
  const e = createWorkerEnemy(def, edgeSpawnAt());
  scaleLlmEnemyToWave(e);
  S.enemies.push(e);
  if (def.snake) buildSnake(e); // the body follows the head in (needs the head in the arena first)
  recordLlmSpawn(def);
  floatText(e.x, e.y - 30, def.name, def.color, 16, 2);
  sfx.wave();
  return e;
}

function buildTickState(e: Enemy): LlmTickState {
  const rt = e.llm!; // callers guarantee runtime presence
  const p = S.player;
  const threats: Array<{ x: number; y: number; vx: number; vy: number; d2: number }> = [];
  for (const b of S.bullets) {
    if (b.dead) continue;
    const d2 = dist2(b.x, b.y, e.x, e.y);
    if (d2 < 260 * 260) threats.push({ x: b.x, y: b.y, vx: b.vx, vy: b.vy, d2 });
  }
  threats.sort((a, b) => a.d2 - b.d2);
  const allies: Array<LlmAllyView & { d2: number }> = [];
  const myName = rt.def.name;
  let kin = 0;
  for (const o of S.enemies) {
    if (o === e || o.dead) continue;
    const d2 = dist2(o.x, o.y, e.x, e.y);
    if (d2 < 400 * 400) {
      const name = o.llm?.def.name ?? o.type.toUpperCase();
      if (name === myName) kin++;
      allies.push({ x: o.x, y: o.y, vx: o.vx, vy: o.vy, name, r: o.r, d2 });
    }
  }
  allies.sort((a, b) => a.d2 - b.d2);
  const hitsTaken = rt.hitsSinceTick;
  rt.hitsSinceTick = 0;
  return {
    x: e.x,
    y: e.y,
    vx: e.vx,
    vy: e.vy,
    hp: e.hp,
    maxHp: e.maxHp,
    age: S.time - rt.bornAt,
    time: S.time,
    wave: S.wave,
    canShoot: rt.shootTimer <= 0 && rt.fireTokens >= 1 && !rt.burst,
    player: { x: p.x, y: p.y, vx: p.vx, vy: p.vy, hp: p.hp, maxHp: p.maxHp, alive: p.alive },
    arena: { w: S.W, h: S.H },
    threats: threats.slice(0, 8).map(({ x, y, vx, vy }) => ({ x, y, vx, vy })),
    name: myName,
    allies: allies.slice(0, 6).map(({ x, y, vx, vy, name, r }) => ({ x, y, vx, vy, name, r })),
    nearby: allies.length,
    kin,
    hitsTaken,
    canDash: rt.dashCd <= 0,
    canBlink: rt.blinkCd <= 0,
    canShield: rt.shieldCd <= 0,
    canSpawn: rt.spawnBank >= SPAWN_CD_BY_MINION.tiny && canSummon(e),
    charge: chargeProgress(e),
    playerAngle: p.angle,
    parts: partViews(rt.sections),
    stats: { dps: currentWaveDps(), kills: S.stats.waveKills },
    avgSpawnHp: averageSpawnHp(),
    upgradeCount: (Object.keys(UPG) as Array<keyof typeof UPG>).reduce(
      (sum, id) => sum + (S.owned[id] || 0),
      0,
    ),
  };
}

/** Fire one bullet; false when this body already owns its bullet cap. */
function fireLlmBullet(e: Enemy, angle: number, speed?: number, origin?: { x: number; y: number }, heavy = false): boolean {
  const rt = e.llm!; // callers guarantee runtime presence
  let owned = 0;
  for (const b of S.eBullets) {
    if (!b.dead && b.owner === e) owned++;
  }
  if (owned >= MAX_OWNED_BULLETS) return false;
  const bs = clamp(speed ?? rt.def.bulletSpeed, 80, 480) * (heavy ? HEAVY_SPEED_MULT : 1);
  const br = clamp(rt.def.bulletSize ?? 5, 2, 10) * (heavy ? HEAVY_SIZE_MULT : 1);
  const a = angle + rand(-0.03, 0.03);
  const ox = origin?.x ?? e.x;
  const oy = origin?.y ?? e.y;
  S.eBullets.push({
    x: ox,
    y: oy,
    vx: Math.cos(a) * bs,
    vy: Math.sin(a) * bs,
    life: 5,
    r: br,
    owner: e,
    ...(heavy ? { heavy: true, hp: HEAVY_HP } : {}),
    dead: false,
  });
  flash(ox, oy, heavy ? 16 : 8);
  return true;
}

export function updateLlmEnemy(e: Enemy, dt: number): void {
  const rt = e.llm;
  if (!rt) return;
  // a carried snake segment: the head places it (snake.ts); its brain
  // waits, and it comes loose on its own if the head is gone
  if (rt.link) {
    const head = rt.link.head;
    if (head.dead || !head.llm?.chain) {
      rt.link = undefined;
      rt.bornAt = S.time;
    }
  }
  // carried: the brain still ticks and may fire, shield, summon or charge
  // (at CARRIED_RATE), but the head moves the body
  const carried = !!rt.link;
  const rate = carried ? CARRIED_RATE : 1;
  const now = performance.now();
  // watchdog: only judge latency while a tick is actually outstanding,
  // otherwise long pauses would look like hangs
  if (!rt.ready && now - rt.bornPerf > INIT_TIMEOUT_MS) {
    crashLlmEnemy(e, 'init timeout');
    return;
  }
  if (
    rt.ready &&
    now - rt.lastAck > ACK_TIMEOUT_MS &&
    now - rt.lastTickSent <= ACK_TIMEOUT_MS
  ) {
    crashLlmEnemy(e, 'tick timeout (possible infinite loop)');
    return;
  }
  if (rt.ready && now - rt.lastTickSent >= TICK_MS) {
    // nothing outstanding (previous tick acked, or none sent yet): the
    // ack clock starts with this tick, so a pause never reads as a hang
    if (rt.lastAck >= rt.lastTickSent) rt.lastAck = now;
    rt.lastTickSent = now;
    rt.worker.postMessage({ type: 'tick', state: buildTickState(e) });
  }
  // survival stats: only time where the player is actively firing counts
  if (isFiring()) rt.fireTime += dt;
  // benching metrics: time spent pressed against a wall, or moving away
  // from the player while already far — a design that mostly does this is
  // not a threat and is dropped from spawn pools (see enemy-catalog)
  {
    const m = e.r + 12;
    const nearWall = e.x <= m || e.x >= S.W - m || e.y <= m || e.y >= S.H - m;
    const dx = S.player.x - e.x;
    const dy = S.player.y - e.y;
    const d = Math.hypot(dx, dy) || 1;
    const sp = Math.hypot(e.vx, e.vy);
    const away = d > 300 && sp > 20 && (e.vx * dx + e.vy * dy) / (d * sp) < -0.5;
    if (nearWall || away) rt.evasiveTime += dt;
  }
  rt.shootTimer = Math.max(0, rt.shootTimer - dt * rate);
  rt.dashCd = Math.max(0, rt.dashCd - dt);
  rt.blinkCd = Math.max(0, rt.blinkCd - dt);
  const fireCap = FIRE_RATE_CAP[classOf(rt.def)];
  if (rt.chargeUntil) {
    // charging banks fire: the bucket ceiling rises by one cap per second
    // charged; once complete the charge waits (and glows) until spent
    rt.fireBank = Math.min(fireCap * CHARGE_BANK_MAX_S, fireCap * (Math.min(S.time, rt.chargeUntil) - rt.chargeStart));
    if (!rt.charged && S.time >= rt.chargeUntil) {
      rt.charged = true;
      rt.chargedAt = S.time;
      flash(e.x, e.y, rt.extent * 1.4);
    } else if (rt.charged && S.time - rt.chargedAt >= CHARGE_HOLD_S) {
      // held too long: the charge fizzles
      spendCharge(rt);
      burst(e.x, e.y, e.color, 10, 90, 1.5, 0.4);
    }
    // sparks converging on the body while it charges
    if (Math.random() < dt * 30) {
      const a = rand(0, TAU);
      const d = rt.extent * 2.4;
      const t = 0.3;
      S.particles.push({ x: e.x + Math.cos(a) * d, y: e.y + Math.sin(a) * d, vx: (-Math.cos(a) * d) / t, vy: (-Math.sin(a) * d) / t, life: t, maxLife: t, color: e.color, s: 1.6, drag: 0 });
    }
  }
  // tokens refill at the cap; banked tokens above it are only ever spent
  const ceiling = fireCap + rt.fireBank;
  rt.fireTokens = Math.min(Math.max(ceiling, rt.fireTokens), rt.fireTokens + fireCap * dt * rate);
  // a burst in progress: one shot per gap while tokens last
  while (rt.burst && S.time >= rt.burst.next) {
    if (rt.fireTokens >= 1 && fireLlmBullet(e, rt.burst.angle, rt.burst.speed)) {
      rt.fireTokens -= 1;
      rt.burst.left--;
      rt.burst.next += BURST_GAP_S;
      if (rt.burst.left <= 0) rt.burst = null;
    } else rt.burst = null;
  }
  if (rt.blinkTo) {
    // wind-up: hold position and ignore steering until the jump lands
    // (a dash burst or ram knockback from the same tick is held too)
    const hold = Math.exp(-12 * dt);
    e.vx *= hold;
    e.vy *= hold;
    rt.dvx *= hold;
    rt.dvy *= hold;
    rt.kbx *= hold;
    rt.kby *= hold;
    rt.cmds = rt.cmds.filter((c) => c.c !== 'acc' && c.c !== 'vel');
    if (S.time >= rt.blinkAt) landBlink(e);
  }
  rt.shieldCd = Math.max(0, rt.shieldCd - dt * rate);
  rt.spawnBank = Math.min(SPAWN_BANK_MAX_S, rt.spawnBank + dt * rate);
  if (carried) return; // the head places it (snake.ts); no physics, drift or facing of its own

  // apply latest movement commands, then physics
  for (const cmd of rt.cmds) {
    if (cmd.c === 'acc') {
      e.vx += clamp(cmd.ax, -1, 1) * LLM_ACCEL * dt;
      e.vy += clamp(cmd.ay, -1, 1) * LLM_ACCEL * dt;
    } else if (cmd.c === 'vel') {
      const m = Math.min(1, e.speed / (Math.hypot(cmd.vx, cmd.vy) || 1));
      e.vx = cmd.vx * m;
      e.vy = cmd.vy * m;
    }
  }
  // brief grace period: let spawn bursts (splitter shards) fly unclamped
  if (S.time - rt.bornAt >= 0.4) {
    const damp = Math.exp(-0.6 * dt);
    e.vx *= damp;
    e.vy *= damp;
    const sp = Math.hypot(e.vx, e.vy);
    if (sp > e.speed) {
      e.vx *= e.speed / sp;
      e.vy *= e.speed / sp;
    }
  }
  // external knockback (ram bounces off large/boss bodies) — decays and
  // ignores the speed clamp so slow giants visibly recoil
  e.x += rt.kbx * dt;
  e.y += rt.kby * dt;
  const kd = Math.exp(-8 * dt);
  rt.kbx *= kd;
  rt.kby *= kd;
  // dash burst: same idea, slower decay, so a lurker can lunge past its speed
  e.x += rt.dvx * dt;
  e.y += rt.dvy * dt;
  const dd = Math.exp(-rt.dashDecay * dt);
  rt.dvx *= dd;
  rt.dvy *= dd;
  if (rt.dashTrail > 0) {
    // charged lunge: afterimages shed behind the body
    rt.dashTrail -= dt;
    const back = Math.atan2(-rt.dvy, -rt.dvx);
    for (let k = 0; k < 2; k++) {
      const a = back + rand(-0.4, 0.4);
      const m = rand(30, 120);
      const life = rand(0.2, 0.4);
      S.particles.push({ x: e.x + rand(-3, 3), y: e.y + rand(-3, 3), vx: Math.cos(a) * m, vy: Math.sin(a) * m, life, maxLife: life, color: e.color, s: rand(1.5, 3), drag: 3 });
    }
  }
  e.x += e.vx * dt;
  e.y += e.vy * dt;
  // edge-idle drift (see the constants above)
  if (S.time - rt.bornAt >= 0.5 && !rt.blinkTo) {
    const moving = Math.hypot(e.vx, e.vy) + Math.hypot(rt.dvx, rt.dvy) > IDLE_SPEED;
    rt.idleTime = moving ? 0 : rt.idleTime + dt;
    if (rt.idleTime >= IDLE_AFTER_S) {
      const cx = S.W / 2;
      const cy = S.H / 2;
      const dx = cx - e.x;
      const dy = cy - e.y;
      const d = Math.hypot(dx, dy) || 1;
      if (d > CENTER_ZONE * Math.min(S.W, S.H)) {
        e.x += (dx / d) * DRIFT_SPEED * dt;
        e.y += (dy / d) * DRIFT_SPEED * dt;
        if (!rt.driftLogged) {
          rt.driftLogged = true;
          debugLogEvent(null, `${rt.def.name}: idle at the arena edge — drifting toward the center`, true);
        }
      }
    }
  }
  if ((e.x < e.r && e.vx < 0) || (e.x > S.W - e.r && e.vx > 0)) e.vx *= -0.6;
  if ((e.y < e.r && e.vy < 0) || (e.y > S.H - e.r && e.vy > 0)) e.vy *= -0.6;
  if (rt.chain) updateSnake(e, dt);
  e.x = clamp(e.x, e.r, S.W - e.r);
  e.y = clamp(e.y, e.r, S.H - e.r);
  // orientation: tip 0 / the facing axis is body-frame angle 0
  const facing = rt.def.facing ?? 'spin';
  if (facing === 'player') {
    e.rot = turnToward(e.rot, Math.atan2(S.player.y - e.y, S.player.x - e.x), 8 * dt);
  } else if (facing === 'heading') {
    if (Math.hypot(e.vx, e.vy) > 12) e.rot = turnToward(e.rot, Math.atan2(e.vy, e.vx), 10 * dt);
  } else {
    e.rot += dt * 2;
  }
}

function crashLlmEnemy(e: Enemy, reason: string): void {
  if (!e.llm) return;
  const name = e.llm.def.name;
  if (e.llm.chain) releaseSnake(e);
  disposeLlmRuntime(e, { failed: true, reason });
  e.dead = true;
  debugLogEvent(false, `${name} malfunctioned in the arena: ${reason}`);
  burst(e.x, e.y, '#ff5cf4', 20, 300, 3.5, 0.6);
  flash(e.x, e.y, 24);
  floatText(e.x, e.y - e.r - 12, 'MALFUNCTION', '#ff5cf4', 14, 1.2);
  sfx.boom(false);
}

/** Terminate the worker and write the attempt into the catalog (once). */
export function disposeLlmRuntime(e: Enemy, opts: { failed?: boolean; reason?: string } = {}): void {
  const rt = e.llm;
  if (!rt) return;
  e.llm = undefined;
  if (!rt.recorded) {
    rt.recorded = true;
    const age = S.time - rt.bornAt;
    // success means the brain WORKED (no crash, hang or malfunction) —
    // dying fast is a balance signal, not a failure. Gating the
    // replacement pools on survival made fodder-sized designs drop out
    // and let the greyscale roster back in.
    const success = !opts.failed;
    if (rt.def.builtinType) recordBuiltinDeath(rt.fireTime);
    recordLlmOutcome(rt.def.name, {
      success,
      ageSeconds: age,
      reason: opts.failed ? (opts.reason ?? 'unknown failure') : '',
      fireTime: rt.fireTime,
      evasiveTime: rt.evasiveTime,
    });
  }
  rt.worker.terminate();
}

export function terminateAllLlmEnemies(): void {
  for (const e of S.enemies) {
    if (e.llm) disposeLlmRuntime(e, { reason: 'run ended' });
  }
}
