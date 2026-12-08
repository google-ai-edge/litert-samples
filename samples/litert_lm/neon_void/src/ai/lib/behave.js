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

// Behavior sequences — a small behavior-tree grammar for phased brains.
//
// A STEP is { update(s, api, ctx) -> true when finished }. Compose steps
// with sequence/loop/parallel/select, drive one with run():
//
//   import { run, loop, sequence, wait, dashAtPlayer, burst, doFor, until, select } from '/lib/behave.js';
//   import { orbit, drive } from '/lib/steer.js';
//   const brain = run(loop(
//     doFor(2.5, (s, api) => drive(api, orbit(s, 220))),   // circle for 2.5 s
//     dashAtPlayer(1),                                     // then lunge
//     burst(3, 0.25),                                      // three quick shots
//     wait(0.8),                                           // breathe
//   ));
//   export function update(s, api) { brain.update(s, api); }
//
// "Fire faster when hurt": api.setFireRate(0.25 + 1.2 * (s.hp / s.maxHp)).
// "Change modes": select([(s) => s.hp < s.maxHp / 2, ragePhase], [() => true, calmPhase]).
// Steps keep their own timers via ctx.time (game seconds) and s.age.

/** Drive a step (usually a loop) from update(); restarts it if it finishes. */
export function run(step) {
  let started = false;
  return {
    update(s, api) {
      const ctx = { time: s.time };
      if (!started) {
        started = true;
        if (step.start) step.start(s, api, ctx);
      }
      if (step.update(s, api, ctx)) {
        started = false;
      }
    },
  };
}

/** Run steps one after another; finished when the last one finishes. */
export function sequence(...steps) {
  let i = 0;
  let entered = false;
  return {
    start() {
      i = 0;
      entered = false;
    },
    update(s, api, ctx) {
      while (i < steps.length) {
        const step = steps[i];
        if (!entered) {
          entered = true;
          if (step.start) step.start(s, api, ctx);
        }
        if (!step.update(s, api, ctx)) return false;
        entered = false;
        i++;
      }
      i = 0;
      return true;
    },
  };
}

/** A sequence that restarts forever. */
export function loop(...steps) {
  const seq = sequence(...steps);
  return {
    start(s, api, ctx) {
      seq.start(s, api, ctx);
    },
    update(s, api, ctx) {
      if (seq.update(s, api, ctx)) seq.start(s, api, ctx);
      return false;
    },
  };
}

/** Run every step each tick; finished when all have finished. */
export function parallel(...steps) {
  let done = [];
  return {
    start(s, api, ctx) {
      done = steps.map(() => false);
      for (const st of steps) if (st.start) st.start(s, api, ctx);
    },
    update(s, api, ctx) {
      if (!done.length) done = steps.map(() => false);
      let all = true;
      for (let k = 0; k < steps.length; k++) {
        if (!done[k]) done[k] = !!steps[k].update(s, api, ctx);
        all = all && done[k];
      }
      return all;
    },
  };
}

/** Pick the first branch whose predicate holds when entered: select([pred, step], ...). */
export function select(...branches) {
  let active = null;
  const node = {
    start(s, api, ctx) {
      active = null;
      for (const [pred, step] of branches) {
        if (pred(s)) {
          active = step;
          if (step.start) step.start(s, api, ctx);
          break;
        }
      }
    },
    update(s, api, ctx) {
      if (!active) {
        node.start(s, api, ctx);
        if (!active) return true;
      }
      return !!active.update(s, api, ctx);
    },
  };
  return node;
}

/** Do nothing for `seconds`. */
export function wait(seconds) {
  let endAt = null;
  return {
    start(s) {
      endAt = s.time + seconds;
    },
    update(s) {
      if (endAt === null) endAt = s.time + seconds;
      return s.time >= endAt;
    },
  };
}

/** Run fn(s, api) every tick for `seconds`. */
export function doFor(seconds, fn) {
  const w = wait(seconds);
  return {
    start(s) {
      w.start(s);
    },
    update(s, api, ctx) {
      fn(s, api, ctx);
      return w.update(s);
    },
  };
}

/** Run fn(s, api) every tick until pred(s) holds. */
export function until(pred, fn) {
  return {
    update(s, api, ctx) {
      if (pred(s)) return true;
      if (fn) fn(s, api, ctx);
      return false;
    },
  };
}

/** Run fn(s, api) exactly once, then finish. */
export function once(fn) {
  return {
    update(s, api, ctx) {
      fn(s, api, ctx);
      return true;
    },
  };
}

/** Dash straight at the player (waits for the dash cooldown first). */
export function dashAtPlayer(power = 1) {
  return {
    update(s, api) {
      if (!s.canDash) return false;
      api.dash(api.aimAtPlayer(), power);
      return true;
    },
  };
}

/** Dash away from the player (retreat). */
export function dashAway(power = 1) {
  return {
    update(s, api) {
      if (!s.canDash) return false;
      api.dash(api.aimAtPlayer() + Math.PI, power);
      return true;
    },
  };
}

/**
 * Fire `count` volleys at the player, one per firing opportunity, `spread`
 * radians wide (0 = single shots). Finishes after the last volley.
 */
export function burst(count, spread = 0, shotsPerVolley = 1) {
  let fired = 0;
  return {
    start() {
      fired = 0;
    },
    update(s, api) {
      if (!s.canShoot) return false;
      const base = api.aimAtPlayer();
      for (let k = 0; k < shotsPerVolley; k++) {
        const t = shotsPerVolley === 1 ? 0 : k / (shotsPerVolley - 1) - 0.5;
        api.shoot(base + t * spread);
      }
      fired++;
      return fired >= count;
    },
  };
}

/** Blink to a point beside the player (waits for the blink cooldown). */
export function blinkBesidePlayer(distance = 160) {
  return {
    update(s, api) {
      if (!s.canBlink) return false;
      const a = Math.random() * Math.PI * 2;
      api.blink(s.player.x + Math.cos(a) * distance, s.player.y + Math.sin(a) * distance);
      return true;
    },
  };
}

/** Raise a shield for `seconds` (waits for the shield cooldown). */
export function shieldFor(seconds = 1) {
  return {
    update(s, api) {
      if (!s.canShield) return false;
      api.shield(seconds);
      return true;
    },
  };
}
