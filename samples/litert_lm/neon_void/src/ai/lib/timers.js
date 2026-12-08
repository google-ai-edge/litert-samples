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

// Timing helpers built on s.time / s.age (no setTimeout in a brain).
//
//   import { every, cooldown, pulse } from '/lib/timers.js';
//   const volley = every(1.5);          // module level: one per instance
//   export function update(s, api) {
//     if (volley(s)) { ...fires once every 1.5s... }
//     if (pulse(s, 4)) { ...true for the first half of every 4s... }
//   }

/** Returns a function that is true once every `seconds` (first at `offset`). */
export function every(seconds, offset = 0) {
  let next = null;
  return (s) => {
    if (next === null) next = s.time + offset;
    if (s.time >= next) {
      next += seconds;
      if (next < s.time) next = s.time + seconds; // skipped ticks: resync
      return true;
    }
    return false;
  };
}

/** True once this instance is older than `seconds`. */
export function after(seconds) {
  return (s) => s.age >= seconds;
}

/** Square wave on game time: true for the first `duty` fraction of each `period`. */
export function pulse(s, period, duty = 0.5) {
  return (s.time % period) / period < duty;
}

/** Manual cooldown: cd.ready(s) to test, cd.use(s) to start it. */
export function cooldown(seconds) {
  let readyAt = -Infinity;
  return {
    ready: (s) => s.time >= readyAt,
    use: (s) => {
      readyAt = s.time + seconds;
    },
    remaining: (s) => Math.max(0, readyAt - s.time),
  };
}
