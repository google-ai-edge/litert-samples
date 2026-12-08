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

// Tiny state machine for phased behavior — lurk, then lunge, then retreat.
//
//   import { machine } from '/lib/fsm.js';
//   const brain = machine({
//     lurk:   { update(s, api, m) { ...; if (m.elapsed(s) > 2) return 'lunge'; } },
//     lunge:  { enter(s, m) { api-free setup }, update(s, api, m) { ...; return 'lurk'; } },
//   }, 'lurk');
//   export function update(s, api) { brain.update(s, api); }
//
// A state's update returns the name of the next state (or nothing to stay).
// m.elapsed(s) is seconds in the current state; m.state is its name.

export function machine(states, initial) {
  const m = {
    state: initial,
    enteredAt: null,
    elapsed(s) {
      return m.enteredAt === null ? 0 : s.time - m.enteredAt;
    },
    go(name, s) {
      if (!states[name]) return;
      m.state = name;
      m.enteredAt = s.time;
      if (states[name].enter) states[name].enter(s, m);
    },
    update(s, api) {
      if (m.enteredAt === null) m.go(initial, s);
      const cur = states[m.state];
      const next = cur && cur.update ? cur.update(s, api, m) : undefined;
      if (typeof next === 'string' && next !== m.state) m.go(next, s);
    },
  };
  return m;
}

/** Alternate between two states on a fixed period: phase(s, 4) -> true for 2s, false for 2s. */
export function phase(s, period, duty = 0.5) {
  return (s.time % period) / period < duty;
}
