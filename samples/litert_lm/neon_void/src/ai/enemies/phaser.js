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

// PHASER — A restless diamond that blinks to your flank and fires a tight burst.
// hp 2, sides 4, radius 12, speed 130, pts 220
// TECHNIQUE: blink + burst + fire-rate control, as a sequence. It hangs
// back for a moment, api.blink()s to a point beside the player (the engine
// plays the wind-up and the jump), fires three quick volleys at a fast
// fire rate, then slows its fire rate back down and drifts away. Facing
// "player" keeps its nose on the target between jumps.
import { run, loop, doFor, blinkBesidePlayer, burst, wait, once } from '/lib/behave.js';
import { holdBand, strafe, flee, blend, drive } from '/lib/steer.js';
const brain = run(
  loop(
    doFor(1.6, (s, api) => drive(api, blend([holdBand(s, 300, 380), 1], [strafe(s, 1), 0.5]))),
    blinkBesidePlayer(150),
    once((s, api) => api.setFireRate(0.25)),
    burst(3, 0.35, 3),
    once((s, api) => api.setFireRate(1.4)),
    doFor(1.0, (s, api) => drive(api, flee(s, s.player.x, s.player.y), 0.8)),
    wait(0.4),
  ),
);
export function update(s, api) {
  brain.update(s, api);
}
