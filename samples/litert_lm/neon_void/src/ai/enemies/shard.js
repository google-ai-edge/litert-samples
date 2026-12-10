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

// SHARD — A live square turret torn free of a composite body.
// hp 1, sides 4, radius 9, speed 150, pts 80
// TECHNIQUE: a behavior sequence from /lib/behave.js. It circles the
// player while firing for three seconds, lunges with a dash, and rests —
// forever. Each step finishes on its own clock; the brain is one line.
import { run, loop, doFor, dashAtPlayer, wait } from '/lib/behave.js';
import { orbit, drive, dist } from '/lib/steer.js';
const band = 200 + Math.random() * 60;
const dir = Math.random() < 0.5 ? 1 : -1;
const brain = run(
  loop(
    doFor(3, (s, api) => {
      drive(api, orbit(s, band, dir));
      if (s.canShoot && s.player.alive && dist(s) < 460) api.shootAtPlayer();
    }),
    dashAtPlayer(1),
    wait(0.8),
  ),
);
export function update(s, api) {
  brain.update(s, api);
}
