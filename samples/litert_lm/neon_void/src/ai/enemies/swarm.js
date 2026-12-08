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

// SWARM — A shard that gathers with its own kind, then attacks as one wave.
// hp 1, sides 3, radius 7, speed 160, pts 40
// TECHNIQUE: boids with kin. flock(s, spacing, kin(s)) keeps the pack
// spaced, aligned and together; s.kin (how many of its own design are
// within 400 px) decides the mode. Alone or in a small group it drifts to
// the middle to find the others; once the pack is big enough every member
// sees the same count and they all turn on the player together. A pack
// that never fills out attacks anyway after 5 s, so a few leftovers cannot
// idle in the middle and stall the wave.
import { flock, kin, toCenter, toPlayer, wander, blend, drive } from '/lib/steer.js';
const seed = Math.random() * 6.28;
let attacking = false;
export function update(s, api) {
  if (!attacking && (s.kin > 4 || s.age > 5)) attacking = true;
  const pack = kin(s);
  const together = flock(s, 40, pack);
  const goal = attacking ? toPlayer(s) : pack.length ? toCenter(s) : wander(s, seed);
  drive(api, blend([together, 1], [goal, attacking ? 1 : 0.5]), attacking ? 1 : 0.6);
}
