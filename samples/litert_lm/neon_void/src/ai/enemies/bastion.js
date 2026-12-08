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

// BASTION — A composite fortress: elongated pentagon hull with a SHARD turret on each arm tip.
// hp 10, sides 5, radius 18, speed 55, pts 500
// TECHNIQUE: composite bodies + enrage. The hull has two arms (aspect 1.7,
// aspectSymmetry 2) and its SHARD parts are mounted on the arm tips
// ("tip0", "tip1"). s.parts lists every mounted section; turrets() finds
// the squares and fireFrom fires from each, so the brain works for any
// layout the engine builds. api.setFireRate shortens the volley gap as
// hp drops — an enraging fortress. It faces the player ("player").
import { toPlayer, blend, drive, dist } from '/lib/steer.js';
import { fireFrom, turrets } from '/lib/aim.js';
export function update(s, api) {
  const v = toPlayer(s);
  const sway = Math.sin(s.time * 1.2) * 0.35;
  drive(api, blend([{ x: v.x - v.y * sway, y: v.y + v.x * sway }, 1]), 0.5);
  api.setFireRate(0.5 + 1.1 * (s.hp / s.maxHp));
  if (s.canShoot && s.player.alive && dist(s) < 520) {
    const guns = turrets(s);
    for (let k = 0; k < guns.length; k++) {
      const p = s.parts[guns[k]];
      fireFrom(api, guns[k], [api.aimAtPlayer(0, s.x + p.dx, s.y + p.dy) + (k % 2 ? -0.05 : 0.05)]);
    }
  }
}
