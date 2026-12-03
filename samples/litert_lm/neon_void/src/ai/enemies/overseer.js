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

// OVERSEER — Colossal war-platform. Twin BASTION flanks detach when the hull fails.
// hp 60, sides 6, radius 30, speed 45, pts 1500
// TECHNIQUE: boss phases from hp, reactive shielding, and a retreat blink.
// Above half hp it holds 300px and every turret snipes with a predictive
// angle. Below half it closes in, turrets sweep spirals, it raises
// api.shield whenever it has just been hit (s.hitsTaken), and when the
// player gets too close it blinks away to open the range again.
import { holdBand, toPlayer, strafe, blend, drive, dist } from '/lib/steer.js';
import { spiral, fireFrom, turrets } from '/lib/aim.js';
import { every } from '/lib/timers.js';
const volley = every(0.9);
export function update(s, api) {
  const enraged = s.hp < s.maxHp * 0.5;
  const sway = Math.sin(s.time * 0.7);
  if (enraged) {
    drive(api, blend([toPlayer(s), 0.7], [strafe(s, sway > 0 ? 1 : -1), 0.6]));
    if (s.hitsTaken > 0 && s.canShield) api.shield(1.2);
    if (dist(s) < 120 && s.canBlink) {
      const away = api.aimAtPlayer() + Math.PI;
      api.blink(s.x + Math.cos(away) * 320, s.y + Math.sin(away) * 320);
    }
  } else {
    drive(api, blend([holdBand(s, 280, 340), 1], [strafe(s, 1), 0.6 * sway]));
  }
  if (s.canShoot && s.player.alive && volley(s)) {
    const guns = turrets(s);
    for (let k = 0; k < guns.length; k++) {
      const p = s.parts[guns[k]];
      const a = enraged
        ? spiral(s, 3, (k * Math.PI * 2) / Math.max(1, guns.length))
        : api.aimAtPlayer(300, s.x + p.dx, s.y + p.dy);
      fireFrom(api, guns[k], [a]);
    }
  }
}
