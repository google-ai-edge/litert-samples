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

// SHOOTER — Keeps its distance and snipes magenta bolts.
// hp 2, sides 4, radius 15, speed 105, pts 200
// TECHNIQUE: band-holding + engine-side aim. holdBand keeps it 250-340px
// out, strafe slides it along the band (flipping direction now and then),
// and api.aimAtPlayer() returns the angle to the player — no atan2 to get
// backwards. It aims at where the player IS, not where they will be: an
// early enemy the player can dodge by moving. (Pass your bulletSpeed as
// the lead argument for predictive aim on a later, meaner design.) It
// faces the player (facing "player") and is drawn as a stubby barrel
// (aspect 1.5, two arms), nose toward the target.
import { holdBand, strafe, blend, drive, dist } from '/lib/steer.js';
let dir = Math.random() < 0.5 ? 1 : -1;
let lastFlip = 0;
export function update(s, api) {
  if (s.time - lastFlip > 2 && Math.random() < 0.02) {
    dir *= -1;
    lastFlip = s.time;
  }
  drive(api, blend([holdBand(s, 250, 340), 1], [strafe(s, dir), 0.8]));
  if (s.canShoot && s.player.alive && dist(s) < 560) {
    const bs = Math.min(430, 290 + s.wave * 8);
    api.shoot(api.aimAtPlayer(), bs);
  }
}
