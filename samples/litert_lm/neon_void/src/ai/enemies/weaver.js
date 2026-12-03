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

// WEAVER — A regular diamond flown point-first; weaves toward you while sidestepping fire.
// hp 3, sides 4, radius 13, speed 170, pts 250
// TECHNIQUE: threat dodging. dodge() reads s.threats (nearest player
// bullets) and pushes away from each; blended over a sine weave it makes
// a target that slips between shots instead of eating them.
import { toPlayer, dodge, blend, drive, dist } from '/lib/steer.js';
import { atPlayer } from '/lib/aim.js';
export function update(s, api) {
  const v = toPlayer(s);
  const sway = Math.sin(s.time * 4) * 0.8;
  const weave = { x: v.x - v.y * sway, y: v.y + v.x * sway };
  drive(api, blend([weave, 1], [dodge(s, 90, 1.5), 1]));
  if (s.canShoot && dist(s) < 380) api.shoot(atPlayer(s));
}
