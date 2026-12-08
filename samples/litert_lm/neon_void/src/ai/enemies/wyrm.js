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

// WYRM — The head of a snake: sweeps toward the player in wide S-curves so the
// body it tows (snake: MINI, MINI, CHASER x 18) whips across the arena.
// hp 8, sides 3, radius 18, speed 130, pts 400
// TECHNIQUE: a snake head never stops or reverses sharply — the segments
// follow the path it draws, so a smooth sway makes the whole body a
// moving wall. Wall avoidance keeps the curve from pinning the tail.
import { toPlayer, stayInArena, blend, drive } from '/lib/steer.js';
const seed = Math.random() * 6.28;
export function update(s, api) {
  const v = toPlayer(s);
  const w = Math.sin(s.time * 1.6 + seed) * 0.9;
  const sway = { x: v.x - v.y * w, y: v.y + v.x * w };
  drive(api, blend([sway, 1], [stayInArena(s, 90), 1.5]), 0.8);
}
