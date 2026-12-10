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

// CHASER — Relentless hunter. Wobbles as it closes in and detonates on contact.
// hp 1, sides 3, radius 13, speed 120, pts 100
// TECHNIQUE: the raw api. Per-instance randomness lives in module-level
// state (each spawned copy gets its own phase), and the wobble is a
// perpendicular sine added to the pursuit vector. Its silhouette is a
// one-armed teardrop (aspect 1.6, aspectSymmetry 1) flown nose-first
// (facing "heading"), so the dart points where it is going.
const phase = Math.random() * 6.28;
export function update(s, api) {
  const dx = s.player.x - s.x, dy = s.player.y - s.y;
  const d = Math.hypot(dx, dy) || 1;
  const nx = dx / d, ny = dy / d;
  const wob = Math.sin(s.time * 3 + phase) * 0.5;
  api.acc(nx - ny * wob, ny + nx * wob);
}
