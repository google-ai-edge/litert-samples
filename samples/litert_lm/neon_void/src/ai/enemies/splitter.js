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

// SPLITTER — Slow pentagon tank carrying a MINI on every edge. Shatters into all five.
// hp 3, sides 5, radius 16, speed 75, pts 250
// TECHNIQUE: hp-threshold behavior change + a composite body as the split.
// Above half health it drifts in with a lazy sway; once hurt it drops the
// sway and beelines. Its five shards are real parts (parts: [{ref: "MINI",
// mount: "all"}]) — they are drawn on its edges and break off alive when
// it dies. Nothing to code: a body that should split carries its pieces.
import { toPlayer, intercept, blend, drive } from '/lib/steer.js';
const phase = Math.random() * 6.28;
export function update(s, api) {
  const hurt = s.hp <= s.maxHp * 0.5;
  if (hurt) {
    drive(api, intercept(s, 75));
    return;
  }
  const v = toPlayer(s);
  const wob = Math.sin(s.time * 2 + phase) * 0.3;
  drive(api, blend([{ x: v.x - v.y * wob, y: v.y + v.x * wob }, 1]));
}
