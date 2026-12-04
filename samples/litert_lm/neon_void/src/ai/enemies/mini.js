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

// MINI — A fast, fragile shard — the piece a SPLITTER is built from.
// hp 1, sides 3, radius 8, speed 175, pts 50
// TECHNIQUE: flocking with the steering library. Pursuit is blended with
// separation from allies (s.allies) so a burst of minis fans out into a
// swarm instead of stacking into one dot.
import { toPlayer, separate, blend, drive } from '/lib/steer.js';
const phase = Math.random() * 6.28;
export function update(s, api) {
  const chase = toPlayer(s);
  const wob = Math.sin(s.time * 5 + phase) * 0.35;
  const weave = { x: chase.x - chase.y * wob, y: chase.y + chase.x * wob };
  drive(api, blend([weave, 1], [separate(s, 36), 1.4]));
}
