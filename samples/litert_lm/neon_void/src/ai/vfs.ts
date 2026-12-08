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

import { BUILTIN_ENEMIES } from './builtin-enemies';
import { BASTION_DEF, SHARD_DEF } from './composite-enemy';
import patternsSrc from './lib/patterns.js?raw';
import steerSrc from './lib/steer.js?raw';
import fsmSrc from './lib/fsm.js?raw';
import aimSrc from './lib/aim.js?raw';
import timersSrc from './lib/timers.js?raw';
import behaveSrc from './lib/behave.js?raw';
import fstSrc from './lib/fst.js?raw';

// In-memory virtual filesystem for file-based enemy brains. Seeded with the
// hand-authored roster (already ES modules) and the helper library; the LLM
// reads/writes these files and composes new designs by importing prior
// exports. Session-scoped.

const files = new Map<string, string>();

export function vfsWrite(path: string, content: string): void {
  files.set(path, content);
}

export function vfsRead(path: string): string | null {
  return files.get(path) ?? null;
}

export function vfsList(): Array<{ path: string; bytes: number }> {
  return [...files.entries()]
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([path, content]) => ({ path, bytes: content.length }));
}

const SEED_DEFS = [...BUILTIN_ENEMIES, BASTION_DEF, SHARD_DEF];
for (const def of SEED_DEFS) {
  vfsWrite(`/enemies/${def.name.toLowerCase()}.js`, def.code);
}
// the helper library: steering, state machines, aiming, timers, patterns
const LIB_FILES: Record<string, string> = {
  '/lib/steer.js': steerSrc,
  '/lib/fsm.js': fsmSrc,
  '/lib/aim.js': aimSrc,
  '/lib/timers.js': timersSrc,
  '/lib/behave.js': behaveSrc,
  '/lib/fst.js': fstSrc,
  '/lib/patterns.js': patternsSrc,
};
for (const [path, src] of Object.entries(LIB_FILES)) vfsWrite(path, src);
