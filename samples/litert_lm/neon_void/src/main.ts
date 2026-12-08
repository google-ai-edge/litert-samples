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

import './style.css';
import { initGame } from './game/game';
import { initPanel } from './render/panel';

initPanel();
initGame();

// Dev hook: open the page with ?llm to pre-fetch the Gemma 4 E4B model (~3 GB),
// cache it in Cache Storage, and run a one-shot prompt in the console.
// Requires a WebGPU browser (Chrome/Edge).
if (new URLSearchParams(window.location.search).has('llm')) {
  void import('./ai/llm').then(async ({ ensureLlm, createLlmConversation, messageText }) => {
    await ensureLlm((p) => {
      const mb = (n: number): number => Math.round(n / 1048576);
      const size = p.total ? ` / ${mb(p.total)} MB` : '';
      console.log(`[llm] ${p.phase}: ${mb(p.loaded)} MB${size}`);
    });
    const chat = await createLlmConversation({});
    const reply = await chat.sendMessage('Reply with exactly: NEON VOID ONLINE');
    console.log('[llm] smoke test →', messageText(reply));
  }).catch((err: unknown) => console.error('[llm] failed:', err));
}
