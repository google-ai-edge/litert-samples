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

// Which on-device Gemma 4 model runs the AI Director (LiteRT-LM on WebGPU).
// The choice persists per browser.

import { S } from '../game/state';

const MODEL_KEY = 'neonvoid_local_model';

/** On-device model choices (official LiteRT-LM Gemma 4 releases). */
export type LocalModel = 'e4b' | '26b';
export type ModelChoice = LocalModel;

export interface LocalModelSpec {
  id: LocalModel;
  label: string;
  url: string;
  /** Exact file size (some CDN paths omit Content-Length on GET). */
  bytes: number;
  /**
   * Let the model think before answering. Gemma 4's template only offers
   * on/off (no effort level); the 26B thought for 17k characters and ran
   * out of output budget before ever calling a tool, so it runs without.
   */
  thinking: boolean;
  /**
   * Engine-side constrained decoding: sampling is restricted to tokens that
   * keep a tool call valid against the declared schemas. Keep off until a
   * newer engine resolves template grammar mismatches around tool calls.
   */
  constrainedDecoding: boolean;
}

export const LOCAL_MODELS: Record<LocalModel, LocalModelSpec> = {
  e4b: {
    id: 'e4b',
    label: 'Gemma 4 E4B',
    url: 'https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/main/gemma-4-E4B-it-web.litertlm',
    bytes: 2_969_059_328,
    thinking: true,
    constrainedDecoding: false,
  },
  '26b': {
    id: '26b',
    label: 'Gemma 4 26B A4B',
    url: 'https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/resolve/main/gemma-4-26B-A4B-it-gpu.litertlm',
    bytes: 15_786_524_672,
    thinking: false,
    constrainedDecoding: false,
  },
};

let localModel: LocalModel = (() => {
  try {
    return localStorage.getItem(MODEL_KEY) === '26b' ? '26b' : 'e4b';
  } catch {
    return 'e4b';
  }
})();

export function getLocalModel(): LocalModelSpec {
  return LOCAL_MODELS[localModel];
}

/** Persist the choice; the engine loads one model per page, so a reload applies it. */
export function setLocalModel(id: LocalModel): void {
  localModel = id;
  try {
    localStorage.setItem(MODEL_KEY, id);
  } catch {
    /* storage unavailable */
  }
}

/**
 * Can a run start? The director must be fully prepared — model loaded AND
 * the prompt template prefilled — so the first generation does not land as
 * a multi-second hitch mid-wave. A failed director never blocks the game.
 */
export function directorReady(): boolean {
  return S.modelChosen && (S.llmPhase === 'ready' || S.llmPhase === 'error' || S.llmPhase === 'idle');
}

/**
 * Thinking control. Gemma 4's template offers only on/off, so 'auto' means
 * the model's default (LOCAL_MODELS.thinking).
 */
export type LocalThinking = 'auto' | 'on' | 'off';
const LOCAL_THINKING_CYCLE: LocalThinking[] = ['auto', 'on', 'off'];
const THINK_LOCAL_KEY = 'neonvoid_think_local';
// OFF by default: thinking is too slow for a wave-paced game
let thinkLocal: LocalThinking = (() => {
  try {
    const v = localStorage.getItem(THINK_LOCAL_KEY);
    return v === 'on' || v === 'auto' ? v : 'off';
  } catch {
    return 'off';
  }
})();

const thinkingListeners = new Set<() => void>();
export function onThinkingChange(cb: () => void): () => void {
  thinkingListeners.add(cb);
  return () => void thinkingListeners.delete(cb);
}

/** Advance thinking to the next value in its cycle. */
export function cycleThinking(): void {
  thinkLocal = LOCAL_THINKING_CYCLE[(LOCAL_THINKING_CYCLE.indexOf(thinkLocal) + 1) % LOCAL_THINKING_CYCLE.length]!;
  try {
    localStorage.setItem(THINK_LOCAL_KEY, thinkLocal);
  } catch {
    /* storage unavailable */
  }
  for (const cb of thinkingListeners) cb();
}

/** Effective on-device thinking flag. */
export function localThinking(): boolean {
  return thinkLocal === 'auto' ? getLocalModel().thinking : thinkLocal === 'on';
}

/** Label for the panel toggle. */
export function describeThinking(): string {
  return thinkLocal === 'auto' ? `AUTO (${getLocalModel().thinking ? 'ON' : 'OFF'})` : thinkLocal.toUpperCase();
}

/** The title-screen choices, in display order. */
const ALL_MODEL_CHOICES: Array<{ id: ModelChoice; title: string; blurb: string }> = [
  { id: 'e4b', title: 'GEMMA 4 E4B', blurb: 'on-device · 3 GB · quick to load' },
  { id: '26b', title: 'GEMMA 4 26B A4B', blurb: 'on-device · 16 GB · much smarter, same decode speed' },
];

export function modelChoices(): Array<{ id: ModelChoice; title: string; blurb: string }> {
  return ALL_MODEL_CHOICES;
}

/** The remembered choice (what the chooser highlights first). */
export function rememberedChoice(): ModelChoice {
  return localModel;
}
