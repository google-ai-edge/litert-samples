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

import type { Conversation, ConversationConfig, Message } from '@litert-lm/core';
import type { LlmLoadPhase } from '../game/types';
import { getLocalModel } from './backend';

export type LlmPhase = Exclude<LlmLoadPhase, 'idle'>;

// Main-thread client for the on-device model, which runs in a dedicated Web
// Worker (llm-worker.ts) so its tokenization, sampling and wasm loop stay off
// the frame budget. The engine and every conversation live in the worker;
// this module hands out proxies with the Conversation surface the generator
// and AutoToolChat use (sendMessage, sendMessageStreaming, getTokenCount,
// getHistory, delete). One engine per page; the model choice is read once.

// Engine context window. 128000 — deliberately not a power of two, which
// trips an engine bug. A large window lets the shared template conversation
// serve many generations before its history needs a rebuild.
const LLM_MAX_NUM_TOKENS = 128000;
// Bump this (here and in llm-worker.ts) if the caching scheme ever changes.

export interface LlmProgress {
  phase: LlmPhase;
  loaded: number;
  total: number;
  message?: string;
}

export type LlmProgressListener = (p: LlmProgress) => void;

type Res =
  | { id: number; type: 'progress'; phase: string; loaded: number; total: number; message?: string }
  | { id: number; type: 'result'; value: unknown }
  | { id: number; type: 'chunk'; value: unknown }
  | { id: number; type: 'done' }
  | { id: number; type: 'error'; message: string };

interface Pending {
  resolve: (v: unknown) => void;
  reject: (e: Error) => void;
  onProgress?: LlmProgressListener | undefined;
  onChunk?: ((v: unknown) => void) | undefined;
}

let worker: Worker | null = null;
const pending = new Map<number, Pending>();
let nextId = 1;

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL('./llm-worker.ts', import.meta.url), { type: 'module', name: 'neonvoid-llm' });
  worker.onmessage = (ev: MessageEvent<Res>) => {
    const r = ev.data;
    const p = pending.get(r.id);
    if (!p) return;
    if (r.type === 'progress') {
      p.onProgress?.({
        phase: r.phase as LlmPhase,
        loaded: r.loaded,
        total: r.total,
        ...(r.message !== undefined ? { message: r.message } : {}),
      });
    } else if (r.type === 'chunk') {
      p.onChunk?.(r.value);
    } else if (r.type === 'done') {
      pending.delete(r.id);
      p.resolve(null);
    } else if (r.type === 'result') {
      pending.delete(r.id);
      p.resolve(r.value);
    } else {
      pending.delete(r.id);
      p.reject(new Error(r.message));
    }
  };
  worker.onerror = (ev: ErrorEvent) => {
    const err = new Error(`llm worker: ${ev.message}`);
    for (const p of pending.values()) p.reject(err);
    pending.clear();
  };
  return worker;
}

function call(
  msg: Record<string, unknown>,
  opts: { onProgress?: LlmProgressListener | undefined; onChunk?: ((v: unknown) => void) | undefined } = {},
): Promise<unknown> {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, ...opts });
    getWorker().postMessage({ id, ...msg });
  });
}

let enginePromise: Promise<void> | null = null;

/**
 * Load the model exactly once per page and keep the engine alive (in the
 * worker) afterwards. The model file is stored in Cache Storage on first
 * run, so later sessions load fully offline.
 */
export function ensureLlm(onProgress?: LlmProgressListener): Promise<void> {
  if (!enginePromise) {
    const model = getLocalModel();
    enginePromise = call(
      { op: 'load', url: model.url, bytes: model.bytes, maxNumTokens: LLM_MAX_NUM_TOKENS, prefillBatchSizes: prefillBatchSizes() },
      { onProgress },
    )
      .then(() => undefined)
      .catch((err: unknown) => {
        enginePromise = null; // allow a retry after a failed load
        onProgress?.({ phase: 'error', loaded: 0, total: 0, message: String(err) });
        throw err;
      });
  }
  return enginePromise;
}

/** A conversation living in the worker, with the surface the generator uses. */
class WorkerConversation {
  constructor(private readonly id: number) {}

  sendMessage(message: string): Promise<Message> {
    return call({ op: 'send', conv: this.id, message }) as Promise<Message>;
  }

  sendMessageStreaming(message: string): ReadableStream<Message> {
    const id = this.id;
    return new ReadableStream<Message>({
      start(controller) {
        call({ op: 'stream', conv: id, message }, { onChunk: (v) => controller.enqueue(v as Message) })
          .then(() => controller.close())
          .catch((err: unknown) => controller.error(err));
      },
    });
  }

  getTokenCount(): Promise<number> {
    return call({ op: 'tokens', conv: this.id }) as Promise<number>;
  }

  getHistory(): Promise<Message[]> {
    return call({ op: 'history', conv: this.id }) as Promise<Message[]>;
  }

  delete(): Promise<void> {
    return call({ op: 'delete', conv: this.id }).then(() => undefined);
  }
}

/** Create a conversation in the worker (loads the engine first if needed). */
export async function createLlmConversation(config: ConversationConfig): Promise<Conversation> {
  await ensureLlm();
  const id = (await call({ op: 'create', config })) as number;
  // the proxy implements the subset the app touches; engine-side extras
  // (clone, benchmark info) are not available across the boundary
  return new WorkerConversation(id) as unknown as Conversation;
}

let templatePromise: Promise<Conversation> | null = null;

/**
 * Create (once) a conversation holding the static prompt state — instructions,
 * reference enemies, tool declarations — fully settled by a priming turn.
 * Generations reuse it directly, so the prefill is paid once at load time
 * instead of saturating the GPU on every request; the generator rebuilds it
 * when its context fills up.
 */
export async function ensureLlmTemplate(config: () => ConversationConfig): Promise<Conversation> {
  if (!templatePromise) {
    templatePromise = createLlmConversation(config()).catch((err: unknown) => {
      templatePromise = null; // allow a retry after a failed prefill
      throw err;
    });
  }
  return templatePromise;
}

/** Discard the cached template (used when a variant fails mid-preparation). */
export async function resetLlmTemplate(): Promise<void> {
  const stale = templatePromise;
  templatePromise = null;
  if (!stale) return;
  try {
    const t = await stale;
    await t.delete();
  } catch {
    /* nothing to clean up */
  }
}

/** Flatten a response Message into plain text (skips non-text parts). */
/**
 * Experiment hook for prefill jank: localStorage.neonvoid_prefill_batch =
 * "64" (or "32,128") sets LiteRT-LM's prefill_batch_sizes; unset means the
 * engine's default. Takes effect at the next model load.
 */
function prefillBatchSizes(): number[] | undefined {
  try {
    const v = localStorage.getItem('neonvoid_prefill_batch');
    if (!v) return undefined;
    const sizes = v.split(',').map((x) => Number(x.trim())).filter((n) => Number.isFinite(n) && n > 0);
    return sizes.length ? sizes : undefined;
  } catch {
    return undefined;
  }
}

export function messageText(message: Message): string {
  const content = message.content;
  if (typeof content === 'string') return content;
  let out = '';
  for (const part of content ?? []) {
    if (part.type === 'text') out += part.text;
  }
  return out;
}
