/// <reference lib="webworker" />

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

// The on-device model runs here, in a dedicated Web Worker, so tokenization,
// sampling and the wasm's asyncify loop never touch the main thread's frame
// budget. The main thread (llm.ts) talks to this worker with a small RPC:
// load the engine, create conversations, send messages (streamed or not),
// count tokens, delete. Everything crossing the boundary is plain JSON.
//
// litert-lm's wasm loader injects its glue script with importScripts (classic
// workers) or a <script> tag (windows). A module worker has an importScripts
// that throws and no document, so both are shimmed below to fetch the script
// and evaluate it in the worker's global scope, which is all the loader needs.

import type { Conversation, ConversationConfig, Engine, EngineSettings, GpuArtisanConfig } from '@litert-lm/core';

type Req =
  | { id: number; op: 'load'; url: string; bytes: number; maxNumTokens: number; prefillBatchSizes?: number[] | undefined }
  | { id: number; op: 'create'; config: ConversationConfig }
  | { id: number; op: 'send'; conv: number; message: string }
  | { id: number; op: 'stream'; conv: number; message: string }
  | { id: number; op: 'tokens'; conv: number }
  | { id: number; op: 'history'; conv: number }
  | { id: number; op: 'delete'; conv: number };

type Res =
  | { id: number; type: 'progress'; phase: string; loaded: number; total: number; message?: string }
  | { id: number; type: 'result'; value: unknown }
  | { id: number; type: 'chunk'; value: unknown }
  | { id: number; type: 'done' }
  | { id: number; type: 'error'; message: string };

const post = (r: Res): void => self.postMessage(r);

// --- importScripts / document shims for the wasm glue loader ------------------
// The loader prefers importScripts when it is a function. A module worker
// HAS the function but it throws ("Module scripts don't support
// importScripts"), so it is replaced with a synchronous equivalent: fetch
// the script with a synchronous XHR (allowed in workers), run it as a
// function with a fake CommonJS module, and publish the export as the
// global the loader reads (ModuleFactory).
function runClassicScript(text: string): void {
  const mod: { exports: unknown } = { exports: {} };
  new Function('module', 'exports', text)(mod, mod.exports);
  (globalThis as { ModuleFactory?: unknown }).ModuleFactory = mod.exports;
}

/**
 * Point the Emscripten module at the directory the glue came from. In a
 * window the glue reads document.currentScript.src for this; in a worker
 * it falls back to the worker's own URL, and the .wasm request then hits
 * our origin (and gets index.html back). The loader passes
 * `self.Module || fileLocator` to the factory, so a global Module with
 * locateFile wins.
 */
function anchorWasmTo(scriptUrl: string): void {
  const base = scriptUrl.slice(0, scriptUrl.lastIndexOf('/') + 1);
  (globalThis as { Module?: unknown }).Module = { locateFile: (file: string) => base + file };
}

(globalThis as { importScripts?: unknown }).importScripts = (...urls: string[]): void => {
  for (const url of urls) {
    const xhr = new XMLHttpRequest();
    xhr.open('GET', url, false);
    xhr.send();
    if (xhr.status < 200 || xhr.status >= 300) throw new Error(`HTTP ${xhr.status} loading ${url}`);
    anchorWasmTo(url);
    runClassicScript(xhr.responseText);
  }
};

interface ShimScript {
  src: string;
  crossOrigin: string;
  addEventListener: (type: string, cb: (e?: unknown) => void) => void;
  listeners: Record<string, Array<(e?: unknown) => void>>;
}
if (typeof (globalThis as { document?: unknown }).document === 'undefined') {
  const shim = {
    createElement(): ShimScript {
      const el: ShimScript = {
        src: '',
        crossOrigin: '',
        listeners: {},
        addEventListener(type, cb) {
          (el.listeners[type] ??= []).push(cb);
        },
      };
      return el;
    },
    body: {
      appendChild(el: ShimScript): void {
        const fire = (type: string, e?: unknown): void => {
          for (const cb of el.listeners[type] ?? []) cb(e);
        };
        fetch(el.src)
          .then((r) => {
            if (!r.ok) throw new Error(`HTTP ${r.status} loading ${el.src}`);
            return r.text();
          })
          .then((text) => {
            anchorWasmTo(el.src);
            runClassicScript(text);
            fire('load');
          })
          .catch((err: unknown) => fire('error', err));
      },
    },
  };
  (globalThis as { document?: unknown }).document = shim;
}

// --- engine + conversations -------------------------------------------------
let engine: Engine | null = null;
const conversations = new Map<number, Conversation>();
let nextConv = 1;

/** Cache Storage keyed by model URL; streams straight into the engine. */
async function loadEngine(req: Extract<Req, { op: 'load' }>): Promise<void> {
  const core = await import('@litert-lm/core');
  const { Backend, Engine } = core;
  const report = (phase: string, loaded = 0, total = 0, message?: string): void =>
    post({ id: req.id, type: 'progress', phase, loaded, total, ...(message !== undefined ? { message } : {}) });

  report('checking');
  try {
    void navigator.storage?.persist?.().catch(() => undefined);
  } catch {
    /* unavailable */
  }
  const cache = typeof caches === 'undefined' ? null : await caches.open('neonvoid-llm-v1');
  let cached = cache ? ((await cache.match(req.url)) ?? null) : null;
  const sizeOf = (res: Response): number => Number(res.headers.get('content-length') ?? 0) || req.bytes;
  if (cached) {
    report('cached', sizeOf(cached), sizeOf(cached));
  } else {
    if (!cache) report('checking', 0, 0, 'no Cache Storage over plain HTTP — the model re-downloads each session');
    cached = await downloadToCache(cache, req, report);
  }
  const body = cached.body;
  if (!body) throw new Error('cached model has no body');
  const total = sizeOf(cached);
  report('loading', 0, total);
  const settings = {
    model: countedStream(body, (loaded) => report('loading', loaded, total)),
    // GPU_ARTISAN streams the model in slices; other backends materialize
    // the whole file (past Chrome's ~2 GB ArrayBuffer limit)
    backend: Backend.GPU_ARTISAN,
    mainExecutorSettings: {
      maxNumTokens: req.maxNumTokens,
      // experiment: smaller prefill batches mean shorter GPU dispatches
      // (localStorage neonvoid_prefill_batch, e.g. "64" or "32,128")
      ...(req.prefillBatchSizes?.length ? { advancedSettings: { prefill_batch_sizes: req.prefillBatchSizes } } : {}),
      backendConfig: {
        num_output_candidates: 1,
        wait_for_weight_uploads: true,
        num_decode_steps_per_sync: 1,
        sequence_batch_size: 0,
        supported_lora_ranks: [],
        // ceiling for any sampler's top-k; the Gemma 4 26B bundle samples at 64
        max_top_k: 64,
        enable_decode_logits: false,
        enable_external_embeddings: false,
        use_submodel: true,
        use_autosized_ringbuffers: true,
      } satisfies GpuArtisanConfig,
    },
  } satisfies EngineSettings;
  engine = await Engine.create(settings);
  report('ready', total, total);
}

function countedStream(source: ReadableStream<Uint8Array>, onBytes: (loaded: number) => void): ReadableStream<Uint8Array> {
  let loaded = 0;
  let lastTick = 0;
  return source.pipeThrough(
    new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, controller) {
        loaded += chunk.byteLength;
        const now = performance.now();
        if (now - lastTick > 100) {
          lastTick = now;
          onBytes(loaded);
        }
        controller.enqueue(chunk);
      },
    }),
  );
}

async function downloadToCache(
  cache: Cache | null,
  req: Extract<Req, { op: 'load' }>,
  report: (phase: string, loaded?: number, total?: number, message?: string) => void,
): Promise<Response> {
  const res = await fetch(req.url);
  if (!res.ok || !res.body) throw new Error(`model download failed: HTTP ${res.status}`);
  const total = Number(res.headers.get('content-length') ?? 0) || req.bytes;
  const withProgress = countedStream(res.body, (loaded) => report('downloading', loaded, total));
  if (!cache) return new Response(withProgress);
  const headers: Record<string, string> = { 'Content-Type': 'application/octet-stream' };
  if (total > 0) headers['Content-Length'] = String(total);
  try {
    await cache.put(req.url, new Response(withProgress, { headers }));
  } catch {
    // quota exceeded / storage unavailable: hand back a fresh network stream
    const retry = await fetch(req.url);
    if (!retry.ok || !retry.body) throw new Error(`model download failed: HTTP ${retry.status}`);
    report('downloading', 0, 0);
    return retry;
  }
  const stored = await cache.match(req.url);
  if (!stored || !stored.body) throw new Error('model vanished from cache right after download');
  report('downloading', total, total);
  return stored;
}

function conv(id: number): Conversation {
  const c = conversations.get(id);
  if (!c) throw new Error(`no such conversation ${id}`);
  return c;
}

/** Messages cross the boundary as plain JSON (they are, but this guarantees it). */
const plain = (v: unknown): unknown => JSON.parse(JSON.stringify(v));

async function handle(req: Req): Promise<void> {
  switch (req.op) {
    case 'load':
      await loadEngine(req);
      post({ id: req.id, type: 'result', value: null });
      return;
    case 'create': {
      if (!engine) throw new Error('engine not loaded');
      const c = await engine.createConversation(req.config);
      const id = nextConv++;
      conversations.set(id, c);
      post({ id: req.id, type: 'result', value: id });
      return;
    }
    case 'send': {
      const reply = await conv(req.conv).sendMessage(req.message);
      post({ id: req.id, type: 'result', value: plain(reply) });
      return;
    }
    case 'stream': {
      const reader = conv(req.conv).sendMessageStreaming(req.message).getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        post({ id: req.id, type: 'chunk', value: plain(value) });
      }
      post({ id: req.id, type: 'done' });
      return;
    }
    case 'tokens':
      post({ id: req.id, type: 'result', value: await conv(req.conv).getTokenCount() });
      return;
    case 'history':
      post({ id: req.id, type: 'result', value: plain(await conv(req.conv).getHistory()) });
      return;
    case 'delete': {
      const c = conversations.get(req.conv);
      conversations.delete(req.conv);
      if (c) await c.delete();
      post({ id: req.id, type: 'result', value: null });
      return;
    }
  }
}

self.onmessage = (ev: MessageEvent<Req>) => {
  const req = ev.data;
  handle(req).catch((err: unknown) => {
    post({ id: req.id, type: 'error', message: String((err as Error)?.message ?? err) });
  });
};
