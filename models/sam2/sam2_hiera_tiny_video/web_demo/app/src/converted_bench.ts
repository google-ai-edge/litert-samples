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

// converted_bench.html?dir=models/converted/clean_384&objects=7&frames=60
//
// Converted-model baseline (EI 2027 comparison): runs the four litert-torch
// SAM 2 graphs (encode, memcond{n}, decode, memorize) from
// experiments/converted_baseline/export_converted.py on LiteRT.js WebGPU, the
// same runtime and browser as the authored pipeline, and reports:
//   - isFullyAccelerated for each graph (any CPU/WASM fallback),
//   - "gpu_resident": model compute only, inputs pre-staged on the GPU, one
//     sync per frame (a lower bound that ignores the host loop),
//   - "host_loop_mem2" (MediaPipe bundle only): host_loop with MediaPipe's
//     memory schedule, see runEdgeTamMediaPipe.
//   - "graph_times" (structured exports only): a separate synchronized pass
//     measuring latency per invocation and total time per graph per frame.
//   - "host_loop": the converted pipeline as the recipe deploys it - canvas
//     pre-processing + getImageData, per-object readback, host mask
//     selection and upsampling, flat-buffer assembly and upload.

import * as litert from '@litertjs/core';

const q = new URLSearchParams(location.search);
const base = import.meta.env.BASE_URL;
const dir = q.get('dir') ?? 'models/converted/clean_384';
const numObjects = Number(q.get('objects') ?? 7);
const frames = Number(q.get('frames') ?? 60);
const precision = (q.get('precision') ?? 'fp16') as 'fp16' | 'fp32';
const modes = (q.get('modes') ?? 'gpu_resident,host_loop').split(',');
// The e2e runner checks this before waiting for a profiling run.
(window as unknown as {__graphTimesSupported: boolean}).__graphTimesSupported = true;
const logEl = document.getElementById('log')!;
const lines: string[] = [];
const log = (s: string) => { lines.push(s); logEl.textContent = lines.join('\n'); console.log(s); };

interface Meta {
  mode: string; io?: 'flat' | 'structured' | 'edgetam' | 'edgetam_mediapipe' | 'edgetam_batched' | 'sam2_batched'; model?: string; size: number; nmm: number; G: number; IE: number; F0: number;
  F1: number; M: number; DEC_IN: number; MEM_IN: number; MEMCOND_IN: number;
  /** Tokens per memory slot when not G*G (EdgeTAM: 512 perceiver latents). */
  slot_tokens?: number;
  /** Objects per call of the batched graph (io '*_batched'). */
  batch?: number;
  /** Graph file names (without .tflite) when not the SAM 2 defaults. */
  names?: Record<string, string>;
}

const median = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1] ?? NaN; };
const p95 = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(s.length * 0.95))] ?? NaN; };
const r1 = (x: number) => Math.round(x * 10) / 10;

function randn(n: number, scale = 0.1): Float32Array {
  const a = new Float32Array(n);
  for (let i = 0; i < n; ++i) a[i] = (Math.random() * 2 - 1) * scale;
  return a;
}

async function up(a: Float32Array, dims: number[]): Promise<litert.Tensor> {
  return new litert.Tensor(a, dims).moveTo('webgpu');
}

async function down(t: litert.Tensor): Promise<Float32Array> {
  const c = await t.moveTo('wasm');
  const a = (c.toTypedArray() as Float32Array).slice();
  c.delete();
  return a;
}

function delAll(ts: litert.Tensor[]) { for (const t of ts) { try { t.delete(); } catch { /* moved */ } } }

/** Bilinear M x M -> S x S upsample of one mask channel (host post-processing). */
function upsample(src: Float32Array, off: number, m: number, s: number, dst: Float32Array, dstOff: number) {
  const sc = m / s;
  for (let y = 0; y < s; ++y) {
    const fy = Math.max(0, (y + 0.5) * sc - 0.5), y0 = Math.min(m - 1, fy | 0), y1 = Math.min(m - 1, y0 + 1), wy = fy - y0;
    for (let x = 0; x < s; ++x) {
      const fx = Math.max(0, (x + 0.5) * sc - 0.5), x0 = Math.min(m - 1, fx | 0), x1 = Math.min(m - 1, x0 + 1), wx = fx - x0;
      const a = src[off + y0 * m + x0], b = src[off + y0 * m + x1], c = src[off + y1 * m + x0], d = src[off + y1 * m + x1];
      const v = (a * (1 - wx) + b * wx) * (1 - wy) + (c * (1 - wx) + d * wx) * wy;
      dst[dstOff + y * s + x] = v > 0 ? 1 : 0;
    }
  }
}

async function main() {
  const meta: Meta = await (await fetch(`${base}${dir}/report.json`, {cache: 'no-store'})).json();
  const {size: S, IE, F0, F1, M, DEC_IN, MEM_IN, MEMCOND_IN, nmm} = meta;
  const HW = meta.G * meta.G;
  log(`converted ${meta.model === 'edgetam' ? 'EdgeTAM' : 'SAM 2'} (${meta.mode}) · ${S} px · nmm=${nmm} · ${numObjects} objects · ${precision}`);

  await litert.loadLiteRt(`${base}litert-wasm/`);
  const gpuErrors: string[] = [];
  litert.getWebGpuDevice()?.addEventListener('uncapturederror', (e) =>
    gpuErrors.push(String((e as GPUUncapturedErrorEvent).error.message).slice(0, 200)));

  const names = meta.names ?? (meta.model === 'edgetam'
    ? {encode: `edgetam_image_encoder_${S}_fp16`, memcond: `edgetam_memory_attention_${S}_fp16`,
       decode: `edgetam_mask_decoder_${S}_fp16`, memorize: `edgetam_memory_encoder_${S}_fp16`}
    : {encode: 'sam2c_encode', memcond: `sam2c_memcond${nmm}`, decode: 'sam2c_decode', memorize: 'sam2c_memorize'});
  const models: Record<string, litert.CompiledModel> = {};
  const compile: Record<string, {ms: number; fullyAccelerated: boolean | string}> = {};
  for (const [k, n] of Object.entries(names)) {
    const t0 = performance.now();
    try {
      models[k] = await litert.loadAndCompile(`${base}${dir}/${n}.tflite`,
          {accelerator: 'webgpu', gpuOptions: {precision}} as litert.CompileOptions);
      compile[k] = {ms: Math.round(performance.now() - t0), fullyAccelerated: models[k].isFullyAccelerated};
    } catch (e) {
      compile[k] = {ms: Math.round(performance.now() - t0), fullyAccelerated: `compile failed: ${String(e).slice(0, 160)}`};
    }
    log(`  ${n}: ${JSON.stringify(compile[k])}`);
  }
  const result: Record<string, unknown> = {meta, objects: numObjects, precision, compile};
  if (Object.keys(models).length < Object.keys(names).length) {
    result.error = 'not all graphs compiled';
    finish(result, gpuErrors);
    return;
  }
  if (modes.includes('graph_times')) {
    if (meta.io !== 'structured') {
      throw new Error('graph_times requires a structured export, e.g. clean_structured_384');
    }
    if (![frames, numObjects].every(v => Number.isSafeInteger(v) && v > 0)) {
      throw new Error('graph_times requires positive integer frames and objects');
    }
  }
  if (meta.io === 'edgetam_batched' || meta.io === 'sam2_batched') {
    await runBatched(meta, models, result);
    finish(result, gpuErrors);
    return;
  }
  if (meta.io === 'edgetam_mediapipe') {
    await runEdgeTamMediaPipe(meta, models, result);
    finish(result, gpuErrors);
    return;
  }
  if (meta.io === 'edgetam') {
    await runEdgeTam(meta, models, result);
    finish(result, gpuErrors);
    return;
  }
  if (meta.io === 'structured') {
    await runStructured(meta, models, result);
    finish(result, gpuErrors);
    return;
  }

  // ---------------- gpu_resident: model compute only (lower bound)
  if (modes.includes('gpu_resident')) {
    const img = await up(randn(3 * S * S), [1, 3, S, S]);
    const mc = await up(randn(MEMCOND_IN), [1, MEMCOND_IN]);
    const dc = await up(randn(DEC_IN), [1, DEC_IN]);
    const mz = await up(randn(MEM_IN), [1, MEM_IN]);
    const frame = async () => {
      const outs: litert.Tensor[] = [];
      outs.push(...await models.encode.run(img));
      for (let o = 0; o < numObjects; ++o) {
        outs.push(...await models.memcond.run(mc));
        outs.push(...await models.decode.run(dc));
        outs.push(...await models.memorize.run(mz));
      }
      await down(outs[outs.length - 1]);  // one sync per frame
      delAll(outs);
    };
    for (let i = 0; i < 3; ++i) await frame();
    const t: number[] = [];
    for (let i = 0; i < frames; ++i) { const s = performance.now(); await frame(); t.push(performance.now() - s); }
    result.gpu_resident = {median_ms: r1(median(t)), p95_ms: r1(p95(t)), fps: r1(1000 / median(t))};
    log(`  gpu_resident: ${JSON.stringify(result.gpu_resident)}`);
    delAll([img, mc, dc, mz]);
  }

  // ---------------- host_loop: the converted pipeline as deployed
  if (modes.includes('host_loop')) {
    const W = 985, H = 554;
    const src = new OffscreenCanvas(W, H);
    const sctx = src.getContext('2d')!;
    const grad = sctx.createLinearGradient(0, 0, W, H);
    grad.addColorStop(0, '#2a6'); grad.addColorStop(1, '#a62');
    sctx.fillStyle = grad; sctx.fillRect(0, 0, W, H);
    const dst = new OffscreenCanvas(S, S);
    const dctx = dst.getContext('2d', {willReadFrequently: true})!;
    const pix = new Float32Array(3 * S * S);
    const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    const banks = Array.from({length: numObjects}, () => randn(MEMCOND_IN));
    const decIn = new Float32Array(DEC_IN);
    const memIn = new Float32Array(MEM_IN);
    const stage = {pre: [] as number[], encode: [] as number[], memcond: [] as number[], decode: [] as number[],
                   post: [] as number[], memorize: [] as number[]};
    let slot = 0;
    const frame = async (rec: boolean) => {
      let s = performance.now();
      dctx.drawImage(src, 0, 0, S, S);
      const rgba = dctx.getImageData(0, 0, S, S).data;
      for (let i = 0, n = S * S; i < n; ++i) {
        pix[i] = (rgba[4 * i] / 255 - mean[0]) / std[0];
        pix[n + i] = (rgba[4 * i + 1] / 255 - mean[1]) / std[1];
        pix[2 * n + i] = (rgba[4 * i + 2] / 255 - mean[2]) / std[2];
      }
      if (rec) stage.pre.push(performance.now() - s);
      s = performance.now();
      const img = await up(pix, [1, 3, S, S]);
      const eo = await models.encode.run(img);
      const enc = await down(eo[0]);
      delAll([img, ...eo]);
      if (rec) stage.encode.push(performance.now() - s);
      let tm = 0, td = 0, tp = 0, tz = 0;
      for (let o = 0; o < numObjects; ++o) {
        let t0 = performance.now();
        const bank = banks[o];
        bank.set(enc.subarray(0, IE), 0);
        const mt = await up(bank, [1, MEMCOND_IN]);
        const mo = await models.memcond.run(mt);
        const feat = await down(mo[0]);
        delAll([mt, ...mo]);
        tm += performance.now() - t0; t0 = performance.now();
        decIn.set(feat, 0);
        decIn.set(enc.subarray(IE, IE + F0 + F1), IE);
        const dt = await up(decIn, [1, DEC_IN]);
        const dout = await models.decode.run(dt);
        const dec = await down(dout[0]);
        delAll([dt, ...dout]);
        td += performance.now() - t0; t0 = performance.now();
        const iouOff = 4 * M * M;
        let best = 1;
        for (let k = 2; k < 4; ++k) if (dec[iouOff + k] > dec[iouOff + best]) best = k;
        memIn.set(enc.subarray(0, IE), 0);
        upsample(dec, best * M * M, M, S, memIn, IE);
        memIn[IE + S * S] = 0;
        tp += performance.now() - t0; t0 = performance.now();
        const zt = await up(memIn, [1, MEM_IN]);
        const zo = await models.memorize.run(zt);
        const mem = await down(zo[0]);
        delAll([zt, ...zo]);
        bank.set(mem, IE + slot * HW * 64);
        tz += performance.now() - t0;
      }
      slot = (slot + 1) % nmm;
      if (rec) { stage.memcond.push(tm); stage.decode.push(td); stage.post.push(tp); stage.memorize.push(tz); }
    };
    for (let i = 0; i < 3; ++i) await frame(false);
    const t: number[] = [];
    for (let i = 0; i < frames; ++i) { const s = performance.now(); await frame(true); t.push(performance.now() - s); }
    const per: Record<string, number> = {};
    for (const [k, v] of Object.entries(stage)) per[k] = r1(median(v));
    result.host_loop = {median_ms: r1(median(t)), p95_ms: r1(p95(t)), fps: r1(1000 / median(t)), stage_median_ms: per};
    log(`  host_loop: ${JSON.stringify(result.host_loop)}`);
  }
  finish(result, gpuErrors);
}

// ============================================================================
// Structured I/O (export_converted.py SAM2C_IO=structured): each graph takes
// and returns rank-4 tensors, so encoder outputs can stay on the GPU and no
// 1-D tensor exceeds the WebGPU 65535-workgroup dispatch limit.
//   encode(img[1,3,S,S]) -> pix[1,256,G,G], hi0[1,32,4G,4G], hi1[1,64,2G,2G]
//   memcond(pix, mem[1,n,HW,64], tpe[1,n,1,64], ptr[1,1,64,64],
//           ppos[1,1,64,64], km[1,1,1,n*HW+64]) -> feat[1,256,G,G]
//   decode(feat, hi0, hi1, sparse[1,1,2,256], nomem[1,1,1,1])
//       -> masks[1,4,M,M], iou[1,4], ptr[1,4,256], obj[1,1]
//   memorize(pix, mfm[1,1,S,S], occ[1,1]) -> mem[1,1,HW,64]

type Sig = {inNames: string[]; outNames: string[]; outShapes: number[][]};

function sigOf(m: litert.CompiledModel): Sig {
  const key = (n: string) => Number(/(\d+)$/.exec(n)?.[1] ?? 0);
  const ins = [...m.getInputDetails()].sort((a, b) => key(a.name) - key(b.name));
  const outs = [...m.getOutputDetails()].sort((a, b) => key(a.name) - key(b.name));
  return {inNames: ins.map((d) => d.name), outNames: outs.map((d) => d.name),
          outShapes: outs.map((d) => Array.from(d.shape))};
}

/** Runs with inputs bound by signature name; returns outputs in output_k order. */
async function runSig(m: litert.CompiledModel, sig: Sig, ins: litert.Tensor[]): Promise<litert.Tensor[]> {
  const rec: Record<string, litert.Tensor> = {};
  sig.inNames.forEach((n, i) => { rec[n] = ins[i]; });
  const out = await m.run(rec);
  return sig.outNames.map((n) => out[n]);
}

async function runStructured(meta: Meta, models: Record<string, litert.CompiledModel>,
                             result: Record<string, unknown>) {
  const {size: S, G, M, nmm: n} = meta;
  const HW = meta.slot_tokens ?? G * G;  // tokens per memory slot
  const sigs: Record<string, Sig> = {};
  for (const k of Object.keys(models)) {
    sigs[k] = sigOf(models[k]);
    log(`  ${k}: in=${sigs[k].inNames.join(',')} out=${sigs[k].outShapes.map((s) => `[${s}]`).join(' ')}`);
  }
  const expectOut: Record<string, number[][]> = {
    encode: [[1, 256, G, G], [1, 32, 4 * G, 4 * G], [1, 64, 2 * G, 2 * G]],
    memcond: [[1, 256, G, G]],
    decode: [[1, 4, M, M], [1, 4], [1, 4, 256], [1, 1]],
    memorize: [[1, 1, HW, 64]],
  };
  for (const [k, e] of Object.entries(expectOut)) {
    if (JSON.stringify(sigs[k].outShapes) !== JSON.stringify(e)) {
      log(`  WARNING ${k} output shapes ${JSON.stringify(sigs[k].outShapes)} != expected ${JSON.stringify(e)}`);
    }
  }

  const kmLen = n * HW + 64;
  const zeros = (len: number) => new Float32Array(len);

  // Probe: run each graph once on its own (fresh uploads, then a readback of every output), so a
  // failure names the graph instead of surfacing from inside the frame loop.
  {
    const probeIn: Record<string, () => Promise<litert.Tensor[]>> = {
      encode: async () => [await up(randn(3 * S * S), [1, 3, S, S])],
      memcond: async () => [await up(randn(256 * G * G), [1, 256, G, G]), await up(randn(n * HW * 64), [1, n, HW, 64]),
                            await up(randn(n * 64), [1, n, 1, 64]), await up(randn(64 * 64), [1, 1, 64, 64]),
                            await up(randn(64 * 64), [1, 1, 64, 64]), await up(zeros(kmLen), [1, 1, 1, kmLen])],
      decode: async () => [await up(randn(256 * G * G), [1, 256, G, G]), await up(randn(32 * 16 * G * G), [1, 32, 4 * G, 4 * G]),
                           await up(randn(64 * 4 * G * G), [1, 64, 2 * G, 2 * G]), await up(randn(512), [1, 1, 2, 256]),
                           await up(zeros(1), [1, 1, 1, 1])],
      memorize: async () => [await up(randn(256 * G * G), [1, 256, G, G]), await up(randn(S * S), [1, 1, S, S]),
                             await up(zeros(1), [1, 1])],
    };
    for (const k of ['encode', 'memcond', 'decode', 'memorize']) {
      const ins = await probeIn[k]();
      try {
        const outs = await runSig(models[k], sigs[k], ins);
        for (const o of outs) await down(o);
        log(`  probe ${k}: ok`);
      } catch (e) {
        log(`  probe ${k}: FAILED (${String(e).slice(0, 120)})`);
        throw new Error(`graph ${k} failed in isolation: ${String(e).slice(0, 200)}`);
      }
      delAll(ins);
    }
  }

  // ---------------- gpu_resident: model compute only (lower bound)
  if (modes.includes('gpu_resident') || modes.includes('graph_times')) {
    const img = await up(randn(3 * S * S), [1, 3, S, S]);
    const mem = await up(randn(n * HW * 64), [1, n, HW, 64]);
    const tpe = await up(randn(n * 64), [1, n, 1, 64]);
    const ptr = await up(randn(64 * 64), [1, 1, 64, 64]);
    const ppos = await up(randn(64 * 64), [1, 1, 64, 64]);
    const km = await up(zeros(kmLen), [1, 1, 1, kmLen]);
    const sparse = await up(randn(2 * 256), [1, 1, 2, 256]);
    const nomem = await up(zeros(1), [1, 1, 1, 1]);
    const mfm = await up(randn(S * S), [1, 1, S, S]);
    const occ = await up(zeros(1), [1, 1]);
    const staged = [img, mem, tpe, ptr, ppos, km, sparse, nomem, mfm, occ];
    const frame = async () => {
      const outs: litert.Tensor[] = [];
      const eo = await runSig(models.encode, sigs.encode, [img]);
      outs.push(...eo);
      for (let o = 0; o < numObjects; ++o) {
        const [feat] = await runSig(models.memcond, sigs.memcond, [eo[0], mem, tpe, ptr, ppos, km]);
        outs.push(feat);
        outs.push(...await runSig(models.decode, sigs.decode, [feat, eo[1], eo[2], sparse, nomem]));
        outs.push(...await runSig(models.memorize, sigs.memorize, [eo[0], mfm, occ]));
      }
      await down(outs[outs.length - 1]);  // one sync per frame
      delAll(outs);
    };
    if (modes.includes('gpu_resident')) {
      for (let i = 0; i < 3; ++i) await frame();
      const t: number[] = [];
      for (let i = 0; i < frames; ++i) { const s = performance.now(); await frame(); t.push(performance.now() - s); }
      result.gpu_resident = {median_ms: r1(median(t)), p95_ms: r1(p95(t)), fps: r1(1000 / median(t))};
      log(`  gpu_resident: ${JSON.stringify(result.gpu_resident)}`);
    }
    if (modes.includes('graph_times')) {
      const device = litert.getWebGpuDevice();
      if (!device) throw new Error('graph_times requires WebGPU');
      // Drain prior work before timing. The extra fences deliberately serialize
      // invocations: these are wall latencies, not a split of gpu_resident time.
      const queue = device.queue;
      const keys = ['encode', 'memcond', 'decode', 'memorize'] as const;
      type Stage = typeof keys[number];
      const calls: Record<Stage, number[]> = {encode: [], memcond: [], decode: [], memorize: []};
      const totals: Record<Stage, number[]> = {encode: [], memcond: [], decode: [], memorize: []};
      await queue.onSubmittedWorkDone();
      for (let i = -3; i < frames; ++i) {
        const elapsed = {encode: 0, memcond: 0, decode: 0, memorize: 0};
        const outputs: litert.Tensor[] = [];
        const timed = async (key: Stage, inputs: litert.Tensor[]) => {
          const start = performance.now();
          const out = await runSig(models[key], sigs[key], inputs);
          outputs.push(...out);
          await queue.onSubmittedWorkDone();
          const ms = performance.now() - start;
          if (i >= 0) calls[key].push(ms);
          elapsed[key] += ms;
          return out;
        };
        try {
          const eo = await timed('encode', [img]);
          for (let o = 0; o < numObjects; ++o) {
            const [feat] = await timed('memcond', [eo[0], mem, tpe, ptr, ppos, km]);
            await timed('decode', [feat, eo[1], eo[2], sparse, nomem]);
            await timed('memorize', [eo[0], mfm, occ]);
          }
          if (i >= 0) for (const key of keys) totals[key].push(elapsed[key]);
        } finally {
          delAll(outputs);
        }
      }
      const report = Object.fromEntries(keys.map(key => [key, {
        calls_per_frame: calls[key].length / frames,
        median_ms_per_call: r1(median(calls[key])),
        median_ms_per_frame: r1(median(totals[key])),
      }]));
      result.graph_times = report;
      log(`  graph_times (synchronized wall time): ${JSON.stringify(report)}`);
    }
    delAll(staged);
  }

  // ---------------- host_loop: the converted pipeline as an app deploys it.
  // Encoder outputs stay on the GPU (structured I/O allows it); everything the
  // converter cannot express - memory-bank ring buffer, object pointers, mask
  // selection, upsampling to the memory-encoder resolution - is host code with
  // a readback and re-upload per object per frame.
  if (modes.includes('host_loop')) {
    const W = 985, H = 554;
    const src = new OffscreenCanvas(W, H);
    const sctx = src.getContext('2d')!;
    const grad = sctx.createLinearGradient(0, 0, W, H);
    grad.addColorStop(0, '#2a6'); grad.addColorStop(1, '#a62');
    sctx.fillStyle = grad; sctx.fillRect(0, 0, W, H);
    const dst = new OffscreenCanvas(S, S);
    const dctx = dst.getContext('2d', {willReadFrequently: true})!;
    const pix = new Float32Array(3 * S * S);
    const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    // Per-object host state: memory bank ring, object-pointer bank.
    const banks = Array.from({length: numObjects}, () => randn(n * HW * 64));
    const ptrs = Array.from({length: numObjects}, () => randn(64 * 64));
    // Constant inputs, uploaded once.
    const tpe = await up(randn(n * 64), [1, n, 1, 64]);
    const ppos = await up(randn(64 * 64), [1, 1, 64, 64]);
    const km = await up(zeros(kmLen), [1, 1, 1, kmLen]);
    const nomem = await up(zeros(1), [1, 1, 1, 1]);
    const occ = await up(zeros(1), [1, 1]);
    const sparse = await up(zeros(2 * 256), [1, 1, 2, 256]);
    const mfmHost = new Float32Array(S * S);
    const stage = {pre: [] as number[], encode: [] as number[], memcond: [] as number[], decode: [] as number[],
                   post: [] as number[], memorize: [] as number[]};
    let slot = 0;
    const frame = async (rec: boolean) => {
      let s = performance.now();
      dctx.drawImage(src, 0, 0, S, S);
      const rgba = dctx.getImageData(0, 0, S, S).data;
      for (let i = 0, np = S * S; i < np; ++i) {
        pix[i] = (rgba[4 * i] / 255 - mean[0]) / std[0];
        pix[np + i] = (rgba[4 * i + 1] / 255 - mean[1]) / std[1];
        pix[2 * np + i] = (rgba[4 * i + 2] / 255 - mean[2]) / std[2];
      }
      if (rec) stage.pre.push(performance.now() - s);
      s = performance.now();
      const img = await up(pix, [1, 3, S, S]);
      const eo = await runSig(models.encode, sigs.encode, [img]);
      img.delete();
      if (rec) stage.encode.push(performance.now() - s);
      let tm = 0, td = 0, tp = 0, tz = 0;
      for (let o = 0; o < numObjects; ++o) {
        let t0 = performance.now();
        const memT = await up(banks[o], [1, n, HW, 64]);
        const ptrT = await up(ptrs[o], [1, 1, 64, 64]);
        const [feat] = await runSig(models.memcond, sigs.memcond, [eo[0], memT, tpe, ptrT, ppos, km]);
        delAll([memT, ptrT]);
        tm += performance.now() - t0; t0 = performance.now();
        const dout = await runSig(models.decode, sigs.decode, [feat, eo[1], eo[2], sparse, nomem]);
        const masks = await down(dout[0]);
        const iou = await down(dout[1]);
        const optr = await down(dout[2]);
        delAll([feat, ...dout]);
        td += performance.now() - t0; t0 = performance.now();
        let best = 1;
        for (let k = 2; k < 4; ++k) if (iou[k] > iou[best]) best = k;
        upsample(masks, best * M * M, M, S, mfmHost, 0);
        // Object-pointer ring: newest pointer (256 = 4 x 64 split) into slot 0.
        ptrs[o].copyWithin(256, 0, 64 * 64 - 256);
        ptrs[o].set(optr.subarray(best * 256, best * 256 + 256), 0);
        tp += performance.now() - t0; t0 = performance.now();
        const mfmT = await up(mfmHost, [1, 1, S, S]);
        const [memOut] = await runSig(models.memorize, sigs.memorize, [eo[0], mfmT, occ]);
        const mem = await down(memOut);
        delAll([mfmT, memOut]);
        banks[o].set(mem, slot * HW * 64);
        tz += performance.now() - t0;
      }
      delAll(eo);
      slot = (slot + 1) % n;
      if (rec) { stage.memcond.push(tm); stage.decode.push(td); stage.post.push(tp); stage.memorize.push(tz); }
    };
    for (let i = 0; i < 3; ++i) await frame(false);
    const t: number[] = [];
    for (let i = 0; i < frames; ++i) { const s = performance.now(); await frame(true); t.push(performance.now() - s); }
    const per: Record<string, number> = {};
    for (const [k, v] of Object.entries(stage)) per[k] = r1(median(v));
    result.host_loop = {median_ms: r1(median(t)), p95_ms: r1(p95(t)), fps: r1(1000 / median(t)), stage_median_ms: per};
    log(`  host_loop: ${JSON.stringify(result.host_loop)}`);
    delAll([tpe, ppos, km, nomem, occ, sparse]);
  }
}

// ============================================================================
// Converted EdgeTAM with named, NHWC I/O and 2 memory slots.
//   image_encoder(image [1,S,S,3] RGB in [0,1]) -> high_res_feat0 [1,S/4,S/4,32], high_res_feat1
//       [1,S/8,S/8,64], vision_features [1,G,G,256], vision_features_no_mem
//   memory_attention(vision_features, memory [1,m*512,64], memory_valid [1,m], obj_ptrs [1,16,256],
//       obj_ptr_valid [1,16]) -> pix_feat_with_mem [1,G,G,256]
//   mask_decoder(image_embed, high_res_feat0, high_res_feat1, point_coords [1,8,2], point_labels
//       [1,8], multimask [1,1]) -> mask_logits [1,S/4,S/4,1] (selected), all_mask_logits, iou_scores
//       [1,4], obj_ptr [1,256], object_score_logits [1,1]
//   memory_encoder(vision_features, mask_logits [1,S/4,S/4,1], binarize [1,1]) -> maskmem_features
//       [1,512,64]  (mask downsampler + fuser + 2D spatial perceiver)
// The host loop follows edgetam_tracker.py: memory bank and object pointers live on the host; the
// selected mask goes from the decoder straight into the memory encoder on the GPU.
async function runEdgeTam(meta: Meta, models: Record<string, litert.CompiledModel>,
                          result: Record<string, unknown>) {
  const S = meta.size, G = S / 16, m = meta.nmm, MT = 512, NP = 16, P = 8, MG = S / 4;
  const run = async (k: string, ins: Record<string, litert.Tensor>) =>
    await models[k].run(ins) as Record<string, litert.Tensor>;
  const zeros = (n: number) => new Float32Array(n);
  const ones = (n: number) => new Float32Array(n).fill(1);
  // Tracking frames: no prompt points (all slots unused = -2), multimask on, memory slots valid.
  const coords = await up(zeros(P * 2), [1, P, 2]);
  const labels = await up(new Float32Array(P).fill(-2), [1, P]);
  const multimask = await up(ones(1), [1, 1]);
  const binarize = await up(zeros(1), [1, 1]);
  const memValid = await up(ones(m), [1, m]);
  const ptrValid = await up(ones(NP), [1, NP]);
  const consts = [coords, labels, multimask, binarize, memValid, ptrValid];

  if (modes.includes('gpu_resident')) {
    const img = await up(randn(S * S * 3, 0.5), [1, S, S, 3]);
    const mem = await up(randn(m * MT * 64), [1, m * MT, 64]);
    const ptrs = await up(randn(NP * 256), [1, NP, 256]);
    const frame = async () => {
      const outs: litert.Tensor[] = [];
      const e = await run('encode', {image: img});
      outs.push(...Object.values(e));
      for (let o = 0; o < numObjects; ++o) {
        const a = await run('memcond', {vision_features: e.vision_features, memory: mem, memory_valid: memValid,
                                        obj_ptrs: ptrs, obj_ptr_valid: ptrValid});
        const d = await run('decode', {image_embed: a.pix_feat_with_mem, high_res_feat0: e.high_res_feat0,
                                       high_res_feat1: e.high_res_feat1, point_coords: coords,
                                       point_labels: labels, multimask});
        const z = await run('memorize', {vision_features: e.vision_features, mask_logits: d.mask_logits, binarize});
        outs.push(...Object.values(a), ...Object.values(d), ...Object.values(z));
      }
      await down(outs[outs.length - 1]);
      delAll(outs);
    };
    for (let i = 0; i < 3; ++i) await frame();
    const t: number[] = [];
    for (let i = 0; i < frames; ++i) { const s = performance.now(); await frame(); t.push(performance.now() - s); }
    result.gpu_resident = {median_ms: r1(median(t)), p95_ms: r1(p95(t)), fps: r1(1000 / median(t))};
    log(`  gpu_resident: ${JSON.stringify(result.gpu_resident)}`);
    delAll([img, mem, ptrs]);
  }

  if (modes.includes('host_loop')) {
    const W = 985, H = 554;
    const src = new OffscreenCanvas(W, H);
    const sctx = src.getContext('2d')!;
    const grad = sctx.createLinearGradient(0, 0, W, H);
    grad.addColorStop(0, '#2a6'); grad.addColorStop(1, '#a62');
    sctx.fillStyle = grad; sctx.fillRect(0, 0, W, H);
    const dst = new OffscreenCanvas(S, S);
    const dctx = dst.getContext('2d', {willReadFrequently: true})!;
    const pix = new Float32Array(S * S * 3);
    const banks = Array.from({length: numObjects}, () => randn(m * MT * 64));
    const ptrBanks = Array.from({length: numObjects}, () => randn(NP * 256));
    const stage = {pre: [] as number[], encode: [] as number[], memcond: [] as number[], decode: [] as number[],
                   memorize: [] as number[]};
    let slot = 0;
    const frame = async (rec: boolean) => {
      let s = performance.now();
      dctx.drawImage(src, 0, 0, S, S);
      const rgba = dctx.getImageData(0, 0, S, S).data;
      for (let i = 0, n = S * S; i < n; ++i) {   // NHWC RGB in [0, 1] (normalization is in the graph)
        pix[3 * i] = rgba[4 * i] / 255; pix[3 * i + 1] = rgba[4 * i + 1] / 255; pix[3 * i + 2] = rgba[4 * i + 2] / 255;
      }
      if (rec) stage.pre.push(performance.now() - s);
      s = performance.now();
      const img = await up(pix, [1, S, S, 3]);
      const e = await run('encode', {image: img});
      img.delete();
      if (rec) stage.encode.push(performance.now() - s);
      let tm = 0, td = 0, tz = 0;
      for (let o = 0; o < numObjects; ++o) {
        let t0 = performance.now();
        const memT = await up(banks[o], [1, m * MT, 64]);
        const ptrT = await up(ptrBanks[o], [1, NP, 256]);
        const a = await run('memcond', {vision_features: e.vision_features, memory: memT, memory_valid: memValid,
                                        obj_ptrs: ptrT, obj_ptr_valid: ptrValid});
        delAll([memT, ptrT]);
        tm += performance.now() - t0; t0 = performance.now();
        const d = await run('decode', {image_embed: a.pix_feat_with_mem, high_res_feat0: e.high_res_feat0,
                                       high_res_feat1: e.high_res_feat1, point_coords: coords,
                                       point_labels: labels, multimask});
        td += performance.now() - t0; t0 = performance.now();
        // Memory encoder first: down() is a moveTo (it consumes the GPU tensor), so the mask is read
        // back for display only after the memory encoder has used it on the GPU.
        const z = await run('memorize', {vision_features: e.vision_features, mask_logits: d.mask_logits, binarize});
        await down(d.mask_logits);                    // display / post
        const optr = await down(d.obj_ptr);
        await down(d.object_score_logits);
        const mem = await down(z.maskmem_features);
        banks[o].set(mem, (slot % m) * MT * 64);
        ptrBanks[o].copyWithin(256, 0, (NP - 1) * 256);
        ptrBanks[o].set(optr.subarray(0, 256), 0);
        delAll([...Object.values(a), ...Object.values(d), ...Object.values(z)]);
        tz += performance.now() - t0;
      }
      delAll(Object.values(e));
      slot = 1 + ((slot) % Math.max(1, m - 1));   // slot 0 = conditioning frame
      if (rec) { stage.memcond.push(tm); stage.decode.push(td); stage.memorize.push(tz); }
    };
    for (let i = 0; i < 3; ++i) await frame(false);
    const t: number[] = [];
    for (let i = 0; i < frames; ++i) { const s = performance.now(); await frame(true); t.push(performance.now() - s); }
    const per: Record<string, number> = {};
    for (const [k, v] of Object.entries(stage)) per[k] = r1(median(v));
    result.host_loop = {median_ms: r1(median(t)), p95_ms: r1(p95(t)), fps: r1(1000 / median(t)), stage_median_ms: per};
    log(`  host_loop: ${JSON.stringify(result.host_loop)}`);
  }
  delAll(consts);
}

// ============================================================================
// Public MediaPipe EdgeTAM bundle (litert-community/MediaPipe-MaskTracker-EdgeTAM, unpacked by
// tools/fetch_mediapipe_edgetam.mjs): three graphs, NHWC, one object per call.
//   image_encoder(image [1,S,S,3] RGB in [0,255]) -> vision_features, high_res_feats_0/1
//   mask_decoder(features, memory, prompt) -> one mask per object. Memory attention and the choice
//       of the best mask are inside this graph.
//   memory_encoder(features, mask, token, score, memory) -> updated memory [1,T,64] and its mask
//
// "host_loop" is the closest match to the other converted loops, but the memory never leaves the
// GPU: each object's updated memory is the next frame's input. MediaPipe refreshes an object's
// memory every 2nd frame for this bundle, while every other pipeline here does so every frame, so
// both are reported: host_loop (every frame) and host_loop_mem2 (MediaPipe's schedule, staggered so
// that half of the objects update on each frame).
async function runEdgeTamMediaPipe(meta: Meta, models: Record<string, litert.CompiledModel>,
                                   result: Record<string, unknown>) {
  const S = meta.size, G = meta.G, T = G * G + 64;
  const run = async (k: string, ins: Record<string, litert.Tensor>) =>
    await models[k].run(ins) as Record<string, litert.Tensor>;
  const load = async (n: string, dims: number[]) => {
    const r = await fetch(`${base}${dir}/${n}.f32`);
    if (!r.ok) throw new Error(`${n}.f32: HTTP ${r.status} (run tools/fetch_mediapipe_edgetam.mjs)`);
    const a = new Float32Array(await r.arrayBuffer());
    if (a.length !== dims.reduce((x, y) => x * y)) throw new Error(`${n}.f32: ${a.length} values`);
    return up(a, dims);
  };
  // A tracking frame has no prompt: MediaPipe feeds these constants instead.
  const consts = {
    vision_pos_enc: await load('vision_pos_enc', [1, G, G, 256]),
    memory_position_encoding: await load('memory_position_encoding', [1, T, 64]),
    sparse_embeddings: await load('sparse_embeddings', [1, 8, 256]),
    dense_embeddings: await load('dense_embeddings', [1, G, G, 256]),
    is_reference_frame: await up(new Float32Array(1), [1]),
  };
  const newMemory = async () => ({
    features: await up(randn(T * 64), [1, T, 64]),
    // Both slots and all pointers in use, as in a running tracker.
    mask: await up(new Float32Array(T).fill(1), [1, T]),
  });
  type Memory = Awaited<ReturnType<typeof newMemory>>;
  const decode = (e: Record<string, litert.Tensor>, m: Memory) => run('decode', {
    ...consts, vision_features: e.vision_features, high_res_feats_0: e.high_res_feats_0,
    high_res_feats_1: e.high_res_feats_1, memory_features: m.features, memory_mask: m.mask});
  const memorize = (e: Record<string, litert.Tensor>, d: Record<string, litert.Tensor>, m: Memory) =>
    run('memorize', {
      vision_features: e.vision_features, mask_logits: d.low_res_mask_logits,
      sam_output_token: d.sam_output_token, object_score_logits: d.object_score_logits,
      is_reference_frame: consts.is_reference_frame, current_memories: m.features,
      current_memory_mask: m.mask});
  const time = async (key: string, frame: (i: number) => Promise<void>) => {
    for (let i = 0; i < 4; ++i) await frame(i);
    const t: number[] = [];
    for (let i = 0; i < frames; ++i) { const s = performance.now(); await frame(i); t.push(performance.now() - s); }
    result[key] = {median_ms: r1(median(t)), p95_ms: r1(p95(t)), fps: r1(1000 / median(t))};
    log(`  ${key}: ${JSON.stringify(result[key])}`);
  };

  if (modes.includes('gpu_resident')) {
    const img = await up(randn(S * S * 3, 100), [1, S, S, 3]);
    const mem = await newMemory();
    await time('gpu_resident', async () => {
      const e = await run('encode', {image: img});
      const outs = Object.values(e);
      for (let o = 0; o < numObjects; ++o) {
        const d = await decode(e, mem);
        outs.push(...Object.values(d), ...Object.values(await memorize(e, d, mem)));
      }
      await down(outs[outs.length - 1]);
      delAll(outs);
    });
    delAll([img, mem.features, mem.mask]);
  }

  if (modes.includes('host_loop')) {
    const W = 985, H = 554;
    const src = new OffscreenCanvas(W, H);
    const sctx = src.getContext('2d')!;
    const grad = sctx.createLinearGradient(0, 0, W, H);
    grad.addColorStop(0, '#2a6'); grad.addColorStop(1, '#a62');
    sctx.fillStyle = grad; sctx.fillRect(0, 0, W, H);
    const dst = new OffscreenCanvas(S, S);
    const dctx = dst.getContext('2d', {willReadFrequently: true})!;
    const pix = new Float32Array(S * S * 3);
    for (const every of [1, 2]) {
      const mems: Memory[] = [];
      for (let o = 0; o < numObjects; ++o) mems.push(await newMemory());
      let bad = 0;
      await time(every === 1 ? 'host_loop' : 'host_loop_mem2', async (f) => {
        dctx.drawImage(src, 0, 0, S, S);
        const rgba = dctx.getImageData(0, 0, S, S).data;
        for (let i = 0, n = S * S; i < n; ++i) {
          pix[3 * i] = rgba[4 * i]; pix[3 * i + 1] = rgba[4 * i + 1]; pix[3 * i + 2] = rgba[4 * i + 2];
        }
        const img = await up(pix, [1, S, S, 3]);
        const e = await run('encode', {image: img});
        img.delete();
        const ds: Record<string, litert.Tensor>[] = [];
        for (let o = 0; o < numObjects; ++o) ds.push(await decode(e, mems[o]));
        for (let o = 0; o < numObjects; ++o) {
          if ((f + o) % every) continue;
          const z = await memorize(e, ds[o], mems[o]);
          delAll([mems[o].features, mems[o].mask]);
          mems[o] = {features: z.updated_memories, mask: z.updated_memory_mask};
        }
        // Read back what the app needs, after the graphs are queued (down() consumes the tensor).
        for (const d of ds) {
          const mask = await down(d.low_res_mask_logits);
          const score = await down(d.object_score_logits);
          if (!Number.isFinite(mask[0]) || !Number.isFinite(score[0])) ++bad;
          delAll(Object.values(d));
        }
        delAll(Object.values(e));
      });
      for (const m of mems) {
        if (!(await down(m.features)).every(Number.isFinite)) ++bad;
        delAll([m.features, m.mask]);
      }
      if (bad) throw new Error(`${bad} non-finite outputs with memory updates every ${every} frame(s)`);
    }
  }
  delAll(Object.values(consts));
}

// ============================================================================
// Batched exports (experiments/converted_baseline/export_converted_{edgetam,sam2}_batched.py): two
// graphs, one call each per frame.
//   encode(img [1,3,S,S]) -> pix, hi0, hi1
//   track(pix, hi0, hi1, mem0, mem1, ptr, tpe, ppos, km) -> mem1', ptr', low_mask, score, iou
// All objects go through one track call and the choice of the best mask is inside it, so memory and
// object pointers never leave the GPU: this frame's outputs are the next frame's inputs. Only the
// final masks and scores are read back, as in the Tensor API pipelines.
async function runBatched(meta: Meta, models: Record<string, litert.CompiledModel>,
                          result: Record<string, unknown>) {
  const {size: S, G, M} = meta, B = meta.batch ?? 0, T = meta.slot_tokens ?? 512, KM = 2 * T + 64;
  if (B !== numObjects) throw new Error(`the graph tracks ${B} objects, not ${numObjects}`);
  const sigs = {encode: sigOf(models.encode), track: sigOf(models.track)};
  const expected = {
    encode: [[1, 256, G, G], [1, 32, 4 * G, 4 * G], [1, 64, 2 * G, 2 * G]],
    track: [[1, B, T, 64], [1, B, 64, 64], [1, B, M, M], [1, 1, 1, B], [1, 1, 1, B]],
  };
  for (const k of ['encode', 'track'] as const) {
    if (JSON.stringify(sigs[k].outShapes) !== JSON.stringify(expected[k])) {
      throw new Error(`${k} output shapes ${JSON.stringify(sigs[k].outShapes)}`);
    }
  }
  const load = async (n: string, dims: number[]) => {
    const r = await fetch(`${base}${dir}/${n}.f32`);
    if (!r.ok) throw new Error(`${n}.f32: HTTP ${r.status}`);
    const a = new Float32Array(await r.arrayBuffer());
    if (a.length !== dims.reduce((x, y) => x * y)) throw new Error(`${n}.f32: ${a.length} values`);
    return up(a, dims);
  };
  const consts = [await load('tpe', [1, B, 2, 64]), await load('ppos', [1, B, 64, 64]), await load('km', [1, B, 1, KM])];
  const mem0 = await up(randn(B * T * 64), [1, B, T, 64]);  // the prompt frame's memory

  const W = 985, H = 554;
  const src = new OffscreenCanvas(W, H);
  const sctx = src.getContext('2d')!;
  const grad = sctx.createLinearGradient(0, 0, W, H);
  grad.addColorStop(0, '#2a6'); grad.addColorStop(1, '#a62');
  sctx.fillStyle = grad; sctx.fillRect(0, 0, W, H);
  const dst = new OffscreenCanvas(S, S);
  const dctx = dst.getContext('2d', {willReadFrequently: true})!;
  const pix = new Float32Array(3 * S * S);
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
  const fixed = await up(randn(3 * S * S), [1, 3, S, S]);

  for (const key of ['gpu_resident', 'host_loop']) {
    if (!modes.includes(key)) continue;
    let mem1 = await up(randn(B * T * 64), [1, B, T, 64]);
    let ptr = await up(randn(B * 64 * 64), [1, B, 64, 64]);
    let bad = 0;
    const frame = async () => {
      let img = fixed;
      if (key === 'host_loop') {
        dctx.drawImage(src, 0, 0, S, S);
        const rgba = dctx.getImageData(0, 0, S, S).data;
        for (let i = 0, n = S * S; i < n; ++i) {
          pix[i] = (rgba[4 * i] / 255 - mean[0]) / std[0];
          pix[n + i] = (rgba[4 * i + 1] / 255 - mean[1]) / std[1];
          pix[2 * n + i] = (rgba[4 * i + 2] / 255 - mean[2]) / std[2];
        }
        img = await up(pix, [1, 3, S, S]);
      }
      const e = await runSig(models.encode, sigs.encode, [img]);
      if (img !== fixed) img.delete();
      const [nextMem, nextPtr, mask, score, iou] =
          await runSig(models.track, sigs.track, [e[0], e[1], e[2], mem0, mem1, ptr, ...consts]);
      delAll([mem1, ptr, ...e]);
      mem1 = nextMem; ptr = nextPtr;
      const s = await down(score);
      if (!s.every(Number.isFinite)) ++bad;
      if (key === 'host_loop') {
        const m = await down(mask);
        for (let o = 0; o < B; ++o) if (!Number.isFinite(m[o * M * M])) ++bad;
      } else {
        mask.delete();
      }
      iou.delete();
    };
    for (let i = 0; i < 4; ++i) await frame();
    const t: number[] = [];
    for (let i = 0; i < frames; ++i) { const s = performance.now(); await frame(); t.push(performance.now() - s); }
    for (const x of [mem1, ptr]) if (!(await down(x)).every(Number.isFinite)) ++bad;
    if (bad) throw new Error(`${bad} non-finite outputs in ${key}`);
    result[key] = {median_ms: r1(median(t)), p95_ms: r1(p95(t)), fps: r1(1000 / median(t))};
    log(`  ${key}: ${JSON.stringify(result[key])}`);
  }
  delAll([...consts, mem0, fixed]);
}

function finish(result: Record<string, unknown>, gpuErrors: string[]) {
  result.gpuErrors = gpuErrors.length;
  result.firstGpuErrors = gpuErrors.slice(0, 3);
  log(JSON.stringify(result, null, 1));
  (window as unknown as {__result: unknown}).__result = result;
}

main().catch((e) => {
  // Script/resource load failures reject with a DOM Event, not an Error.
  const msg = e instanceof Event
      ? `${e.type} event loading ${(e.target as HTMLScriptElement | null)?.src ?? '(unknown resource)'}`
      : String((e as Error).stack ?? e);
  log(`FAILED: ${msg}`);
  (window as unknown as {__result: unknown}).__result = {error: msg};
});
