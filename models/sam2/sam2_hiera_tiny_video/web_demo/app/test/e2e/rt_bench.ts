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

// Real-time pipeline benchmark in the browser (wasm C++ ModelChain on WebGPU via LiteRT.js).
//
//   rt_bench.html?clip=bird_feeding&W=640&H=360&T=90&objects=3&mode=batched|legacy
//                &depth=2&prec=fp32&dprec=fp16&nmm=7
//
// mode=batched: sam2_stream model, all objects in one trackb{B} run, no composite, one packed
//               readback per frame (encodeWithDepth -> track -> pack -> readPacked).
// mode=legacy : the app's path: per-object track steps + composite, readMasks of all objects.
// Frames are uploaded the way the app does it (copyExternalImageToTexture -> buffer), from
// ImageBitmaps prepared before timing. Returns per-frame wall times.

import {ChainRuntime, type ChainClick} from '../../src/chain/runtime';

const q = new URLSearchParams(location.search);
const status = document.getElementById('status')!;
const num = (k: string, d: number) => Number(q.get(k) ?? d);

// Boxes (x0, y0, x1, y1 in 0..1) for up to 6 objects; the first ones are the golden preset's.
const BOXES: Record<string, number[][]> = {
  bird_feeding: [[0.50, 0.43, 0.69, 1.0], [0.56, 0.60, 0.625, 0.64], [0.30, 0.55, 0.45, 0.95],
                 [0.05, 0.10, 0.25, 0.40], [0.75, 0.10, 0.95, 0.40], [0.20, 0.05, 0.40, 0.30]],
  skate: [[0.46, 0.31, 0.65, 0.73], [0.43, 0.725, 0.615, 0.79], [0.0, 0.5, 0.3, 0.9],
          [0.7, 0.2, 1.0, 0.6], [0.1, 0.1, 0.3, 0.4], [0.35, 0.0, 0.6, 0.25]],
};

async function run() {
  const clip = q.get('clip') ?? 'bird_feeding';
  const W = num('W', 640), H = num('H', 360), T = num('T', 90), N = num('objects', 3);
  const mode = q.get('mode') ?? 'batched';
  const dEvery = num('depth', 0);
  const size = num('size', 384);
  const batched = mode === 'batched';
  const t0 = performance.now();
  const rt = await ChainRuntime.create({
    modelUrl: batched ? `/models/sam2_stream_${size}${q.get('slim') ? '_slim' : ''}.tflite` : `/models/sam2_chain_${size}.tflite`,
    hostConstsUrl: '/models/sam2_host_consts.safetensors',
    depthModelUrl: dEvery ? `/models/da2_s${size}_d266.tflite` : undefined,
    imageSize: size, litertWasm: '/litert-wasm/', chainWasm: '/wasm/', nmm: num('nmm', 7) as 2 | 7,
    precision: (q.get('prec') ?? 'fp32') as 'fp16' | 'fp32',
    depthPrecision: (q.get('dprec') ?? 'fp16') as 'fp16' | 'fp32',
    trackBatches: batched ? (q.get('tb') ?? '2,3,4,5,6').split(',').filter(Boolean).map(Number) : undefined,
    composite: !batched,
    packFeats: q.get('feats') === '1',
    packMaps: q.get('maps') ? q.get('maps') === '1' : undefined,
    onProgress: (m) => { status.textContent = m; },
  });
  const loadMs = performance.now() - t0;
  await rt.setGeometry(W, H);
  rt.setResultRetention(2);

  status.textContent = 'decoding clip';
  const raw = new Uint8Array(await (await fetch(`/test/rt/${clip}_${W}x${H}.rgba`)).arrayBuffer());
  const avail = Math.floor(raw.length / (W * H * 4));
  const frames: ImageBitmap[] = [];
  for (let t = 0; t < Math.min(T, avail); t++) {
    const px = new Uint8ClampedArray(raw.buffer, t * W * H * 4, W * H * 4);
    frames.push(await createImageBitmap(new ImageData(px, W, H)));
  }
  const boxes = (BOXES[clip] ?? BOXES.bird_feeding).slice(0, N);
  const S = rt.imageSize;
  const ms: number[] = [];
  const stage: Record<string, number[]> = {encode: [], track: [], pack: [], read: []};
  let packedLen = 0;
  // pipe=1: frame t's readback is awaited only after frame t+1 is submitted. pace=F: frames
  // arrive on an F fps clock (a camera / video), latency = arrival -> result readable.
  const pipe = q.get('pipe') === '1', pace = num('pace', 0);
  // dump=1 (maps in the pack): every frame's binary masks (logit > 0), base64 bitsets per object,
  // plus the relation-feature block when packed (feats=1), for offline precision / parity checks.
  const dump = q.get('dump') === '1';
  const dumps: {masks: string[]; feats?: number[]}[] = [];
  const mg = S / 4, P = mg * mg;
  const maskBits = (p: Float32Array) => {
    const masks: string[] = [];
    for (let k = 0; k < N; k++) {
      const bits = new Uint8Array(P / 8);
      for (let i = 0; i < P; i++) if (p[k * P + i] > 0) bits[i >> 3] |= 1 << (i & 7);
      masks.push(btoa(String.fromCharCode(...bits)));
    }
    return q.get('feats') === '1' ? {masks, feats: Array.from(p.subarray(p.length - 842))} : {masks};
  };
  const latency: number[] = [], doneAt: number[] = [];
  let prev: {p: Promise<Float32Array>; arrive: number} | null = null;
  const settle = async () => {
    if (!prev) return;
    const out = await prev.p;
    packedLen = out.length;
    const now = performance.now();
    latency.push(now - prev.arrive);
    doneAt.push(now);
    prev = null;
  };
  // The clock starts after WARM frames: first runs of each signature compile shaders.
  const WARM = 12;
  let clock0 = 0;
  for (let t = 0; t < frames.length; t++) {
    status.textContent = `frame ${t}`;
    if (pace > 0 && t >= WARM) {
      if (t === WARM) clock0 = performance.now();
      const due = clock0 + (t - WARM) * 1000 / pace;
      const wait = due - performance.now();
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
    }
    const f0 = performance.now();
    if (pipe && batched) {
      rt.uploadFrame(frames[t]);
      await rt.encodeWithDepth(t, dEvery > 0 && t % dEvery === 0);
      if (t === 0) {
        for (let k = 0; k < boxes.length; k++) {
          const [x0, y0, x1, y1] = boxes[k];
          await rt.prompt(k, 0, [{x: x0 * S, y: y0 * S, label: 2}, {x: Math.min(x1 * S, S - 1), y: Math.min(y1 * S, S - 1), label: 3}]);
        }
      } else {
        await rt.track(t);
      }
      await rt.pack(t);
      const p = rt.readPackedLater();
      await settle();                       // frame t-1, while frame t computes
      prev = {p, arrive: pace > 0 && t >= WARM ? clock0 + (t - WARM) * 1000 / pace : f0};
      ms.push(performance.now() - f0);
      continue;
    }
    rt.uploadFrame(frames[t]);
    const withDepth = dEvery > 0 && t % dEvery === 0;
    if (batched) await rt.encodeWithDepth(t, withDepth); else await rt.encode(t);
    const f1 = performance.now();
    if (t === 0) {
      for (let k = 0; k < boxes.length; k++) {
        const [x0, y0, x1, y1] = boxes[k];
        const clicks: ChainClick[] = [{x: x0 * S, y: y0 * S, label: 2}, {x: Math.min(x1 * S, S - 1), y: Math.min(y1 * S, S - 1), label: 3}];
        await rt.prompt(k, 0, clicks);
      }
    } else {
      await rt.track(t);
    }
    const f2 = performance.now();
    if (batched) {
      await rt.pack(t);
      const f4 = performance.now();
      const p = await rt.readPacked();
      packedLen = p?.length ?? 0;
      if (dump && p) dumps.push(maskBits(p));
      stage.pack.push(f4 - f2);
      stage.read.push(performance.now() - f4);
    } else {
      const f4 = performance.now();
      await rt.readMasks(boxes.map((_, k) => k), t);
      stage.read.push(performance.now() - f4);
    }
    stage.encode.push(f1 - f0);
    stage.track.push(f2 - f1);
    ms.push(performance.now() - f0);
  }
  await settle();
  const med = (v: number[]) => v.length ? [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] : 0;
  const pct = (v: number[], p: number) => v.length ? [...v].sort((a, b) => a - b)[Math.floor(v.length * p)] : 0;
  const r1 = (x: number) => +x.toFixed(1);
  const steady = ms.slice(5);
  const res: Record<string, unknown> = {mode, N, T: frames.length, dEvery, loadMs: Math.round(loadMs),
    median: r1(med(steady)), p90: r1(pct(steady, 0.9)), mean: r1(steady.reduce((a, b) => a + b, 0) / steady.length),
    stages: Object.fromEntries(Object.entries(stage).map(([k, v]) => [k, r1(med(v.slice(5)))])),
    packedLen, ...(dump ? {dumps} : {})};
  if (pipe) {
    const w = pace > 0 ? WARM : 5;
    const lat = latency.slice(w), gaps = doneAt.slice(w + 1).map((x, i) => x - doneAt[i + w]);
    const period = pace > 0 ? 1000 / pace : 0;
    Object.assign(res, {pipe, pace,
      fps: r1(1000 * (doneAt.length - w - 1) / (doneAt[doneAt.length - 1] - doneAt[w])),
      latency: {median: r1(med(lat)), p90: r1(pct(lat, 0.9)), max: r1(Math.max(...lat))},
      interval: {median: r1(med(gaps)), p90: r1(pct(gaps, 0.9)), max: r1(Math.max(...gaps))},
      // results later than 2 frame periods after their frame arrived (would be shown late)
      late: period ? lat.filter((x) => x > 2 * period).length : undefined});
  }
  status.textContent = JSON.stringify(res);
  rt.dispose();
  return res;
}

(window as unknown as {runBench: () => Promise<unknown>}).runBench = run;
