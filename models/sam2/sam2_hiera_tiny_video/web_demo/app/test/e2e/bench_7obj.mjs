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

// Multi-object WebGPU benchmark (default: 7 objects on football_ai_studio.mp4).
//
// Examples:
//   npm run e2e:bench7
//   npm run e2e:bench7 -- --fast_comp=1
//   npm run e2e:bench7 -- --model=sam2_chain_384_b7.tflite --batches=7 --fast_comp=1
//   npm run e2e:bench7 -- --model=sam2_chain_384_b7.tflite --batches=7 --fast_comp=1 --profile=gpu

import {resolve} from 'node:path';
import {chromium} from 'playwright-core';
import {createServer} from 'vite';

const args = Object.fromEntries(
  process.argv.slice(2).map((a) => {
    const [k, v = '1'] = a.replace(/^--/, '').split('=');
    return [k, v];
  }),
);
const backend = args.backend ?? 'litert';
const numObjects = Number(args.objects ?? 7);
const nmm = Number(args.nmm ?? 2);
const size = Number(args.size ?? (args.arch === 'edgetam' ? 512 : 384));
const precision = args.precision ?? 'fp16';
const fastComp = args.fast_comp === '1';
const wgslComp = args.wgsl_comp === '1';
const batches = args.batches ?? '';
const model = args.model ?? '';
const profile = args.profile ?? '';
const gpu = args.gpu ?? '';
const tgemm = args.tgemm ?? '';
// --arch=edgetam: EdgeTAM through the same pipeline (512 px; LiteRT.js loads edgetam_chain_512.tflite
// unless --model is given, ML Drift loads edgetam_512_video.safetensors).
const arch = args.arch ?? '';

// Click targets on football_ai_studio.mp4: [x, y] normalized, optional frame (default 0). Frame 0 has 5 real
// objects (4 players + ball); a 6th player (orange, right) enters at ~frame 8 and gets a box prompt there.
// --objects=6 tracks every player + the ball. Prompts 6..7 are background regions (trees, grass) that only
// add load: SAM 2's per-object cost does not depend on what the prompt selects.
// (The original points hit only 3 real objects: main player, ball and the far blue player.)
const POINTS = [
  [0.44, 0.28],       // obj 0: main player (blue, foreground) torso
  [0.484, 0.79],      // obj 1: ball
  [0.231, 0.444],     // obj 2: red player torso
  [0.625, 0.444],     // obj 3: blue player (midfield) torso
  {box: [0.745, 0.445, 0.787, 0.590]},  // obj 4: goalkeeper (small and far: a box gets the whole body)
  {frame: 8, box: [0.825, 0.235, 0.975, 0.685]},  // obj 5: orange player entering on the right: box on frame 8
                                                   // (one click on his shirt segments only the shirt)
  [0.31, 0.50],       // obj 6: background region (trees, mid-left)
  [0.10, 0.65],       // obj 7: background region (grass, far-left)
];

const app = resolve(import.meta.dirname, '../..');
const server = await createServer({root: app, logLevel: 'error', server: {port: 5181}});
await server.listen();
const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu'],
});

const q = new URLSearchParams({
  size: String(size),
  nmm: String(nmm),
  precision,
  depth: '0',
  cache: '0',
});
q.set('backend', backend);
if (fastComp) q.set('fast_comp', '1');
if (args.wgsl_comp !== undefined) q.set('wgsl_comp', wgslComp ? '1' : '0');
if (batches) q.set('batches', batches);
if (model) q.set('model', model);
if (profile) q.set('profile', profile);
if (gpu) q.set('gpu', gpu);
if (tgemm !== '') q.set('tgemm', tgemm);
if (arch) q.set('arch', arch);

const pct = (xs, p) => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(s.length * p))] ?? 0;
};
const mb = (b) => `${(b / 1e6).toFixed(1)} MB`;

try {
  const page = await browser.newPage({viewport: {width: 1440, height: 900}});
  page.on('pageerror', (e) => console.error(`  [pageerror] ${e.message}`));
  const url = `http://localhost:5181/?${q}`;
  console.log(`Benchmark: ${arch ? `${arch} · ` : ''}${backend} · ${numObjects} objects · ${size}px · ${precision} · nmm=${nmm}` +
      `${batches ? ` · batches=${batches}` : ' · sequential'}` +
      `${wgslComp ? ' · wgsl_comp=1' : fastComp ? ' · fast_comp=1' : ''}` +
      `${gpu ? ` · gpu=${gpu}` : ''}` +
      `${tgemm !== '' ? ` · tgemm=${tgemm}` : ''}` +
      `${profile ? ` · profile=${profile}` : ''}`);
  page.on('console', (m) => { if (m.type() === 'error') console.error(`  [console] ${m.text().slice(0, 400)}`); });
  await page.goto(url);
  await page.waitForFunction(() => (window.__sam2?.engine && window.__sam2?.clip && !window.__sam2.loading) ||
      document.getElementById('backendPill')?.classList.contains('warn'), null, {timeout: 300000});
  const failure = await page.evaluate(() => document.getElementById('backendPill')?.classList.contains('warn')
      ? document.getElementById('overlayText')?.textContent?.trim() || 'pipeline failed to load' : '');
  if (failure) throw new Error(failure);

  const info = await page.evaluate(async () => {
    const dev = window.__sam2.engine.device;
    window.__gpuErrors = [];
    dev.addEventListener('uncapturederror', (e) => window.__gpuErrors.push(e.error.message));
    const a = await navigator.gpu.requestAdapter();
    const lrt = window.__sam2.engine.mod.lrt;
    const models = lrt
      ? [...lrt.models.values()].map((m) => ({
          signatures: Object.keys(m.model.signatures).length,
          full: m.model.isFullyAccelerated,
        }))
      : [{signatures: 'direct-mldrift', full: true}];
    return {
      vendor: a.info?.vendor ?? '',
      arch: a.info?.architecture ?? '',
      maxObjects: window.__sam2.engine.maxObjects,
      layout: window.__sam2.engine.bufferLayout,
      buildMs: window.__sam2.engine.buildMs,
      models,
      clip: {w: window.__sam2.clip.width, h: window.__sam2.clip.height, frames: window.__sam2.clip.frames.length},
    };
  });
  console.log(`  adapter: ${info.vendor} (${info.arch}) · maxObjects=${info.maxObjects} · layout=${info.layout} · init=${(info.buildMs / 1000).toFixed(2)}s · clip=${info.clip.w}x${info.clip.h} (${info.clip.frames} frames)`);
  console.log(`  models: ${info.models.map((m) => `${m.signatures} sigs (full WebGPU: ${m.full})`).join('; ')}`);
  if (numObjects > info.maxObjects) {
    throw new Error(`requested ${numObjects} objects but wasm maxObjects=${info.maxObjects}; rebuild wasm/`);
  }

  const click = async ([nx, ny]) => {
    const b = await page.locator('#view').boundingBox();
    const s = Math.min(b.width / info.clip.w, b.height / info.clip.h);
    await page.mouse.click(
      b.x + (b.width - info.clip.w * s) / 2 + nx * info.clip.w * s,
      b.y + (b.height - info.clip.h * s) / 2 + ny * info.clip.h * s,
    );
    await page.waitForFunction(() => !window.__sam2.busy, null, {timeout: 60000});
  };

  const seek = async (f) => {
    await page.evaluate((fr) => {
      const s = document.getElementById('scrubber');
      s.value = String(fr);
      s.dispatchEvent(new Event('input'));
    }, f);
    await page.waitForFunction((fr) => window.__sam2.frame === fr && !window.__sam2.busy, f, {timeout: 60000});
  };
  const toPx = async ([nx, ny]) => {
    const b = await page.locator('#view').boundingBox();
    const sc = Math.min(b.width / info.clip.w, b.height / info.clip.h);
    return [b.x + (b.width - info.clip.w * sc) / 2 + nx * info.clip.w * sc,
            b.y + (b.height - info.clip.h * sc) / 2 + ny * info.clip.h * sc];
  };
  const box = async ([x0, y0, x1, y1]) => {
    await page.click('#polSeg button[data-v="box"]');
    const [ax, ay] = await toPx([x0, y0]), [bx, by] = await toPx([x1, y1]);
    await page.mouse.move(ax, ay);
    await page.mouse.down();
    await page.mouse.move(bx, by, {steps: 8});
    await page.mouse.up();
    await page.waitForFunction(() => !window.__sam2.busy, null, {timeout: 60000});
    await page.click('#polSeg button[data-v="pos"]');
  };
  for (let i = 0; i < numObjects; i++) {
    const p = Array.isArray(POINTS[i]) ? {pt: POINTS[i]} : POINTS[i];
    const frame = p.frame ?? 0;
    if (frame !== (await page.evaluate(() => window.__sam2.frame))) await seek(frame);
    if (i > 0) await page.click('#addObjBtn');
    if (p.box) await box(p.box); else await click(p.pt);
  }
  if ((await page.evaluate(() => window.__sam2.frame)) !== 0) await seek(0);
  // Clear warmup profile records from prompting.
  if (profile) await page.evaluate(() => {
    window.__sam2.engine.takeProfile();
    window.__sam2.engine.takeOpProfiles?.();
  });

  await page.evaluate(() => {
    window.__frameTimes = [];
    let last = performance.now();
    const obs = new MutationObserver(() => {
      const now = performance.now();
      window.__frameTimes.push(now - last);
      last = now;
    });
    obs.observe(document.getElementById('counter'), {childList: true, characterData: true, subtree: true});
    window.__obs = obs;
  });

  const t0 = performance.now();
  await page.click('#trackBtn');
  await page.waitForFunction(
    () => !window.__sam2.tracking && /Done|Stopped|failed/.test(document.getElementById('trackInfo').textContent),
    null,
    {timeout: 20 * 60 * 1000, polling: 250},
  );
  const wallMs = performance.now() - t0;

  const res = await page.evaluate(async () => {
    window.__obs.disconnect();
    const eng = window.__sam2.engine;
    const lrt = eng.mod.lrt;
    let gpuBufs = 0;
    let gpuBytes = 0;
    if (lrt) {
      const bufs = [...lrt.buffers.values()];
      gpuBufs = bufs.length;
      gpuBytes = bufs.reduce((a, b) => a + b.size, 0);
    } else if (eng.chain?.gpuBufferStats) {
      const st = eng.chain.gpuBufferStats();
      gpuBufs = st.count;
      gpuBytes = st.mb * 1e6;
    }
    const lastT = window.__sam2.clip.frames.length - 1;
    const summarize = async (t) => {
      const out = [];
      for (const k of [0, 1]) {
        const sc = await eng.readScores(k, t);
        const mk = await eng.readMask(k, t);
        let pos = 0;
        if (mk) for (let i = 0; i < mk.length; i++) if (mk[i] > 0) pos++;
        out.push({k, score: sc ? sc[0] : NaN, iou: sc ? sc[1] : NaN, pos, len: mk ? mk.length : 0});
      }
      return out;
    };
    const f0 = await summarize(0);
    const f1 = await summarize(1);
    const fLast = await summarize(lastT);
    const traj = [];
    for (const ft of [0, 1, 2, 5, 10, 25, 50, 100, 150, lastT]) {
      const sc = await eng.readScores(0, ft);
      traj.push({t: ft, score: sc ? sc[0] : NaN, iou: sc ? sc[1] : NaN});
    }
    return {
      status: document.getElementById('trackInfo').textContent,
      times: window.__frameTimes.slice(1),
      prof: eng.takeProfile(),
      opProf: eng.takeOpProfiles?.() ?? [],
      gpuBufs,
      gpuBytes,
      f0,
      f1,
      fLast,
      traj,
      errors: window.__gpuErrors,
    };
  });

  const med = pct(res.times, 0.5);
  const p95 = pct(res.times, 0.95);
  const q1 = pct(res.times.slice(0, Math.floor(res.times.length / 4)), 0.5);
  const q4 = pct(res.times.slice(Math.floor(res.times.length * 3 / 4)), 0.5);
  const fps = 1000 / med;
  console.log(`  result (${res.times.length} tracked frames, wall ${(wallMs / 1000).toFixed(2)} s):`);
  console.log(`    median ${med.toFixed(1)} ms (${fps.toFixed(1)} fps) · p95 ${p95.toFixed(1)} ms · q1 ${q1.toFixed(1)} ms vs q4 ${q4.toFixed(1)} ms`);
  console.log(`    GPU buffers: ${res.gpuBufs} (${mb(res.gpuBytes)}) · WebGPU errors: ${res.errors.length} · status: ${res.status}`);
  const fmt = (arr) => arr.map((x) => `obj${x.k}(score=${x.score.toFixed(2)},iou=${x.iou.toFixed(3)},px=${x.pos}/${x.len})`).join(' ');
  console.log(`    sanity f0: ${fmt(res.f0)}`);
  console.log(`    sanity f1: ${fmt(res.f1)} | fLast: ${fmt(res.fLast)}`);
  console.log(`    obj0 traj: ${res.traj.map((x) => `f${x.t}:${x.score.toFixed(1)}/${x.iou.toFixed(2)}`).join(' ')}`);

  if (res.prof.length) {
    const byKey = new Map();
    for (const r of res.prof) {
      if (!byKey.has(r.key)) byKey.set(r.key, []);
      byKey.get(r.key).push(r);
    }
    console.log('  per-signature profile (median ms):');
    for (const [key, recs] of byKey) {
      const runM = pct(recs.map((r) => r.run), 0.5);
      const gpuM = pct(recs.map((r) => r.gpu), 0.5);
      const copied = recs.reduce((a, r) => a + (r.copied ?? 0), 0);
      console.log(`    ${key.padEnd(20)} n=${String(recs.length).padStart(4)}  run=${runM.toFixed(2)} ms` +
          `${Number.isFinite(gpuM) ? `  gpu=${gpuM.toFixed(2)} ms` : ''}  copied=${copied}`);
    }
  }
  if (res.opProf?.length) {
    console.log('  per-op WebGPU timestamp profile:');
    for (const sp of res.opProf) {
      console.log(`    [${sp.sig}] total=${sp.totalMs.toFixed(2)} ms`);
      for (const op of sp.byOp.slice(0, 15)) {
        const pctMs = sp.totalMs > 0 ? (100 * op.ms / sp.totalMs).toFixed(1) : '0.0';
        console.log(`      ${op.ms.toFixed(2).padStart(6)} ms (${pctMs.padStart(4)}%)  ${String(op.count).padStart(3)}x  ${op.name}`);
      }
      console.log(`      -- top 12 individual nodes in ${sp.sig}:`);
      for (const nd of sp.topNodes.slice(0, 12)) {
        console.log(`         #${String(nd.idx).padStart(3)}  ${nd.ms.toFixed(3).padStart(6)} ms  ${nd.name}`);
      }
    }
  }
  if (res.errors.length) {
    console.error('  WebGPU errors:', res.errors.slice(0, 5));
    process.exitCode = 1;
  }
} finally {
  await browser.close();
  await server.close();
}
