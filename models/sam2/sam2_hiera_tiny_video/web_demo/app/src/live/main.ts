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

// Live video analysis page (live.html): the whole real-time pipeline in the browser.
//
//   video frame -> ChainRuntime (C++ Tensor API ModelChain in wasm, WebGPU via LiteRT.js):
//     encode (+ Depth Anything V2 every few frames) -> SAM 2 batched track -> pack graph
//     (mask logits + depth + scores + 1,474 relation features for 8 slots, one buffer) -> pipelined readback
//   -> Analyzer (relations, event log) -> Decisions (rule signals, effects) -> canvas
//   Display (?gpu_overlay=1, opt-in): frame + masks are drawn on a WebGPU canvas
//   straight from the tracker's mask buffers (display.ts overlay shader), so masks are never read
//   back; the 2D canvas above it only draws labels, relations and effects. Default: the CPU path
//   (mask + depth maps in the pack, drawn with 2D canvas; also the depth view), which is faster on
//   unified-memory Macs. ?gpu_cam=1: camera motion from the pack graph instead of a frame thumbnail.
//   -> at the end: Gemma 4 (WebGPU) reads the log, the signals and annotated keyframes.
//
// Golden clips and their presets are in public/golden/ (sources and licences: presets.json).

import {ChainRuntime} from '../chain/runtime';
import {GpuView} from '../display';
import {type LlmInference, loadWebGemma, webGemmaSupported} from '../gemma_web';
import {Analyzer, CameraMotion, Decisions, eventLogText, FEATS_LEN, NMAX, SYMMETRIC, type Packed, type Rule,
  type Signal, unpack, type Cond} from './engine';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const asset = (p: string) => new URL(p, document.baseURI).href;
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]!));
const COLORS = ['#ff5050', '#50a0ff', '#ffd200', '#50dc78', '#dc5aff', '#00dcdc', '#ff9e2c', '#f0529c'];
const RGB = COLORS.map((c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)));
// ?arch=edgetam: EdgeTAM through the same pipeline (512 px: its perceiver needs a multiple of 256).
const EDGETAM = new URLSearchParams(location.search).get('arch') === 'edgetam';
const ARCH = EDGETAM ? 'EdgeTAM' : 'SAM 2';
const SIZE = EDGETAM ? 512 : 384, MG = SIZE / 4;
/** Debug switches: ?slim=1 (4-click export) &depth=0|196|266|378 &dprec=fp16|fp32 &prec=fp32|fp16 &rel_grid=48 &adapt_depth=1 */
const Q = new URLSearchParams(location.search);
/**
 * Backend: Direct ML Drift WebGPU (the agent-tuned graphs: Tensor API lowered straight to ML Drift, zero
 * .tflite, tiled GEMM) by default; ?backend=litert for the LiteRT.js .tflite path.
 * Tuned defaults on ML Drift: fp16, 2 memory frames (?nmm=7|2|1, ?prec, ?dprec, ?tgemm, ?gpu).
 */
const BACKEND = (Q.get('backend') === 'litert' ? 'litert' : 'mldrift') as 'litert' | 'mldrift';
const NMM = (Q.get('nmm') === '7' ? 7 : Q.get('nmm') === '1' ? 1 : Q.get('nmm') === '2' ? 2
    : BACKEND === 'mldrift' ? 2 : 7) as 7 | 2 | 1;
const PREC = (Q.get('prec') ?? (BACKEND === 'mldrift' ? 'fp16' : 'fp32')) as 'fp16' | 'fp32';
const DPREC = (Q.get('dprec') ?? (BACKEND === 'mldrift' ? 'fp16' : 'fp32')) as 'fp16' | 'fp32';
const DEPTH = Q.get('depth') === '0' ? 0 : Number(Q.get('depth')) || 266;
/**
 * ?gpu_overlay=1: masks drawn on the GPU from the tracker's buffers (no mask readback); see the
 * header. Off by default: on an M4 Pro (unified memory) the 84K-float readback is nearly free and
 * the CPU drawing overlaps the GPU, while the extra render work queues behind the models
 * (capture_shots.mjs --only=ab: +0.6..2.9 ms/frame). Likely a win where readback is expensive
 * (discrete GPUs, phones).
 */
const GPU_OVERLAY = Q.get('gpu_overlay') === '1';
/**
 * ?gpu_cam=1: camera motion matched in the pack graph on the GPU (169 NCC scores in the readback;
 * no frame pixels read back) instead of the JS phase correlation on a 160-px thumbnail. Off by
 * default: same reference hits, but +0..4.6 ms/frame on an M4 Pro (its 0.42 ms of kernels queue
 * behind the models on the busy 30 fps clips).
 */
const GPU_CAM = Q.get('gpu_cam') === '1';
/** ?profile=ops: per-op WebGPU timestamps (Direct ML Drift), logged per signature after each run. */
const PROFILE_OPS = Q.get('profile') === 'ops';
const CAM_T = SIZE / 4, CAM_R = 6, CAM_K = 2 * CAM_R + 1, CAM_N = CAM_K * CAM_K;   // chain_graphs.h kCam*
/** chain_graphs.cc CamShiftFromScores: NCC peak + parabola -> (dx, dy) in thumbnail px. */
function camShift(ncc: Float32Array): [number, number] {
  let best = 0;
  for (let i = 1; i < CAM_N; i++) if (ncc[i] > ncc[best]) best = i;
  const a = Math.floor(best / CAM_K), b = best % CAM_K, c = ncc[best];
  const sub = (m: number, p: number) => { const den = m - 2 * c + p; return den < -1e-6 ? Math.min(0.5, Math.max(-0.5, 0.5 * (m - p) / den)) : 0; };
  const sx = b > 0 && b < CAM_K - 1 ? sub(ncc[best - 1], ncc[best + 1]) : 0;
  const sy = a > 0 && a < CAM_K - 1 ? sub(ncc[best - CAM_K], ncc[best + CAM_K]) : 0;
  return [b - CAM_R + sx, a - CAM_R + sy];
}
const MAX_IMAGES = 8, KEYFRAME_EVERY_S = 2;
const HIGHLIGHTS = "What are the highlights of this video? Give 3 to 5 highlights in time order, one line each, " +
    "formatted as 'mm:ss - what happens' (use the times from the log and the frames), then one " +
    'sentence summing up the whole video. Only state what the frames or the log support.';
const ANSWER_SUFFIX = '\nAnswer concisely (at most 150 words).';

interface Prompt { frame?: number; box?: number[]; points?: number[][] }
interface Obj extends Prompt { name: string; prompts?: Prompt[] }
interface Preset {
  title: string; domain: string; source: string; objects: Obj[]; rules: Rule[];
  schedule?: {depth_every?: number}; questions?: string[]; max_seconds?: number;
}
interface ClipInfo { fps: number; width: number; height: number; frames: number }
interface Truth { signal: string; t: [number, number]; why?: string }
interface Keyframe { t: number; kind: 'signal' | 'periodic'; label: string; canvas: HTMLCanvasElement; url: string }

const S = {
  presets: {} as Record<string, Preset>, info: {} as Record<string, ClipInfo>, truth: {} as Record<string, Truth[]>,
  key: '', rt: null as ChainRuntime | null, video: document.createElement('video'),
  W: 0, H: 0, running: false, finished: false,
  an: null as Analyzer | null, dc: null as Decisions | null,
  keyframes: [] as Keyframe[], view: 'masks', showRels: true,
  sideTab: 'signals' as 'signals' | 'log' | 'rels' | 'pipe',
  lastShift: [0, 0] as [number, number], lastDepthFrame: -1, packedLen: 0,
  dEvery: 0, lastFps: 0, lastGpuMs: 0, lastMedLat: 0, lastNow: 0, lastProcMs: 0, proc: [] as number[],
  lastDraw: null as {bmp: ImageBitmap; pk: Packed} | null,
  gemma: null as Promise<LlmInference> | null, gemmaId: '', hist: [] as Array<[string, string]>, asking: false,
};
S.video.muted = true;
S.video.playsInline = true;
S.video.preload = 'auto';
S.video.crossOrigin = 'anonymous';

const view = $<HTMLCanvasElement>('view');
const vctx = view.getContext('2d')!;
/** WebGPU canvas under `view` (GPU_OVERLAY): frame + masks. */
const gview = $<HTMLCanvasElement>('gview');
let gpuView: GpuView | null = null;
let frameTex: GPUTexture | null = null;

// ------------------------------------------------------------------------------------- loading
function overlay(text: string | null, frac?: number) {
  $('overlayMsg').hidden = text === null;
  if (text !== null) $('overlayText').textContent = text;
  $('loadProgress').hidden = frac === undefined;
  if (frac !== undefined) $('loadBar').style.width = `${Math.round(frac * 100)}%`;
}

async function init() {
  const [presets, info, truth] = await Promise.all(['presets', 'clips', 'truth'].map(async (f) => {
    const r = await fetch(asset(`golden/${f}.json`), {cache: 'no-store'});
    if (!r.ok || !r.headers.get('content-type')?.includes('json')) {
      throw new Error(`golden/${f}.json missing: run tools/sync_golden.sh`);
    }
    return r.json();
  }));
  S.presets = presets; S.info = info; S.truth = truth;
  renderClipList();
  await pick(Object.keys(S.presets).find((k) => S.info[k]) ?? '');
  overlay('Loading the C++ pipeline…');
  const t0 = performance.now();
  S.rt = await ChainRuntime.create({
    backend: BACKEND,
    modelUrl: EDGETAM ? asset(`models/edgetam_chain_${SIZE}.tflite`)
        : asset(`models/sam2_stream_${SIZE}${Q.get('slim') === '1' ? '_slim' : ''}.tflite`),
    hostConstsUrl: asset(EDGETAM ? 'models/edgetam_host_consts.safetensors' : 'models/sam2_host_consts.safetensors'),
    // Direct ML Drift authors every graph in the browser from weights (no .tflite).
    weightsUrl: BACKEND === 'mldrift'
        ? asset(EDGETAM ? `models/edgetam_${SIZE}_video.safetensors` : `models/sam2_tiny_${SIZE}_video.safetensors`)
        : undefined,
    depthModelUrl: DEPTH ? asset(`models/da2_s${SIZE}_d${DEPTH}.tflite`) : undefined,
    depthWeightsUrl: BACKEND === 'mldrift' && DEPTH ? asset('models/da2_small.safetensors') : undefined,
    depthGrid: Number(Q.get('dgrid')) || (DEPTH === 196 ? 14 : 19),  // same as index.html
    imageSize: SIZE, litertWasm: asset('litert-wasm/'), chainWasm: asset('wasm/'), nmm: NMM,
    trackNmms: BACKEND === 'mldrift' ? [NMM] : undefined,
    precision: PREC, depthPrecision: DPREC,
    // edgetam_chain_512.tflite (LiteRT.js) exports trackb6/7 only.
    trackBatches: (Q.get('batches') ?? (BACKEND === 'mldrift' ? '2,3,4,5,6,7' : EDGETAM ? '6,7' : '2,3,4,5,6')).split(',').map(Number).filter((n) => n >= 2), composite: false, packFeats: true, packMaps: !GPU_OVERLAY, packCamera: GPU_CAM,
    fastComposite: Q.get('fast_comp') === '1',
    relGrid: Number(Q.get('rel_grid')) || 0,
    tiledGemmMode: Q.get('tgemm') !== null ? Number(Q.get('tgemm')) : undefined,
    gpuHint: Q.get('gpu') ?? undefined,
    cache: Q.get('cache') !== '0',
    onProgress: (m, f) => overlay(m, f),
  });
  // GPU_OVERLAY draws frame t-1's masks after frame t is tracked (and redraws the last masks while
  // the next frame computes), so keep 3 frames of results.
  S.rt.setResultRetention(GPU_OVERLAY ? 3 : 2);
  if (GPU_OVERLAY) {
    gpuView = new GpuView(gview, document.createElement('canvas'), S.rt.device, S.rt.bufferLayout, RGB);
    if (S.W) gpuView.resize(S.W, S.H);
    gview.hidden = false;
    for (const b of [$<HTMLButtonElement>('depthQuickBtn'),
                     ...Array.from($('viewSeg').querySelectorAll<HTMLButtonElement>('button[data-v="depth"]'))]) {
      b.disabled = true;
      b.title = 'The depth view reads the depth map back: open with ?gpu_overlay=0';
    }
  }
  const adapter = await navigator.gpu.requestAdapter();
  $('backendPill').textContent = `${BACKEND === 'mldrift' ? 'Direct ML Drift WebGPU' : 'LiteRT.js WebGPU'} ${PREC} · ` +
      `${adapter?.info?.vendor || 'GPU'} · ${S.rt.depthSize ? `${ARCH} + Depth` : ARCH} · ${NMM}-frame memory`;
  $('stats').innerHTML = metric('models ready', `${((performance.now() - t0) / 1000).toFixed(1)} s`);
  overlay(null);
  $<HTMLButtonElement>('runBtn').disabled = false;
  $<HTMLButtonElement>('playBtn').disabled = false;
  preview();
  renderPipeline();
  warmGemma();
}

const metric = (k: string, v: string, w = 5) => `<span class="metric">${k} <b style="min-width:${w}ch">${v}</b></span>`;

// ------------------------------------------------------------------------------------- clips
function renderClipList() {
  $('clips').innerHTML = Object.entries(S.presets).map(([k, p], i) => `
    <button class="clip" data-k="${k}" ${S.info[k] ? '' : 'disabled title="clip file missing"'}>
      <kbd>${i + 1}</kbd><span class="ti">${esc(p.title.replace(/^[^:]+:\s*/, ''))}</span>
      <span class="dom ${esc(p.domain)}">${esc(p.domain)}</span></button>`).join('');
  $('clips').querySelectorAll<HTMLButtonElement>('.clip').forEach((b) => b.onclick = () => pick(b.dataset.k!));
}

async function pick(key: string) {
  if (!key || S.running) return;
  S.key = key;
  S.finished = false;
  const p = S.presets[key], inf = S.info[key];
  $('clips').querySelectorAll('.clip').forEach((b) => b.classList.toggle('on', (b as HTMLElement).dataset.k === key));
  $('clips').querySelector('.clip.on')?.scrollIntoView({block: 'nearest'});
  const dur = Math.min(inf.frames / inf.fps, p.max_seconds ?? Infinity);
  $('clipInfo').className = 'hint clipHint';
  $('clipInfo').textContent = `${inf.width}×${inf.height} · ${inf.fps.toFixed(0)} fps · ${dur.toFixed(1)} s · ${p.source}`;
  $('objs').innerHTML = p.objects.map((o, k) => `<li style="--c:${COLORS[k]}"><span class="dot"></span>${esc(o.name)}
      <span class="st" id="ost${k}"></span></li>`).join('');
  renderRules();
  $('qs').innerHTML = (p.questions ?? []).filter((q) => !/highlight/i.test(q))
      .map((q) => `<button type="button" disabled>${esc(q)}</button>`).join('');
  $('qs').querySelectorAll('button').forEach((b) => b.onclick = () => ask(b.textContent!));
  resetOutputs();
  S.W = Math.min(640, inf.width) & ~1;
  S.H = Math.round(inf.height * S.W / inf.width / 2) * 2;
  view.width = S.W; view.height = S.H;
  gpuView?.resize(S.W, S.H);
  S.video.src = asset(`golden/${key}.mp4`);
  await new Promise<void>((ok, bad) => { S.video.onloadeddata = () => ok(); S.video.onerror = () => bad(new Error(`golden/${key}.mp4`)); });
  $('counter').textContent = `0.0 / ${dur.toFixed(1)} s`;
  drawTimeline(0);
  preview();
}

function condText(w: Cond): string {
  if (w.all) return w.all.map(condText).join(' & ');
  if (w.any) return w.any.map(condText).join(' | ');
  const who = (x: unknown) => (x === undefined || x === '*' ? 'any' : Array.isArray(x) ? x.join('/') : String(x));
  const pred = Array.isArray(w.pred) ? w.pred.join(' / ') : w.pred ?? '*';
  return `${who(w.s)} ${pred}${w.o !== undefined ? ' ' + who(w.o) : ''}`;
}

function renderRules() {
  const p = S.presets[S.key];
  $('rules').innerHTML = p.rules.map((r) => {
    const when = r.on === 'end' ? 'ends: ' : '';
    const extra = [r.count ? 'counted' : '', r.after ? `after ${r.after}` : '', r.once ? 'once' : ''].filter(Boolean).join(', ');
    return `<li id="rule-${esc(r.id)}" title="${esc(r.label ?? '')}"><code>${esc(r.signal ?? r.id)}</code>
      <span>${esc(when + condText(r.when))}${extra ? ' · ' + esc(extra) : ''}${r.effect ? ' → ' + r.effect.type : ''}</span>
      <span class="n" id="rn-${esc(r.id)}"></span></li>`;
  }).join('');
}

function resetOutputs() {
  $('feed').innerHTML = '<li class="empty">Signals from the Decision API appear here, live.</li>';
  $('eventFeed').innerHTML = '<li class="empty">Continuous relation events (start–end spans) appear here in real time.</li>';
  $('relSnapObjs').innerHTML = '';
  $('relDetail').innerHTML = '<li class="empty">Start analysis to inspect live geometric relations and object depth.</li>';
  $('sigCount').textContent = '';
  $('kfs').innerHTML = '';
  $('answer').innerHTML = '<span class="m">When the clip ends, Gemma 4 reads the event log, the signals and annotated ' +
      'keyframes and writes the highlights.</span>';
  S.keyframes = [];
  S.hist = [];
  S.an = null; S.dc = null;
  S.lastDraw?.bmp.close();
  S.lastDraw = null;
  depthLo = NaN; depthHi = NaN;
  lastDepthKey = ''; lastMaskKey = '';
  S.lastDepthFrame = -1; S.packedLen = 0; S.lastShift = [0, 0]; S.lastNow = 0;
  renderPipeline();
  setAskEnabled();
}

/** First frame with the preset's boxes (before running). */
function preview() {
  if (!S.W || S.running) return;
  vctx.drawImage(S.video, 0, 0, S.W, S.H);
  const p = S.presets[S.key];
  vctx.lineWidth = 2;
  vctx.setLineDash([6, 4]);
  p.objects.forEach((o, k) => {
    const pr = (o.prompts ?? [o])[0];
    if (!pr.box) return;
    const [x0, y0, x1, y1] = pr.box;
    vctx.strokeStyle = COLORS[k];
    vctx.strokeRect(x0 * S.W, y0 * S.H, (x1 - x0) * S.W, (y1 - y0) * S.H);
    tag(o.name + ((pr.frame ?? 0) > 0 ? ` (from ${((pr.frame ?? 0) / S.info[S.key].fps).toFixed(1)} s)` : ''),
        x0 * S.W, y0 * S.H, k);
  });
  vctx.setLineDash([]);
}

function tag(text: string, x: number, y: number, k: number, center = false) {
  vctx.font = '600 12px system-ui, sans-serif';
  const w = vctx.measureText(text).width + 8;
  if (center) x = Math.min(Math.max(x - w / 2, 2), S.W - w - 2);
  y = Math.max(y, 16);
  vctx.fillStyle = COLORS[k];
  vctx.fillRect(x, y - 16, w, 16);
  vctx.fillStyle = '#000';
  vctx.fillText(text, x + 4, y - 4);
}

// ------------------------------------------------------------------------------------- run
interface InFlight { p: Promise<Float32Array>; t: number; bmp: ImageBitmap; depthFrame: number }

async function start() {
  const rt = S.rt;
  if (!rt || S.running || !S.key) return;
  const p = S.presets[S.key], inf = S.info[S.key];
  resetOutputs();
  S.running = true; S.finished = false;
  $('runBtn').textContent = 'Stop';
  $('runBtn').classList.add('live');
  $('playBtn').textContent = '■';
  if (rt.width !== S.W || rt.height !== S.H) {
    overlay('Building the frame graph for this size (Tensor API)…');
    await rt.setGeometry(S.W, S.H);
  }
  const fps = inf.fps, names = p.objects.map((o) => o.name);
  const dEvery = rt.depthSize ? p.schedule?.depth_every ?? 3 : 0;
  S.dEvery = dEvery;
  await warmUp(rt, p, fps, dEvery > 0);
  overlay(null);
  rt.reset();
  if (PROFILE_OPS && rt.isDirectMlDrift) { rt.setProfile('ops'); rt.takeOpProfiles(); }
  const an = S.an = new Analyzer(names, fps, S.W, S.H);
  const dc = S.dc = new Decisions(p.rules, names, fps);
  const cam = new CameraMotion();
  const pending = p.objects.flatMap((o, k) => (o.prompts ?? [o]).map((pr) => ({k, frame: pr.frame ?? 0, pr})));
  const maxT = Math.min(p.max_seconds ?? Infinity, inf.frames / fps);
  const hasDepth = rt.depthSize > 0;
  const expect = packLen(rt);
  S.packedLen = expect;

  let prev: InFlight | null = null, busy = false, lastT = -1, lastDepth = -1e9, lastKf = -1e9, firstPack = true;
  let done = 0, skipped = 0, gpuMs = 0, wall0 = 0;
  const lat: number[] = [];
  S.proc = [];

  const settle = async (f: InFlight) => {
    const out = await f.p;
    if (out.length !== expect) throw new Error(`packed ${out.length} floats, expected ${expect}`);
    const pk = unpack(out, f.t, MG, hasDepth, !GPU_OVERLAY, f.depthFrame);
    // GPU_CAM: NCC scores against the previous pack at the end of the pack -> shift in thumbnail
    // px -> frame px (the first pack after a reset has no previous frame).
    let shift: [number, number] = [0, 0];
    if (!GPU_CAM) shift = cam.shift(f.bmp, S.W, S.H);
    else if (!firstPack) {
      const [tx, ty] = camShift(out.subarray(out.length - CAM_N));
      shift = [tx * S.W / CAM_T, ty * S.H / CAM_T];
    }
    firstPack = false;
    S.lastShift = shift;
    S.lastDepthFrame = f.depthFrame;
    an.step(pk, shift);
    if (Q.get('dump') === '1') {   // debug: per-frame pack summary for offline replay
      (S as unknown as {dump: unknown[]}).dump.push({t: f.t, d: f.depthFrame, cam: shift, score: Array.from(pk.score),
        feats: Array.from(out.subarray(out.length - FEATS_LEN - (GPU_CAM ? CAM_N : 0), out.length - (GPU_CAM ? CAM_N : 0)))});
    }
    const sigs = dc.update(f.t, an);
    S.lastDraw?.bmp.close();
    S.lastDraw = {bmp: f.bmp, pk};
    draw(f.bmp, pk);
    const now = f.t / fps;
    for (const s of sigs) { addSignal(s); keyframe(now, 'signal', s.label); }
    if (now - lastKf >= KEYFRAME_EVERY_S) { keyframe(now, 'periodic', ''); lastKf = now; }
    done++;
    if (done % 3 === 0) liveUi(now, maxT, done / ((performance.now() - wall0) / 1000), skipped, gpuMs, lat);
  };

  /** Frame t through the GPU pipeline; returns its pending readback (frame t-1 is settled meanwhile). */
  const submit = async (t: number, bmp: ImageBitmap) => {
    const f0 = performance.now();
    if (lastT >= 0) skipped += Math.max(0, t - lastT - 1);
    lastT = t;
    rt.uploadFrame(bmp);
    // Motion-gated adaptive depth scheduling (?adapt_depth=1): skip DA2 on
    // steady segments up to 2x dEvery when camera and object motion are small.
    let withDepth = dEvery > 0 && t - lastDepth >= dEvery;
    if (withDepth && Q.get('adapt_depth') === '1' && t > 0 && t - lastDepth < 2 * dEvery) {
      const camMag = Math.hypot(S.lastShift[0], S.lastShift[1]);
      let objMag = 0;
      const st = an.state;
      if (st) {
        for (let k = 0; k < st.vis.length; k++) {
          if (st.vis[k]) objMag = Math.max(objMag, st.speed[k] / Math.max(fps, 1));
        }
      }
      if (camMag < 2.0 && objMag < 3.0) withDepth = false;
    }
    if (withDepth) lastDepth = t;
    await rt.encodeWithDepth(t, withDepth);
    for (let i = pending.length - 1; i >= 0; i--) {
      const q = pending[i];
      if (q.frame > t) continue;
      await rt.prompt(q.k, t, clicks(q.pr));
      pending.splice(i, 1);
    }
    await rt.track(t);
    await rt.pack(t);
    const cur: InFlight = {p: rt.readPackedLater(expect), t, bmp, depthFrame: rt.packedDepthFrame};
    gpuMs = 0.9 * gpuMs + 0.1 * (performance.now() - f0);
    // Processing time: frame start -> GPU queue done with upload, encode (+depth), track, pack and the
    // readback copy. Independent of the clip's frame rate; 1000 / median = pipeline capacity in fps.
    rt.device.queue.onSubmittedWorkDone().then(() => {
      S.proc.push(performance.now() - f0);
      if (S.proc.length > 120) S.proc.shift();
    });
    cur.p.then(() => { lat.push(performance.now() - f0); if (lat.length > 120) lat.shift(); });
    if (prev) await settle(prev);      // frame t-1, while frame t computes
    prev = cur;
  };

  // Frame 0 (the annotated frame) before the clock starts, so prompts land exactly on it.
  (S as unknown as {dump: unknown[]}).dump = [];
  await seek(0);
  wall0 = performance.now();
  await submit(0, await grab());
  await S.video.play();
  const finished = new Promise<void>((resolve) => {
    // The end can arrive while a frame is in flight (busy): the last rVFC, or `ended` on a clip
    // shorter than max_seconds (skate: 3.9 s clip, max 4 s), fires no further callback. Remember it
    // and finish as soon as the in-flight frame is done, so the run always ends.
    let endPending = false, over = false;
    const onFrame = async (_now: number, meta: VideoFrameCallbackMetadata) => {
      if (over) return;
      const end = !S.running || meta.mediaTime >= maxT - 0.5 / fps || S.video.ended;
      if (!end) S.video.requestVideoFrameCallback(onFrame);
      if (busy) {
        if (end) endPending = true;
        // Keep video motion smooth at native fps while the GPU finishes the in-flight frame.
        else if (S.lastDraw) draw(S.video, S.lastDraw.pk);
        return;
      }
      busy = true;
      try {
        const t = Math.round(meta.mediaTime * fps);
        if (!end && t > lastT) await submit(t, await grab());
        if (end) {
          over = true;
          if (prev) await settle(prev);
          prev = null;
          resolve();
        }
      } catch (e) {
        console.error(e);
        $('stats').textContent = `error: ${(e as Error).message}`;
        S.running = false;
        over = true;
        resolve();
      } finally {
        busy = false;
        if (endPending && !over) {
          endPending = false;
          void onFrame(0, {mediaTime: maxT} as VideoFrameCallbackMetadata);
        }
      }
    };
    S.video.requestVideoFrameCallback(onFrame);
    S.video.onended = () => {
      if (busy) endPending = true;
      else void onFrame(0, {mediaTime: maxT} as VideoFrameCallbackMetadata);
    };
  });
  await finished;
  S.video.pause();
  if (PROFILE_OPS && rt.isDirectMlDrift) {
    for (const sp of rt.takeOpProfiles()) {
      console.log(`[live] ops ${S.key} [${sp.sig}] total=${sp.totalMs.toFixed(2)} ms: ` +
          sp.byOp.slice(0, 10).map((o) => `${o.name} ${o.ms.toFixed(2)}ms x${o.count}`).join(' | '));
      console.log(`[live] ops ${S.key} [${sp.sig}] top nodes: ` +
          sp.topNodes.slice(0, 8).map((n) => `#${n.idx} ${n.name} ${n.ms.toFixed(3)}`).join(' | '));
    }
    rt.setProfile(null);
  }
  an.finish();
  S.running = false;
  S.finished = true;
  $('runBtn').textContent = 'Run again';
  $('runBtn').classList.remove('live');
  $('playBtn').textContent = '▶';
  liveUi(maxT, maxT, done / ((performance.now() - wall0) / 1000), skipped, gpuMs, lat);
  finalCheck();
  refreshInspector();
  setAskEnabled();
  if (($<HTMLSelectElement>('gemmaModel').value) !== 'off' && dc.signals.length + an.events.length > 0) ask(null);
}

const grab = () => S.video.videoWidth === S.W && S.video.videoHeight === S.H
  ? createImageBitmap(S.video)
  : createImageBitmap(S.video, {resizeWidth: S.W, resizeHeight: S.H, resizeQuality: 'medium'});

/**
 * Compiles every signature the clip will use before the clock starts: frame 0 + 1 with each number
 * of tracked objects the preset reaches (objects may join later, e.g. the bird), so no first-use
 * shader compile stalls the real-time run. Once per clip and frame size.
 */
const warmed = new Set<string>();
/**
 * Floats in the packed buffer: scores + ious + GPU relation features, plus (CPU display path only)
 * 8 mask maps and the depth map.
 */
const packLen = (rt: ChainRuntime) => (GPU_CAM ? CAM_N : 0) + (GPU_OVERLAY ? 2 * NMAX + FEATS_LEN
    : NMAX * MG * MG + 2 * NMAX + (rt.depthSize > 0 ? MG * MG : 0) + FEATS_LEN);
async function warmUp(rt: ChainRuntime, p: Preset, fps: number, depth: boolean) {
  const id = `${S.key}:${S.W}x${S.H}`;
  if (warmed.has(id)) return;
  overlay('Warming up the GPU pipeline for this clip…');
  await seek(0);
  const b0 = await grab();
  await seek(1 / fps);
  const b1 = await grab();
  const first = p.objects.map((o) => (o.prompts ?? [o])[0]);
  const n0 = Math.max(1, first.filter((pr) => (pr.frame ?? 0) === 0).length);
  for (let c = n0; c <= p.objects.length; c++) {
    rt.reset();
    rt.uploadFrame(b0);
    await rt.encodeWithDepth(0, depth);
    for (let k = 0; k < c; k++) await rt.prompt(k, 0, clicks(first[k]));
    await rt.pack(0);
    rt.uploadFrame(b1);
    await rt.encodeWithDepth(1, false);
    await rt.track(1);
    await rt.pack(1);
    const js = await rt.readPackedLater(packLen(rt));
    if (rt.isDirectMlDrift && c === n0) {
      // One-time check: the JS pipelined readback must match the wasm readback of the same buffer.
      const ref = await rt.readPacked();
      let maxd = ref && ref.length === js.length ? 0 : Infinity;
      if (ref && ref.length === js.length) for (let i = 0; i < js.length; i++) maxd = Math.max(maxd, Math.abs(js[i] - ref[i]));
      console.log(`[live] ML Drift packed readback: ${js.length} floats, JS vs wasm max |diff| = ${maxd}`);
      if (!(maxd < 1e-3)) console.warn('[live] packed layout mismatch: check readPackedLaterMlDrift');
    }
  }
  b0.close(); b1.close();
  rt.reset();
  warmed.add(id);
}

function stop() { S.running = false; }

const clicks = (pr: Prompt) => {
  if (pr.points) return pr.points.map(([x, y, l]) => ({x: x * SIZE, y: y * SIZE, label: l as 0 | 1}));
  const [x0, y0, x1, y1] = pr.box!;
  return [{x: x0 * SIZE, y: y0 * SIZE, label: 2 as const},
          {x: Math.min(x1 * SIZE, SIZE - 1), y: Math.min(y1 * SIZE, SIZE - 1), label: 3 as const}];
};

function seek(t: number) {
  return new Promise<void>((ok) => {
    if (Math.abs(S.video.currentTime - t) < 1e-3 && S.video.readyState >= 2) return ok();
    S.video.onseeked = () => ok();
    S.video.currentTime = t;
  });
}

// ------------------------------------------------------------------------------------- drawing
const maskCanvas = new OffscreenCanvas(1, 1);
const mctx = maskCanvas.getContext('2d')!;
const depthCanvas = new OffscreenCanvas(MG, MG);
const dctx = depthCanvas.getContext('2d')!;

let lastMaskKey = '';
/** Masks of the visible objects, bilinear from the 96x96 logits, at half the frame size (cached per frame). */
function maskLayer(pk: Packed, vis: boolean[], fill: number) {
  const OW = S.W >> 1, OH = S.H >> 1;
  const key = `${pk.t}|${fill}|${OW}x${OH}|${vis.map((v) => (v ? 1 : 0)).join('')}`;
  if (key === lastMaskKey && maskCanvas.width === OW && maskCanvas.height === OH) return maskCanvas;
  lastMaskKey = key;
  if (maskCanvas.width !== OW || maskCanvas.height !== OH) { maskCanvas.width = OW; maskCanvas.height = OH; }
  const img = mctx.createImageData(OW, OH);
  const d = img.data, L = pk.logits!, P = MG * MG;
  const on = new Uint8Array(OW * OH);
  for (let k = 0; k < vis.length; k++) {
    if (!vis[k]) continue;
    on.fill(0);
    for (let y = 0; y < OH; y++) {
      const gy = Math.min(Math.max((y + 0.5) / OH * MG - 0.5, 0), MG - 1), y0 = Math.floor(gy), y1 = Math.min(y0 + 1, MG - 1), fy = gy - y0;
      for (let x = 0; x < OW; x++) {
        const gx = Math.min(Math.max((x + 0.5) / OW * MG - 0.5, 0), MG - 1), x0 = Math.floor(gx), x1 = Math.min(x0 + 1, MG - 1), fx = gx - x0;
        const b = k * P;
        const v = (L[b + y0 * MG + x0] * (1 - fx) + L[b + y0 * MG + x1] * fx) * (1 - fy) +
                  (L[b + y1 * MG + x0] * (1 - fx) + L[b + y1 * MG + x1] * fx) * fy;
        if (v > 0) on[y * OW + x] = 1;
      }
    }
    const [r, g, b] = RGB[k];
    for (let y = 0; y < OH; y++) for (let x = 0; x < OW; x++) {
      const i = y * OW + x;
      if (!on[i]) continue;
      const edge = x === 0 || y === 0 || x === OW - 1 || y === OH - 1 || !on[i - 1] || !on[i + 1] || !on[i - OW] || !on[i + OW];
      if (!edge && !fill) continue;  // fill = interior alpha (0: outline only)
      d[4 * i] = r; d[4 * i + 1] = g; d[4 * i + 2] = b; d[4 * i + 3] = edge ? 255 : fill;
    }
  }
  mctx.putImageData(img, 0, 0);
  return maskCanvas;
}

// 256-entry Spectral_r colormap (matching depth-anything.github.io):
// 0.0 (far) = deep blue -> cyan -> green -> yellow -> orange -> 1.0 (near) = vivid red.
const RAINBOW_LUT = (() => {
  const stops: Array<[number, number, number, number]> = [
    [0.00,  66,  52, 168],  // far: deep violet-blue
    [0.18,  48, 126, 224],  // blue
    [0.36,  56, 196, 184],  // cyan-teal
    [0.54, 148, 226, 118],  // green
    [0.72, 254, 232,  96],  // yellow
    [0.86, 250, 134,  48],  // orange
    [1.00, 214,  34,  52],  // near: red
  ];
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
    const [t0, r0, g0, b0] = stops[k], [t1, r1, g1, b1] = stops[k + 1];
    const u = (t - t0) / Math.max(t1 - t0, 1e-6);
    lut[3 * i] = Math.round(r0 + (r1 - r0) * u);
    lut[3 * i + 1] = Math.round(g0 + (g1 - g0) * u);
    lut[3 * i + 2] = Math.round(b0 + (b1 - b0) * u);
  }
  return lut;
})();

let depthLo = NaN, depthHi = NaN;
let lastDepthKey = '';
const depthSort = new Float32Array(MG * MG);

function depthLayer(pk: Packed) {
  if (!pk.depth) return null;
  const key = `${pk.depthFrame}|${pk.depth[0]}`;
  if (key === lastDepthKey) return depthCanvas;
  lastDepthKey = key;
  const d = pk.depth, n = d.length;
  // Reuse the GPU-computed 2nd–98th percentile bounds from RelFeatures when
  // available, avoiding a 9,216-element CPU sort on every depth frame.
  let p02: number, p98: number;
  if (pk.feats.hi > pk.feats.lo + 1e-4) {
    p02 = pk.feats.lo;
    p98 = pk.feats.hi;
  } else {
    depthSort.set(d);
    depthSort.sort();
    p02 = depthSort[Math.floor(0.02 * (n - 1))];
    p98 = depthSort[Math.floor(0.98 * (n - 1))];
  }
  depthLo = Number.isNaN(depthLo) ? p02 : 0.75 * depthLo + 0.25 * p02;
  depthHi = Number.isNaN(depthHi) ? p98 : 0.75 * depthHi + 0.25 * p98;
  const norm = Math.max(depthHi - depthLo, 1e-6);
  const img = dctx.createImageData(MG, MG);
  for (let i = 0; i < n; i++) {
    const idx = Math.min(255, Math.max(0, Math.round(((d[i] - depthLo) / norm) * 255)));
    img.data[4 * i] = RAINBOW_LUT[3 * idx];
    img.data[4 * i + 1] = RAINBOW_LUT[3 * idx + 1];
    img.data[4 * i + 2] = RAINBOW_LUT[3 * idx + 2];
    img.data[4 * i + 3] = 255;
  }
  dctx.putImageData(img, 0, 0);
  return depthCanvas;
}

function drawDepthLegend(W: number, H: number) {
  const s = Math.max(Math.min(W, H) / 480, 0.58);
  const barW = Math.round(92 * s), barH = Math.round(9 * s), pad = Math.round(6 * s);
  const x = Math.round(10 * s), y = Math.round(10 * s);
  vctx.save();
  vctx.font = `600 ${Math.round(11 * s)}px system-ui, sans-serif`;
  const nearW = vctx.measureText('Near').width, farW = vctx.measureText('Far').width;
  const boxW = nearW + farW + barW + pad * 4, boxH = Math.round(22 * s);
  vctx.fillStyle = 'rgba(10,12,18,0.78)';
  vctx.fillRect(x, y, boxW, boxH);
  vctx.strokeStyle = 'rgba(255,255,255,0.16)';
  vctx.lineWidth = 1;
  vctx.strokeRect(x + 0.5, y + 0.5, boxW - 1, boxH - 1);
  vctx.textBaseline = 'middle';
  const cy = y + boxH / 2;
  vctx.fillStyle = '#ff6b6b';
  vctx.fillText('Near', x + pad, cy);
  const bx = x + pad * 2 + nearW, by = cy - barH / 2;
  const grad = vctx.createLinearGradient(bx, 0, bx + barW, 0);
  grad.addColorStop(0.00, '#d62234');
  grad.addColorStop(0.14, '#fa8630');
  grad.addColorStop(0.28, '#fee860');
  grad.addColorStop(0.46, '#94e276');
  grad.addColorStop(0.64, '#38c4b8');
  grad.addColorStop(0.82, '#307ee0');
  grad.addColorStop(1.00, '#4234a8');
  vctx.fillStyle = grad;
  vctx.fillRect(bx, by, barW, barH);
  vctx.fillStyle = '#7bb0ff';
  vctx.fillText('Far', bx + barW + pad, cy);
  vctx.restore();
}

/** Draws curved connecting lines + predicate pills between visible objects on the video canvas. */
function drawRelations(an: Analyzer, W: number, H: number) {
  const st = an.state;
  if (!st) return;
  const s = Math.max(Math.min(W, H) / 480, 0.58);
  const grouped = new Map<string, {s: number; o: number; preds: string[]; conf: number; dir: boolean}>();
  for (const r of an.activeRels()) {
    if (r.o < 0 || r.pred === 'still' || !st.vis[r.s] || !st.vis[r.o]) continue;
    const k = `${r.s}->${r.o}`;
    const cur = grouped.get(k);
    const dir = !SYMMETRIC.has(r.pred);
    if (cur) {
      if (!cur.preds.includes(r.pred)) cur.preds.push(r.pred);
      cur.conf = Math.max(cur.conf, r.conf);
      cur.dir = cur.dir || dir;
    } else {
      grouped.set(k, {s: r.s, o: r.o, preds: [r.pred], conf: r.conf, dir});
    }
  }
  if (!grouped.size) return;
  const edges = [...grouped.values()].sort((a, b) => b.conf - a.conf).slice(0, 8);
  const placed: Array<[number, number, number, number]> = [];
  const hits = (x0: number, y0: number, x1: number, y1: number) =>
    placed.some(([a, b, c, d]) => x0 < c && a < x1 && y0 < d && b < y1);

  vctx.save();
  vctx.font = `600 ${Math.round(11.5 * s)}px system-ui, sans-serif`;
  vctx.textBaseline = 'middle';
  for (const e of edges) {
    const x0 = st.cx[e.s], y0 = st.cy[e.s], x1 = st.cx[e.o], y1 = st.cy[e.o];
    const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len, ny = dx / len;
    const hasRev = grouped.has(`${e.o}->${e.s}`);
    const bow = (hasRev ? 0.16 : 0.08) * len;
    const cx = (x0 + x1) / 2 + nx * bow, cy = (y0 + y1) / 2 + ny * bow;
    const col = COLORS[e.s];
    const colO = COLORS[e.o];

    vctx.globalAlpha = 0.45 + 0.55 * Math.min(1, e.conf);
    for (const [style, w] of [['rgba(0,0,0,0.72)', 4.2], [col, 2.2]] as const) {
      vctx.strokeStyle = style;
      vctx.lineWidth = w * s;
      vctx.beginPath();
      vctx.moveTo(x0, y0);
      vctx.quadraticCurveTo(cx, cy, x1, y1);
      vctx.stroke();
    }
    // Endpoint markers: dot at subject, arrowhead (directed) or dot (symmetric) at object.
    const dot = (px: number, py: number, fill: string) => {
      vctx.beginPath();
      vctx.arc(px, py, 4.2 * s, 0, Math.PI * 2);
      vctx.fillStyle = fill;
      vctx.fill();
      vctx.lineWidth = 1.5 * s;
      vctx.strokeStyle = '#000';
      vctx.stroke();
    };
    dot(x0, y0, col);
    if (e.dir) {
      const tx = x1 - cx, ty = y1 - cy, tl = Math.hypot(tx, ty) || 1;
      const ux = tx / tl, uy = ty / tl, h = 10 * s;
      vctx.fillStyle = col;
      vctx.beginPath();
      vctx.moveTo(x1, y1);
      vctx.lineTo(x1 - ux * h - uy * h * 0.5, y1 - uy * h + ux * h * 0.5);
      vctx.lineTo(x1 - ux * h + uy * h * 0.5, y1 - uy * h - ux * h * 0.5);
      vctx.closePath();
      vctx.fill();
    } else {
      dot(x1, y1, colO);
    }

    // Predicate pill at the curve midpoint, clamped inside the frame with overlap avoidance.
    const text = e.preds.slice(0, 2).join(' · ');
    const tw = vctx.measureText(text).width, pad = 6 * s, th = 18 * s;
    const bw = tw + pad * 2 + 3 * s;
    let mx = Math.min(Math.max(0.25 * x0 + 0.5 * cx + 0.25 * x1, bw / 2 + 4), W - bw / 2 - 4);
    let my = Math.min(Math.max(0.25 * y0 + 0.5 * cy + 0.25 * y1, th / 2 + 4), H - th / 2 - 4);
    for (let i = 0; i < 8 && hits(mx - bw / 2, my - th / 2, mx + bw / 2, my + th / 2); i++) {
      my = Math.min(my + th + 3 * s, H - th / 2 - 4);
    }
    placed.push([mx - bw / 2, my - th / 2, mx + bw / 2, my + th / 2]);
    vctx.globalAlpha = 0.92;
    const rx = mx - bw / 2, ry = my - th / 2;
    vctx.fillStyle = 'rgba(10,12,18,0.84)';
    vctx.fillRect(rx, ry, bw, th);
    vctx.fillStyle = col;
    vctx.fillRect(rx, ry, 3 * s, th);
    vctx.fillStyle = '#fff';
    vctx.fillText(text, rx + 3 * s + pad, my);
  }
  vctx.restore();
}

/**
 * GPU_OVERLAY: frame + masks of frame `t` on the WebGPU canvas, read straight from the tracker's mask
 * buffers. Returns false when `src` is not frame-sized (the caller keeps the previous image).
 */
function drawGpu(src: CanvasImageSource, t: number, vis: boolean[], spotSlots: number[], showMasks: boolean) {
  const rt = S.rt;
  if (!rt || !gpuView) return false;
  const sw = src instanceof HTMLVideoElement ? src.videoWidth : (src as ImageBitmap).width;
  const sh = src instanceof HTMLVideoElement ? src.videoHeight : (src as ImageBitmap).height;
  if (sw !== S.W || sh !== S.H) return false;
  if (!frameTex || frameTex.width !== S.W || frameTex.height !== S.H) {
    frameTex?.destroy();
    frameTex = rt.device.createTexture({
      size: [S.W, S.H], format: 'rgba8unorm',
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }
  rt.device.queue.copyExternalImageToTexture({source: src as ImageBitmap | HTMLVideoElement}, {texture: frameTex},
      [S.W, S.H]);
  // Frame t's deferred tracker commands go first. Not from the in-between video redraws: they run
  // while frame t+1 is still being recorded (its own readback flushes it).
  if (!(src instanceof HTMLVideoElement)) rt.flush();
  let spotMask = 0, drawMask = 0;
  const masks = vis.slice(0, NMAX).map((v, k) => {
    const spot = v && spotSlots.includes(k);
    if (spot) spotMask |= 1 << k;
    if (v && showMasks) drawMask |= 1 << k;
    return spot || (v && showMasks) ? rt.maskBuffer(k, t) : null;
  });
  // Same look as the CPU path: ~2 px outline in the object colour over a 40 % fill.
  gpuView.showOverlay(frameTex, masks, MG, 2, {fill: 100 / 255, ringTint: 1, spotMask, spotDim: 0.3, drawMask});
  return true;
}

function draw(bmp: CanvasImageSource, pk: Packed) {
  const an = S.an!, dc = S.dc!, st = an.state!, W = S.W, H = S.H;
  const spot = dc.effects.filter((e) => e.type === 'spotlight');
  if (GPU_OVERLAY) {
    drawGpu(bmp, pk.t, st.vis, spot.flatMap((e) => e.objects), S.view !== 'clean');
    vctx.clearRect(0, 0, W, H);
  } else {
    vctx.drawImage(bmp, 0, 0, W, H);
  }
  if (spot.length && pk.logits) {
    // Shade the frame to 30 %, then redraw it at full brightness inside the spotlit masks.
    const keep = maskLayer(pk, st.vis.map((v, k) => v && spot.some((e) => e.objects.includes(k))), 255);
    vctx.fillStyle = 'rgba(0,0,0,0.7)';
    vctx.fillRect(0, 0, W, H);
    vctx.drawImage(maskedFrame(bmp, keep), 0, 0);
  }
  const isDepth = S.view === 'depth';
  if (isDepth) {
    const dl = depthLayer(pk);
    if (dl) {
      vctx.globalAlpha = 1;
      vctx.imageSmoothingEnabled = true;
      vctx.drawImage(dl, 0, 0, W, H);
      drawDepthLegend(W, H);
    }
  }
  if (S.view !== 'clean' && (pk.logits || GPU_OVERLAY)) {
    vctx.imageSmoothingEnabled = true;
    // In depth mode draw crisp object outlines only so the rainbow depth map stays pure inside each mask.
    if (pk.logits) vctx.drawImage(maskLayer(pk, st.vis, isDepth ? 0 : 100), 0, 0, W, H);
    const unary = new Map<number, string>();
    if (S.showRels) {
      for (const r of an.activeRels()) {
        if (r.o < 0 && r.pred !== 'still' && !unary.has(r.s)) unary.set(r.s, r.pred);
      }
    }
    st.vis.forEach((v, k) => {
      if (!v) return;
      const u = unary.get(k);
      tag(u ? `${an.names[k]} · ${u}` : an.names[k], st.cx[k], Math.max(st.cy[k] - st.h[k] / 2, 18), k, true);
    });
  }
  if (S.showRels && S.view !== 'clean') drawRelations(an, W, H);
  for (const e of dc.effects) {
    if (e.type === 'flash') {
      vctx.strokeStyle = '#ffe600'; vctx.lineWidth = 10; vctx.strokeRect(5, 5, W - 10, H - 10);
    }
    if (e.type === 'zoom') {
      const ks = e.objects.filter((k) => st.vis[k]);
      if (!ks.length) continue;
      const x0 = Math.max(0, Math.min(...ks.map((k) => st.cx[k] - st.w[k] * 0.7)));
      const x1 = Math.min(W, Math.max(...ks.map((k) => st.cx[k] + st.w[k] * 0.7)));
      const y0 = Math.max(0, Math.min(...ks.map((k) => st.cy[k] - st.h[k] * 0.7)));
      const y1 = Math.min(H, Math.max(...ks.map((k) => st.cy[k] + st.h[k] * 0.7)));
      if (x1 - x0 < 8 || y1 - y0 < 8) continue;
      const s = Math.min(W * 0.35 / (x1 - x0), H * 0.35 / (y1 - y0));
      const w = (x1 - x0) * s, h = (y1 - y0) * s;
      vctx.drawImage(bmp, x0, y0, x1 - x0, y1 - y0, W - w - 6, H - h - 6, w, h);
      vctx.strokeStyle = '#ffe600'; vctx.lineWidth = 2; vctx.strokeRect(W - w - 7, H - h - 7, w + 2, h + 2);
    }
  }
  const caps = dc.effects.filter((e) => e.text).map((e) => e.text).slice(-2);
  caps.forEach((c, i) => {
    vctx.font = '700 17px system-ui, sans-serif';
    const fs = Math.min(17, Math.floor(17 * (W - 28) / vctx.measureText(c).width));   // fit narrow (portrait) frames
    vctx.font = `700 ${fs}px system-ui, sans-serif`;
    const w = vctx.measureText(c).width, x = (W - w) / 2, y = 34 + i * 30;
    vctx.fillStyle = 'rgba(20,20,20,0.85)'; vctx.fillRect(x - 10, y - fs - 3, w + 20, fs + 11);
    vctx.fillStyle = '#ffe600'; vctx.fillText(c, x, y);
  });
  let y = H - 10;
  vctx.font = '600 13px system-ui, sans-serif';
  for (const r of dc.rules) {
    if (!r.count) continue;
    const txt = `${r.label ?? r.id}: ${dc.counts[r.id]}`;
    vctx.lineWidth = 3; vctx.strokeStyle = 'rgba(0,0,0,.8)'; vctx.strokeText(txt, 10, y);
    vctx.fillStyle = '#fff'; vctx.fillText(txt, 10, y);
    y -= 20;
  }
}

const mfCanvas = new OffscreenCanvas(1, 1);
function maskedFrame(bmp: CanvasImageSource, keep: OffscreenCanvas) {
  if (mfCanvas.width !== S.W || mfCanvas.height !== S.H) { mfCanvas.width = S.W; mfCanvas.height = S.H; }
  const c = mfCanvas.getContext('2d')!;
  c.globalCompositeOperation = 'source-over';
  c.clearRect(0, 0, S.W, S.H);
  c.drawImage(keep, 0, 0, S.W, S.H);
  c.globalCompositeOperation = 'source-in';
  c.drawImage(bmp, 0, 0, S.W, S.H);
  c.globalCompositeOperation = 'source-over';
  return mfCanvas;
}

function keyframe(t: number, kind: Keyframe['kind'], label: string) {
  const w = Math.min(512, S.W), h = Math.round(S.H * w / S.W);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const g = c.getContext('2d')!;
  if (GPU_OVERLAY && gpuView) g.drawImage(gview, 0, 0, w, h);   // frame + masks (rendered this task)
  g.drawImage(view, 0, 0, w, h);
  S.keyframes.push({t, kind, label, canvas: c, url: ''});
}

// ------------------------------------------------------------------------------------- live UI
function truthHit(s: Signal) {
  return (S.truth[S.key] ?? []).some((x) => x.signal === s.signal && s.t >= x.t[0] - 1 && s.t <= x.t[1] + 1);
}

function addSignal(s: Signal) {
  const feed = $('feed');
  feed.querySelector('.empty')?.remove();
  const k = S.presets[S.key].objects.findIndex((o) => o.name === s.subject);
  const li = document.createElement('li');
  li.className = 'new';
  li.style.setProperty('--c', COLORS[Math.max(k, 0)]);
  const ref = S.truth[S.key]?.length ? (truthHit(s) ? '<span class="ok">✓ ref</span>' : '<span class="miss">✗ ref</span>') : '';
  li.innerHTML = `<span class="t">${s.t.toFixed(1)} s</span><span class="sig">${esc(s.signal)}${s.count ? ' #' + s.count : ''}${ref}</span>
    <span class="lab">${esc(s.label)}${s.duration_s ? ` (${s.duration_s} s)` : ''}</span>`;
  feed.prepend(li);
  $('sigCount').textContent = `${S.dc!.signals.length}`;
  $(`rule-${s.rule}`)?.classList.add('fired');
  const n = $(`rn-${s.rule}`);
  if (n) n.textContent = `${S.dc!.signals.filter((x) => x.rule === s.rule).length}×`;
  updateSideMeta();
}

function updateSideMeta() {
  const sigs = S.dc?.signals.length ?? 0;
  const evs = S.an?.events.length ?? 0;
  const rels = S.an ? S.an.activeRels().filter((r) => r.pred !== 'still').length : 0;
  if (S.sideTab === 'signals') {
    $('sigCount').textContent = sigs ? `${sigs}` : '';
    if (S.finished) finalCheck();
  } else if (S.sideTab === 'log') {
    $('sigCount').textContent = evs ? `${evs} events` : '';
  } else if (S.sideTab === 'rels') {
    $('sigCount').textContent = S.an ? `${rels} active` : '';
  } else {
    $('sigCount').textContent = S.packedLen ? `${S.packedLen.toLocaleString()} f32/fr` : '';
  }
}

function renderEventLog() {
  const an = S.an;
  if (!an) return;
  const ul = $('eventFeed');
  if (!an.events.length) {
    ul.innerHTML = '<li class="empty">Waiting for sustained relations (≥ 0.2 s hysteresis)…</li>';
    return;
  }
  const fps = an.fps;
  const recent = [...an.events].reverse().slice(0, 80);
  ul.innerHTML = recent.map((e) => {
    const live = e.t1 === null;
    const t0 = (e.t0 / fps).toFixed(1);
    const span = live ? `<span class="liveDot"></span>${t0}s–now` : `${t0}–${(e.t1! / fps).toFixed(1)}s`;
    const subj = `<b>${esc(e.sName)}</b>`;
    const obj = e.o >= 0 ? `<b>${esc(e.oName)}</b>` : '';
    return `<li class="${live ? 'open' : ''}" style="--c:${COLORS[e.s] ?? COLORS[0]}"><span class="t">${span}</span>` +
        `<span class="evTxt">${subj}<span class="pred">${esc(e.pred)}</span>${obj}</span></li>`;
  }).join('');
}

function renderRelInspector() {
  const an = S.an;
  if (!an || !an.state) return;
  const st = an.state;
  $('relSnapObjs').innerHTML = an.names.map((nm, k) => {
    const v = st.vis[k];
    const near = v && !isNaN(st.near[k]) ? ` · d ${st.near[k].toFixed(2)}` : '';
    const sp = v && isFinite(st.speed[k]) ? ` · ${Math.round(st.speed[k])} px/s` : '';
    return `<span class="objStat ${v ? '' : 'dim'}" style="--c:${COLORS[k]}"><span class="dot"></span>${esc(nm)}${v ? near + sp : ' · hidden'}</span>`;
  }).join('');
  const rels = an.activeRels().sort((a, b) => (a.pred === 'still' ? 1 : 0) - (b.pred === 'still' ? 1 : 0) || b.conf - a.conf);
  $('relDetail').innerHTML = rels.length
    ? rels.map((r) => `<li><span class="dot" style="background:${COLORS[r.s]}"></span>` +
        `<b>${esc(an.names[r.s])}</b>&nbsp;${esc(r.pred)}${r.o >= 0 ? `&nbsp;<b>${esc(an.names[r.o])}</b>` : ''}` +
        `<span class="score">${r.conf.toFixed(2)}</span><span class="confBar"><i style="width:${Math.round(Math.min(1, Math.max(0, r.conf)) * 100)}%"></i></span></li>`).join('')
    : '<li class="empty">No active relations on this frame.</li>';
}

function renderPipeline() {
  const box = $('pipeBox');
  const rt = S.rt, p = S.presets[S.key];
  if (!rt || !p) {
    box.innerHTML = '<p class="emptyPipe">Loading WebGPU pipeline…</p>';
    return;
  }
  const an = S.an, dc = S.dc;
  const ams = an?.analyzeMs.length ? [...an.analyzeMs].sort((a, b) => a - b)[an.analyzeMs.length >> 1] : 0;
  const nObj = p.objects.length;
  const depthInfo = rt.depthSize
    ? `DA2-Small ${rt.depthSize}px (${DPREC}) · every ${S.dEvery || p.schedule?.depth_every || 3} frames` +
      (S.lastDepthFrame >= 0 ? ` · frame #${S.lastDepthFrame}` : '')
    : 'disabled (?depth=0)';
  const packInfo = S.packedLen
    ? GPU_OVERLAY
      ? `${S.packedLen.toLocaleString()} floats/frame (${FEATS_LEN} GPU rel feats + scores${GPU_CAM ? ' + GPU camera-match scores' : ''}) · ` +
        `masks drawn on the GPU, not read back · 1 pipelined readback`
      : `${S.packedLen.toLocaleString()} floats/frame (${NMAX}×${MG}×${MG} masks${rt.depthSize ? ` + ${MG}×${MG} depth` : ''} + ${FEATS_LEN} GPU rel feats) · 1 pipelined readback`
    : `${FEATS_LEN} GPU relation features + masks/depth packed into 1 WebGPU buffer`;
  const anInfo = an
    ? `${ams.toFixed(2)} ms/frame · cam Δ(${S.lastShift[0].toFixed(1)}, ${S.lastShift[1].toFixed(1)}) px · ${an.events.length} events · ${dc?.signals.length ?? 0} signals`
    : 'TypeScript Analyzer + Decision API (phase-correlation camera compensation)';
  const ctxPreview = an && dc ? contextText() : 'Run a clip to see the live Decision Signals + Relation Log sent to Gemma 4.';
  box.innerHTML = `<ol class="pipeSteps">
    <li><span class="stNum">1</span><span class="stName">${EDGETAM ? 'EdgeTAM' : 'SAM 2.1'} Tensor API (${BACKEND === 'mldrift' ? 'Direct ML Drift WebGPU' : 'WASM → LiteRT.js WebGPU'})<code>${S.lastGpuMs ? S.lastGpuMs.toFixed(1) + ' ms' : SIZE + 'px'}</code></span>
      <span class="stSub">Batched trackb${Math.max(2, nObj)} (${nObj} objects) · ${PREC} · nmm=${NMM}${BACKEND === 'mldrift' ? ' · zero .tflite' : ''}</span></li>
    <li><span class="stNum">2</span><span class="stName">Depth Anything V2 (WebGPU)<code>${rt.depthSize ? rt.depthSize + 'px' : 'off'}</code></span>
      <span class="stSub">${esc(depthInfo)}</span></li>
    <li><span class="stNum">3</span><span class="stName">Tensor API Pack Graph<code>${FEATS_LEN} feats</code></span>
      <span class="stSub">${esc(packInfo)}</span></li>
    <li><span class="stNum">4</span><span class="stName">Analyzer + Decision API (JS)<code>${an ? ams.toFixed(2) + ' ms' : 'ready'}</code></span>
      <span class="stSub">${esc(anInfo)}</span></li>
  </ol>
  <div class="ctxWrap"><div class="ctxHead"><span>Gemma 4 context (live log)</span><span>${S.keyframes.length} keyframes</span></div>
    <pre class="ctxPre">${esc(ctxPreview)}</pre></div>`;
}

function refreshInspector() {
  updateSideMeta();
  if (S.sideTab === 'log') renderEventLog();
  else if (S.sideTab === 'rels') renderRelInspector();
  else if (S.sideTab === 'pipe') renderPipeline();
}

function liveUi(now: number, total: number, fps: number, dropped: number, gpuMs: number, lat: number[]) {
  const an = S.an!, st = an.state;
  $('counter').textContent = `${now.toFixed(1)} / ${total.toFixed(1)} s`;
  const med = lat.length ? [...lat].sort((a, b) => a - b)[lat.length >> 1] : 0;
  const pms = S.proc.length ? [...S.proc].sort((a, b) => a - b)[S.proc.length >> 1] : 0;
  const cap = pms > 0 ? 1000 / pms : 0;
  // Pill = processing speed (what the pipeline can sustain), not the clip's playback rate.
  $('perfPill').textContent = pms > 0 ? `${cap.toFixed(0)} fps processing` : `${fps.toFixed(0)} fps`;
  $('perfPill').title = `Processing ${pms.toFixed(1)} ms/frame (median of last ${S.proc.length} frames, frame start to GPU done). ` +
      `The clip plays at ${fps.toFixed(1)} fps, so at most that many frames are analyzed per second.`;
  const ams = an.analyzeMs.length ? [...an.analyzeMs].sort((a, b) => a - b)[an.analyzeMs.length >> 1] : 0;
  S.lastFps = fps; S.lastGpuMs = gpuMs; S.lastMedLat = med; S.lastNow = now; S.lastProcMs = pms;
  $('stats').innerHTML = metric('processing', `${pms.toFixed(1)} ms/frame`, 11) + metric('capacity', `${cap.toFixed(0)} fps`, 7) +
      metric('video', `${fps.toFixed(1)} fps`, 8) + metric('latency', `${med.toFixed(0)} ms`, 6) +
      metric('analysis', `${ams.toFixed(1)} ms`, 6) + metric('skipped', `${dropped}`, 3) + metric('events', `${an.events.length}`, 3);
  if (st) st.vis.forEach((v, k) => {
    const el = document.getElementById(`ost${k}`);
    if (el) el.textContent = v ? (isNaN(st.near[k]) ? 'tracked' : `near ${st.near[k].toFixed(2)}`) : 'not visible';
  });
  refreshInspector();
  drawTimeline(now / total);
}

function drawTimeline(frac: number) {
  const c = $<HTMLCanvasElement>('timeline');
  const w = c.clientWidth || 600;
  c.width = w;
  const g = c.getContext('2d')!, h = c.height;
  const inf = S.info[S.key], p = S.presets[S.key];
  if (!inf) return;
  const total = Math.min(inf.frames / inf.fps, p.max_seconds ?? Infinity);
  g.clearRect(0, 0, w, h);
  g.fillStyle = '#1b202b'; g.fillRect(0, 0, w, h);
  g.fillStyle = 'rgba(91,140,255,.35)'; g.fillRect(0, 0, w * frac, h);
  for (const x of S.truth[S.key] ?? []) {   // reference windows
    g.fillStyle = 'rgba(62,207,142,.28)';
    g.fillRect(w * x.t[0] / total, h - 4, Math.max(2, w * (x.t[1] - x.t[0]) / total), 4);
  }
  for (const s of S.dc?.signals ?? []) {
    const k = Math.max(0, p.objects.findIndex((o) => o.name === s.subject));
    g.fillStyle = COLORS[k]; g.fillRect(w * s.t / total - 1.5, 0, 3, h);
  }
}

/** Signals vs the reference windows (public/golden/truth.json, tolerance 1 s). */
function finalCheck() {
  const truth = S.truth[S.key] ?? [], sigs = S.dc?.signals ?? [];
  if (!truth.length) return;
  const used = new Set<number>();
  let tp = 0;
  for (const x of truth) {
    const i = sigs.findIndex((s, j) => !used.has(j) && s.signal === x.signal && s.t >= x.t[0] - 1 && s.t <= x.t[1] + 1);
    if (i >= 0) { used.add(i); tp++; }
  }
  const fp = sigs.length - used.size;
  $('sigCount').textContent = `${sigs.length} · reference: ${tp}/${truth.length} found, ${fp} extra`;
}

// ------------------------------------------------------------------------------------- Gemma 4
function gemmaId() { return $<HTMLSelectElement>('gemmaModel').value; }

function warmGemma() {
  const id = gemmaId();
  if (id === 'off' || !webGemmaSupported()) { $('gemmaMeta').textContent = id === 'off' ? 'off' : 'needs WebGPU + Cache API'; return; }
  if (S.gemma && S.gemmaId === id) return;
  S.gemmaId = id;
  $('gemmaMeta').textContent = 'loading…';
  S.gemma = loadWebGemma(id, (m) => { $('gemmaMeta').textContent = m.replace(/ in the browser.*$/, ''); },
                         {maxTokens: 8192, maxNumImages: MAX_IMAGES});
  S.gemma.then(() => { $('gemmaMeta').textContent = `${id.includes('e4b') ? 'E4B' : 'E2B'} ready`; setAskEnabled(); },
               (e) => { $('gemmaMeta').textContent = `failed: ${(e as Error).message}`; });
}

function setAskEnabled() {
  const ok = S.finished && !S.asking && gemmaId() !== 'off';
  for (const id of ['hlBtn', 'askBtn']) $<HTMLButtonElement>(id).disabled = !ok;
  $('qs').querySelectorAll('button').forEach((b) => (b.disabled = !ok));
}

/** Signal frames first, then evenly spaced periodic ones; time order. */
function pickKeyframes(n = MAX_IMAGES) {
  let sig = S.keyframes.filter((k) => k.kind === 'signal');
  let per = S.keyframes.filter((k) => k.kind === 'periodic');
  const lin = <T>(a: T[], m: number) => (m <= 0 ? [] : m === 1 ? [a[0]] : [...Array(m).keys()].map((i) => a[Math.floor(i * (a.length - 1) / (m - 1))]));
  if (sig.length > n - 2) sig = lin(sig, n - 2);
  const room = n - sig.length;
  per = per.length && room > 0 ? lin(per, Math.min(room, per.length)) : [];
  return [...new Set([...sig, ...per])].sort((a, b) => a.t - b.t);
}

function contextText() {
  const an = S.an!, dc = S.dc!, p = S.presets[S.key], inf = S.info[S.key];
  const {log, sig} = eventLogText(an.events, dc.signals, an.fps);
  const lines = log.slice(0, 120);
  const dur = Math.min(inf.frames / inf.fps, p.max_seconds ?? Infinity);
  return `Video: ${p.title}\nDuration: ${dur.toFixed(1)} s. Tracked objects: ${an.names.join(', ')}.\n\n` +
      'The images are keyframes in time order; each has the tracked objects outlined and named. ' +
      'Below is what an on-device tracking system logged in real time (object masks, depth, motion ' +
      'and relation detectors; times in seconds; detectors can be wrong, so check them against ' +
      'the frames).\n\n' +
      'DECISION SIGNALS (rules fired in real time):\n' + (sig.join('\n') || '(none)') + '\n\n' +
      'RELATION LOG (start-end: subject relation object):\n' + (lines.join('\n') || '(none)') + '\n';
}

const stamp = (t: number) => `${String(Math.floor(t / 60)).padStart(2, '0')}:${(t % 60).toFixed(1).padStart(4, '0')}`;

async function ask(q: string | null) {
  if (S.asking || !S.finished || gemmaId() === 'off') return;
  warmGemma();
  S.asking = true;
  setAskEnabled();
  const question = q ?? HIGHLIGHTS;
  const ans = $('answer');
  if (!S.hist.length) ans.innerHTML = '';
  const head = document.createElement('span');
  head.className = 'q';
  head.textContent = q ? `Q: ${q}` : 'Highlights';
  const out = document.createElement('span');
  out.className = 'cursor';
  ans.append(head, out);
  const frames = pickKeyframes();
  if (!$('kfs').children.length) {
    $('kfs').innerHTML = frames.map((k) => `<figure title="${esc(k.label)}"><img src="${k.canvas.toDataURL('image/jpeg', 0.8)}" />
      <figcaption>${stamp(k.t)}</figcaption></figure>`).join('');
  }
  try {
    const llm = await S.gemma!;
    out.textContent = '';
    const parts: Array<string | {imageSource: CanvasImageSource}> = ['<|turn>user\n'];
    for (const k of frames) {
      parts.push(`[${stamp(k.t)}${k.label ? ' ' + k.label : ''}]`, {imageSource: k.canvas});
    }
    parts.push(contextText());
    const turns: Array<[string, string | null]> = [...S.hist, [question, null]];
    turns.forEach(([tq, ta], i) => {
      parts.push((i ? '<|turn>user\n' : '\n') + tq + (ta === null ? ANSWER_SUFFIX : '') + '<turn|>\n<|turn>model\n');
      if (ta !== null) parts.push(ta + '<turn|>\n');
    });
    const t0 = performance.now();
    let first = 0, raw = '';
    await llm.generateResponse(parts, (partial) => {
      if (!first) first = performance.now() - t0;
      raw += partial;
      out.textContent = raw;
      ans.scrollTop = 1e9;
    });
    S.hist.push([question, raw.trim()]);
    $('gemmaMeta').textContent = `${gemmaId().includes('e4b') ? 'E4B' : 'E2B'} · first token ${(first / 1000).toFixed(1)} s · ` +
        `${((performance.now() - t0) / 1000).toFixed(1)} s`;
  } catch (e) {
    out.textContent = `Gemma failed: ${(e as Error).message}`;
  } finally {
    out.className = '';
    S.asking = false;
    setAskEnabled();
  }
}

// ------------------------------------------------------------------------------------- wiring
$('runBtn').onclick = () => (S.running ? stop() : start());
$('playBtn').onclick = () => (S.running ? stop() : start());
$('hlBtn').onclick = () => ask(null);
$('askForm').onsubmit = (e) => {
  e.preventDefault();
  const q = $<HTMLInputElement>('ask').value.trim();
  if (q) { $<HTMLInputElement>('ask').value = ''; ask(q); }
};
$('gemmaModel').onchange = () => { warmGemma(); setAskEnabled(); };
const seg = (id: string, f: (v: string) => void) => $(id).querySelectorAll<HTMLButtonElement>('button').forEach((b) => {
  b.onclick = () => {
    $(id).querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
    f(b.dataset.v!);
  };
});
function redrawLast() {
  if (!S.running && S.lastDraw && S.an && S.dc) draw(S.lastDraw.bmp, S.lastDraw.pk);
}
function setView(v: string) {
  if (GPU_OVERLAY && v === 'depth') return;   // needs the depth map on the CPU (?gpu_overlay=0)
  S.view = v;
  $('viewSeg').querySelectorAll<HTMLButtonElement>('button').forEach((x) => x.classList.toggle('on', x.dataset.v === v));
  const db = $<HTMLButtonElement>('depthQuickBtn');
  const isDepth = v === 'depth';
  db.classList.toggle('on', isDepth);
  db.setAttribute('aria-pressed', String(isDepth));
  redrawLast();
}
function setShowRels(on: boolean) {
  S.showRels = on;
  $('relSeg').querySelectorAll<HTMLButtonElement>('button').forEach((x) => x.classList.toggle('on', (x.dataset.v === 'on') === on));
  const rb = $<HTMLButtonElement>('relQuickBtn');
  rb.classList.toggle('on', on);
  rb.setAttribute('aria-pressed', String(on));
  redrawLast();
}
function setSideTab(v: 'signals' | 'log' | 'rels' | 'pipe') {
  S.sideTab = v;
  $('sideTabs').querySelectorAll<HTMLButtonElement>('button').forEach((x) => x.classList.toggle('on', x.dataset.v === v));
  for (const id of ['signals', 'log', 'rels', 'pipe']) $(`pane-${id}`).hidden = id !== v;
  refreshInspector();
}
seg('viewSeg', setView);
seg('sideTabs', (v) => setSideTab(v as 'signals' | 'log' | 'rels' | 'pipe'));
$('depthQuickBtn').onclick = () => setView(S.view === 'depth' ? 'masks' : 'depth');
$('relQuickBtn').onclick = () => setShowRels(!S.showRels);
seg('relSeg', (v) => setShowRels(v === 'on'));
$('dockTabs').querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.onclick = () => {
  $('dockTabs').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
  $('dock').dataset.tab = b.dataset.tab;
});
document.addEventListener('keydown', (e) => {
  if ((e.target as HTMLElement).tagName === 'INPUT') return;
  const keys = Object.keys(S.presets);
  if (e.key >= '1' && e.key <= '9' && +e.key <= keys.length) pick(keys[+e.key - 1]);
  else if (e.key === ' ') { e.preventDefault(); if (S.rt) (S.running ? stop() : start()); }
  else if (e.key === 'd' || e.key === 'D') setView(S.view === 'depth' ? 'masks' : 'depth');
  else if (e.key === 'l' || e.key === 'L') setSideTab(S.sideTab === 'log' ? 'signals' : 'log');
  else if (e.key === 'r' || e.key === 'R') setSideTab(S.sideTab === 'rels' ? 'signals' : 'rels');
  else if (e.key === 'i' || e.key === 'I') setSideTab(S.sideTab === 'pipe' ? 'signals' : 'pipe');
  else if (e.key === 'h' || e.key === 'H') ask(null);
});
window.addEventListener('resize', () => drawTimeline(0));

const debug = window as unknown as {__live: unknown};
debug.__live = S;
init().catch((e) => { console.error(e); overlay(`Error: ${(e as Error).message}`); $('spinner').hidden = true; });
