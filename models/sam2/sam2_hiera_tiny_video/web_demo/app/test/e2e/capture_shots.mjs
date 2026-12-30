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

// Talk captures (EI 2027 #114): screenshots + demo video, recorded on this machine's WebGPU.
//
//   npm run e2e:capture                 # shots + signal check (mldrift vs litert) + demo video
//   npm run e2e:capture -- --only=shots # or --only=video | --only=check
//   npm run e2e:capture -- --only=ab    # live.html GPU vs CPU overlay timing (--rounds=2 --clips=a,b)
//   npm run e2e:capture -- --headed     # watch it run
//
// Output in captures/: robot_book_final.png, robot_book_pipeline.png, robot_book_depth.png,
// bird.png, skate.png (1600x900 @2x), summary_<mode>.json. --only=video opens a visible 1920x1080
// window and drives the demo while you screen-record it (Cmd+Shift+5); demo_marks.json has the step
// times. (--record uses Playwright's recorder instead, but headless frames come out blank.)
// A persistent Chrome profile (captures/.profile) keeps the Gemma 4 download between runs.

import {mkdirSync, renameSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {chromium} from 'playwright-core';
import {createServer} from 'vite';

const args = Object.fromEntries(process.argv.slice(2).map((a) => {
  const b = a.replace(/^--/, ''), i = b.indexOf('=');   // values may contain '=' (--q=gpu_overlay=0)
  return i < 0 ? [b, '1'] : [b.slice(0, i), b.slice(i + 1)];
}));
const only = args.only ?? 'all';
const want = (s) => only === 'all' || only.split(',').includes(s);
const app = resolve(import.meta.dirname, '../..');
const out = resolve(app, args.out ?? 'captures');
mkdirSync(out, {recursive: true});
const PORT = 5183, BASE = `http://localhost:${PORT}`;
const LONG = 20 * 60 * 1000;   // first run downloads Gemma 4 (GBs)
const summary = {when: new Date().toISOString(), runs: []};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const log = (s) => console.log(`  ${s}`);

const server = await createServer({root: app, logLevel: 'error', server: {port: PORT}});
await server.listen();

async function launch(opts) {
  // One browser profile for every --out, so model + Gemma downloads stay cached (a fresh profile
  // re-downloads Gemma 4 and skews timings).
  return chromium.launchPersistentContext(resolve(app, args.profile ?? 'captures/.profile'), {
    channel: 'chrome', headless: !args.headed,
    args: ['--enable-unsafe-webgpu', '--autoplay-policy=no-user-gesture-required'], ...opts,
  });
}

function hookConsole(page, sink) {
  page.on('console', (m) => {
    const t = m.text();
    if (t.includes('[live]') || m.type() === 'error' || m.type() === 'warning') sink.push(`${m.type()}: ${t.split('\n')[0]}`);
  });
  page.on('pageerror', (e) => sink.push(`pageerror: ${e.message}`));
}

const text = (page, sel) => page.locator(sel).innerText().catch(() => '');
/** Seconds into the clip from the live.html counter ("10.4 / 26.5 s"). */
const clipTime = async (page) => parseFloat((await text(page, '#counter')).split('/')[0]) || 0;
const waitClipTime = async (page, s) => {
  const t0 = Date.now();
  while (await clipTime(page) < s) {
    if (Date.now() - t0 > 120000) throw new Error(`clip never reached ${s} s`);
    if ((await text(page, '#runBtn')).includes('again')) return;   // already finished
    await sleep(50);
  }
};

// ----------------------------------------------------------------------------------- live.html
async function liveReady(page, backend) {
  // --q=a=1&b=2: extra live.html query parameters (e.g. --q=gpu_overlay=0 for the CPU display path).
  const q = new URLSearchParams(args.q ?? '');
  if (backend === 'litert') q.set('backend', 'litert');
  await page.goto(`${BASE}/live.html${q.size ? `?${q}` : ''}`);
  // Ready = Start enabled; a failed init shows "Error: ..." in the overlay (never wait silently).
  const t0 = Date.now();
  let lastLog = 0;
  for (;;) {
    const st = await page.evaluate(() => ({
      ready: !document.getElementById('runBtn').disabled,
      msg: document.getElementById('overlayText')?.textContent ?? '',
    })).catch(() => ({ready: false, msg: ''}));
    if (st.ready) return;
    if (/^Error/.test(st.msg)) throw new Error(`live.html (${backend}) failed to load: ${st.msg}`);
    if (Date.now() - t0 > LONG) throw new Error(`live.html (${backend}) not ready after ${LONG / 60000} min: ${st.msg}`);
    if (Date.now() - lastLog > 15000) { log(`[${backend}] loading: ${st.msg || '…'}`); lastLog = Date.now(); }
    await sleep(500);
  }
}
async function liveRun(page, clip, {mid = [], gemma = true} = {}) {
  await page.click(`.clip[data-k="${clip}"]`);
  await sleep(1500);
  await page.waitForFunction(() => !document.getElementById('runBtn').disabled, null, {timeout: LONG});
  await page.click('#runBtn');
  // The button reads "Run again" from the previous clip until this run starts (after warm-up).
  await page.waitForFunction(() => document.getElementById('runBtn').textContent.includes('Stop'), null,
                             {timeout: LONG});
  for (const [t, fn] of mid) { await waitClipTime(page, t); await fn(); }
  const t1 = Date.now();
  await page.waitForFunction(() => document.getElementById('runBtn').textContent.includes('again'), null,
                             {timeout: LONG});
  log(`${clip} finished (${((Date.now() - t1) / 1000).toFixed(0)} s after the last mid-run shot)`);
  if (gemma) {   // Gemma 4 highlights start automatically when the clip ends
    await page.waitForFunction(() => {
      const a = document.getElementById('answer')?.innerText ?? '';
      return /\d\d:\d\d/.test(a) && !document.getElementById('hlBtn').disabled;
    }, null, {timeout: LONG}).catch(() => log('Gemma highlights did not finish (continuing)'));
  }
  return {
    backend: await text(page, '#backendPill'), perf: await text(page, '#perfPill'),
    stats: (await text(page, '#stats')).replace(/\s+/g, ' '), signals: await text(page, '#sigCount'),
  };
}
const ensureSignalsTab = async (page) => page.click('#sideTabs button[data-v="signals"]').catch(() => {});

async function shotsAndCheck() {
  const ctx = await launch({viewport: {width: 1600, height: 900}, deviceScaleFactor: 2});
  const page = ctx.pages()[0] ?? await ctx.newPage();
  const con = [];
  hookConsole(page, con);
  for (const backend of want('shots') || want('check') ? ['mldrift', ...(want('check') ? ['litert'] : [])] : []) {
    console.log(`live.html · ${backend}`);
    try {
      await liveReady(page, backend);
    } catch (e) {
      log(`SKIPPED ${backend}: ${e.message}`);
      summary.runs.push({page: 'live', clip: 'robot_book', backendFlag: backend, error: e.message});
      continue;
    }
    const shoot = backend === 'mldrift' && want('shots');
    const mid = shoot ? [
      [10, async () => { await page.keyboard.press('i'); await sleep(400);
                         await page.screenshot({path: resolve(out, 'robot_book_pipeline.png')}); log('robot_book_pipeline.png'); }],
      [12, async () => { await page.keyboard.press('d'); await page.keyboard.press('r'); await sleep(400);
                         await page.screenshot({path: resolve(out, 'robot_book_depth.png')}); log('robot_book_depth.png');
                         await page.keyboard.press('d'); await ensureSignalsTab(page); }],
    ] : [];
    const r = await liveRun(page, 'robot_book', {mid, gemma: shoot});
    await ensureSignalsTab(page);
    await sleep(500);
    r.signals = await text(page, '#sigCount');
    if (shoot) { await page.screenshot({path: resolve(out, 'robot_book_final.png')}); log('robot_book_final.png'); }
    log(`${r.backend} | ${r.perf} | ${r.signals}`);
    log(r.stats);
    summary.runs.push({page: 'live', clip: 'robot_book', backendFlag: backend, ...r});
    if (shoot) {
      for (const [clip, t, file] of [['bird_feeding', 16.8, 'bird.png'], ['skate', 1.3, 'skate.png']]) {
        const rr = await liveRun(page, clip, {gemma: false, mid: [[t, async () => {
          await page.screenshot({path: resolve(out, file)}); log(file);
        }]]});
        summary.runs.push({page: 'live', clip, backendFlag: backend, ...rr});
        log(`${clip}: ${rr.perf} | ${rr.stats}`);
      }
    }
  }
  summary.console = con.filter((l) => l.includes('[live]') || l.startsWith('pageerror'));
  for (const l of summary.console) log(l);
  await ctx.close();
}

// ----------------------------------------------------------------------------------- demo video
async function demoVideo() {
  console.log('demo video');
  // Visible window must fit a laptop screen: 1440x810 logical (2880x1620 on Retina), --vw/--vh to change.
  const vw = Number(args.vw) || (args.record ? 1920 : 1440), vh = Number(args.vh) || Math.round(vw * 9 / 16);
  const ctx = await launch({viewport: {width: vw, height: vh}, ...(args.record ? {deviceScaleFactor: 1} : {}),
                            ...(args.record ? {recordVideo: {dir: out, size: {width: 1920, height: 1080}}}
                                            : {headless: false})});
  const page = await ctx.newPage();   // a fresh page so the recording starts here
  if (!args.record) {
    // Headless recordVideo can't see WebGPU canvases (frames come out blank): drive the demo in a visible
    // window and record it with macOS Cmd+Shift+5 (Record Selected Portion over the 1920x1080 page).
    await page.goto('about:blank');
    for (let s = 10; s > 0; s--) { process.stdout.write(`\r  start your screen recording now: ${s} s `); await sleep(1000); }
    process.stdout.write('\n');
  }
  const t0 = Date.now(), marks = [];
  const mark = (name) => { marks.push({name, t: +((Date.now() - t0) / 1000).toFixed(2)}); log(`${marks.at(-1).t}s ${name}`); };
  const con = [];
  hookConsole(page, con);

  // Part 1: Segment page (Direct ML Drift): Gemma finds the objects, SAM 2 tracks them all.
  await page.goto(`${BASE}/?size=384`);
  await page.waitForFunction(() => /Direct ML Drift|LiteRT/.test(document.getElementById('backendPill').textContent) &&
                             !/loading/.test(document.getElementById('backendPill').textContent), null, {timeout: LONG});
  await page.selectOption('#sampleSel', 'football');
  await page.click('#demoBtn');
  await page.waitForFunction(() => !document.getElementById('gemmaBtn').disabled, null, {timeout: LONG});
  await sleep(1000);
  mark('index_ready');
  await page.fill('#gemmaAsk', 'find all players and the soccer ball');
  await sleep(600);
  await page.click('#gemmaBtn');
  mark('gemma_find');
  const found = await page.waitForFunction(() => / found \d+/.test(document.getElementById('objHint').textContent),
                                           null, {timeout: 180000}).then(() => true).catch(() => false);
  // Clicks in clip coordinates (the clip is letterboxed inside the #view canvas), same as bench_7obj.mjs.
  const clickClip = async (nx, ny) => {
    const b = await page.locator('#view').boundingBox();
    const c = await page.evaluate(() => ({w: window.__sam2.clip.width, h: window.__sam2.clip.height}));
    const s = Math.min(b.width / c.w, b.height / c.h);
    await page.mouse.click(b.x + (b.width - c.w * s) / 2 + nx * c.w * s, b.y + (b.height - c.h * s) / 2 + ny * c.h * s);
    await page.waitForFunction(() => !window.__sam2.busy, null, {timeout: 60000});
  };
  const seekFrame = async (f) => {
    await page.evaluate((fr) => {
      const s = document.getElementById('scrubber');
      s.value = String(fr);
      s.dispatchEvent(new Event('input'));
    }, f);
    await page.waitForFunction((fr) => window.__sam2.frame === fr && !window.__sam2.busy, f, {timeout: 60000});
  };
  if (!found) {   // fallback: click the 4 players + ball (same points as bench_7obj.mjs)
    log('Gemma find timed out: clicking the 5 objects');
    const pts = [[0.44, 0.28], [0.484, 0.79], [0.231, 0.444], [0.625, 0.444], [0.764, 0.50]];
    for (let i = 0; i < pts.length; i++) {
      if (i > 0) await page.click('#addObjBtn');
      await clickClip(...pts[i]);
      await sleep(400);
    }
  }
  await sleep(2000);
  mark('objects_placed');
  const toPx = async (nx, ny) => {
    const b = await page.locator('#view').boundingBox();
    const c = await page.evaluate(() => ({w: window.__sam2.clip.width, h: window.__sam2.clip.height}));
    const s = Math.min(b.width / c.w, b.height / c.h);
    return [b.x + (b.width - c.w * s) / 2 + nx * c.w * s, b.y + (b.height - c.h * s) / 2 + ny * c.h * s];
  };
  /** Box prompt on the selected object (a new box replaces its previous one). */
  const boxDrag = async ([x0, y0, x1, y1]) => {
    await page.click('#polSeg button[data-v="box"]');
    const [ax, ay] = await toPx(x0, y0), [bx, by] = await toPx(x1, y1);
    await page.mouse.move(ax, ay);
    await page.mouse.down();
    await page.mouse.move(bx, by, {steps: 15});
    await page.mouse.up();
    await page.waitForFunction(() => !window.__sam2.busy, null, {timeout: 60000});
    await page.click('#polSeg button[data-v="pos"]');
  };
  // Gemma's box for the small, far goalkeeper can cover only his legs: find that object and redraw its box.
  const KEEPER_BOX = [0.745, 0.445, 0.787, 0.590];
  const keeper = await page.evaluate(([kx, ky]) => {
    let best = null;
    window.__sam2.objects.forEach((o, idx) => {
      if (!o.point || o.point.frame !== 0) return;
      const xs = o.point.pts.map((p) => p.nx), ys = o.point.pts.map((p) => p.ny);   // Click = {nx, ny, label}
      const d = Math.hypot((Math.min(...xs) + Math.max(...xs)) / 2 - kx, (Math.min(...ys) + Math.max(...ys)) / 2 - ky);
      if (!best || d < best.d) best = {idx, d};
    });
    return best;
  }, [(KEEPER_BOX[0] + KEEPER_BOX[2]) / 2, (KEEPER_BOX[1] + KEEPER_BOX[3]) / 2]);
  if (keeper && keeper.d < 0.06) {
    await page.locator('#objectList li').nth(keeper.idx).click({position: {x: 24, y: 10}});
    await sleep(600);
    await boxDrag(KEEPER_BOX);
    mark('keeper_box_redrawn');
    await sleep(1200);
  } else {
    log(`no Gemma object on the goalkeeper (nearest d=${keeper?.d?.toFixed(3)}): adding one`);
    await page.click('#addObjBtn');
    await boxDrag(KEEPER_BOX);
    await sleep(1200);
  }
  // A 6th player (orange, right) walks in at ~frame 8: add him there with a box (a single click on his
  // shirt segments only the shirt).
  await sleep(500);
  await seekFrame(8);
  await sleep(800);
  await page.click('#addObjBtn');
  await boxDrag([0.825, 0.235, 0.975, 0.685]);
  mark('late_player_added');
  await sleep(1500);
  await seekFrame(0);
  await sleep(500);
  await page.waitForFunction(() => !document.getElementById('trackBtn').disabled, null, {timeout: 60000});
  await page.click('#trackBtn');
  mark('track');
  await page.waitForFunction(() => /Press play/.test(document.getElementById('trackInfo').textContent), null,
                             {timeout: 120000});
  mark('tracked');
  summary.demoIndex = {backend: await text(page, '#backendPill'), perf: await text(page, '#perfPill'),
                       track: await text(page, '#trackInfo'), objects: await text(page, '#objHint')};
  await sleep(1500);
  await page.click('#playBtn');
  mark('play');
  await sleep(8500);   // 192 frames @ 24 fps
  for (const fx of ['spotlight', 'cutout', 'overlay']) {
    await page.click(`#fxSeg button[data-v="${fx}"]`);
    await page.click('#playBtn');
    mark(`fx_${fx}`);
    await sleep(3000);
    await page.click('#playBtn');
    await sleep(300);
  }

  // Part 2: Live analysis (Direct ML Drift): robot task, signals, depth, pipeline, Gemma highlights.
  mark('live_load');
  await liveReady(page, 'mldrift');
  await page.click('.clip[data-k="robot_book"]');
  await sleep(2000);
  mark('live_ready');
  const r = await liveRun(page, 'robot_book', {mid: [
    [9, async () => { mark('depth_on'); await page.keyboard.press('d'); await sleep(2500); await page.keyboard.press('d'); }],
    [13, async () => { mark('pipeline'); await page.keyboard.press('i'); await sleep(3000); await ensureSignalsTab(page); }],
  ]});
  mark('live_done');
  await sleep(4000);
  mark('end');
  summary.demoLive = r;
  summary.demoMarks = marks;
  writeFileSync(resolve(out, 'demo_marks.json'), JSON.stringify(marks, null, 1));
  const video = args.record ? page.video() : null;
  // Persistent contexts close the browser with the context, so saveAs() can't run after close();
  // the recording is already a file in `out` (random name): take its path and rename it.
  const vpath = video ? await video.path() : null;
  await ctx.close();
  if (vpath) { renameSync(vpath, resolve(out, 'demo.webm')); log('demo.webm'); }
  summary.demoConsole = con.filter((l) => l.startsWith('pageerror'));
}

// ----------------------------------------------------------------------------------- A/B timing
/**
 * --only=ab: live.html host paths head to head in one browser session, Gemma off (its generation
 * would share the GPU with the next clip). Default columns: GPU overlay + GPU camera match (one
 * 1,659-float readback, no frame pixels read back) | GPU overlay + JS camera | the default CPU path
 * (masks + depth read back, 2D-canvas drawing, JS phase correlation on a frame thumbnail), each
 * clip --rounds times (default 2), alternating, no screenshots.
 */
async function abTiming() {
  const ctx = await launch({viewport: {width: 1600, height: 900}, deviceScaleFactor: 2});
  const page = ctx.pages()[0] ?? await ctx.newPage();
  const con = [];
  hookConsole(page, con);
  const clips = (args.clips ?? 'robot_book,bird_feeding,skate').split(',');
  // --modes=q1,q2,...: live.html query per column (default: all-GPU host path vs CPU host path).
  const modes = (args.modes ?? 'gpu_overlay=1&gpu_cam=1,gpu_overlay=1&gpu_cam=0,gpu_overlay=0').split(',');
  const rows = [];
  for (let round = 0; round < Number(args.rounds ?? 2); round++) {
    for (const mode of modes) {
      args.q = `${mode}${args.extra ? `&${args.extra}` : ''}`;
      await liveReady(page, 'mldrift');
      // Gemma 4 warms up at page load; let it settle first so it doesn't share the GPU with a clip.
      await page.waitForFunction(() => /ready|off|failed|needs/.test(document.getElementById('gemmaMeta')?.textContent ?? ''),
                                 null, {timeout: LONG}).catch(() => log('Gemma warm-up did not settle (continuing)'));
      await page.selectOption('#gemmaModel', 'off');
      for (const clip of clips) {
        const r = await liveRun(page, clip, {gemma: false});
        const ms = Number(/processing ([\d.]+) ms\/frame/.exec(r.stats)?.[1] ?? NaN);
        const lat = Number(/latency ([\d.]+) ms/.exec(r.stats)?.[1] ?? NaN);
        rows.push({round, mode, clip, ms, lat, stats: r.stats, perf: r.perf});
        const ref = /reference: [^|]*/.exec(`${r.perf} ${r.signals}`)?.[0]?.trim() ?? '';
        log(`round ${round} · ${mode} · ${clip}: ${ms} ms/frame, latency ${lat} ms` +
            `${ref ? ` · ${ref}` : ''} · ${r.stats.match(/events \d+/)?.[0] ?? ''}`);
      }
    }
  }
  const mean = (a) => a.length ? (a.reduce((x, y) => x + y, 0) / a.length).toFixed(1) : 'NaN';
  console.log(`\n  mean processing ms/frame over rounds (latency ms):  ${modes.join('  |  ')}`);
  for (const clip of clips) {
    const pick = (m, k) => mean(rows.filter((r) => r.clip === clip && r.mode === m).map((r) => r[k]));
    log(`${clip.padEnd(14)} ${modes.map((m) => `${pick(m, 'ms')} (${pick(m, 'lat')})`).join('  |  ')}`);
  }
  summary.ab = rows;
  summary.console = con.filter((l) => l.includes('[live]') || l.startsWith('pageerror'));
  for (const l of summary.console) log(l);
  await ctx.close();
}

try {
  if (want('ab') && only !== 'all') await abTiming();
  if (want('shots') || want('check')) await shotsAndCheck();
  if (want('video')) await demoVideo();
} finally {
  writeFileSync(resolve(out, `summary_${only.replace(/,/g, '+')}.json`), JSON.stringify(summary, null, 1));
  console.log(`\nwrote ${out}/summary_${only.replace(/,/g, '+')}.json`);
  await server.close();
}
