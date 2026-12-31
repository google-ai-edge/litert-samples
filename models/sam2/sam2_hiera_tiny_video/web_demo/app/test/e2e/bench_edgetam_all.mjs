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

// EdgeTAM, 512 px, 6 objects, 2 memory frames, fp16: every pipeline in one session.
//
//   node test/e2e/bench_edgetam_all.mjs [--rounds=3]
//
// Downloads the public MediaPipe bundle if needed, then alternates the five pipelines (reversing
// the order every other round) and prints the median of the per-round medians.

import {spawnSync} from 'node:child_process';
import {existsSync, mkdirSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';

const app = resolve(import.meta.dirname, '../..');
const args = Object.fromEntries(process.argv.slice(2).map((a) => {
  const [k, v = '1'] = a.replace(/^--/, '').split('=');
  return [k, v];
}));
const rounds = Number(args.rounds ?? 3);
if (!Number.isSafeInteger(rounds) || rounds < 1) throw new Error('--rounds must be a positive integer');

const node = (script, extra) => {
  const r = spawnSync(process.execPath, [resolve(app, script), ...extra], {cwd: app, encoding: 'utf8', maxBuffer: 1 << 28});
  const text = `${r.stdout ?? ''}${r.stderr ?? ''}`;
  if (r.status !== 0) throw new Error(`${script} ${extra.join(' ')} failed:\n${text.slice(-3000)}`);
  return text;
};

const need = ['public/models/converted/edgetam_open_512/report.json', 'public/models/converted/edgetam_batched_512/report.json',
              'public/models/edgetam_chain_512.tflite',
              'public/models/edgetam_512_video.safetensors', 'public/wasm/sam2_mldrift.wasm', 'public/assets/football_ai_studio.mp4'];
const missing = need.filter((f) => !existsSync(resolve(app, f)));
if (missing.length) throw new Error(`missing files:\n  ${missing.join('\n  ')}`);
console.log(node('tools/fetch_mediapipe_edgetam.mjs', []).trim());

const samples = {};   // row name -> median ms, one per round
const add = (k, ms) => {
  if (!Number.isFinite(ms) || ms <= 0) throw new Error(`no timing for ${k}`);
  (samples[k] ??= []).push(ms);
  console.log(`  ${k}: ${ms} ms`);
};
const converted = (dir) => {
  const out = node('test/e2e/bench_converted.mjs', [`--dir=models/converted/${dir}`, '--objects=6']);
  const r = JSON.parse(out.split('\n').find((l) => l.startsWith('RESULT ')).slice(7));
  for (const [k, c] of Object.entries(r.compile)) {
    if (c.fullyAccelerated !== true) throw new Error(`${dir}/${k} is not fully on the GPU: ${c.fullyAccelerated}`);
  }
  return r;
};
const authored = (extra) => {
  const out = node('test/e2e/bench_7obj.mjs', ['--arch=edgetam', '--objects=6', '--nmm=2', ...extra]);
  return Number(/median ([\d.]+) ms/.exec(out)?.[1]);
};
const runs = [
  () => {
    const r = converted('edgetam_open_512');
    add('Our conversion · one object per call', r.host_loop.median_ms);
    add('Our conversion · one object, model only', r.gpu_resident.median_ms);
  },
  () => {
    const r = converted('edgetam_mediapipe_512');
    add('MediaPipe bundle · memory every frame', r.host_loop.median_ms);
    add('MediaPipe bundle · its own schedule', r.host_loop_mem2.median_ms);
    add('MediaPipe bundle · model only', r.gpu_resident.median_ms);
  },
  () => {
    const r = converted('edgetam_batched_512');
    add('Our conversion · all six per call', r.host_loop.median_ms);
    add('Our conversion · all six, model only', r.gpu_resident.median_ms);
  },
  () => add('Tensor API -> LiteRT.js', authored(['--batches=6', '--fast_comp=1'])),
  () => add('Tensor API -> ML Drift', authored(['--backend=mldrift', '--batches=2,3,4,5,6,7', '--wgsl_comp=1', '--tgemm=1'])),
];
for (let i = 0; i < rounds; ++i) {
  console.log(`round ${i + 1}/${rounds}`);
  for (const run of i % 2 ? [...runs].reverse() : runs) run();
}

const median = (a) => { const s = [...a].sort((x, y) => x - y), h = s.length >> 1; return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2; };
const best = median(samples['Tensor API -> ML Drift']);
console.log('\nEdgeTAM 512 px · 6 objects · 2 memory frames · fp16 · Chrome WebGPU');
console.table(Object.fromEntries(Object.entries(samples).map(([k, v]) => {
  const ms = median(v);
  return [k, {median_ms: +ms.toFixed(1), fps: +(1000 / ms).toFixed(1), 'ML Drift is faster by': `${(ms / best).toFixed(2)}x`, rounds: v.join(' / ')}];
})));
const out = resolve(app, 'captures');
mkdirSync(out, {recursive: true});
writeFileSync(resolve(out, 'edgetam_all.json'), JSON.stringify({date: new Date().toISOString(), rounds, samples}, null, 1));
console.log(`wrote ${resolve(out, 'edgetam_all.json')}`);
