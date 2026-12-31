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

// SAM 2.1 Hiera-Tiny, 384 px, 6 objects, 2 memory frames, fp16: every pipeline in one session.
//
//   node test/e2e/bench_sam2_all.mjs [--rounds=3]
//
// Alternates the pipelines (reversing the order every other round) and prints the median of the
// per-round medians. sam2_chain_384_b6.tflite: sam2_chain_main --track_batches=6 --track_nmms=2.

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

const has = (f) => existsSync(resolve(app, f));
const missing = ['public/models/converted/clean_structured_384/report.json', 'public/models/converted/sam2_batched_384/report.json',
                 'public/models/sam2_chain_384_b6.tflite', 'public/models/sam2_tiny_384_video.safetensors',
                 'public/wasm/sam2_mldrift.wasm', 'public/assets/football_ai_studio.mp4'].filter((f) => !has(f));
if (missing.length) throw new Error(`missing files:\n  ${missing.join('\n  ')}`);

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
  const out = node('test/e2e/bench_7obj.mjs', ['--objects=6', '--nmm=2', ...extra]);
  return Number(/median ([\d.]+) ms/.exec(out)?.[1]);
};
const runs = [
  () => {
    const r = converted('clean_structured_384');
    add('Converted · one object per call', r.host_loop.median_ms);
    add('Converted · one object, model only', r.gpu_resident.median_ms);
  },
  () => {
    const r = converted('sam2_batched_384');
    add('Converted · all six per call', r.host_loop.median_ms);
    add('Converted · all six, model only', r.gpu_resident.median_ms);
  },
  () => add('Tensor API -> LiteRT.js · six slots', authored(['--model=sam2_chain_384_b6.tflite', '--batches=6', '--fast_comp=1'])),
  () => add('Tensor API -> ML Drift', authored(['--backend=mldrift', '--batches=2,3,4,5,6,7', '--wgsl_comp=1', '--tgemm=1'])),
];
// The deck's 42.0 ms came from this model: seven slots, one unused.
if (has('public/models/sam2_chain_384_b7.tflite')) {
  runs.splice(2, 0, () => add('Tensor API -> LiteRT.js · seven slots',
                              authored(['--model=sam2_chain_384_b7.tflite', '--batches=7', '--fast_comp=1'])));
}
for (let i = 0; i < rounds; ++i) {
  console.log(`round ${i + 1}/${rounds}`);
  for (const run of i % 2 ? [...runs].reverse() : runs) run();
}

const median = (a) => { const s = [...a].sort((x, y) => x - y), h = s.length >> 1; return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2; };
const best = median(samples['Tensor API -> ML Drift']);
console.log('\nSAM 2.1 Hiera-Tiny 384 px · 6 objects · 2 memory frames · fp16 · Chrome WebGPU');
console.table(Object.fromEntries(Object.entries(samples).map(([k, v]) => {
  const ms = median(v);
  return [k, {median_ms: +ms.toFixed(1), fps: +(1000 / ms).toFixed(1), 'ML Drift is faster by': `${(ms / best).toFixed(2)}x`, rounds: v.join(' / ')}];
})));
const out = resolve(app, 'captures');
mkdirSync(out, {recursive: true});
writeFileSync(resolve(out, 'sam2_all.json'), JSON.stringify({date: new Date().toISOString(), rounds, samples}, null, 1));
console.log(`wrote ${resolve(out, 'sam2_all.json')}`);
