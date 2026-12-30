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

// Converted-model baseline benchmark (headless Chrome, WebGPU).
//
//   npm run e2e:converted                                  # clean recipe, 384, 7 objects
//   npm run e2e:converted -- --dir=models/converted/raw_384
//   npm run e2e:converted -- --objects=1 --frames=30
//   npm run e2e:converted -- --dir=models/converted/clean_structured_384 --objects=6 --modes=graph_times

import {resolve} from 'node:path';
import {chromium} from 'playwright-core';
import {createServer} from 'vite';

const args = Object.fromEntries(process.argv.slice(2).map((a) => {
  const [k, v = '1'] = a.replace(/^--/, '').split('=');
  return [k, v];
}));
const q = new URLSearchParams({
  dir: args.dir ?? 'models/converted/clean_384',
  objects: args.objects ?? '7',
  frames: args.frames ?? '60',
  precision: args.precision ?? 'fp16',
  modes: args.modes ?? 'gpu_resident,host_loop',
});

const app = resolve(import.meta.dirname, '../..');
const server = await createServer({root: app, logLevel: 'error', server: {host: '127.0.0.1', port: 5182}});
await server.listen();
const browser = await chromium.launch({channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu']});
try {
  const page = await browser.newPage();
  page.on('console', (m) => { if (m.type() === 'log') console.log(`  ${m.text().split('\n')[0]}`); });
  page.on('pageerror', (e) => console.error(`  [pageerror] ${e.message}`));
  // Vite can choose another port when 5182 is already occupied.
  const origin = server.resolvedUrls?.local[0];
  if (!origin) throw new Error('Vite did not report a local benchmark URL');
  const url = new URL('converted_bench.html', origin);
  url.search = q.toString();
  console.log(`Benchmark page: ${url.href}`);
  await page.goto(url.href);
  const profile = q.get('modes').split(',').includes('graph_times');
  if (profile && !await page.evaluate(() => window.__graphTimesSupported === true)) {
    throw new Error('The loaded page lacks graph_times. Sync src/converted_bench.ts and test/e2e/bench_converted.mjs together.');
  }
  // Query the adapter on the served (secure-context) page, not about:blank.
  const adapter = await page.evaluate(async () => {
    const a = await navigator.gpu?.requestAdapter();
    return a ? `${a.info?.vendor ?? ''} (${a.info?.architecture ?? ''})` : 'no WebGPU';
  });
  console.log(`Converted baseline · adapter: ${adapter} · ${q}`);
  await page.waitForFunction(() => window.__result, null, {timeout: 30 * 60 * 1000, polling: 500});
  const r = await page.evaluate(() => window.__result);
  console.log('RESULT ' + JSON.stringify(r));
  if (r.error || r.gpuErrors) {
    process.exitCode = 1;
  } else if (profile) {
    for (const key of ['encode', 'memcond', 'decode', 'memorize']) {
      const entry = r.graph_times?.[key];
      const count = key === 'encode' ? 1 : Number(q.get('objects'));
      if (entry?.calls_per_frame !== count || !Number.isFinite(entry.median_ms_per_call) ||
          !Number.isFinite(entry.median_ms_per_frame)) {
        throw new Error(`Missing or incomplete graph_times for ${key} (expected ${count} calls/frame)`);
      }
    }
    console.table(r.graph_times);
  }
} finally {
  await browser.close();
  await server.close();
}
