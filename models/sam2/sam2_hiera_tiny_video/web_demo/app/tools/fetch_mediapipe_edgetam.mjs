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

// Downloads the public MediaPipe EdgeTAM bundle (Apache-2.0) from
// https://huggingface.co/litert-community/MediaPipe-MaskTracker-EdgeTAM, checks its SHA-256 and
// unpacks the three GPU graphs and the constant inputs that converted_bench.ts needs.
//
//   node tools/fetch_mediapipe_edgetam.mjs [--file=/path/to/edgetam_S512_m2_fp16.task]

import {createHash} from 'node:crypto';
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';

// Pinned by checksum, so that a later upload can't silently change the benchmark.
const FILE = 'edgetam_S512_m2_fp16.task';
const SHA256 = '7db57811cc546e85f6437bf84f99b32ed9d01da563e202fd9148124246aa8c5e';
const URL_ = `https://huggingface.co/litert-community/MediaPipe-MaskTracker-EdgeTAM/resolve/main/${FILE}`;

const app = resolve(import.meta.dirname, '..');
const out = resolve(app, 'public/models/converted/edgetam_mediapipe_512');
const local = process.argv.find((a) => a.startsWith('--file='))?.slice(7);
const sha = (b) => createHash('sha256').update(b).digest('hex');

async function load() {
  const cached = resolve(out, FILE);
  if (!local && existsSync(cached) && sha(readFileSync(cached)) === SHA256) return readFileSync(cached);
  let b;
  if (local) {
    b = readFileSync(local);
  } else {
    console.log(`downloading ${URL_}`);
    const r = await fetch(URL_);
    if (!r.ok) throw new Error(`download failed: HTTP ${r.status}`);
    b = Buffer.from(await r.arrayBuffer());
  }
  if (sha(b) !== SHA256) throw new Error(`${FILE}: SHA-256 is ${sha(b)}, expected ${SHA256}`);
  mkdirSync(out, {recursive: true});
  writeFileSync(cached, b);
  return b;
}

/** Entries of a zip whose members are stored uncompressed (MediaPipe .task bundles are). */
function unzipStored(b) {
  let e = b.length - 22;
  while (e >= 0 && b.readUInt32LE(e) !== 0x06054b50) --e;
  if (e < 0) throw new Error('not a zip file');
  const files = {};
  for (let i = 0, p = b.readUInt32LE(e + 16); i < b.readUInt16LE(e + 10); ++i) {
    if (b.readUInt16LE(p + 10) !== 0) throw new Error('compressed zip member');
    const size = b.readUInt32LE(p + 24), n = b.readUInt16LE(p + 28), at = b.readUInt32LE(p + 42);
    const start = at + 30 + b.readUInt16LE(at + 26) + b.readUInt16LE(at + 28);
    files[b.toString('utf8', p + 46, p + 46 + n)] = b.subarray(start, start + size);
    p += 46 + n + b.readUInt16LE(p + 30) + b.readUInt16LE(p + 32);
  }
  return files;
}

/** Minimal protobuf wire-format reader: [field number, value] pairs. */
function fields(b) {
  const res = [];
  let i = 0;
  const varint = () => {
    let r = 0, m = 1;
    for (;;) {
      const c = b[i++];
      r += (c & 127) * m;
      m *= 128;
      if (c < 128) return r;
    }
  };
  while (i < b.length) {
    const t = varint(), f = Math.floor(t / 8), w = t % 8;
    if (w === 0) res.push([f, varint()]);
    else if (w === 1) { res.push([f, Number(b.readBigUInt64LE(i))]); i += 8; }
    else if (w === 2) { const n = varint(); res.push([f, b.subarray(i, i + n)]); i += n; }
    else throw new Error(`unexpected wire type ${w}`);
  }
  return res;
}

/** .xpak: "XPAK", uint32 header size, header proto {2: metadata, 3: {name, {offset, size}}}. */
function unpackXpak(b) {
  if (b.toString('latin1', 0, 4) !== 'XPAK') throw new Error('not an XPAK package');
  const files = {};
  for (const [f, v] of fields(b.subarray(8, 8 + b.readUInt32LE(4)))) {
    if (f !== 3) continue;
    const d = Object.fromEntries(fields(v)), at = Object.fromEntries(fields(d[2]));
    files[d[1].toString()] = b.subarray(at[1] ?? 0, (at[1] ?? 0) + at[2]);
  }
  return files;
}

/** Float payload (field 4) of a serialized constant tensor. */
function constant(b) {
  const raw = Buffer.from(Object.fromEntries(fields(b))[4]);
  return new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
}

/** SAM 2's sine position encoding, [G*G, D]: D/2 channels for y, then D/2 for x. */
function sine(G, D) {
  const half = D / 2, a = new Float32Array(G * G * D);
  for (let y = 0; y < G; ++y) for (let x = 0; x < G; ++x) for (let k = 0; k < half; ++k) {
    const w = 10000 ** (2 * Math.floor(k / 2) / half), fn = k % 2 ? Math.cos : Math.sin;
    a[(y * G + x) * D + k] = fn((y + 1) / (G + 1e-6) * 2 * Math.PI / w);
    a[(y * G + x) * D + half + k] = fn((x + 1) / (G + 1e-6) * 2 * Math.PI / w);
  }
  return a;
}

const files = unpackXpak(unzipStored(await load())['mask_tracker.xpak']);
const S = 512, G = S / 16, MD = 64, T = G * G + 16 * 4;   // one block of image tokens + 16 pointers
const repeat = (a, n) => { const r = new Float32Array(a.length * n); for (let i = 0; i < n; ++i) r.set(a, i * a.length); return r; };
const tpos = constant(files['maskmem_tpos_enc.pb']);
const mpos = new Float32Array(T * MD);                    // zeros for the object pointers
mpos.set(sine(G, MD).map((v, i) => v + tpos[i % MD]));
const write = (n, a) => writeFileSync(resolve(out, n), Buffer.from(a.buffer, a.byteOffset, a.byteLength));
for (const n of ['image_encoder', 'mask_decoder', 'memory_encoder']) {
  writeFileSync(resolve(out, `${n}.tflite`), files[`${n}.tflite`]);
}
write('vision_pos_enc.f32', constant(files['vision_pos_enc.pb']));
write('sparse_embeddings.f32', repeat(constant(files['not_a_point_embed.pb']), 8));
write('dense_embeddings.f32', repeat(constant(files['no_mask_embed.pb']), G * G));
write('memory_position_encoding.f32', mpos);
writeFileSync(resolve(out, 'report.json'), JSON.stringify({
  model: 'edgetam', io: 'edgetam_mediapipe', size: S, nmm: 2, G, IE: 0, F0: 0, F1: 0, M: S / 4,
  DEC_IN: 0, MEM_IN: 0, MEMCOND_IN: 0, slot_tokens: 512,
  mode: `public MediaPipe bundle ${FILE}`, sha256: SHA256,
  names: {encode: 'image_encoder', decode: 'mask_decoder', memorize: 'memory_encoder'},
}, null, 1));
console.log(`unpacked ${FILE} (SHA-256 verified) -> ${out}`);
