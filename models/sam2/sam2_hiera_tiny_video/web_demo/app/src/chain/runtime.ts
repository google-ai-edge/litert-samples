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

// TypeScript layer over the wasm build of the C++ SAM 2 ModelChain pipeline
// (web-tensorapi/cc + wasm/). Everything that computes — preprocess, encode,
// prompt / track steps, the memory bank, composite — is C++ Tensor API
// models chained by LiteRT's ModelChain inside the wasm module, executed on
// WebGPU through LiteRT.js. This file only loads things, moves video frames
// into the pipeline's frame tensor (a GPU copy) and forwards calls.

import * as litert from '@litertjs/core';

export type Effect = 'overlay' | 'spotlight' | 'cutout' | 'depth' | 'bokeh';
const EFFECT_ID: Record<Effect, number> = {overlay: 0, spotlight: 1, cutout: 2, depth: 3, bokeh: 4};
/** Effects drawn by composite_depth (need the Depth Anything model). */
export const DEPTH_EFFECTS: readonly Effect[] = ['depth', 'bokeh'];

export interface ChainClick {
  x: number;  // model space (S x S)
  y: number;
  label: 0 | 1 | 2 | 3;  // 1 / 0 positive / negative click; 2 / 3 box top-left / bottom-right
}

export interface ChainOptions {
  /** 'litert' (default, LiteRT.js + .tflite) or 'mldrift' (direct Tensor API -> ML Drift WebGPU, zero .tflite). */
  backend?: 'litert' | 'mldrift';
  /** SAM 2 model authored by the C++ Tensor API (native build). */
  modelUrl: string;
  hostConstsUrl: string;
  /** Instead of modelUrl: author the SAM 2 model in the browser from these weights (always used by 'mldrift'). */
  weightsUrl?: string;
  /** Depth Anything V2 model (da2_main) reading the same pixels; optional. */
  depthModelUrl?: string;
  /** Direct ML Drift Depth Anything V2 .safetensors weights + patch grid (14 | 19 | 27). */
  depthWeightsUrl?: string;
  depthGrid?: number;
  imageSize?: number;
  litertWasm: string;  // LiteRT.js runtime files
  chainWasm: string;   // sam2_chain.mjs / sam2_mldrift.mjs
  nmm: 1 | 2 | 7;
  /** Which track{n} / trackb{B}_{n} memory sizes to build in direct ML Drift mode (default: [nmm]). */
  trackNmms?: number[];
  /** Max prompt clicks in direct ML Drift mode (default: 4). */
  maxClicks?: number;
  precision?: 'fp16' | 'fp32';
  /** Per-model precision overrides (default: precision). SAM 2 fp32 + depth fp16 is the real-time setup. */
  depthPrecision?: 'fp16' | 'fp32';
  /**
   * Real-time analysis: trackb{B} batch sizes in the model (sam2_stream_*.tflite has 2..6). All
   * objects then step in ONE graph run; composite=false skips the display composite and results
   * are read with pack() + readPacked() (one readback per frame).
   */
  trackBatches?: number[];
  composite?: boolean;
  /** Pack(t) layout: relation features computed on the GPU (Tensor API graph), and whether the mask /
   * depth maps are still read back (default: true unless packFeats). */
  packFeats?: boolean;
  packMaps?: boolean;
  /** Compute composite SDF at min(H, 2*mg) x min(W, 2*mg) for faster display rendering. */
  fastComposite?: boolean;
  /** Optional downsampled grid for GPU RelFeatures (0 = full mg; e.g. 48). */
  relGrid?: number;
  /**
   * Pack(t) also matches the frame against the previous one on the GPU: + 169 NCC scores (shifts
   * -6..6 thumbnail px in y, x) at the end of the pack; live/main.ts camShift() takes the peak.
   */
  packCamera?: boolean;
  /** Optional GPU device hint for ML Drift WebGPU tuning (e.g. 'apple m4 pro'). */
  gpuHint?: string;
  /** Tiled GEMM mode (0=off, 1=all, 2=no_conv1x1, 3=no_res_fusion, 4=encode_only, 5=track_only). */
  tiledGemmMode?: number;
  /** Keep downloads in the Cache API (default true; see fetchBytes). */
  cache?: boolean;
  onProgress?: (msg: string, frac?: number) => void;
}

interface Sam2ChainNative {
  initWebGpu?(device: GPUDevice, vendor: string, arch: string, deviceName: string, description: string, fp16: boolean): boolean;
  isFp16?(): boolean;
  isDirectMlDrift?(): boolean;
  initFromWeights?(weights: string, size: number, consts: string, nmm: number,
                   batches: number[], nmms: number[], maxClicks: number, fp16: boolean): Promise<boolean>;
  setDepthFromWeights?(weights: string, grid: number, fp16: boolean): Promise<boolean>;
  setTiledGemmMode?(mode: number): void;
  setProfileMode?(mode: string): void;
  takeProfiles?(): RunProfile[];
  takeOpProfiles?(): SigOpProfile[];
  flush?(): void;
  buildSam2Model?(weights: string, size: number, consts: string, out: string): boolean;
  init?(model: string, consts: string, nmm: number): Promise<boolean>;
  setPipelineOptions?(batches: number[], composite: boolean, packMaps: boolean, packFeats: boolean): void;
  setFastOptions?(fastComposite: boolean, relGrid: number): void;
  setPackCamera?(on: boolean): void;
  encodeWithDepth?(t: number, withDepth: boolean): Promise<boolean>;
  pack?(t: number): Promise<boolean>;
  packedFloats?(): number;
  packedBuffer?(): number;
  packedDepthFrame?(): number;
  readPacked?(): Promise<Float32Array | null>;
  reset?(): void;
  setDepthModel?(model: string): Promise<boolean>;
  depthSize?(): number;
  readDepth?(t: number): Promise<Float32Array | null>;
  imageSize(): number;
  setMemorySize(nmm: number): void;
  setResultRetention(frames: number): void;
  setEffect(effect: number, stroke: number): void;
  clearObject(object: number): void;
  condFrame(object: number): number;
  setGeometry(width: number, height: number): Promise<boolean>;
  frameStride(): number;
  frameBuffer(): number;
  outputBuffer(): number;
  maskBuffer?(object: number, t: number): number;
  encode(t: number): Promise<boolean>;
  prompt(object: number, t: number, clicks: ChainClick[]): Promise<boolean>;
  track(t: number): Promise<boolean>;
  composite(t: number): Promise<boolean>;
  trackedObjects(t: number): number[];
  hasResult(object: number, t: number): boolean;
  readMask(object: number, t: number): Promise<Float32Array | null>;
  readMasks(objects: number[], t: number): Promise<Array<Float32Array | null>>;
  readScores(object: number, t: number): Promise<Float32Array | null>;
  readPixels(): Promise<Float32Array | null>;
  readOutput(): Promise<Float32Array | null>;
  times(): {encode: number; step: number; composite: number; depth?: number};
  lastError(): string;
}

interface ChainModule {
  Sam2Chain: new () => Sam2ChainNative;
  FS: {writeFile(path: string, data: Uint8Array): void; unlink(path: string): void};
  lrt?: {buffers: Map<number, GPUBuffer>; prof: {mode: ProfileMode; records: RunProfile[]};
         ctx(): {device: GPUDevice}};
  WebGPU?: {getJsObject(id: number): GPUBuffer};
  maxObjects?(): number;
}

/** 'cpu': time for each run() to return; 'gpu': wait after each run; 'ops': per-op WebGPU timestamps. */
export type ProfileMode = 'cpu' | 'gpu' | 'ops' | null;
export interface SigOpProfile {
  sig: string;
  totalMs: number;
  byOp: Array<{name: string; count: number; ms: number}>;
  topNodes: Array<{idx: number; name: string; ms: number}>;
}
export interface RunProfile {
  key: string;   // signature
  run: number;   // ms until LiteRT.js run() returned
  copy: number;  // ms to queue the output copies (0 when zero-copy transferred)
  copied?: number;  // number of outputs that fell back to copyBufferToBuffer
  gpu: number;   // 'gpu' mode: ms until the GPU finished this run (NaN otherwise)
}

async function readBody(res: Response, onProgress?: (f: number) => void): Promise<Uint8Array<ArrayBuffer>> {
  const total = res.headers.get('content-encoding') ? 0 : Number(res.headers.get('content-length') ?? 0);
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const out = new Uint8Array(total);
  const reader = res.body.getReader();
  let n = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    out.set(value, n);
    n += value.length;
    onProgress?.(n / total);
  }
  return out;
}

// Downloads (models are 100-200 MB) are kept with the Cache API. A cached
// copy is used when a HEAD request says the file is unchanged (ETag,
// Last-Modified and size), or when the server can't be reached.
const CACHE_NAME = 'sam2-tensorapi-models-v1';
const VERSION_HEADERS = ['etag', 'last-modified', 'content-length'];
const SRC = 'x-src-';  // server's version headers, as stored with the cached copy

async function fetchBytes(url: string, onProgress?: (f: number) => void,
                          useCache = true): Promise<Uint8Array<ArrayBuffer>> {
  const cache = useCache && 'caches' in self ? await caches.open(CACHE_NAME).catch(() => null) : null;
  const cached = await cache?.match(url);
  if (cache && cached) {
    const head = await fetch(url, {method: 'HEAD', cache: 'no-store'}).catch(() => null);
    const same = !head?.ok ||
        VERSION_HEADERS.every((h) => (head.headers.get(h) ?? '') === (cached.headers.get(SRC + h) ?? ''));
    if (same) return readBody(cached, onProgress);
  }
  const res = await fetch(url, {cache: 'no-store'});
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  // A dev server answers a missing file with its index page (200, text/html).
  if (res.headers.get('content-type')?.startsWith('text/html')) {
    throw new Error(`${url} not found (the server returned an HTML page); see tools/build_models.sh`);
  }
  const bytes = await readBody(res, onProgress);
  if (cache) {
    const headers = new Headers({'content-length': String(bytes.byteLength)});
    for (const h of VERSION_HEADERS) headers.set(SRC + h, res.headers.get(h) ?? '');
    // Not awaited: storing 100+ MB shouldn't delay the start. Quota errors are harmless.
    cache.put(url, new Response(bytes, {headers})).catch((e) => console.warn(`cache ${url}:`, e));
  }
  return bytes;
}

/** Deletes every cached download (see fetchBytes). */
export async function clearModelCache(): Promise<boolean> {
  return 'caches' in self ? caches.delete(CACHE_NAME) : false;
}

// LiteRT.js's Winograd 3x3 convolution kernels (f32 compute) declare their
// transform tables as `array<f16, N>(...)` without enabling f16, so those
// pipelines fail to compile and the convolution silently writes nothing (hit
// by Depth Anything's DPT neck/head; SAM 2 has no such convolutions). In a
// shader that uses f16 without `enable f16;`, retype f16 as f32 (the tables
// are then the exact f32 values the kernel computes with).
function patchWinogradF16Tables() {
  const proto = (globalThis as {GPUDevice?: {prototype: GPUDevice}}).GPUDevice?.prototype;
  if (!proto || (proto as unknown as {__f16Patched?: boolean}).__f16Patched) return;
  const create = proto.createShaderModule;
  proto.createShaderModule = function(this: GPUDevice, desc: GPUShaderModuleDescriptor) {
    const code = desc.code;
    if (/\bf16\b/.test(code) && !/^\s*enable\s+f16\s*;/m.test(code)) {
      desc = {...desc, code: code.replace(/\bf16\b/g, 'f32')
          .replace(/(\d(?:\.\d*)?(?:[eE][+-]?\d+)?)h\b/g, '$1f')};
    }
    return create.call(this, desc);
  };
  (proto as unknown as {__f16Patched?: boolean}).__f16Patched = true;
}

let liteRtLoaded: Promise<unknown> | null = null;

// Hardware RGBA8 -> padded FP32 [H, stride, 4] unpack on GPU. Keeps upload
// texture in rgba8unorm (4 B/px instead of 16 B/px rgba32float -> 4x less
// upload bandwidth and VRAM) while preserving the exact [0, 1] FP32 frame
// buffer layout expected by preprocess and composite.
const UNPACK_RGBA8_WGSL = /* wgsl */ `
struct Dims { w: u32, h: u32, stride: u32, pad: u32 };
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(2) var<uniform> dims: Dims;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= dims.w || gid.y >= dims.h) { return; }
  dst[gid.y * dims.stride + gid.x] = textureLoad(src, vec2u(gid.x, gid.y), 0);
}`;

const UNPACK_RGBA8_F16_WGSL = /* wgsl */ `
enable f16;
struct Dims { w: u32, h: u32, stride: u32, pad: u32 };
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f16>>;
@group(0) @binding(2) var<uniform> dims: Dims;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= dims.w || gid.y >= dims.h) { return; }
  dst[gid.y * dims.stride + gid.x] = vec4<f16>(textureLoad(src, vec2u(gid.x, gid.y), 0));
}`;

let f16Table: Float32Array | null = null;
function getF16Table(): Float32Array {
  if (!f16Table) {
    f16Table = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = (h & 0x8000) ? -1 : 1;
      const e = (h >> 10) & 0x1f;
      const m = h & 0x03ff;
      if (e === 0) f16Table[h] = s * (m / 1024) * 6.103515625e-5;
      else if (e === 31) f16Table[h] = m ? NaN : s * Infinity;
      else f16Table[h] = s * (1 + m / 1024) * Math.pow(2, e - 15);
    }
  }
  return f16Table;
}

let directWebGpu: Promise<{device: GPUDevice; info: GPUAdapterInfo}> | null = null;
async function getDirectWebGpu(): Promise<{device: GPUDevice; info: GPUAdapterInfo}> {
  if (!directWebGpu) {
    directWebGpu = (async () => {
      const adapter = await navigator.gpu.requestAdapter({powerPreference: 'high-performance'});
      if (!adapter) throw new Error('No WebGPU adapter found');
      const requiredFeatures: GPUFeatureName[] = [];
      for (const f of ['shader-f16', 'subgroups', 'timestamp-query'] as GPUFeatureName[]) {
        if (adapter.features.has(f)) requiredFeatures.push(f);
      }
      const lim = adapter.limits;
      const requiredLimits: Record<string, number> = {
        maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
        maxBufferSize: lim.maxBufferSize,
        maxComputeInvocationsPerWorkgroup: lim.maxComputeInvocationsPerWorkgroup,
        maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
      };
      const device = await adapter.requestDevice({requiredFeatures, requiredLimits});
      return {device, info: adapter.info};
    })();
  }
  return directWebGpu;
}

export class ChainRuntime {
  width = 0;
  height = 0;
  private uploadTex: GPUTexture | null = null;
  private unpackPipe: GPUComputePipeline | null = null;
  private unpackUniform: GPUBuffer | null = null;
  private unpackBind: {buf: GPUBuffer; tex: GPUTexture; group: GPUBindGroup} | null = null;
  private directProfMode: ProfileMode = null;

  private constructor(private readonly mod: ChainModule, private readonly chain: Sam2ChainNative,
                      readonly buildMs: number,
                      private readonly directDevice: GPUDevice | null = null) {}

  static async create(o: ChainOptions): Promise<ChainRuntime> {
    if (!('gpu' in navigator)) throw new Error('WebGPU is not available in this browser');
    if (o.backend === 'mldrift') {
      return ChainRuntime.createDirectMlDrift(o);
    }
    o.onProgress?.('Loading LiteRT.js');
    patchWinogradF16Tables();
    liteRtLoaded ??= litert.loadLiteRt(o.litertWasm);
    await liteRtLoaded;
    o.onProgress?.('Loading the C++ pipeline (wasm)');
    const factory = (await import(/* @vite-ignore */ `${o.chainWasm}sam2_chain.mjs`)).default;
    const mod: ChainModule = await factory({
      litert: {core: litert, precision: o.precision ?? 'fp16'},
      locateFile: (p: string) => `${o.chainWasm}${p}`,
    });
    const chain = new mod.Sam2Chain();
    if (o.trackBatches || o.composite === false || o.packFeats) {
      if (!chain.setPipelineOptions) throw new Error('this wasm build has no real-time options; rebuild wasm/');
      chain.setPipelineOptions(o.trackBatches ?? [], o.composite ?? true, o.packMaps ?? !o.packFeats,
                               o.packFeats ?? false);
    }
    if ((o.fastComposite || o.relGrid) && chain.setFastOptions) {
      chain.setFastOptions(o.fastComposite ?? false, o.relGrid ?? 0);
    }
    if (o.packCamera) {
      if (!chain.setPackCamera) throw new Error('this wasm build has no GPU camera shift; rebuild wasm/');
      chain.setPackCamera(true);
    }
    // The bridge reads Module.litert.precision at each compile: set it per model.
    const lit = (mod as unknown as {litert: {precision: string}}).litert;
    const basePrecision = o.precision ?? 'fp16';
    const withPrecision = async <T>(p: string | undefined, f: () => Promise<T>) => {
      lit.precision = p ?? basePrecision;
      try { return await f(); } finally { lit.precision = basePrecision; }
    };
    mod.FS.writeFile('/host_consts.safetensors', await fetchBytes(o.hostConstsUrl, undefined, o.cache ?? true));
    let buildMs = 0;
    if (o.weightsUrl) {
      const w = await fetchBytes(o.weightsUrl, (f) => o.onProgress?.('Downloading weights', f),
                                 o.cache ?? true);
      mod.FS.writeFile('/weights.safetensors', w);
      o.onProgress?.('Building the SAM 2 model with the Tensor API (in the browser)');
      await new Promise((r) => setTimeout(r, 0));
      const t0 = performance.now();
      if (!chain.buildSam2Model!('/weights.safetensors', o.imageSize ?? 384, '/host_consts.safetensors', '/sam2.tflite')) {
        throw new Error(`building the model failed: ${chain.lastError()}`);
      }
      buildMs = performance.now() - t0;
      mod.FS.unlink('/weights.safetensors');
    } else {
      const bytes = await fetchBytes(o.modelUrl, (f) => o.onProgress?.('Loading model', f),
                                     o.cache ?? true);
      // TFLite flatbuffer file identifier: parsing anything else traps in wasm.
      if (new TextDecoder().decode(bytes.subarray(4, 8)) !== 'TFL3') {
        throw new Error(`${o.modelUrl} is not a .tflite model`);
      }
      mod.FS.writeFile('/sam2.tflite', bytes);
    }
    o.onProgress?.('Compiling for WebGPU');
    const ok = await chain.init!('/sam2.tflite', '/host_consts.safetensors', o.nmm);
    mod.FS.unlink('/sam2.tflite');
    if (!ok) throw new Error(`pipeline init failed: ${chain.lastError()}`);
    if (o.depthModelUrl && chain.setDepthModel) {
      // Optional: a missing depth model only disables the depth effects.
      try {
        const bytes = await fetchBytes(o.depthModelUrl, (f) => o.onProgress?.('Loading depth model', f),
                                       o.cache ?? true);
        if (new TextDecoder().decode(bytes.subarray(4, 8)) !== 'TFL3') throw new Error('not a .tflite model');
        mod.FS.writeFile('/da2.tflite', bytes);
        o.onProgress?.('Compiling Depth Anything for WebGPU');
        const dok = await withPrecision(o.depthPrecision, () => chain.setDepthModel!('/da2.tflite'));
        mod.FS.unlink('/da2.tflite');
        if (!dok) throw new Error(chain.lastError());
      } catch (e) {
        console.warn(`depth model ${o.depthModelUrl} unavailable:`, e);
      }
    }
    return new ChainRuntime(mod, chain, buildMs);
  }

  /** Direct Tensor API -> ML Drift WebGPU path (zero @litertjs/core, zero .tflite). */
  private static async createDirectMlDrift(o: ChainOptions): Promise<ChainRuntime> {
    o.onProgress?.('Initializing WebGPU (Direct ML Drift)');
    const {device, info} = await getDirectWebGpu();
    o.onProgress?.('Loading Direct ML Drift WebGPU wasm');
    const factory = (await import(/* @vite-ignore */ `${o.chainWasm}sam2_mldrift.mjs`)).default;
    const mod: ChainModule = await factory({
      locateFile: (p: string) => `${o.chainWasm}${p}`,
    });
    const chain = new mod.Sam2Chain();
    const fp16 = (o.precision ?? 'fp16') === 'fp16';
    const devHint = o.gpuHint || info.device || '';
    if (!chain.initWebGpu!(device, info.vendor ?? '', info.architecture ?? '',
                           devHint, info.description ?? '', fp16)) {
      throw new Error(`ML Drift WebGPU init failed: ${chain.lastError()}`);
    }
    if (o.tiledGemmMode !== undefined && chain.setTiledGemmMode) {
      chain.setTiledGemmMode(o.tiledGemmMode);
    }
    if (o.trackBatches || o.composite === false || o.packFeats) {
      chain.setPipelineOptions!(o.trackBatches ?? [], o.composite ?? true,
                                o.packMaps ?? !o.packFeats, o.packFeats ?? false);
    }
    if ((o.fastComposite || o.relGrid) && chain.setFastOptions) {
      chain.setFastOptions(o.fastComposite ?? false, o.relGrid ?? 0);
    }
    if (o.packCamera) {
      if (!chain.setPackCamera) throw new Error('this wasm build has no GPU camera shift; rebuild wasm/');
      chain.setPackCamera(true);
    }
    mod.FS.writeFile('/host_consts.safetensors',
                     await fetchBytes(o.hostConstsUrl, undefined, o.cache ?? true));
    const weightsUrl = o.weightsUrl ?? o.modelUrl.replace(/sam2_chain_(\d+)\.tflite$/, 'sam2_tiny_$1_video.safetensors');
    const w = await fetchBytes(weightsUrl, (f) => o.onProgress?.('Loading SAM 2 weights', f),
                               o.cache ?? true);
    mod.FS.writeFile('/weights.safetensors', w);
    o.onProgress?.('Lowering Tensor API -> ML Drift WebGPU (zero .tflite)');
    const t0 = performance.now();
    const ok = await chain.initFromWeights!(
      '/weights.safetensors', o.imageSize ?? 384, '/host_consts.safetensors',
      o.nmm, o.trackBatches ?? [], o.trackNmms ?? [o.nmm], o.maxClicks ?? 4, fp16,
    );
    const buildMs = performance.now() - t0;
    mod.FS.unlink('/weights.safetensors');
    if (!ok) throw new Error(`ML Drift SAM 2 init failed: ${chain.lastError()}`);

    if (o.depthWeightsUrl && chain.setDepthFromWeights) {
      try {
        const dw = await fetchBytes(o.depthWeightsUrl,
                                    (f) => o.onProgress?.('Loading Depth Anything weights', f),
                                    o.cache ?? true);
        mod.FS.writeFile('/da2.safetensors', dw);
        o.onProgress?.('Lowering Depth Anything -> ML Drift WebGPU');
        const dok = await chain.setDepthFromWeights(
          '/da2.safetensors', o.depthGrid ?? 19, (o.depthPrecision ?? 'fp16') === 'fp16');
        mod.FS.unlink('/da2.safetensors');
        if (!dok) throw new Error(chain.lastError());
      } catch (e) {
        console.warn(`direct depth weights ${o.depthWeightsUrl} unavailable:`, e);
      }
    }
    return new ChainRuntime(mod, chain, buildMs, device);
  }

  /** Frees the C++ pipeline (its WebGPU buffers and compiled models). */
  dispose() {
    this.uploadTex?.destroy();
    this.uploadTex = null;
    this.unpackUniform?.destroy();
    this.unpackUniform = null;
    this.unpackBind = null;
    for (const b of this.maskStagingPool) b.destroy();
    this.maskStagingPool = [];
    for (const b of this.stagingPool) b.destroy();
    this.stagingPool = [];
    (this.chain as unknown as {delete(): void}).delete();
  }

  get imageSize(): number { return this.chain.imageSize(); }
  /** Side of the Depth Anything output; 0 = no depth model (depth effects off). */
  get depthSize(): number { return this.chain.depthSize?.() ?? 0; }
  readDepth(t: number) { return this.chain.readDepth?.(t) ?? Promise.resolve(null); }
  /** Object slots of this wasm build (kMaxObjects); older builds had 3. */
  get maxObjects(): number { return this.mod.maxObjects?.() ?? 3; }
  get isDirectMlDrift(): boolean { return this.directDevice !== null; }
  get isFp16(): boolean { return this.isDirectMlDrift && (this.chain.isFp16?.() ?? false); }
  get bufferLayout(): 'litert' | 'mldrift_f16' | 'mldrift_f32' {
    if (!this.isDirectMlDrift) return 'litert';
    return this.isFp16 ? 'mldrift_f16' : 'mldrift_f32';
  }
  get device(): GPUDevice { return this.directDevice ?? litert.getWebGpuDevice()!; }
  get stride(): number { return this.chain.frameStride(); }

  private gpuBuf(id: number): GPUBuffer | null {
    if (id <= 0) return null;
    if (this.isDirectMlDrift) return this.mod.WebGPU?.getJsObject(id) ?? null;
    return this.mod.lrt?.buffers.get(id) ?? null;
  }

  private check(ok: boolean, what: string) {
    if (!ok) throw new Error(`${what}: ${this.chain.lastError()}`);
  }

  /** Builds (Tensor API, in C++) and compiles the frame model for W x H frames. Clears objects. */
  async setGeometry(width: number, height: number) {
    this.check(await this.chain.setGeometry(width, height), 'setGeometry');
    this.width = width;
    this.height = height;
    this.uploadTex?.destroy();
    this.unpackBind = null;
    this.uploadTex = this.device.createTexture({
      size: [width, height], format: 'rgba8unorm',
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    if (!this.unpackPipe) {
      const module = this.device.createShaderModule({
        code: this.isFp16 ? UNPACK_RGBA8_F16_WGSL : UNPACK_RGBA8_WGSL,
      });
      this.unpackPipe = this.device.createComputePipeline({
        layout: 'auto',
        compute: {module, entryPoint: 'main'},
      });
      this.unpackUniform = this.device.createBuffer({
        size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    this.device.queue.writeBuffer(this.unpackUniform!, 0, new Uint32Array([width, height, this.stride, 0]));
  }

  get frameBuffer(): GPUBuffer { return this.gpuBuf(this.chain.frameBuffer())!; }
  get outputBuffer(): GPUBuffer { return this.gpuBuf(this.chain.outputBuffer())!; }
  get uploadTexture(): GPUTexture | null { return this.uploadTex; }
  maskBuffer(object: number, t: number): GPUBuffer | null {
    return this.gpuBuf(this.chain.maskBuffer?.(object, t) ?? 0);
  }

  /** Submits any deferred ML Drift WebGPU command buffers in a single queue.submit(). */
  flush() { this.chain.flush?.(); }

  /** Video frame -> rgba8unorm texture (4 B/px) -> GPU unpack into RGBA FP32 frame buffer. */
  uploadFrame(source: GPUCopyExternalImageSource) {
    this.flush();
    const tex = this.uploadTex!;
    const dst = this.frameBuffer;
    this.device.queue.copyExternalImageToTexture({source}, {texture: tex}, [this.width, this.height]);
    if (!this.unpackBind || this.unpackBind.buf !== dst || this.unpackBind.tex !== tex) {
      this.unpackBind = {
        buf: dst,
        tex,
        group: this.device.createBindGroup({
          layout: this.unpackPipe!.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: tex.createView()},
            {binding: 1, resource: {buffer: dst}},
            {binding: 2, resource: {buffer: this.unpackUniform!}},
          ],
        }),
      };
    }
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.unpackPipe!);
    pass.setBindGroup(0, this.unpackBind.group);
    pass.dispatchWorkgroups(Math.ceil(this.width / 16), Math.ceil(this.height / 16));
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  /** Raw RGBA floats [H, stride, 4] in [0,1] -> frame tensor (tests). */
  uploadFloats(data: Float32Array) {
    this.flush();
    this.device.queue.writeBuffer(this.frameBuffer, 0, data.buffer, data.byteOffset, data.byteLength);
  }

  async encode(t: number) { this.check(await this.chain.encode(t), `encode ${t}`); }

  // ---- real-time analysis path (ChainOptions.trackBatches / composite=false)
  /** Encode frame t; with depth, Depth Anything also runs on it (in the same chain run). */
  async encodeWithDepth(t: number, withDepth: boolean) {
    this.check(await this.chain.encodeWithDepth!(t, withDepth), `encode ${t}`);
  }
  /** GPU pack stage: masks, scores, ious (6 slots), depth -> one buffer. */
  async pack(t: number) { this.check(await this.chain.pack!(t), `pack ${t}`); }
  readPacked() { return this.chain.readPacked!(); }
  /**
   * Pipelined readback: queues the copy of the packed buffer (as it stands after pack(t)) into a
   * staging buffer and returns at once; the promise resolves when the GPU got there. Submit the
   * next frame before awaiting it, so frame t+1 computes while frame t is mapped (one frame of
   * latency, throughput = mean GPU time per frame instead of the worst frame's).
   */
  readPackedLater(floats?: number): Promise<Float32Array> {
    if (this.isDirectMlDrift) return this.readPackedLaterMlDrift(floats);
    const buf = this.packedBuffer;
    if (!buf) return Promise.reject(new Error('no packed buffer: setGeometry + pack first'));
    const size = this.packedFloats * 4;
    const device = this.device;
    let staging = this.stagingPool.find((b) => b.size === size && b.mapState === 'unmapped');
    if (!staging) {
      staging = device.createBuffer({size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
      this.stagingPool.push(staging);
    }
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(buf, 0, staging, 0, size);
    device.queue.submit([enc.finish()]);
    const s = staging;
    return s.mapAsync(GPUMapMode.READ).then(() => {
      const out = new Float32Array(s.getMappedRange().slice(0));
      s.unmap();
      return out;
    });
  }
  /**
   * Direct ML Drift pipelined readback of the packed [1, N] tensor, done in JS on the shared
   * WebGPU device. Awaiting the wasm readPacked() instead would leave a JSPI call suspended while
   * the next frame enters wasm. ML Drift stores [1, N] as BHWC (1, 1, 1, N) in DCHWBC4 slices, so
   * the raw buffer is linear with N padded to a multiple of 4, in fp16 or fp32 storage.
   * `floats` = the logical N (the caller knows the pack layout); defaults to packedFloats.
   */
  private readPackedLaterMlDrift(floats?: number): Promise<Float32Array> {
    const n = floats ?? this.packedFloats;
    const buf = this.packedBuffer;
    const fp16 = this.isFp16;
    const bytes = ((n + 3) & ~3) * (fp16 ? 2 : 4);
    if (!buf || n <= 0 || buf.size < bytes) {
      // Unknown layout: the blocking wasm readback (fine when nothing else is in flight).
      return this.readPacked().then((v) => v ?? new Float32Array(0));
    }
    this.flush();
    const device = this.device;
    let staging = this.stagingPool.find((b) => b.size === bytes && b.mapState === 'unmapped');
    if (!staging) {
      staging = device.createBuffer({size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
      this.stagingPool.push(staging);
    }
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(buf, 0, staging, 0, bytes);
    device.queue.submit([enc.finish()]);
    const s = staging;
    return s.mapAsync(GPUMapMode.READ).then(() => {
      const out = new Float32Array(n);
      try {
        const range = s.getMappedRange();
        if (fp16) {
          const lut = getF16Table();
          const src = new Uint16Array(range, 0, n);
          for (let i = 0; i < n; i++) out[i] = lut[src[i]];
        } else {
          out.set(new Float32Array(range, 0, n));
        }
      } finally {
        s.unmap();
      }
      return out;
    });
  }
  private stagingPool: GPUBuffer[] = [];
  private maskStagingPool: GPUBuffer[] = [];

  /**
   * Non-blocking pipelined mask readback: enqueues ONE CopyBufferToBuffer encoder
   * for all `objects` on frame `t` into a double-buffered MAP_READ staging buffer
   * and kicks off `mapAsync` immediately without awaiting. Submit frame `t+1`
   * before awaiting the returned promise so GPU compute never stalls on readback.
   */
  readMasksLater(objects: number[], t: number): Promise<Array<Float32Array | null>> {
    if (!this.isDirectMlDrift) {
      return this.readMasks(objects, t);
    }
    this.flush();
    const mg = this.imageSize / 4;
    const slices = Math.ceil(mg / 4);
    const elemsPerMask = slices * mg * 4;
    const isFp16 = this.isFp16;
    const rawBytes = elemsPerMask * (isFp16 ? 2 : 4);
    const alignedBytes = (rawBytes + 15) & ~15;
    const slicesToCopy: Array<{idx: number; buf: GPUBuffer; offset: number}> = [];
    let totalBytes = 0;
    for (let i = 0; i < objects.length; i++) {
      const buf = this.maskBuffer(objects[i], t);
      if (!buf) continue;
      slicesToCopy.push({idx: i, buf, offset: totalBytes});
      totalBytes += alignedBytes;
    }
    if (!slicesToCopy.length) return Promise.resolve(objects.map(() => null));

    const device = this.device;
    let staging = this.maskStagingPool.find((b) => b.size >= totalBytes && b.mapState === 'unmapped');
    if (!staging) {
      staging = device.createBuffer({
        size: totalBytes,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      this.maskStagingPool.push(staging);
    }
    const enc = device.createCommandEncoder();
    for (const sl of slicesToCopy) {
      enc.copyBufferToBuffer(sl.buf, 0, staging, sl.offset, rawBytes);
    }
    device.queue.submit([enc.finish()]);

    const sBuf = staging;
    const nOut = objects.length;
    return sBuf.mapAsync(GPUMapMode.READ, 0, totalBytes).then(() => {
      const out: Array<Float32Array | null> = new Array(nOut).fill(null);
      try {
        const range = sBuf.getMappedRange(0, totalBytes);
        if (isFp16) {
          const lut = getF16Table();
          for (const sl of slicesToCopy) {
            const src = new Uint16Array(range, sl.offset, elemsPerMask);
            const dst = new Float32Array(mg * mg);
            for (let s = 0; s < slices; s++) {
              const bx = s << 2;
              const rem = mg - bx;
              const sBase = s * mg;
              if (rem >= 4) {
                for (let y = 0; y < mg; y++) {
                  const si = (sBase + y) << 2;
                  const di = y * mg + bx;
                  dst[di] = lut[src[si]];
                  dst[di + 1] = lut[src[si + 1]];
                  dst[di + 2] = lut[src[si + 2]];
                  dst[di + 3] = lut[src[si + 3]];
                }
              } else {
                for (let y = 0; y < mg; y++) {
                  const si = (sBase + y) << 2;
                  const di = y * mg + bx;
                  for (let c = 0; c < rem; c++) dst[di + c] = lut[src[si + c]];
                }
              }
            }
            out[sl.idx] = dst;
          }
        } else {
          for (const sl of slicesToCopy) {
            const src = new Float32Array(range, sl.offset, elemsPerMask);
            const dst = new Float32Array(mg * mg);
            for (let s = 0; s < slices; s++) {
              const bx = s << 2;
              const rem = mg - bx;
              const sBase = s * mg;
              for (let y = 0; y < mg; y++) {
                const si = (sBase + y) << 2;
                const di = y * mg + bx;
                for (let c = 0; c < Math.min(4, rem); c++) dst[di + c] = src[si + c];
              }
            }
            out[sl.idx] = dst;
          }
        }
      } finally {
        try { sBuf.unmap(); } catch {}
      }
      return out;
    });
  }
  get packedFloats(): number { return this.chain.packedFloats?.() ?? 0; }
  get packedBuffer(): GPUBuffer | undefined { return this.gpuBuf(this.chain.packedBuffer?.() ?? 0) ?? undefined; }
  get packedDepthFrame(): number { return this.chain.packedDepthFrame?.() ?? -1; }
  /** Forget all objects and frames (same geometry, compiled models kept). */
  reset() { this.chain.reset?.(); }
  async prompt(object: number, t: number, clicks: ChainClick[]) {
    this.check(await this.chain.prompt(object, t, clicks), `prompt ${object}@${t}`);
  }
  async track(t: number) { this.check(await this.chain.track(t), `track ${t}`); }
  async composite(t: number) { this.check(await this.chain.composite(t), `composite ${t}`); }

  setEffect(effect: Effect, stroke: number) { this.chain.setEffect(EFFECT_ID[effect], stroke); }
  setMemorySize(nmm: 1 | 2 | 7) { this.chain.setMemorySize(nmm); }
  setResultRetention(frames: number) { this.chain.setResultRetention(frames); }
  clearObject(object: number) { this.chain.clearObject(object); }
  condFrame(object: number): number { return this.chain.condFrame(object); }
  trackedObjects(t: number): number[] { return this.chain.trackedObjects(t); }
  hasResult(object: number, t: number): boolean { return this.chain.hasResult(object, t); }
  readMask(object: number, t: number) { return this.chain.readMask(object, t); }
  readMasks(objects: number[], t: number) { return this.chain.readMasks(objects, t); }
  readScores(object: number, t: number) { return this.chain.readScores(object, t); }
  readPixels() { return this.chain.readPixels(); }
  readOutput() { return this.chain.readOutput(); }
  times() { return this.chain.times(); }

  /** Per-run profiling (LiteRT.js bridge or direct ML Drift WebGPU runtime). */
  setProfile(mode: ProfileMode) {
    if (this.isDirectMlDrift) {
      this.directProfMode = mode;
      this.chain.setProfileMode?.(mode ?? '');
      return;
    }
    this.mod.lrt!.prof.mode = mode;
    this.mod.lrt!.prof.records = [];
  }
  get profileMode(): ProfileMode {
    return this.isDirectMlDrift ? this.directProfMode : this.mod.lrt!.prof.mode;
  }
  /** Runs recorded since the last call. */
  takeProfile(): RunProfile[] {
    if (this.isDirectMlDrift) {
      return this.chain.takeProfiles?.() ?? [];
    }
    const r = this.mod.lrt!.prof.records;
    this.mod.lrt!.prof.records = [];
    return r;
  }
  takeOpProfiles(): SigOpProfile[] {
    if (this.isDirectMlDrift) {
      return this.chain.takeOpProfiles?.() ?? [];
    }
    return [];
  }
  /** Resolves when the GPU has finished all submitted work. */
  gpuIdle(): Promise<void> { return this.device.queue.onSubmittedWorkDone(); }
}
