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

// JS side of the LiteRT runtime in litert_js_runtime.cc: compiles and runs
// .tflite signatures with LiteRT.js on its WebGPU device and manages the
// WebGPU buffers that back LiteRT tensor buffers.
//
// The embedding page passes the LiteRT.js module in the module factory
// options: createSam2Chain({litert: {core, precision?}}), after
// core.loadLiteRt(...). The WebGPU device is LiteRT.js's own (created by its
// first WebGPU compile), so tensors are shared with it without copies.

addToLibrary({
  // Module.lrt.buffers maps the ids the C++ side hands out (frameBuffer(),
  // outputBuffer()) to GPUBuffers, for zero-copy frame upload and display.
  $lrt__postset: "Module['lrt'] = lrt;",
  $lrt: {
    models: new Map(),
    buffers: new Map(),
    ownedTensors: new Map(),  // bufId -> core.Tensor (zero-copy owned output)
    tensors: new Map(),  // bufId -> Map(shapeKey -> core.Tensor)
    next: 1,
    staging: new Map(),  // size -> MAP_READ buffer
    prof: {mode: null, records: []},  // see lrtjs_run
    releaseBacking(id) {
      const byShape = lrt.tensors.get(id);
      if (byShape) {
        for (const t of byShape.values()) t.delete();
        lrt.tensors.delete(id);
      }
      const owned = lrt.ownedTensors.get(id);
      if (owned) {
        owned.delete();
        lrt.ownedTensors.delete(id);
      } else {
        lrt.buffers.get(id)?.destroy();
      }
    },
    ctx() {
      const l = Module['litert'];
      if (!l || !l.core) throw new Error('litert-js: Module.litert = {core} not set');
      const device = l.core.getWebGpuDevice();
      return {core: l.core, device, precision: l.precision ?? 'fp16'};
    },
  },

  lrtjs_compile__deps: ['$lrt'],
  lrtjs_compile__async: true,
  lrtjs_compile: async function(bytesPtr, size, gpu) {
    try {
      const {core, precision} = lrt.ctx();
      const bytes = HEAPU8.slice(bytesPtr, bytesPtr + size);
      const model = await core.loadAndCompile(bytes, gpu
        ? {accelerator: 'webgpu', gpuOptions: {precision}} : {accelerator: 'wasm'});
      const details = {};
      for (const [key, sig] of Object.entries(model.signatures)) {
        details[key] = Object.fromEntries(sig.getInputDetails().map((d) => [
          d.name,
          {shape: Array.from(d.shape), dtype: d.dtype, shapeKey: `${d.dtype}:${d.shape.join('x')}`},
        ]));
      }
      const id = lrt.next++;
      lrt.models.set(id, {model, details});
      return id;
    } catch (e) {
      console.error('litert-js compile:', e);
      return -1;
    }
  },

  lrtjs_destroy_model__deps: ['$lrt'],
  lrtjs_destroy_model: function(id) {
    lrt.models.get(id)?.model.delete();
    lrt.models.delete(id);
  },

  lrtjs_fully_accelerated__deps: ['$lrt'],
  lrtjs_fully_accelerated: function(id) {
    return lrt.models.get(id)?.model.isFullyAccelerated ? 1 : 0;
  },

  lrtjs_run__deps: ['$lrt'],
  lrtjs_run__async: true,
  lrtjs_run: async function(id, sigPtr, inNamesPtr, inIdsPtr, nIn, outNamesPtr, outIdsPtr, outBytesPtr, nOut) {
    const {core, device} = lrt.ctx();
    const entry = lrt.models.get(id);
    const key = UTF8ToString(sigPtr);
    const inNames = UTF8ToString(inNamesPtr).split(',');
    const outNames = UTF8ToString(outNamesPtr).split(',');
    const inputs = {};
    let out = null;
    const claimed = new Set();
    // Profiling (Module.lrt.prof.mode, set by the page): 'cpu' records how
    // long run() takes to return; 'gpu' also waits for the GPU after each
    // signature (serializes the queue, so only use it to split the time).
    const prof = lrt.prof;
    const p0 = prof.mode ? performance.now() : 0;
    try {
      const details = entry.details[key];
      const inputIds = new Set();
      for (let i = 0; i < nIn; i++) {
        const name = inNames[i];
        const d = details[name];
        const bufId = HEAP32[(inIdsPtr >> 2) + i];
        inputIds.add(bufId);
        let byShape = lrt.tensors.get(bufId);
        if (!byShape) {
          byShape = new Map();
          lrt.tensors.set(bufId, byShape);
        }
        let t = byShape.get(d.shapeKey);
        if (!t) {
          t = new core.Tensor(lrt.buffers.get(bufId), d.shape, d.dtype);
          byShape.set(d.shapeKey, t);
        }
        inputs[name] = t;
      }
      out = await entry.model.run(key, inputs);
      const p1 = prof.mode ? performance.now() : 0;
      // Zero-copy output ownership transfer: rebind each chain output bufId
      // directly to the GPUBuffer inside LiteRT.js's output core.Tensor and
      // release the previous backing buffer. Falls back to copyBufferToBuffer
      // only if an output aliases an input buffer or cannot be transferred.
      let enc = null;
      let copied = 0;
      for (let i = 0; i < nOut; i++) {
        const outName = outNames[i];
        const outId = HEAP32[(outIdsPtr >> 2) + i];
        const bytes = HEAP32[(outBytesPtr >> 2) + i];
        const outTensor = out[outName];
        const gpuBuf = outTensor?.toGpuBuffer?.();
        const canTransfer = gpuBuf && !inputIds.has(outId) &&
            gpuBuf.size >= bytes &&
            (gpuBuf.usage & GPUBufferUsage.STORAGE) !== 0 &&
            (gpuBuf.usage & GPUBufferUsage.COPY_SRC) !== 0;
        if (canTransfer) {
          lrt.releaseBacking(outId);
          lrt.buffers.set(outId, gpuBuf);
          lrt.ownedTensors.set(outId, outTensor);
          claimed.add(outName);
        } else {
          if (!enc) enc = device.createCommandEncoder();
          let dst = lrt.buffers.get(outId);
          const aligned = Math.max(4, Math.ceil(bytes / 4) * 4);
          if (!dst || (dst.usage & GPUBufferUsage.COPY_DST) === 0 || dst.size < aligned) {
            lrt.releaseBacking(outId);
            dst = device.createBuffer({
              size: aligned,
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            });
            lrt.buffers.set(outId, dst);
          }
          enc.copyBufferToBuffer(gpuBuf, 0, dst, 0, bytes);
          copied++;
        }
      }
      if (enc) device.queue.submit([enc.finish()]);
      if (prof.mode) {
        const p2 = performance.now();
        let gpu = NaN;
        if (prof.mode === 'gpu') {
          await device.queue.onSubmittedWorkDone();
          gpu = performance.now() - p0;
        }
        prof.records.push({key, run: p1 - p0, copy: p2 - p1, copied, gpu});
      }
      return 1;
    } catch (e) {
      console.error(`litert-js run ${key}:`, e);
      return 0;
    } finally {
      if (out) {
        for (const [name, t] of Object.entries(out)) {
          if (!claimed.has(name)) t.delete();
        }
      }
    }
  },

  lrtjs_create_buffer__deps: ['$lrt'],
  lrtjs_create_buffer: function(bytes) {
    const {device} = lrt.ctx();
    const buf = device.createBuffer({
      size: Math.max(4, Math.ceil(bytes / 4) * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const id = lrt.next++;
    lrt.buffers.set(id, buf);
    return id;
  },

  lrtjs_destroy_buffer__deps: ['$lrt'],
  lrtjs_destroy_buffer: function(id) {
    lrt.releaseBacking(id);
    lrt.buffers.delete(id);
  },

  lrtjs_write__deps: ['$lrt'],
  lrtjs_write: function(id, src, bytes) {
    const {device} = lrt.ctx();
    const aligned = Math.ceil(bytes / 4) * 4;
    let buf = lrt.buffers.get(id);
    if (!buf || (buf.usage & GPUBufferUsage.COPY_DST) === 0 || buf.size < aligned) {
      lrt.releaseBacking(id);
      buf = device.createBuffer({
        size: Math.max(4, aligned),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      lrt.buffers.set(id, buf);
    }
    device.queue.writeBuffer(buf, 0, HEAPU8.buffer, src, aligned);
  },

  lrtjs_read__deps: ['$lrt'],
  lrtjs_read__async: true,
  lrtjs_read: async function(id, dst, bytes) {
    const {device} = lrt.ctx();
    const size = Math.ceil(bytes / 4) * 4;
    let staging = lrt.staging.get(size);
    if (!staging || staging.mapState !== 'unmapped') {
      staging = device.createBuffer({size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
      lrt.staging.set(size, staging);
    }
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(lrt.buffers.get(id), 0, staging, 0, size);
    device.queue.submit([enc.finish()]);
    try {
      await staging.mapAsync(GPUMapMode.READ);
      HEAPU8.set(new Uint8Array(staging.getMappedRange(0, size), 0, bytes), dst);
      staging.unmap();
      return 1;
    } catch (e) {
      console.error('litert-js read:', e);
      return 0;
    }
  },

  lrtjs_read_many__deps: ['$lrt'],
  lrtjs_read_many__async: true,
  lrtjs_read_many: async function(idsPtr, bytesPtr, count, dst) {
    const {device} = lrt.ctx();
    let totalSize = 0;
    const items = [];
    for (let i = 0; i < count; i++) {
      const id = HEAP32[(idsPtr >> 2) + i];
      const bytes = HEAP32[(bytesPtr >> 2) + i];
      const size = Math.ceil(bytes / 4) * 4;
      items.push({id, bytes, size, srcOffset: totalSize});
      totalSize += size;
    }
    let staging = lrt.staging.get(totalSize);
    if (!staging || staging.mapState !== 'unmapped') {
      staging = device.createBuffer({
        size: Math.max(4, totalSize),
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      lrt.staging.set(totalSize, staging);
    }
    const enc = device.createCommandEncoder();
    for (const it of items) {
      enc.copyBufferToBuffer(lrt.buffers.get(it.id), 0, staging, it.srcOffset, it.size);
    }
    device.queue.submit([enc.finish()]);
    try {
      await staging.mapAsync(GPUMapMode.READ);
      const range = staging.getMappedRange(0, totalSize);
      let dstOffset = dst;
      for (const it of items) {
        HEAPU8.set(new Uint8Array(range, it.srcOffset, it.bytes), dstOffset);
        dstOffset += it.bytes;
      }
      staging.unmap();
      return 1;
    } catch (e) {
      console.error('litert-js read_many:', e);
      return 0;
    }
  },
});
