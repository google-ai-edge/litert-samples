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

// Shows the pipeline's composite on screen. The composite ([1,H,W,3] fp32,
// produced in-graph by the C++ pipeline) already contains the frame, masks,
// outlines and effect; this is only a blit of that GPU buffer to a WebGPU
// canvas (no readback), plus click markers on a 2D canvas above it.

export type BufferLayout = 'litert' | 'mldrift_f16' | 'mldrift_f32';

function makeBlitShader(layout: BufferLayout): string {
  if (layout === 'litert') {
    return /* wgsl */ `
struct Size { w: u32, h: u32 };
@group(0) @binding(0) var<storage, read> rgb: array<f32>;
@group(0) @binding(1) var<uniform> size: Size;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let x = min(u32(pos.x), size.w - 1u);
  let y = min(u32(pos.y), size.h - 1u);
  let i = (y * size.w + x) * 3u;
  return vec4f(clamp(vec3f(rgb[i], rgb[i + 1u], rgb[i + 2u]), vec3f(0.0), vec3f(1.0)), 1.0);
}`;
  }
  const isF16 = layout === 'mldrift_f16';
  const hdr = isF16 ? 'enable f16;\n' : '';
  const elem = isF16 ? 'vec4<f16>' : 'vec4f';
  return /* wgsl */ `${hdr}
struct Size { w: u32, h: u32 };
@group(0) @binding(0) var<storage, read> rgb: array<${elem}>;
@group(0) @binding(1) var<uniform> size: Size;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let x = min(u32(pos.x), size.w - 1u);
  let y = min(u32(pos.y), size.h - 1u);
  let c = vec3f(rgb[y * size.w + x].rgb);
  return vec4f(clamp(c, vec3f(0.0), vec3f(1.0)), 1.0);
}`;
}

// Single-pass WGSL overlay shader: samples the uploaded rgba8unorm frame
// texture directly + bilinearly interpolates up to 8 low-res mask buffers +
// computes hardware screen-space SDF outlines via dpdx/dpdy in one render pass.
// Supports both linear f32 buffers (LiteRT.js) and ML Drift DCHWBC4 f16/f32
// buffers where low_mask [1, mg, mg] has shape5d=(b=1,h=1,w=mg,d=1,c=mg).
// Optional: a per-slot palette (0..255 RGB), outlines tinted with the slot
// colour (ringTint) and a spotlight (frame dimmed outside the spotMask slots).
const DEFAULT_PALETTE = [
  [76, 141, 255], [255, 158, 44], [62, 207, 142], [240, 82, 156],
  [170, 110, 255], [250, 204, 21], [56, 217, 232], [248, 113, 113],
];

function makeOverlayShader(layout: BufferLayout, palette: number[][] = DEFAULT_PALETTE): string {
  const isMlDrift = layout !== 'litert';
  const isF16 = layout === 'mldrift_f16';
  const hdr = isF16 ? 'enable f16;\n' : '';
  const arrType = !isMlDrift ? 'f32' : (isF16 ? 'vec4<f16>' : 'vec4f');
  const readExpr = (m: string) => !isMlDrift
    ? `return ${m}[y * p.mg + x];`
    : `return f32(${m}[(x >> 2u) * p.mg + y][x & 3u]);`;
  return /* wgsl */ `${hdr}
struct OverlayParams {
  w: u32,
  h: u32,
  mg: u32,
  activeMask: u32,
  stroke: f32,
  fill: f32,
  ring: f32,
  ringTint: f32,
  spotMask: u32,
  spotDim: f32,
  pad0: u32,
  pad1: u32,
};
@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> p: OverlayParams;
@group(0) @binding(2) var<storage, read> m0: array<${arrType}>;
@group(0) @binding(3) var<storage, read> m1: array<${arrType}>;
@group(0) @binding(4) var<storage, read> m2: array<${arrType}>;
@group(0) @binding(5) var<storage, read> m3: array<${arrType}>;
@group(0) @binding(6) var<storage, read> m4: array<${arrType}>;
@group(0) @binding(7) var<storage, read> m5: array<${arrType}>;
@group(0) @binding(8) var<storage, read> m6: array<${arrType}>;
@group(0) @binding(9) var<storage, read> m7: array<${arrType}>;

const PALETTE = array<vec3f, 8>(
${palette.slice(0, 8).map(([r, g, b]) => `  vec3f(${(r / 255).toFixed(4)}, ${(g / 255).toFixed(4)}, ${(b / 255).toFixed(4)}),`).join('\n')}
);

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(q * 2.0 - 1.0, 0.0, 1.0);
}

fn readCell(slot: u32, x: u32, y: u32) -> f32 {
  switch slot {
    case 0u: { ${readExpr('m0')} }
    case 1u: { ${readExpr('m1')} }
    case 2u: { ${readExpr('m2')} }
    case 3u: { ${readExpr('m3')} }
    case 4u: { ${readExpr('m4')} }
    case 5u: { ${readExpr('m5')} }
    case 6u: { ${readExpr('m6')} }
    default: { ${readExpr('m7')} }
  }
}

fn sampleMask(slot: u32, sx: f32, sy: f32) -> f32 {
  let maxI = f32(p.mg - 1u);
  let x0f = floor(sx);
  let y0f = floor(sy);
  let fx = sx - x0f;
  let fy = sy - y0f;
  let x0 = u32(clamp(x0f, 0.0, maxI));
  let y0 = u32(clamp(y0f, 0.0, maxI));
  let x1 = u32(clamp(x0f + 1.0, 0.0, maxI));
  let y1 = u32(clamp(y0f + 1.0, 0.0, maxI));
  let v00 = readCell(slot, x0, y0);
  let v01 = readCell(slot, x1, y0);
  let v10 = readCell(slot, x0, y1);
  let v11 = readCell(slot, x1, y1);
  return mix(mix(v00, v01, fx), mix(v10, v11, fx), fy);
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let x = min(u32(pos.x), p.w - 1u);
  let y = min(u32(pos.y), p.h - 1u);
  var cur = textureLoad(srcTex, vec2u(x, y), 0).rgb;
  let sx = pos.x * f32(p.mg) / f32(p.w) - 0.5;
  let sy = pos.y * f32(p.mg) / f32(p.h) - 0.5;
  let halfStroke = 0.5 * p.stroke + 0.5;
  if (p.spotMask != 0u) {
    var inside = 0.0;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
      if ((p.spotMask & (1u << k)) == 0u) { continue; }
      if (sampleMask(k, sx, sy) > 0.0) { inside = 1.0; }
    }
    cur = cur * mix(p.spotDim, 1.0, inside);
  }
  for (var k: u32 = 0u; k < 8u; k = k + 1u) {
    if ((p.activeMask & (1u << k)) == 0u) { continue; }
    let l = sampleMask(k, sx, sy);
    let g = max(length(vec2f(dpdx(l), dpdy(l))), 1e-4);
    let d = l / g;
    let cov = clamp(d + 0.5, 0.0, 1.0);
    let sa = p.ring * clamp(halfStroke - abs(d), 0.0, 1.0);
    let faUnder = p.fill * cov * (1.0 - sa);
    let premul = faUnder * PALETTE[k] + sa * mix(vec3f(1.0), PALETTE[k], p.ringTint);
    cur = premul + cur * (1.0 - (sa + faUnder));
  }
  return vec4f(clamp(cur, vec3f(0.0), vec3f(1.0)), 1.0);
}`;
}

export interface Marker {
  nx: number;
  ny: number;
  label: 0 | 1 | 2 | 3;  // 2 / 3: a box's top-left / bottom-right corner
  color: [number, number, number];
}

/** showOverlay options (defaults = the segment page's look). */
export interface OverlayOptions {
  fill?: number;       // interior alpha (default 0.5)
  ringTint?: number;   // 0 = white outline, 1 = slot colour (default 0)
  spotMask?: number;   // slots whose masks stay lit; the rest of the frame is dimmed (default 0 = off)
  spotDim?: number;    // brightness outside the spotlight (default 0.3)
  drawMask?: number;   // slots to draw (default: every bound mask)
}

/** A box being dragged (normalized frame coords). */
export interface DraftBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  color: [number, number, number];
}

export class GpuView {
  private readonly ctx: GPUCanvasContext;
  private readonly pipeline: GPURenderPipeline;
  private readonly uniform: GPUBuffer;
  private readonly overlayPipeline: GPURenderPipeline;
  private readonly overlayUniform: GPUBuffer;
  private readonly dummyMask: GPUBuffer;
  private width = 0;
  private height = 0;
  private bind: {buffer: GPUBuffer; group: GPUBindGroup} | null = null;

  constructor(readonly canvas: HTMLCanvasElement, readonly marks: HTMLCanvasElement,
              private readonly device: GPUDevice,
              readonly layout: BufferLayout = 'litert',
              palette?: number[][]) {
    this.ctx = canvas.getContext('webgpu')!;
    const format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({device, format, alphaMode: 'opaque'});
    const module = device.createShaderModule({code: makeBlitShader(layout)});
    this.pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {module, entryPoint: 'vs'},
      fragment: {module, entryPoint: 'fs', targets: [{format}]},
    });
    this.uniform = device.createBuffer({size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    const ovMod = device.createShaderModule({code: makeOverlayShader(layout, palette)});
    this.overlayPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {module: ovMod, entryPoint: 'vs'},
      fragment: {module: ovMod, entryPoint: 'fs', targets: [{format}]},
    });
    this.overlayUniform = device.createBuffer({size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
    this.dummyMask = device.createBuffer({size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST});
  }

  resize(width: number, height: number) {
    this.width = width;
    this.height = height;
    for (const c of [this.canvas, this.marks]) {
      c.width = width;
      c.height = height;
    }
    this.device.queue.writeBuffer(this.uniform, 0, new Uint32Array([width, height]));
  }

  /** Draws frame texture + up to 8 low-res mask buffers directly in one WGSL pass. */
  showOverlay(srcTex: GPUTexture, masks: Array<GPUBuffer | null>, mg: number, strokePx: number,
              opts: OverlayOptions = {}) {
    let activeMask = 0;
    const entries: GPUBindGroupEntry[] = [
      {binding: 0, resource: srcTex.createView()},
      {binding: 1, resource: {buffer: this.overlayUniform}},
    ];
    for (let k = 0; k < 8; k++) {
      const b = masks[k];
      if (b) activeMask |= 1 << k;
      entries.push({binding: 2 + k, resource: {buffer: b ?? this.dummyMask}});
    }
    if (opts.drawMask !== undefined) activeMask &= opts.drawMask;
    const spotMask = (opts.spotMask ?? 0) & (masks.reduce((m, b, k) => (b ? m | (1 << k) : m), 0));
    const u = new ArrayBuffer(48), u32 = new Uint32Array(u), f32 = new Float32Array(u);
    u32[0] = this.width; u32[1] = this.height; u32[2] = mg; u32[3] = activeMask;
    f32[4] = strokePx; f32[5] = opts.fill ?? 0.5; f32[6] = strokePx > 0 ? 0.95 : 0.0; f32[7] = opts.ringTint ?? 0;
    u32[8] = spotMask; f32[9] = opts.spotDim ?? 0.3;
    this.device.queue.writeBuffer(this.overlayUniform, 0, u);
    const group = this.device.createBindGroup({
      layout: this.overlayPipeline.getBindGroupLayout(0),
      entries,
    });
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({colorAttachments: [{
      view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store',
      clearValue: {r: 0, g: 0, b: 0, a: 1}}]});
    pass.setPipeline(this.overlayPipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  /** Draws the composite buffer ([H, W, 3] fp32). */
  show(rgb: GPUBuffer) {
    if (this.bind?.buffer !== rgb) {
      this.bind = {buffer: rgb, group: this.device.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [{binding: 0, resource: {buffer: rgb}}, {binding: 1, resource: {buffer: this.uniform}}],
      })};
    }
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({colorAttachments: [{
      view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store',
      clearValue: {r: 0, g: 0, b: 0, a: 1}}]});
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bind.group);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  /**
   * Prompt markers: positive click = object colour with "+", negative = red
   * with "−", a box = its outline in the object colour; `draft` is a box being
   * dragged.
   */
  drawMarkers(markers: Marker[], draft?: DraftBox) {
    const g = this.marks.getContext('2d')!;
    const {width: W, height: H} = this.marks;
    g.clearRect(0, 0, W, H);
    const s = Math.max(W / 960, 0.6);
    const rect = (x0: number, y0: number, x1: number, y1: number, color: [number, number, number], dashed: boolean) => {
      g.save();
      g.lineWidth = 2.5 * s;
      g.setLineDash(dashed ? [8 * s, 6 * s] : []);
      g.strokeStyle = 'rgba(0,0,0,0.55)';
      g.strokeRect(x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H);
      g.lineWidth = 1.5 * s;
      g.strokeStyle = `rgb(${color.join(',')})`;
      g.strokeRect(x0 * W, y0 * H, (x1 - x0) * W, (y1 - y0) * H);
      g.restore();
    };
    for (const m of markers) {
      if (m.label === 2) {
        const br = markers.find((b) => b.label === 3 && b.color === m.color);
        if (br) rect(m.nx, m.ny, br.nx, br.ny, m.color, false);
      }
    }
    if (draft) {
      rect(Math.min(draft.x0, draft.x1), Math.min(draft.y0, draft.y1), Math.max(draft.x0, draft.x1),
          Math.max(draft.y0, draft.y1), draft.color, true);
    }
    for (const m of markers) {
      if (m.label > 1) continue;
      const x = m.nx * W, y = m.ny * H;
      g.beginPath();
      g.arc(x, y, 9 * s, 0, Math.PI * 2);
      g.fillStyle = m.label === 1 ? `rgb(${m.color.join(',')})` : '#e5484d';
      g.fill();
      g.lineWidth = 2.5 * s;
      g.strokeStyle = '#fff';
      g.stroke();
      g.beginPath();
      g.moveTo(x - 4.5 * s, y);
      g.lineTo(x + 4.5 * s, y);
      if (m.label === 1) {
        g.moveTo(x, y - 4.5 * s);
        g.lineTo(x, y + 4.5 * s);
      }
      g.stroke();
    }
  }
}
