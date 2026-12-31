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

// Real-time video analysis in the browser: feature decoding (Feats / FeatGeometry), per-object and
// pair state (Analyzer), rules (Decisions) and the event log.
//
// Input per frame is the packed GPU result of the C++ Tensor API pack graph (ChainRuntime.pack):
// mask logits, object scores, the depth map and the relation features (RelFeatures,
// cc/chain_graphs.h). The geometry here reads only the few hundred relation-feature floats; the
// mask maps are used for drawing.

export const NMAX = 8;
export const DILATIONS = [1, 2, 3, 4, 6, 8, 12, 16];   // chain_graphs.h kRelDilations
const GROUPS = 11;                                       // 0 mask, 1..8 dilations, 9 depth band, 10 hull
export const FEATS_LEN = 4 * NMAX + 4 * NMAX + 2 * NMAX * NMAX * GROUPS + 2;
const LEVELS = [0, ...DILATIONS];
const RING3 = 1 + DILATIONS.indexOf(3);

/** One frame's packed result (AddPackSignature layout with maps + feats). */
export interface Packed {
  t: number;
  logits: Float32Array | null;   // [NMAX, mg, mg]
  score: Float32Array;           // [NMAX]
  depth: Float32Array | null;    // [mg, mg]
  depthFrame: number;            // frame of the depth in this pack; -1 = none yet
  feats: Feats;
}

export function unpack(a: Float32Array, t: number, mg: number, hasDepth: boolean, maps: boolean,
                       depthFrame: number): Packed {
  const P = mg * mg;
  let o = 0;
  let logits: Float32Array | null = null;
  if (maps) { logits = a.subarray(0, NMAX * P); o = NMAX * P; }
  const score = a.subarray(o, o + NMAX);
  o += 2 * NMAX;   // scores, ious
  let depth: Float32Array | null = null;
  if (hasDepth && maps) { depth = a.subarray(o, o + P); o += P; }
  return {t, logits, score, depth, depthFrame, feats: new Feats(a.subarray(o, o + FEATS_LEN), mg)};
}

/** RelFeatures (chain_graphs.h), computed on the GPU by the Tensor API pack graph. */
export class Feats {
  area: number[] = []; cx: number[] = []; cy: number[] = []; near: number[] = [];
  xmin: number[] = []; xmax: number[] = []; ymin: number[] = []; ymax: number[] = [];
  lo: number; hi: number;
  private pair: Float32Array;
  constructor(f: Float32Array, readonly mg: number) {
    const B = NMAX;
    for (let k = 0; k < B; k++) {
      const s0 = f[k * 4], a = Math.max(s0, 1e-6);
      this.area.push(Math.round(s0));
      this.cx.push(f[k * 4 + 1] / a); this.cy.push(f[k * 4 + 2] / a); this.near.push(f[k * 4 + 3] / a);
      const bx = (c: number) => f[4 * B + c * B + k];
      this.xmin.push(Math.round((1 - bx(1)) * mg)); this.xmax.push(Math.round(bx(0) * mg) - 1);
      this.ymin.push(Math.round((1 - bx(3)) * mg)); this.ymax.push(Math.round(bx(2) * mg) - 1);
    }
    this.pair = f.subarray(8 * B, 8 * B + 2 * B * B * GROUPS);
    this.lo = f[8 * B + 2 * B * B * GROUPS]; this.hi = f[8 * B + 2 * B * B * GROUPS + 1];
  }
  /** pair[row, group, j]; rows B.. are the y-weighted sums. */
  p(row: number, g: number, j: number) { return this.pair[(row * GROUPS + g) * NMAX + j]; }
  ring3(i: number, j: number) { return this.p(i, RING3, j); }
  ring3y(i: number, j: number) { return this.p(NMAX + i, RING3, j); }
  cont(i: number, j: number) { return this.p(i, 9, j); }
  hull(i: number, j: number) { return this.p(i, 10, j); }
  /** Chebyshev-ish gap in cells: the first dilation level at which i reaches j (99 = beyond 16). */
  gap(i: number, j: number) {
    for (let l = 0; l < LEVELS.length; l++) if (this.p(i, l, j) > 0.5) return LEVELS[l];
    return 99;
  }
}

/** Object / pair geometry from the GPU relation features. */
class FeatGeometry {
  area: number[]; vis: boolean[]; hasDepth: boolean;
  cx: number[]; cy: number[]; w: number[]; h: number[]; near: number[];
  constructor(pk: Packed, n: number, W: number, H: number) {
    const f = pk.feats, mg = f.mg;
    this.area = f.area.slice(0, n);
    this.vis = this.area.map((a, k) => pk.score[k] > 0 && a >= 3);
    this.hasDepth = pk.depthFrame >= 0;
    const m = (k: number) => (this.vis[k] ? 1 : NaN);
    const ks = [...Array(n).keys()];
    this.cx = ks.map((k) => f.cx[k] * W * m(k));
    this.cy = ks.map((k) => f.cy[k] * H * m(k));
    this.w = ks.map((k) => (f.xmax[k] - f.xmin[k] + 1) / mg * W * m(k));
    this.h = ks.map((k) => (f.ymax[k] - f.ymin[k] + 1) / mg * H * m(k));
    this.near = ks.map((k) => (this.hasDepth ? f.near[k] * m(k) : NaN));
    this.f = f;
  }
  private f: Feats;
  gap(i: number, j: number) { return this.f.gap(i, j); }
  depthContact(i: number, j: number): [boolean, number] {
    let best = -1;
    for (const [a, b] of [[i, j], [j, i]]) {
      const ring = this.f.ring3(a, b);
      if (ring >= 2) best = Math.max(best, this.f.cont(a, b) / ring);
    }
    return [best >= 0.2, best >= 0 ? Math.min(best, 1) : 0.5];
  }
  hullContainment(i: number, j: number) { return this.f.hull(i, j) / Math.max(this.area[i], 1); }
  contactHeight(i: number, j: number): [number, number] | null {
    const f = this.f;
    if (f.ring3(i, j) < 2) return null;
    const low = (a: number, b: number) => {
      const y = f.ring3y(a, b) / f.ring3(a, b) * f.mg - 0.5;
      return (y - f.ymin[a]) / Math.max(f.ymax[a] - f.ymin[a], 1);
    };
    return [low(i, j), f.ring3(j, i) > 0 ? low(j, i) : 1];
  }
}

// ---------------------------------------------------------------------------------------- camera
/** In-place radix-2 FFT of n complex values (re, im) at offset o with stride s. */
function fft(re: Float64Array, im: Float64Array, n: number, o: number, s: number, inv: boolean,
             tr: Float64Array, ti: Float64Array) {
  for (let i = 0; i < n; i++) { tr[i] = re[o + i * s]; ti[i] = im[o + i * s]; }
  for (let i = 1, j = 0; i < n; i++) {
    let b = n >> 1;
    for (; j & b; b >>= 1) j ^= b;
    j ^= b;
    if (i < j) { let t = tr[i]; tr[i] = tr[j]; tr[j] = t; t = ti[i]; ti[i] = ti[j]; ti[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (inv ? 2 : -2) * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const xr = tr[b] * cr - ti[b] * ci, xi = tr[b] * ci + ti[b] * cr;
        tr[b] = tr[a] - xr; ti[b] = ti[a] - xi; tr[a] += xr; ti[a] += xi;
        const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
  for (let i = 0; i < n; i++) { re[o + i * s] = tr[i]; im[o + i * s] = ti[i]; }
}

/** Global camera motion between frames: phase correlation on a 160-px-wide gray image with a
 * Hann window (the same as OpenCV's phaseCorrelate; ~1.5 px apart over a
 * 1700-frame panning clip), zero-padded to powers of two, 3x3 weighted-centroid sub-pixel peak. */
export class CameraMotion {
  private prev: {re: Float64Array; im: Float64Array} | null = null;
  private cw = 160; private ch = 0; private FW = 0; private FH = 0;
  private win = new Float64Array(0);
  private ctx: OffscreenCanvasRenderingContext2D | null = null;
  private tr = new Float64Array(0); private ti = new Float64Array(0);

  private setup(cw: number, ch: number) {
    this.cw = cw; this.ch = ch; this.prev = null;
    const p2 = (n: number) => { let m = 1; while (m < n) m *= 2; return m; };
    this.FW = p2(cw); this.FH = p2(ch);
    this.tr = new Float64Array(Math.max(this.FW, this.FH)); this.ti = new Float64Array(Math.max(this.FW, this.FH));
    const han = (i: number, n: number) => 0.5 * (1 - Math.cos(2 * Math.PI * i / (n - 1)));
    this.win = new Float64Array(cw * ch);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) this.win[y * cw + x] = Math.sqrt(han(y, ch) * han(x, cw));
  }

  private spectrum(g: Float64Array) {
    const {FW, FH, cw, ch} = this;
    const re = new Float64Array(FW * FH), im = new Float64Array(FW * FH);
    for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) re[y * FW + x] = g[y * cw + x] * this.win[y * cw + x];
    for (let y = 0; y < FH; y++) fft(re, im, FW, y * FW, 1, false, this.tr, this.ti);
    for (let x = 0; x < FW; x++) fft(re, im, FH, x, FW, false, this.tr, this.ti);
    return {re, im};
  }

  /** Camera shift of this frame relative to the previous one, in frame pixels (W x H). */
  shift(src: CanvasImageSource, W: number, H: number): [number, number] {
    const cw = 160, ch = Math.max(8, Math.round(cw * H / W));
    if (!this.ctx || this.ch !== ch) {
      this.ctx = new OffscreenCanvas(cw, ch).getContext('2d', {willReadFrequently: true});
      this.setup(cw, ch);
    }
    const ctx = this.ctx!;
    ctx.drawImage(src, 0, 0, cw, ch);
    const px = ctx.getImageData(0, 0, cw, ch).data;
    const g = new Float64Array(cw * ch);
    for (let i = 0; i < g.length; i++) g[i] = 0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2];
    const [fx, fy] = this.shiftGray(g, cw, ch);
    return [fx * W / cw, fy * H / ch];
  }

  /** Shift of gray image g (cw x ch) relative to the previous one, in its own pixels. */
  shiftGray(g: Float64Array, cw: number, ch: number): [number, number] {
    if (cw !== this.cw || ch !== this.ch || this.win.length !== cw * ch) this.setup(cw, ch);
    const cur = this.spectrum(g);
    const prev = this.prev;
    this.prev = cur;
    if (!prev) return [0, 0];
    const {FW, FH} = this;
    // normalized cross-power spectrum  cur * conj(prev) / |.|, then inverse FFT
    const re = new Float64Array(FW * FH), im = new Float64Array(FW * FH);
    for (let i = 0; i < re.length; i++) {
      const r = cur.re[i] * prev.re[i] + cur.im[i] * prev.im[i];
      const m = cur.im[i] * prev.re[i] - cur.re[i] * prev.im[i];
      const a = Math.max(Math.hypot(r, m), 1e-9);
      re[i] = r / a; im[i] = m / a;
    }
    for (let y = 0; y < FH; y++) fft(re, im, FW, y * FW, 1, true, this.tr, this.ti);
    for (let x = 0; x < FW; x++) fft(re, im, FH, x, FW, true, this.tr, this.ti);
    let best = 0;
    for (let i = 1; i < re.length; i++) if (re[i] > re[best]) best = i;
    const py = Math.floor(best / FW), pxx = best % FW;
    let sx = 0, sy = 0, sw = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const v = re[((py + dy + FH) % FH) * FW + ((pxx + dx + FW) % FW)];
      sx += v * dx; sy += v * dy; sw += v;
    }
    let fx = pxx + (sw ? sx / sw : 0), fy = py + (sw ? sy / sw : 0);
    if (fx > FW / 2) fx -= FW;
    if (fy > FH / 2) fy -= FH;
    if (!isFinite(fx) || !isFinite(fy)) return [0, 0];
    return [fx, fy];
  }
}

// ---------------------------------------------------------------------------------------- analyzer
export const SYMMETRIC = new Set(['touching', 'near', 'moving together with']);
export const GEOMETRIC = new Set(['touching', 'near', 'moving together with', 'in / on', 'moving toward',
  'moving away from', 'moving fast', 'moving up', 'still']);

export interface Rel { s: number; pred: string; o: number }
export interface LogEvent extends Rel {
  t0: number; t1: number | null; sName: string; oName: string; conf: number;
}
export interface ObjState {
  t: number; vis: boolean[]; cx: number[]; cy: number[]; w: number[]; h: number[]; near: number[];
  size: number[]; wx: number[]; wy: number[]; vx: number[]; vy: number[]; speed: number[];
}

const key = (r: Rel) => `${r.s}|${r.pred}|${r.o}`;
const unkey = (k: string): Rel => { const [s, pred, o] = k.split('|'); return {s: +s, pred, o: +o}; };

class Interval { on = false; run = 0; gap = 0; t0 = -1; last = -1; conf = 0; n = 0; }

/** Per-frame state + relations + event log for up to 6 objects. */
export class Analyzer {
  readonly n: number;
  private minOn: number; private maxGap: number;
  active = new Map<string, number>();
  private iv = new Map<string, Interval>();
  events: LogEvent[] = [];
  private open = new Map<string, LogEvent>();
  private hist: ObjState[] = [];
  private cam = [0, 0];
  state: ObjState | null = null;
  lastNew: LogEvent[] = []; lastEnded: LogEvent[] = [];
  analyzeMs: number[] = [];

  constructor(readonly names: string[], readonly fps: number, readonly W: number, readonly H: number,
              minOnS = 0.2, maxGapS = 0.3) {
    this.n = names.length;
    this.minOn = Math.max(2, Math.round(minOnS * fps));
    this.maxGap = Math.max(2, Math.round(maxGapS * fps));
  }

  step(pk: Packed, camShift: [number, number]) {
    const t0 = performance.now();
    const geo = new FeatGeometry(pk, this.n, this.W, this.H);
    const n = this.n, mg = pk.feats.mg, t = pk.t, nd = geo.hasDepth;
    this.cam[0] += camShift[0]; this.cam[1] += camShift[1];
    const ks = [...Array(n).keys()];
    const size = ks.map((k) => Math.sqrt(geo.w[k] * geo.h[k]));
    const st: ObjState = {t, vis: geo.vis, cx: geo.cx, cy: geo.cy, w: geo.w, h: geo.h, near: geo.near, size,
      wx: ks.map((k) => geo.cx[k] - this.cam[0]), wy: ks.map((k) => geo.cy[k] - this.cam[1]),
      vx: [], vy: [], speed: []};
    this.hist.push(st);
    if (this.hist.length > 8) this.hist.shift();
    const old = this.hist[Math.max(0, this.hist.length - 5)];
    const dt = Math.max(t - old.t, 1);
    st.vx = ks.map((k) => (st.wx[k] - old.wx[k]) / dt * this.fps);
    st.vy = ks.map((k) => (st.wy[k] - old.wy[k]) / dt * this.fps);
    st.speed = ks.map((k) => Math.hypot(st.vx[k], st.vy[k]));
    this.state = st;

    const active = new Map<string, number>();
    const set = (s: number, pred: string, o: number, c: number) => active.set(key({s, pred, o}), c);
    const vk = ks.filter((k) => geo.vis[k]);
    const cell = this.W / mg;
    const gap = (i: number, j: number) => geo.gap(i, j);
    for (const i of vk) for (const j of vk) {
      if (i >= j) continue;
      // contact: adjacent masks with continuous depth across the facing boundary
      let touch = false;
      if (gap(i, j) <= 1) {
        const [tc, conf] = nd ? geo.depthContact(i, j) : [true, 0.5] as [boolean, number];
        touch = tc;
        if (touch) set(i, 'touching', j, conf);
      }
      const sz = Math.min(size[i], size[j]);
      const dn = nd ? Math.abs(st.near[i] - st.near[j]) : 0;
      if (!touch && gap(i, j) * cell < 0.6 * sz && dn < 0.15) set(i, 'near', j, 1 - dn / 0.15);
      // moving together (carried, held, ridden)
      const si = st.speed[i], sj = st.speed[j];
      if (si > 0.15 * size[i] && sj > 0.15 * size[j]) {
        const cos = (st.vx[i] * st.vx[j] + st.vy[i] * st.vy[j]) / Math.max(si * sj, 1e-6);
        const dv = Math.hypot(st.vx[i] - st.vx[j], st.vy[i] - st.vy[j]);
        const close = gap(i, j) <= 3 ||
            Math.hypot(st.cx[i] - st.cx[j], st.cy[i] - st.cy[j]) < 1.5 * Math.max(size[i], size[j]);
        if (close && cos > 0.8 && dv < 0.6 * Math.max(si, sj)) set(i, 'moving together with', j, cos);
      }
    }
    // in / on (containment in the hull, or resting on with continuous depth)
    for (const i of vk) for (const j of vk) {
      if (i === j || !geo.area[i]) continue;
      const cont = geo.hullContainment(i, j);
      if (cont >= 0.8 && geo.area[j] >= 3 * geo.area[i]) set(i, 'in / on', j, cont);
      else if (gap(i, j) <= 1 && geo.area[j] >= 0.3 * geo.area[i] && nd) {
        const low = geo.contactHeight(i, j);
        const tk = key({s: Math.min(i, j), pred: 'touching', o: Math.max(i, j)});
        if (low && low[0] >= 0.7 && low[1] <= 0.5 && active.has(tk)) set(i, 'in / on', j, active.get(tk)!);
      }
    }
    // directed motion
    for (const i of vk) {
      const sp = st.speed[i], ref = Math.max(size[i], 1);
      if (!(sp > 0.5 * ref)) continue;
      const ux = st.vx[i] / sp, uy = st.vy[i] / sp;
      let best = -1, bc = 0.85;
      for (const j of vk) {
        if (j === i) continue;
        const dx = st.cx[j] - st.cx[i], dy = st.cy[j] - st.cy[i];
        const nn = Math.hypot(dx, dy);
        const c = (ux * dx + uy * dy) / Math.max(nn, 1e-6);
        if (0.5 * ref < nn && nn < 4 * Math.max(ref, size[j]) && c > bc) { best = j; bc = c; }
        if (nn < 1.5 * Math.max(ref, size[j]) && c < -0.85 && gap(i, j) * cell < ref) {
          set(i, 'moving away from', j, Math.min(sp / ref, 1));
        }
      }
      if (best >= 0) set(i, 'moving toward', best, bc);
    }
    // per-object states
    for (const k of vk) {
      const ref = Math.max(size[k], 1);
      if (st.speed[k] > 1.5 * ref) set(k, 'moving fast', -1, Math.min(st.speed[k] / (3 * ref), 1));
      if (-st.vy[k] > 1.2 * ref) set(k, 'moving up', -1, Math.min(-st.vy[k] / (3 * ref), 1));
      if (st.speed[k] < 0.08 * ref) set(k, 'still', -1, 1);
    }
    this.active = active;
    const logged = new Map([...active].filter(([k]) => !k.includes('|still|')));
    this.updateIntervals(t, logged);
    this.analyzeMs.push(performance.now() - t0);
    if (this.analyzeMs.length > 120) this.analyzeMs.shift();
    return active;
  }

  private updateIntervals(t: number, active: Map<string, number>) {
    const fresh: LogEvent[] = [], ended: LogEvent[] = [];
    for (const k of new Set([...this.iv.keys(), ...active.keys()])) {
      let iv = this.iv.get(k);
      if (!iv) { iv = new Interval(); this.iv.set(k, iv); }
      const r = unkey(k);
      if (active.has(k)) {
        iv.run++; iv.gap = 0; iv.last = t; iv.conf += active.get(k)!; iv.n++;
        if (iv.t0 < 0 || (!iv.on && iv.run === 1)) iv.t0 = t;
        if (!iv.on && iv.run >= this.minOn) {
          iv.on = true;
          const ev: LogEvent = {...r, t0: iv.t0, t1: null, sName: this.names[r.s],
            oName: r.o >= 0 ? this.names[r.o] : '', conf: iv.conf / iv.n};
          this.events.push(ev); this.open.set(k, ev); fresh.push(ev);
        }
      } else {
        iv.gap++;
        if (iv.on && iv.gap > this.maxGap) {
          const ev = this.open.get(k)!;
          this.open.delete(k);
          ev.t1 = iv.last; ev.conf = iv.conf / Math.max(iv.n, 1);
          ended.push(ev);
          this.iv.set(k, new Interval());
        } else if (!iv.on && iv.gap > this.maxGap) {
          this.iv.set(k, new Interval());
        }
      }
    }
    this.lastNew = fresh; this.lastEnded = ended;
  }

  finish() {
    for (const [k, ev] of this.open) {
      const iv = this.iv.get(k)!;
      ev.t1 = iv.last; ev.conf = iv.conf / Math.max(iv.n, 1);
      this.lastEnded.push(ev);
    }
    this.open.clear();
  }

  activeRels(): Array<Rel & {conf: number}> {
    return [...this.active].map(([k, c]) => ({...unkey(k), conf: c}));
  }
}

// ---------------------------------------------------------------------------------------- decisions
export type Who = string | number | string[] | undefined;
export interface Cond { s?: Who; pred?: string | string[]; o?: Who; all?: Cond[]; any?: Cond[] }
export interface Rule {
  id: string; label?: string; when: Cond; on?: 'start' | 'end' | 'while';
  min_s?: number; hold_s?: number; gap_s?: number; signal?: string;
  effect?: {type: 'spotlight' | 'flash' | 'zoom' | 'caption'; seconds?: number};
  count?: boolean; after?: string; once?: boolean; after_each?: string;
}
export interface Signal {
  t: number; frame: number; signal: string; rule: string; label: string; subject: string;
  object: string | null; pred: string; since_s: number; count: number | null; duration_s: number | null;
}
export interface Effect { type: string; seconds?: number; until: number; objects: number[]; text: string }

interface RuleState { on: boolean; run: number; gap: number; t0: number; last: number; fired: boolean;
  pending: boolean; key: Rel | null }

/** The Decision API: rules -> signals + effects. */
export class Decisions {
  counts: Record<string, number> = {};
  signals: Signal[] = [];
  effects: Effect[] = [];
  dwell: Record<string, number> = {};
  private st: Record<string, RuleState> = {};
  constructor(readonly rules: Rule[], readonly names: string[], readonly fps: number) {
    for (const r of rules) {
      this.counts[r.id] = 0;
      this.st[r.id] = {on: false, run: 0, gap: 0, t0: -1, last: -1, fired: false, pending: false, key: null};
    }
  }

  private ok(want: Who, idx: number) {
    if (want === undefined || want === '*') return true;
    if (typeof want === 'number') return want === idx;
    const wants = typeof want === 'string' ? [want] : want;
    const nm = idx >= 0 ? this.names[idx].toLowerCase() : '';
    return wants.some((x) => nm.includes(x.toLowerCase()));
  }
  private match(w: Cond, ev: Rel) {
    const preds = w.pred === undefined ? ['*'] : typeof w.pred === 'string' ? [w.pred] : w.pred;
    if (!preds.includes('*') && !preds.includes(ev.pred)) return false;
    if (this.ok(w.s, ev.s) && this.ok(w.o, ev.o)) return true;
    // symmetric relations are logged once per pair (lower index first): match either order
    return SYMMETRIC.has(ev.pred) && this.ok(w.s, ev.o) && this.ok(w.o, ev.s);
  }
  private cond(w: Cond, active: Map<string, number>): Rel | null {
    if (w.all) {
      const hits = w.all.map((c) => this.cond(c, active));
      return hits.every((h) => h) ? hits[0] : null;
    }
    if (w.any) {
      for (const c of w.any) { const h = this.cond(c, active); if (h) return h; }
      return null;
    }
    for (const k of active.keys()) { const ev = unkey(k); if (this.match(w, ev)) return ev; }
    return null;
  }

  update(t: number, an: Analyzer): Signal[] {
    const out: Signal[] = [];
    const fps = this.fps;
    for (const r of this.rules) {
      const s = this.st[r.id];
      const hit = this.cond(r.when, an.active);
      const hold = Math.max(1, Math.round((r.hold_s ?? 0.2) * fps));
      const gap = Math.max(1, Math.round((r.gap_s ?? 0.6) * fps));
      const on = r.on ?? 'start';
      let fire = false, dur: number | null = null;
      if (hit) {
        s.run++; s.gap = 0; s.last = t; s.key = hit;
        if (s.run === 1 && !s.on) s.t0 = t;
        if (!s.on && s.run >= hold) { s.on = true; s.fired = false; fire = on === 'start'; }
        if (s.on && on === 'while' && !s.fired && (t - s.t0) / fps >= (r.min_s ?? 0)) { fire = true; s.fired = true; }
        if (fire && on === 'start' && r.min_s && (t - s.t0) / fps < r.min_s) { fire = false; s.pending = true; }
        if (s.pending && (t - s.t0) / fps >= (r.min_s ?? 0)) { fire = true; s.pending = false; }
      } else {
        s.gap++;
        if (s.on && s.gap > gap) {
          dur = (s.last - s.t0 + 1) / fps;
          s.on = false; s.run = 0; s.pending = false;
          fire = on === 'end';
          if (fire) this.dwell[r.id] = (this.dwell[r.id] ?? 0) + dur;
        } else if (!s.on && s.gap > gap) {
          s.run = 0; s.pending = false;
        }
      }
      if (!fire) continue;
      if (r.after && !this.signals.some((x) => x.rule === r.after)) continue;
      if (r.once && this.signals.some((x) => x.rule === r.id)) continue;
      if (r.after_each) {
        const pre = this.signals.filter((x) => x.rule === r.after_each).map((x) => x.frame);
        const me = this.signals.filter((x) => x.rule === r.id).map((x) => x.frame);
        if (!pre.length || Math.max(-1, ...me) >= Math.max(...pre)) continue;
      }
      const ev = s.key!;
      if (r.count) this.counts[r.id]++;
      const sig: Signal = {t: +(t / fps).toFixed(2), frame: t, signal: r.signal ?? r.id, rule: r.id,
        label: r.label ?? r.id, subject: an.names[ev.s], object: ev.o >= 0 ? an.names[ev.o] : null,
        pred: ev.pred, since_s: +(s.t0 / fps).toFixed(2), count: r.count ? this.counts[r.id] : null,
        duration_s: dur !== null ? +dur.toFixed(2) : null};
      this.signals.push(sig);
      out.push(sig);
      if (r.effect) {
        this.effects.push({...r.effect, until: t + Math.round((r.effect.seconds ?? 1.5) * fps),
          objects: [ev.s, ev.o].filter((k) => k >= 0),
          text: (r.label ?? r.id) + (r.count ? ` #${this.counts[r.id]}` : '')});
      }
    }
    this.effects = this.effects.filter((e) => e.until >= t);
    return out;
  }
}

// ---------------------------------------------------------------------------------------- log text
/** Compact chronological log for the language model. */
export function eventLogText(events: LogEvent[], signals: Signal[], fps: number, minDurS = 0.2) {
  const lines: string[] = [];
  for (const e of [...events].sort((a, b) => a.t0 - b.t0)) {
    const t1 = e.t1 ?? e.t0;
    if ((t1 - e.t0) / fps < minDurS) continue;
    lines.push(`${(e.t0 / fps).toFixed(1)}-${(t1 / fps).toFixed(1)}s: ${e.sName} ${e.pred}${e.o >= 0 ? ' ' + e.oName : ''}`);
  }
  const sig = signals.map((s) => `${s.t.toFixed(1)}s SIGNAL ${s.signal}: ${s.label}` +
      (s.count ? ` (#${s.count})` : '') + (s.duration_s ? ` after ${s.duration_s}s` : ''));
  return {log: lines, sig};
}
