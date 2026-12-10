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

/* All audio is procedural — no files. */

let audioCtx: AudioContext | null = null;
let masterGain: GainNode | null = null;
let noiseBuf: AudioBuffer | null = null;

export function initAudio(): void {
  if (audioCtx) {
    if (audioCtx.state === 'suspended') void audioCtx.resume();
    return;
  }
  try {
    const Ctor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return;
    audioCtx = new Ctor();
    masterGain = audioCtx.createGain();
    masterGain.gain.value = 0.22;
    masterGain.connect(audioCtx.destination);
  } catch {
    audioCtx = null;
  }
}

function tone(
  type: OscillatorType,
  f0: number,
  f1: number,
  dur: number,
  vol: number,
  delay = 0,
): void {
  if (!audioCtx || !masterGain) return;
  const t0 = audioCtx.currentTime + delay;
  const o = audioCtx.createOscillator();
  const g = audioCtx.createGain();
  o.type = type;
  o.frequency.setValueAtTime(Math.max(1, f0), t0);
  o.frequency.exponentialRampToValueAtTime(Math.max(1, f1), t0 + dur);
  g.gain.setValueAtTime(vol, t0);
  g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
  o.connect(g);
  g.connect(masterGain);
  o.start(t0);
  o.stop(t0 + dur + 0.05);
}

function noise(dur: number, f0: number, f1: number, vol: number): void {
  if (!audioCtx || !masterGain) return;
  if (!noiseBuf) {
    noiseBuf = audioCtx.createBuffer(1, (audioCtx.sampleRate * 0.6) | 0, audioCtx.sampleRate);
    const d = noiseBuf.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
  }
  const t0 = audioCtx.currentTime;
  const src = audioCtx.createBufferSource();
  src.buffer = noiseBuf;
  const f = audioCtx.createBiquadFilter();
  f.type = 'lowpass';
  f.frequency.setValueAtTime(f0, t0);
  f.frequency.exponentialRampToValueAtTime(Math.max(40, f1), t0 + dur);
  const g = audioCtx.createGain();
  g.gain.setValueAtTime(vol, t0);
  g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
  src.connect(f);
  f.connect(g);
  g.connect(masterGain);
  src.start(t0);
  src.stop(t0 + dur + 0.05);
}


export const sfx = {
  shoot() {
    tone('square', 640, 160, 0.09, 0.16);
  },
  enemyShoot() {
    tone('sawtooth', 260, 110, 0.14, 0.1);
  },
  boom(big: boolean) {
    noise(big ? 0.5 : 0.3, big ? 1200 : 900, 80, big ? 0.55 : 0.4);
    tone('sine', big ? 110 : 150, 40, big ? 0.4 : 0.25, 0.35);
  },
  missileLaunch() {
    noise(0.35, 2000, 250, 0.22);
    tone('sawtooth', 500, 120, 0.3, 0.12);
  },
  missileBoom() {
    noise(0.55, 1500, 60, 0.6);
    tone('sine', 130, 35, 0.5, 0.4);
  },
  turret() {
    tone('square', 300, 180, 0.09, 0.1);
  },
  pdef() {
    tone('sawtooth', 1400, 500, 0.06, 0.08);
  },
  nova() {
    tone('sine', 190, 40, 0.45, 0.4);
    noise(0.4, 700, 100, 0.3);
  },
  dash() {
    noise(0.28, 3200, 400, 0.35);
    tone('triangle', 950, 220, 0.2, 0.18);
    tone('sine', 180, 60, 0.25, 0.22);
  },
  chain() {
    tone('sawtooth', 1100, 200, 0.1, 0.1);
  },
  upgradeOpen() {
    tone('sine', 520, 520, 0.1, 0.2);
    tone('sine', 660, 660, 0.1, 0.2, 0.1);
    tone('sine', 880, 880, 0.16, 0.2, 0.2);
  },
  upgradePick() {
    tone('sine', 660, 660, 0.09, 0.25);
    tone('sine', 990, 990, 0.14, 0.25, 0.08);
    noise(0.25, 4000, 900, 0.12);
  },
  hurt() {
    noise(0.25, 2000, 200, 0.5);
    tone('sawtooth', 180, 50, 0.3, 0.4);
  },
  shieldBreak() {
    tone('triangle', 700, 120, 0.3, 0.35);
    noise(0.2, 3000, 400, 0.25);
  },
  power() {
    tone('sine', 520, 520, 0.09, 0.25);
    tone('sine', 780, 780, 0.12, 0.25, 0.09);
  },
  wave() {
    tone('square', 440, 440, 0.08, 0.15);
    tone('square', 660, 660, 0.08, 0.15, 0.09);
    tone('square', 880, 880, 0.14, 0.15, 0.18);
  },
  over() {
    tone('sawtooth', 320, 45, 0.9, 0.4);
    noise(0.7, 800, 60, 0.5);
  },
};
