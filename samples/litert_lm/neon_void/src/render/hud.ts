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

import { S, up } from '../game/state';
import { TAU, clamp } from '../game/utils';
import { ctx } from './canvas';
import { gamepadOwnsAim } from '../game/gamepad';
import { PU } from '../game/powerups';
import { UPG, nextThreshold, prevThreshold, upgradesRemaining } from '../game/upgrades';
import type { UpgradeId } from '../game/upgrades';
import { setOfWave, themeFor } from '../ai/themes';

export function text(
  str: string,
  x: number,
  y: number,
  size: number,
  color: string,
  align: CanvasTextAlign = 'left',
  glow = 0,
): void {
  ctx.font = 'bold ' + size + 'px Consolas, "Courier New", monospace';
  ctx.textAlign = align;
  ctx.textBaseline = 'alphabetic';
  if (glow) {
    ctx.shadowColor = color;
    ctx.shadowBlur = glow;
  }
  ctx.fillStyle = color;
  ctx.fillText(str, x, y);
  ctx.shadowBlur = 0;
}

/** Greedy word wrap measured with the current ctx.font. */
export function wrapText(str: string, maxW: number): string[] {
  const words = str.split(' ');
  const lines: string[] = [];
  let cur = '';
  for (const w of words) {
    const test = cur ? cur + ' ' + w : w;
    if (ctx.measureText(test).width > maxW && cur) {
      lines.push(cur);
      cur = w;
    } else cur = test;
  }
  if (cur) lines.push(cur);
  return lines;
}

function drawUpgradeIcons(): void {
  const ids = (Object.keys(UPG) as UpgradeId[]).filter((id) => S.owned[id]);
  if (!ids.length) return;
  let x = 20;
  const y = S.H - 58;
  text('ARSENAL', x, y - 6, 10, 'rgba(160,200,255,0.55)');
  for (const id of ids) {
    const def = UPG[id];
    const lvl = S.owned[id] ?? 0;
    ctx.font = 'bold 14px Consolas, "Courier New", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.shadowColor = def.color;
    ctx.shadowBlur = 6;
    ctx.fillStyle = def.color;
    ctx.fillText(def.glyph, x, y + 8);
    ctx.shadowBlur = 0;
    let w = ctx.measureText(def.glyph).width;
    if (lvl > 1) {
      ctx.fillStyle = 'rgba(234,246,255,0.75)';
      ctx.font = 'bold 9px Consolas, "Courier New", monospace';
      ctx.fillText('x' + lvl, x + w + 1, y + 8);
      w += ctx.measureText('x' + lvl).width;
    }
    x += w + 12;
    if (x > S.W - 120) break;
  }
}

export function drawHUD(): void {
  text('SCORE', 20, 32, 14, 'rgba(160,200,255,0.75)');
  text(S.score.toLocaleString(), 20, 62, 28, '#eaf6ff', 'left', 8);
  text('BEST ' + S.high.toLocaleString(), 20, 84, 13, 'rgba(160,200,255,0.55)');
  text('WAVE ' + Math.max(1, S.wave), S.W / 2, 34, 18, 'rgba(234,246,255,0.9)', 'center', 8);
  // the current 10-wave set's theme, once the director has named one
  const theme = themeFor(setOfWave(Math.max(1, S.wave)));
  if (theme) text(theme.title.toUpperCase(), S.W / 2, 52, 11, 'rgba(160,200,255,0.7)', 'center');
  // next-upgrade progress (hidden once the whole roster is maxed out)
  if (upgradesRemaining() > 0) {
    const prev = prevThreshold(),
      nc = nextThreshold();
    const frac = clamp((S.score - prev) / (nc - prev), 0, 1);
    const bw = 200,
      bx = S.W / 2 - bw / 2;
    ctx.fillStyle = 'rgba(140,240,255,0.15)';
    ctx.fillRect(bx, 42, bw, 4);
    const hot = frac > 0.8;
    ctx.fillStyle = hot
      ? Math.sin(S.time * 10) > 0
        ? '#ffd24d'
        : '#19e6ff'
      : 'rgba(140,240,255,0.8)';
    ctx.fillRect(bx, 42, bw * frac, 4);
    if (hot) text('UPGRADE IMMINENT', S.W / 2, 60, 10, '#ffd24d', 'center', 6);
    else
      text(
        'NEXT UPGRADE ' + Math.floor(frac * 100) + '%',
        S.W / 2,
        60,
        10,
        'rgba(160,200,255,0.6)',
        'center',
      );
    if (S.pendingUnlocks > 0) {
      text(
        'UNLOCKS QUEUED: ' + S.pendingUnlocks + ' — CHOOSE AT NEXT WAVE',
        S.W / 2,
        74,
        10,
        '#ffd24d',
        'center',
        6,
      );
    }
  } else {
    text('ALL UPGRADES MAXED', S.W / 2, 60, 10, 'rgba(160,200,255,0.45)', 'center');
  }
  if (S.multiplier > 1) {
    text('x' + S.multiplier, S.W - 20, 44, 30, '#ffd24d', 'right', 12);
    const cw = 90,
      cfrac = clamp(S.comboTimer / 2.5, 0, 1);
    ctx.fillStyle = 'rgba(255,210,77,0.25)';
    ctx.fillRect(S.W - 20 - cw, 52, cw, 4);
    ctx.fillStyle = '#ffd24d';
    ctx.fillRect(S.W - 20 - cw * cfrac, 52, cw * cfrac, 4);
  }
  const hy = S.H - 26;
  text('HULL', 20, hy - 16, 12, 'rgba(160,200,255,0.7)');
  for (let i = 0; i < S.player.maxHp; i++) {
    const x = 20 + i * 32;
    if (i < S.player.hp) {
      ctx.fillStyle = '#19e6ff';
      ctx.shadowColor = '#19e6ff';
      ctx.shadowBlur = 8;
      ctx.fillRect(x, hy - 8, 26, 10);
      ctx.shadowBlur = 0;
    } else {
      ctx.strokeStyle = 'rgba(25,230,255,0.35)';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, hy - 8, 26, 10);
    }
  }
  const effects: Array<[string, string, string]> = [];
  if (S.player.triple > 0) effects.push(['T', S.player.triple.toFixed(1) + 's', PU.TRIPLE.c]);
  if (S.player.rapid > 0) effects.push(['R', S.player.rapid.toFixed(1) + 's', PU.RAPID.c]);
  if (S.player.shield) effects.push(['S', 'ON', PU.SHIELD.c]);
  if (S.player.missiles > 0) effects.push(['M', 'x' + S.player.missiles, PU.MISSILE.c]);
  if (up('dash')) effects.push(['»', S.dashCd <= 0 ? 'RDY' : S.dashCd.toFixed(1), '#19e6ff']);
  effects.forEach((ef, i) => {
    text(ef[0] + '  ' + ef[1], S.W - 20, hy - 16 - i * 22, 16, ef[2], 'right', 8);
  });
  drawUpgradeIcons();
}

export function drawBanner(): void {
  const b = S.waveBanner;
  if (!b) return;
  ctx.globalAlpha = clamp(Math.min((b.maxLife - b.life) * 4, b.life * 2), 0, 1);
  text(b.text, S.W / 2, S.H * 0.32, 46, '#eaf6ff', 'center', 22);
  ctx.globalAlpha = 1;
}

export function drawReticle(): void {
  // the mouse reticle is the OS cursor (style.css) so it never freezes with
  // the frame; the canvas only draws one when the right stick owns aim
  const padAim = gamepadOwnsAim();
  if (document.body.classList.contains('pad-aim') !== padAim) document.body.classList.toggle('pad-aim', padAim);
  if (!padAim) return;
  ctx.save();
  ctx.strokeStyle = 'rgba(140,240,255,0.9)';
  ctx.shadowColor = '#8ef7ff';
  ctx.shadowBlur = 8;
  ctx.lineWidth = 1.5;
  const r = 9 + S.reticleKick;
  ctx.beginPath();
  ctx.arc(S.mouse.x, S.mouse.y, r, 0, TAU);
  ctx.stroke();
  ctx.beginPath();
  for (const d of [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ] as Array<[number, number]>) {
    ctx.moveTo(S.mouse.x + d[0] * (r + 2), S.mouse.y + d[1] * (r + 2));
    ctx.lineTo(S.mouse.x + d[0] * (r + 7), S.mouse.y + d[1] * (r + 7));
  }
  ctx.stroke();
  ctx.restore();
}
