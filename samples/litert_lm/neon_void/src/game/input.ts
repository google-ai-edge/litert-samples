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

import { S } from './state';
import { modelChoices, directorReady, rememberedChoice } from '../ai/backend';
import type { ModelChoice } from '../ai/backend';
import { pickUpgrade } from './upgrades';
import { initAudio } from './audio';
import { requestLlmEnemy, requestLlmBoss } from '../ai/enemy-generator';
import { bestiaryEntries, bestiarySpawnRect, spawnBestiaryEntry } from './bestiary';
import { debugKeydown, debugWheel, toggleDebug } from './debug';
import { gamepadConnected, gamepadPressed, mouseTookAim, pollGamepad } from './gamepad';

const BLOCK_DEFAULT = ['Space', 'Tab', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'];

interface FlowHandlers {
  startGame: () => void; chooseModel: (c: ModelChoice) => void;
}
let flow: FlowHandlers | null = null;

function browseBestiary(delta: number): void {
  const last = bestiaryEntries().length - 1;
  S.bestiaryIndex = Math.min(Math.max(0, S.bestiaryIndex + delta), Math.max(0, last));
}

function togglePause(): void {
  if (S.state === 'playing') S.state = 'paused';
  else if (S.state === 'paused') S.state = 'playing';
}

/** Keyboard/pad focus on the title-screen chooser: the first press lands on the remembered choice. */
function moveModelSel(delta: number): void {
  const n = modelChoices().length;
  if (S.modelSel < 0) {
    S.modelSel = Math.max(0, modelChoices().findIndex((c) => c.id === rememberedChoice()));
    return;
  }
  S.modelSel = (S.modelSel + delta + n) % n;
}

/** The menu waits for the director (model + prompt prefill); a failed director never blocks. */
function canStart(): boolean {
  return S.state === 'menu' && directorReady();
}

function canRestart(): boolean {
  return S.state === 'gameover' && S.time - S.gameOverAt > 0.8;
}

/**
 * Per-frame input step, run from the game loop before the sim reads input.
 * Samples the gamepad and mirrors the menu/overlay key bindings onto its
 * buttons: A confirms, Start pauses, d-pad / left stick move the focused
 * upgrade card (edge-triggered with key repeat) or browse the bestiary.
 * Movement, aim and fire are read directly from the pad by the player code.
 */
export function pollInput(dt: number): void {
  pollGamepad(dt);
  if (!gamepadConnected() || !flow || S.state === 'debug') return;
  if (S.state === 'upgrade') {
    const n = S.choices.length;
    if (!n) return;
    const prev = gamepadPressed('left') || gamepadPressed('up');
    const next = gamepadPressed('right') || gamepadPressed('down');
    if (prev || next) {
      const step = next ? 1 : -1;
      S.upgradeSel = S.upgradeSel < 0 ? (next ? 0 : n - 1) : (S.upgradeSel + step + n) % n;
    }
    if (gamepadPressed('a') && S.upgradeSel >= 0) {
      initAudio();
      pickUpgrade(S.upgradeSel);
    }
    return;
  }
  if (gamepadPressed('start')) {
    initAudio();
    togglePause();
    return;
  }
  if (S.state === 'paused') {
    if (gamepadPressed('down')) browseBestiary(1);
    if (gamepadPressed('up')) browseBestiary(-1);
    if (gamepadPressed('a')) spawnBestiaryEntry();
    return;
  }
  if (S.state === 'menu' && !S.modelChosen) {
    // a pad in hand means no hover: keep one pill focused
    if (S.modelSel < 0 && gamepadConnected()) S.modelSel = Math.max(0, modelChoices().findIndex((c) => c.id === rememberedChoice()));
    if (gamepadPressed('left') || gamepadPressed('up')) moveModelSel(-1);
    if (gamepadPressed('right') || gamepadPressed('down')) moveModelSel(1);
    if (gamepadPressed('a') && S.modelSel >= 0) {
      initAudio();
      flow.chooseModel(modelChoices()[S.modelSel]!.id);
    }
    return;
  }
  if (gamepadPressed('a')) {
    initAudio();
    if (canStart() || canRestart()) flow.startGame();
  }
}

export function initInput(handlers: FlowHandlers): void {
  flow = handlers;
  window.addEventListener('keydown', (e: KeyboardEvent) => {
    if (S.state === 'menu' && !S.modelChosen) {
      // title-screen model chooser: 1/2/3, arrows/A-D to move, Enter to confirm
      if (e.code === 'Digit1' || e.code === 'Digit2' || e.code === 'Digit3') {
        initAudio();
        const pick = modelChoices()[Number(e.code.slice(5)) - 1];
        if (pick) handlers.chooseModel(pick.id);
        return;
      }
      if (e.code === 'ArrowLeft' || e.code === 'KeyA' || e.code === 'ArrowUp' || e.code === 'KeyW') {
        moveModelSel(-1);
        return;
      }
      if (e.code === 'ArrowRight' || e.code === 'KeyD' || e.code === 'ArrowDown' || e.code === 'KeyS') {
        moveModelSel(1);
        return;
      }
      if ((e.code === 'Enter' || e.code === 'Space') && S.modelSel >= 0) {
        initAudio();
        handlers.chooseModel(modelChoices()[S.modelSel]!.id);
        return;
      }
    }
    S.keys[e.code] = true;
    if (BLOCK_DEFAULT.includes(e.code)) e.preventDefault();
    initAudio();
    if (e.code === 'Backquote') {
      toggleDebug();
      return;
    }
    if (S.state === 'debug') {
      debugKeydown(e);
      return;
    }
    if (S.state === 'upgrade') {
      if (e.code === 'Digit1') pickUpgrade(0);
      if (e.code === 'Digit2') pickUpgrade(1);
      if (e.code === 'Digit3') pickUpgrade(2);
      return;
    }
    if (e.code === 'KeyP' || e.code === 'Escape') togglePause();
    if (S.state === 'paused') {
      // bestiary browsing while paused
      if (e.code === 'ArrowDown' || e.code === 'KeyS') {
        browseBestiary(1);
        return;
      }
      if (e.code === 'ArrowUp' || e.code === 'KeyW') {
        browseBestiary(-1);
        return;
      }
      if (e.code === 'Enter' || e.code === 'KeyE') {
        spawnBestiaryEntry();
        return;
      }
    }
    if (e.code === 'KeyG' && S.state === 'playing') {
      requestLlmEnemy(); // AI Director: design + spawn a new enemy
      return;
    }
    if (e.code === 'KeyB' && S.state === 'playing') {
      requestLlmBoss(); // AI Director: design + spawn a BOSS
      return;
    }
    if (e.code === 'Enter' || e.code === 'Space') {
      if (canStart() || canRestart()) handlers.startGame();
    }
  });
  window.addEventListener('keyup', (e: KeyboardEvent) => {
    S.keys[e.code] = false;
  });
  window.addEventListener('mousemove', (e: MouseEvent) => {
    if ((e.target as HTMLElement | null)?.closest?.('#llm-panel, #llm-toggle')) return;
    S.mouse.x = e.clientX;
    S.mouse.y = e.clientY;
    mouseTookAim(); // reticle follows the mouse again until the right stick moves
    S.upgradeSel = -1; // card focus goes back to hover
  });
  window.addEventListener('mousedown', (e: MouseEvent) => {
    if (S.state === 'menu' && !S.modelChosen) {
      if ((e.target as HTMLElement | null)?.closest?.('#llm-panel, #llm-toggle')) return;
      initAudio();
      const i = S.modelRects.findIndex((r) => e.clientX >= r.x && e.clientX <= r.x + r.w && e.clientY >= r.y && e.clientY <= r.y + r.h);
      if (i >= 0) handlers.chooseModel(modelChoices()[i]!.id);
      return;
    }
    if (S.state === 'paused' && bestiarySpawnRect) {
      const r = bestiarySpawnRect;
      if (e.clientX >= r.x && e.clientX <= r.x + r.w && e.clientY >= r.y && e.clientY <= r.y + r.h) {
        spawnBestiaryEntry();
        return;
      }
    }
    if ((e.target as HTMLElement | null)?.closest?.('#llm-panel, #llm-toggle')) return;
    initAudio();
    if (S.state === 'upgrade') {
      for (let i = 0; i < S.cardRects.length; i++) {
        const r = S.cardRects[i];
        if (!r) continue;
        if (
          S.mouse.x >= r.x &&
          S.mouse.x <= r.x + r.w &&
          S.mouse.y >= r.y &&
          S.mouse.y <= r.y + r.h
        ) {
          pickUpgrade(i);
          return;
        }
      }
      return;
    }
    if (canStart() || canRestart()) handlers.startGame();
    S.mouse.down = true;
  });
  window.addEventListener('mouseup', () => {
    S.mouse.down = false;
  });
  window.addEventListener('wheel', (e: WheelEvent) => {
    if (S.state === 'debug') {
      debugWheel(e.deltaY);
      return;
    }
    if (S.state !== 'paused') return;
    if (e.deltaY > 0) browseBestiary(1);
    else if (e.deltaY < 0) browseBestiary(-1);
  });
  window.addEventListener('blur', () => {
    if (S.state === 'playing') S.state = 'paused';
    S.mouse.down = false;
    for (const k in S.keys) S.keys[k] = false;
  });
  document.addEventListener('contextmenu', (e) => e.preventDefault());
}
