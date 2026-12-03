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

import { S, newPlayer } from './state';
import { rand } from './utils';
import { ctx, drawBackground, updateStars } from '../render/canvas';
import { resetDashWake, updatePlayer } from './player';
import {
  collideBullets,
  updateBullets,
  updateEnemies,
  updateFloaters,
  updateFxLists,
  updateParticles,
  updatePowerups,
} from './sim';
import {
  resetOrbs,
  updateLaser,
  updateMissiles,
  updateNovaPulse,
  updateOrbs,
  updatePointDefense,
  updateTurrets,
} from './weapons';
import { updateWaves } from './waves';
import { nextThreshold, upgradesRemaining } from './upgrades';
import {
  drawBullets,
  drawEnemies,
  drawFloaters,
  drawLaser,
  drawLightning,
  drawMissiles,
  drawNovas,
  drawDashWake,
  drawOrbs,
  drawParticles,
  drawPlayer,
  drawPowerups,
  drawTurrets,
} from '../render/draw';
import { drawBanner, drawHUD, drawReticle } from '../render/hud';
import { drawGameOver, drawMenu, drawPaused, drawUpgradeOverlay } from '../render/overlays';
import { initInput, pollInput } from './input';
import { terminateAllLlmEnemies } from './llm-enemies';
import { debugLogEvent, drawDebug } from './debug';
import { resetStats } from './stats';
import { prepareLlmTemplate, resetBossHpChain } from '../ai/enemy-generator';
import { modelChoices, getLocalModel, rememberedChoice, setLocalModel } from '../ai/backend';
import { gamepadConnected } from './gamepad';
import type { ModelChoice } from '../ai/backend';
import type { LlmProgress } from '../ai/llm';

/** Latest progress of the on-device load (null until one has started). */
let localProgress: LlmProgress | null = null;
let templatePrepared = false;

/** Mirror on-device load progress into S. */
function showLocalProgress(p: LlmProgress): void {
  S.llmLoaded = p.loaded;
  S.llmTotal = p.total;
  if (p.phase !== 'ready') {
    S.llmPhase = p.phase;
    S.llmMessage = p.message ?? '';
    return;
  }
  // engine ready: the director is only usable once the prompt template is
  // prefilled (several seconds on the GPU), so the menu waits for that
  if (templatePrepared) {
    S.llmPhase = 'ready';
    S.llmMessage = getLocalModel().label;
    return;
  }
  templatePrepared = true;
  S.llmPhase = 'prefilling';
  S.llmMessage = getLocalModel().label;
  prepareLlmTemplate().then(
    () => {
      S.llmPhase = 'ready';
      S.llmMessage = getLocalModel().label;
      debugLogEvent(true, `director ready (${getLocalModel().label})`);
    },
    () => {
      S.llmPhase = 'error';
      S.llmMessage = 'prompt prefill failed';
    },
  );
}

/** Kick off the on-device model load at the menu; progress mirrors into S. */
function preloadLocalLlm(): void {
  if (localProgress && localProgress.phase !== 'error') {
    showLocalProgress(localProgress);
    return;
  }
  localProgress = { phase: 'checking', loaded: 0, total: 0 };
  showLocalProgress(localProgress);
  const report = (p: LlmProgress): void => {
    localProgress = p;
    showLocalProgress(p);
    if (p.phase === 'ready') debugLogEvent(true, 'on-device model ready');
  };
  // dynamic import keeps @litert-lm/core out of the main bundle
  void import('../ai/llm')
    .then(({ ensureLlm }) => ensureLlm(report))
    .catch((err: unknown) => {
      // ensureLlm reports its own failures through the callback; this also
      // covers the dynamic import itself failing
      if (localProgress?.phase !== 'error') {
        report({ phase: 'error', loaded: 0, total: 0, message: String(err) });
      }
      debugLogEvent(false, 'model load failed: ' + String(err).slice(0, 120));
    });
}

/* ---------------- main update ---------------- */
function update(dt: number): void {
  updateStars(dt);
  updatePlayer(dt);
  updateBullets(dt);
  updateEnemies(dt);
  collideBullets();
  updateMissiles(dt, true);
  updateTurrets(dt);
  updatePointDefense(dt);
  updateLaser(dt);
  updateOrbs(dt);
  updateNovaPulse(dt);
  updatePowerups(dt);
  updateWaves(dt);
  updateParticles(dt);
  updateFloaters(dt);
  updateFxLists(dt);
  S.chainCd = Math.max(0, S.chainCd - dt);
  if (S.combo > 0) {
    S.comboTimer -= dt;
    if (S.comboTimer <= 0) {
      S.combo = 0;
      S.multiplier = 1;
    }
  }
  S.shake *= Math.exp(-5.5 * dt);
  if (S.shake < 0.05) S.shake = 0;
  S.redFlash = Math.max(0, S.redFlash - dt * 1.2);
  S.reticleKick = Math.max(0, S.reticleKick - dt * 30);
  if (S.waveBanner) {
    S.waveBanner.life -= dt;
    if (S.waveBanner.life <= 0) S.waveBanner = null;
  }
  S.bullets = S.bullets.filter((b) => !b.dead);
  S.eBullets = S.eBullets.filter((b) => !b.dead);
  S.turretBullets = S.turretBullets.filter((b) => !b.dead);
  S.enemies = S.enemies.filter((e) => !e.dead);
  S.powerups = S.powerups.filter((u) => !u.dead);
  // unlock thresholds queue the upgrade for the next wave instead of
  // interrupting mid-combat; maxed rosters pay a milestone bonus instead
  while (S.score >= nextThreshold()) {
    S.upgradeIdx++;
    if (upgradesRemaining() > 0) S.pendingUnlocks++;
    else S.score += 1000;
  }
}

function updateFrozen(dt: number): void {
  // paused & upgrade: world frozen, only cosmetic fx fade
  S.laserActive = false;
  updateStars(dt);
  updateParticles(dt);
  updateFloaters(dt);
  updateFxLists(dt);
  S.shake *= Math.exp(-5.5 * dt);
  if (S.shake < 0.05) S.shake = 0;
  S.redFlash = Math.max(0, S.redFlash - dt * 1.2);
  if (S.waveBanner) {
    S.waveBanner.life -= dt;
    if (S.waveBanner.life <= 0) S.waveBanner = null;
  }
}

function updateAmbient(dt: number): void {
  // menu & gameover: keep the world running behind the overlay
  S.laserActive = false;
  updateStars(dt);
  updateBullets(dt);
  updateEnemies(dt);
  updateMissiles(dt, false);
  updateParticles(dt);
  updateFloaters(dt);
  updateFxLists(dt);
  S.shake *= Math.exp(-5.5 * dt);
  if (S.shake < 0.05) S.shake = 0;
  S.redFlash = Math.max(0, S.redFlash - dt * 1.2);
  if (S.waveBanner) {
    S.waveBanner.life -= dt;
    if (S.waveBanner.life <= 0) S.waveBanner = null;
  }
  S.bullets = S.bullets.filter((b) => !b.dead);
  S.eBullets = S.eBullets.filter((b) => !b.dead);
  S.turretBullets = S.turretBullets.filter((b) => !b.dead);
  S.enemies = S.enemies.filter((e) => !e.dead);
}

/* ---------------- game flow ---------------- */
export function startGame(): void {
  terminateAllLlmEnemies(); // free any workers left over from the previous run
  S.score = 0;
  S.newBest = false;
  S.combo = 0;
  S.comboTimer = 0;
  S.multiplier = 1;
  S.enemies = [];
  S.bullets = [];
  S.eBullets = [];
  S.particles = [];
  S.powerups = [];
  S.floaters = [];
  S.missiles = [];
  S.turretBullets = [];
  S.novas = [];
  S.lightningFx = [];
  S.owned = {};
  S.upgradeIdx = 0;
  S.choices = [];
  S.cardRects = [];
  S.upgradeSel = -1;
  S.turretAngle = 0;
  S.turretFire = [];
  S.turretAim = [];
  S.orbAngle = 0;
  resetOrbs();
  resetDashWake();
  S.chainCd = 0;
  S.novaTimer = 0;
  S.pdTimer = 0;
  S.regenTimer = 0;
  S.overdrive = 0;
  S.dashCd = 0;
  S.secondWindUsed = false;
  S.pendingUnlocks = 0;
  S.laserActive = false;
  S.laserTick = 0;
  S.wave = 0;
  S.spawnQueue = [];
  S.wavePhase = 'break';
  S.breakTimer = 1.1;
  S.waveBanner = null;
  S.shake = 0;
  S.redFlash = 0;
  resetStats();
  resetBossHpChain();
  S.player = newPlayer(S.W, S.H);
  S.state = 'playing';
}

/* ---------------- drawing ---------------- */
function render(): void {
  drawBackground();
  ctx.save();
  if (S.shake > 0.2) ctx.translate(rand(-S.shake, S.shake), rand(-S.shake, S.shake));
  drawParticles();
  drawNovas();
  drawDashWake();
  drawPowerups();
  drawEnemies();
  drawBullets();
  drawMissiles();
  drawLightning();
  drawLaser();
  drawTurrets();
  drawPlayer();
  drawOrbs();
  drawFloaters();
  ctx.restore();
  if (S.state === 'playing' && S.player.alive && S.player.hp === 1) {
    ctx.fillStyle = `rgba(255,45,80,${0.05 + 0.05 * Math.sin(S.time * 7)})`;
    ctx.fillRect(0, 0, S.W, S.H);
  }
  if (S.state === 'playing' || S.state === 'upgrade') {
    drawHUD();
    drawBanner();
  }
  if (S.state === 'paused') drawPaused();
  if (S.state === 'debug') drawDebug();
  if (S.state === 'menu') drawMenu();
  if (S.state === 'gameover') drawGameOver();
  if (S.state === 'upgrade') drawUpgradeOverlay();
  if (S.redFlash > 0) {
    ctx.fillStyle = `rgba(255,40,60,${S.redFlash * 0.5})`;
    ctx.fillRect(0, 0, S.W, S.H);
  }
  drawReticle();
}

/* ---------------- main loop ---------------- */
let last = performance.now();
function frame(now: number): void {
  const dt = Math.min((now - last) / 1000, 0.033);
  last = now;
  S.time += dt;
  pollInput(dt);
  if (S.state === 'playing') {
    update(dt);
  } else {
    if (S.state === 'paused' || S.state === 'upgrade' || S.state === 'debug') updateFrozen(dt);
    else updateAmbient(dt);
  }
  render();
  requestAnimationFrame(frame);
}

/**
 * Title-screen choice: nothing loads before this. Sets the backend (and the
 * on-device model) and brings it up; the menu then waits for readiness.
 */
function chooseModel(choice: ModelChoice): void {
  if (S.modelChosen) return;
  S.modelChosen = true;
  setLocalModel(choice);
  debugLogEvent(null, `director model chosen: ${choice}`);
  preloadLocalLlm();
}

export function initGame(): void {
  // unselected by default: hover highlights; arrows or a pad focus one.
  // With a pad connected there is no hover, so focus the remembered choice.
  S.modelSel = gamepadConnected() ? modelChoices().findIndex((c) => c.id === rememberedChoice()) : -1;
  initInput({ startGame, chooseModel });
  requestAnimationFrame(frame);
}
