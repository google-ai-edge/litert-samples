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

import { clamp } from '../game/utils';
import { S, up } from '../game/state';
import { averageSpawnHp, averageBuiltinSurvival } from '../game/stats';
import { floatText } from '../game/fx';
import { sfx } from '../game/audio';
import { ensureRosterFingerprints, knownFingerprints, spawnLlmEnemy, spawnWorkerEnemy, simulateLlmBrain } from '../game/llm-enemies';
import { allEntries, hasStats, recordLlmFingerprint, recordLlmSpawn, samplesNeeded } from './enemy-catalog';
import { describeFingerprint, findSimilar } from './fingerprint';
import type { LlmSimResult } from '../game/llm-enemies';
import type { LlmCatalogEntry } from './enemy-catalog';
import { BUILTIN_ENEMIES } from './builtin-enemies';
import { BASTION_DEF } from './composite-enemy';
import { debugLogDef, debugLogEvent, emitPanelStream, emitToolProgress } from '../game/debug';
import type { ToolCallProgress } from '../game/debug';
import { UPG } from '../game/upgrades';
import type { Conversation, ConversationConfig, Engine, FunctionDeclaration, JsonValue, Message } from '@litert-lm/core';
import type { DeathEffect, EnemyPart, Facing, GamePhase, LlmEnemyDef, SnakeSpec } from '../game/types';
import { mountKey, parseMount } from '../game/composite';
import { defByName, partCandidates } from './roster';
import { CUSTOM_COMPOSITE_DEPTH, MAX_COMPOSITE_DEPTH } from '../game/composite';
import { SNAKE_CUSTOM_MAX_LENGTH, SNAKE_CUSTOM_MIN_LENGTH, SNAKE_DEFAULT_LENGTH, SNAKE_MIN_LENGTH } from '../game/snake';
import { checkPlan, drawBodyPlan, planSummary, planText } from './body-plan';
import { BOSS_MIN_TYPES, bufferedDefs, hasBoss, regularCount, regularTarget, releasePerWave, stageBoss, stageRegular, takeBoss, takeRegular } from './design-buffer';
import { bossDef, isCatalogDef } from './roster';
import type { SimFingerprint } from '../game/types';
import type { SimStateTrace } from '../game/llm-enemies';
import { CLASS_BUDGET, FEATURES, FEATURE_COST, budgetRulesText, checkBudget, checkPartClasses, checkSnake, checkUsedVerbs, repairPartClasses, tidySnakeComposites } from './feature-budget';
import type { Feature } from './feature-budget';
import type { BodyPlan } from './body-plan';
import { vfsRead, vfsWrite } from './vfs';
import { isGreyscale, pickDesignColor, requestedColor } from './palette';
import { describeThinking, getLocalModel, localThinking, onThinkingChange } from './backend';
import { FST_ROSTER_NOTES, FST_TEXT_REFERENCE, compileFst, formatFstText, formatPartsText, formatSnakeText, fstFeatures, fstRosterArg, parseFstSpec, parsePartsText, parseSnakeText, trimFstToBudget } from './fst-spec';
import type { FstSpec } from './fst-spec';
import { economyHp, measuredDps } from './hp-economy';
import { SET_SIZE, allThemes, designSetForWave, setRange, setTheme, themeDue, themeText } from './themes';
import { makeVertexScales } from '../game/llm-enemies';
import { briefSummary, briefText, drawBrief } from './design-brief';
import type { DesignBrief, EnemyClass } from '../game/types';

// read through a function: S.state narrows after a guard, but the game keeps
// running across awaits, so re-checks must defeat that narrowing
const gameState = (): GamePhase => S.state;

// NOTE: @litert-lm/core is only imported dynamically (inside runGeneration)
// so the ~200 kB wasm-binding library stays out of the main game bundle.

/** FST tool declaration: stats plus the declarative behavior program (text form). */
const DESIGN_TOOL_DECL: FunctionDeclaration = {
  name: 'design_enemy',
  description:
    'Create an enemy from a behavior program (see BEHAVIOR LANGUAGE) plus its stats. The engine validates the program, simulates it, checks the class budget and stages the design.',
  parameters: {
    type: 'object',
    properties: {
      plan: {
        type: 'string',
        description: 'FIRST, one or two sentences: the idea, how it satisfies the brief, and which states. Your only place to think.',
      },
      name: { type: 'string', description: 'Short unique enemy name' },
      description: { type: 'string', description: 'Scan-data blurb shown to the player' },
      sides: { type: 'integer', description: 'Polygon sides, 3-8' },
      radius: { type: 'number', description: 'Body radius in px, 8-30' },
      toughness: { type: 'number', description: 'HP multiplier 0.5-1.5 on the engine-computed class hp (default 1)' },
      speed: { type: 'number', description: 'Max speed px/s, 40-260' },
      points: { type: 'integer', description: 'Score value, 50-600' },
      attackCooldown: { type: 'number', description: 'Seconds between shots, 0-3 (0 = passive)' },
      bulletSpeed: { type: 'number', description: 'Bullet speed px/s, 120-420' },
      irregular: { type: 'boolean', description: 'On/off: a deliberately misshapen silhouette (default false; most designs are regular)' },
      spikes: { type: 'number', description: 'Stellation 0-1: 0.3 serrated, 0.6 a star, 1 long thorns' },
      symmetry: { type: 'integer', description: 'Rotational symmetry 2-5; omit for none' },
      mirror: { type: 'boolean', description: 'Mirror symmetry across the nose axis (outline and single mounts reflected)' },
      bulletSize: { type: 'number', description: 'Projectile radius px, 2-10' },
      aspect: { type: 'number', description: 'Arm length as a multiple of radius, 1-3 (1 = plain polygon)' },
      aspectSymmetry: { type: 'integer', description: 'Arms the aspect stretches into, 1-6 (2 = elongated, 1 = teardrop, 3+ = star); tips are mounts "tip0".."tipN-1"' },
      nose: {
        type: 'string',
        description: 'What leads on the nose axis when facing player/heading: "corner" (vertex 0, default) or "edge" (edge 0 and its spike lead — a stellated body points a thorn forward). On a 3-sided body the edge spikes outreach the corner nose, so a spiky triangle that should point forward wants nose "edge" or spikes under 0.3',
      },
      facing: { type: 'string', description: '"spin" | "player" (nose tracks the player) | "heading" (nose follows velocity)' },
      deathEffect: {
        type: 'string',
        description: 'none | ring (bullet ring). To release enemies on death, carry them as parts',
      },
      parts: {
        type: 'string',
        description: 'Composite body as TEXT: REF@MOUNT, REF@MOUNT(CHILD@MOUNT, ...) e.g. SHOOTER@0, SHARD@tip1 (large/boss only)',
      },
      color: { type: 'string', description: 'Optional colour, hex ("#ff3b3b") or a name (red, orange, gold, green, teal, cyan, blue, purple, magenta, pink...). A player request that names a colour gets it; otherwise it is used only when no design already wears that hue, else the engine assigns one' },
      snake: { type: 'string', description: 'SNAKE body (LARGE or BOSS only): this design is the HEAD; the body is a repeated pattern of existing designs, then x and the length, e.g. "MINI, MINI, SHOOTER x 24" (4-40 segments, ~30 typical). A LARGE snake uses single-shape segments; a BOSS snake may make up to 20% of its segments composite designs. Segments follow the head; a dead segment frees everything behind it as loose enemies. Counts as carrying (cost 2)' },
      behavior: {
        type: 'string',
        description: 'The behavior program as TEXT: one state per line, clauses separated by |, no quotes or braces — see BEHAVIOR LANGUAGE',
      },
    },
    required: ['name', 'description', 'sides', 'radius', 'speed', 'points', 'behavior'],
  },
};

/** The tools the director can call. */
function toolDecls(): FunctionDeclaration[] {
  return [DESIGN_TOOL_DECL];
}

/** Theme requests: one tool, no design. */
const THEME_TOOL_DECL: FunctionDeclaration = {
  name: 'set_theme',
  description: 'Set the theme for the upcoming 10-wave set. Every design in that set will be asked to fit it.',
  parameters: {
    type: 'object',
    properties: {
      title: { type: 'string', description: 'Two or three words, e.g. "Glass Hornets", "Rust Tide"' },
      description: { type: 'string', description: 'One sentence: who these enemies are and what makes the set feel different' },
      look: { type: 'string', description: 'One phrase on silhouettes: sides, arms, spikes, symmetry, size' },
      play: { type: 'string', description: 'One phrase on how they move and fight (ranges, patterns, tempo)' },
    },
    required: ['title', 'description', 'look', 'play'],
  },
};

/** The theme request: invent a faction for the next set, unlike the previous ones. */
function themePrompt(set: number): string {
  const r = setRange(set);
  const previous = allThemes().map((t) => `waves ${setRange(t.set).from}-${setRange(t.set).to}: ${t.title} (${t.look}; ${t.play})`);
  const names = allEntries().filter((e) => e.success).map((e) => e.def.name);
  return [
    `Waves ${r.from}-${r.to} are a new SET of ten waves. Invent its THEME: a coherent enemy faction or idea that the`,
    'whole set will be built around — every design requested during it must fit the theme in name, description,',
    'silhouette (sides, arms, spikes, symmetry) and behavior (ranges, patterns, tempo). Make it distinct from the',
    previous.length ? `previous themes: ${previous.join('; ')}.` : 'unthemed opening waves (the greyscale roster).',
    names.length ? `Existing designs (the new set replaces them): ${names.slice(-12).join(', ')}.` : '',
    'Call set_theme now with title, description, look and play.',
  ]
    .filter(Boolean)
    .join('\n');
}

/**
 * Synthesize conversation history as if the model created the roster itself
 * through design_enemy calls. This few-shot teaches the call format and
 * completeness (description and behavior are present in every example).
 */
interface RosterStep {
  name: string;
  args: Record<string, JsonValue>;
  response: Record<string, JsonValue>;
}

let rosterStepsCache: RosterStep[] | null = null;

function rosterSteps(): RosterStep[] {
  if (rosterStepsCache) return rosterStepsCache;
  rosterStepsCache = [];
  for (const def of [...BUILTIN_ENEMIES, BASTION_DEF]) {
    const behavior = fstRosterArg(def.name);
    if (!behavior) continue;
    const notes = FST_ROSTER_NOTES[def.name];
    const args: Record<string, JsonValue> = {
      ...(notes ? { plan: notes.plan } : {}), // first: the model generates fields in this order
      name: def.name,
      description: def.description,
      sides: def.sides,
      radius: def.radius,
      maxHp: def.maxHp,
      speed: def.speed,
      points: def.points,
      attackCooldown: def.attackCooldown,
      bulletSpeed: def.bulletSpeed,
      behavior: formatFstText(behavior as unknown as FstSpec, notes?.comment),
    };
    if (def.aspect !== undefined) args['aspect'] = def.aspect;
    if (def.aspectSymmetry !== undefined) args['aspectSymmetry'] = def.aspectSymmetry;
    if (def.facing !== undefined) args['facing'] = def.facing;
    if (def.parts) args['parts'] = formatPartsText(def.parts);
    if (def.snake) args['snake'] = formatSnakeText(def.snake);
    rosterStepsCache.push({ name: 'design_enemy', args, response: { ok: true, name: def.name, status: 'staged' } });
  }
  return rosterStepsCache;
}

/** Roster history in litert-lm message format. */
function rosterHistory(): Message[] {
  const out: Message[] = [];
  for (const step of rosterSteps()) {
    out.push({
      role: 'assistant',
      content: '',
      tool_calls: [{ type: 'function', function: { name: step.name, arguments: step.args } }],
    });
    out.push({
      role: 'tool',
      content: [{ type: 'tool_response', name: step.name, response: step.response }],
    });
  }
  return out;
}

/**
 * Template configs to try, in order. The tools are declared here, in the
 * prefilled preface, because the shim engine hands AutoToolChat this
 * template instead of building a conversation from its own config — so
 * every tool the run binds must already be in the prefix. The wasm
 * prompt-template formatter rejects bare declarations ("undefined value");
 * the wrapped FunctionTool format is the proven winner, kept first, with a
 * tool-less prefix as the last resort.
 */
// enableConstrainedDecoding is a per-model flag (backend.ts LOCAL_MODELS):
// it only makes sense with tools declared, so the tool-less fallback never
// sets it. If a variant fails to create with it on, the loader logs the
// error and falls through to the next variant.

// thinking and the tool call share this budget; a thinking model that runs
// out mid-thought produces no design at all (seen at 6000 with the 26B)
const LOCAL_MAX_OUTPUT_TOKENS = 12000;

const TEMPLATE_VARIANTS: Array<{ label: string; config: () => ConversationConfig }> = [
  {
    label: 'preface.tools (wrapped FunctionTool)',
    config: () => ({
      preface: {
        messages: [{ role: 'system', content: buildSystemPrompt() }, ...rosterHistory()],
        tools: toolDecls().map((decl) => ({ type: 'function', function: decl })),
        extra_context: { enable_thinking: localThinking() },
      },
      enableConstrainedDecoding: getLocalModel().constrainedDecoding,
      sessionConfig: { maxOutputTokens: LOCAL_MAX_OUTPUT_TOKENS },
    }),
  },
  {
    label: 'preface without tools',
    config: () => ({
      preface: {
        messages: [{ role: 'system', content: buildSystemPrompt() }, ...rosterHistory()],
        extra_context: { enable_thinking: localThinking() },
      },
      sessionConfig: { maxOutputTokens: LOCAL_MAX_OUTPUT_TOKENS },
    }),
  },
];

/**
 * Generations in flight, by sequence number. The on-device model runs one
 * at a time (its conversation is single-threaded); the server backend runs
 * up to the panel's PAR setting at once, each on its own conversation.
 */
const active = new Map<number, GenRequest>();
/** Generations currently running (the offline evaluator waits on this). */
export function generationsInFlight(): number {
  return active.size;
}
/** Milliseconds until the refill loop will try again after failures (0 = now). */
export function directorBackoffMs(): number {
  return Math.max(0, retryAt - performance.now());
}
const inFlight = (mode: GenMode): number => [...active.values()].filter((r) => r.mode === mode).length;
function maxConcurrent(): number {
  return 1;
}
/** Consecutive busy-skips by the auto director (self-heals via template reset). */
let busyStreak = 0;

/** One AI-director toast slot: replaces any stale one so statuses never overlap. */
function aiToast(txt: string, color: string): void {
  S.floaters = S.floaters.filter((f) => !f.txt.startsWith('AI DIRECTOR'));
  floatText(S.W / 2, S.H * 0.24, txt, color, 14, 2.5);
}

// Conversation.clone() is broken in the current wasm build ("Dependency task
// is invalid" even on a settled, primed template), so instead of forking we
// REUSE the template conversation directly: the static prefill is paid once
// at load, every generation appends only a small delta, and the context is
// rebuilt (full prefill) once the token budget runs out.
const TEMPLATE_REBUILD_TOKENS = 120000; // window is 128000; leave room for a full generation
let rebuildPending = false;
let resetPending = false; // conversation lost/stuck — delete + rebuild before the next use
let buildPromise: Promise<Conversation> | null = null;

async function buildTemplate(): Promise<Conversation> {
  const { ensureLlmTemplate, resetLlmTemplate } = await import('./llm');
  for (const variant of TEMPLATE_VARIANTS) {
    const t0 = performance.now();
    try {
      const template = await ensureLlmTemplate(variant.config);
      debugLogEvent(
        null,
        `template: conversation created (${variant.label}${variant.label.includes('tools') && getLocalModel().constrainedDecoding ? ', constrained decoding' : ''})`,
      );
      await template.sendMessage(
        'You have absorbed the reference implementations. Reply with exactly: READY',
      );
      debugLogEvent(
        true,
        `template ready (${variant.label}) in ${Math.round(performance.now() - t0)}ms`,
      );
      return template;
    } catch (err) {
      debugLogEvent(
        false,
        `template variant "${variant.label}" failed: ${String(err).slice(0, 100)}`,
      );
      await resetLlmTemplate();
    }
  }
  throw new Error('all template variants failed');
}

/** The shared, primed template conversation (rebuilds when stale/poisoned). */
async function getTemplate(): Promise<Conversation> {
  if (rebuildPending || resetPending) {
    rebuildPending = false;
    resetPending = false;
    buildPromise = null;
    // Safe point to free the old conversation: getTemplate only runs between
    // generations (the on-device backend runs one at a time), so no turn is
    // using it. resetLlmTemplate tolerates an already-deleted object.
    const { resetLlmTemplate } = await import('./llm');
    await resetLlmTemplate();
  }
  if (!buildPromise) {
    buildPromise = buildTemplate().catch((err: unknown) => {
      buildPromise = null;
      throw err;
    });
  }
  return buildPromise;
}

/**
 * HP economy: the boss chain is the ceiling-setter. The first boss is
 * OVERSEER at 60 (doubled by design); each generated boss takes 1.5x the
 * previous boss's HP, bounded by the damage-based cap (30s of measured
 * player dps) so it can never shrink. Non-boss designs cap at 50% of the
 * current boss HP.
 */
const BOSS_HP_START = 60;
let bossHpChain = BOSS_HP_START;
/** A new run starts the boss hull chain over (the catalog of designs carries on). */
export function resetBossHpChain(): void {
  bossHpChain = BOSS_HP_START;
}

/** HP ceiling for generated bosses (1.5x chain, damage-cap bounded). */
function nextBossHp(): number {
  const dpsCap = Math.round(30 * S.stats.lastRoundDps);
  const next = Math.min(Math.round(bossHpChain * 1.5), Math.max(bossHpChain, dpsCap));
  bossHpChain = next;
  return next;
}

/** HP ceiling for non-boss designs: 50% of the largest boss. */
function maxHpCap(): number {
  return Math.round(bossHpChain * 0.5);
}

/**
 * Class for a regular generation. The opening requests replace the
 * greyscale roster role for role — two small (CHASER / MINI), two medium
 * (SHOOTER / WEAVER), one large (BASTION) — so the takeover has a design
 * for every slot it fills; after that the class is rolled, large becoming
 * more likely later.
 */
function pickEnemyClass(): 'tiny' | 'small' | 'medium' | 'large' {
  const have = (cls: string): number =>
    allEntries().filter((e) => e.success && e.def.enemyClass === cls).length +
    bufferedDefs().filter((d) => d.enemyClass === cls).length +
    [...active.values()].filter((r) => r.mode === 'enemy' && r.cls === cls).length;
  if (have('tiny') < 1) return 'tiny';
  if (have('small') < 1) return 'small';
  if (have('medium') < 2) return 'medium';
  if (have('large') < 1) return 'large';
  // weighted roll: tiny half as often as any other size; large grows a
  // little with the wave
  const weights: Array<['tiny' | 'small' | 'medium' | 'large', number]> = [
    ['tiny', 0.5],
    ['small', 1],
    ['medium', 1],
    ['large', Math.min(1, 0.5 + S.wave * 0.03)],
  ];
  let roll = Math.random() * weights.reduce((n, [, w]) => n + w, 0);
  for (const [cls, w] of weights) {
    roll -= w;
    if (roll <= 0) return cls;
  }
  return 'medium';
}

/** Per-class stat windows (hp bounded by the non-boss cap). */
function classCaps(cls: 'tiny' | 'small' | 'medium' | 'large'): {
  minRadius: number;
  maxRadius: number;
  hpMax: number;
} {
  const cap = maxHpCap();
  // tiny is the only class that goes below radius 10: fodder that comes in
  // fives. Small starts at 10 so "small" stops meaning "as small as allowed".
  if (cls === 'tiny') return { minRadius: 5, maxRadius: 9, hpMax: Math.min(3, cap) };
  if (cls === 'small') return { minRadius: 10, maxRadius: 15, hpMax: Math.min(12, cap) };
  if (cls === 'medium') return { minRadius: 13, maxRadius: 22, hpMax: Math.min(Math.round(cap * 0.7), 60) };
  return { minRadius: 22, maxRadius: 30, hpMax: cap };
}

type GenMode = 'enemy' | 'boss' | 'theme' | 'custom';
type GenRequest =
  | { mode: 'enemy'; cls: 'tiny' | 'small' | 'medium' | 'large' }
  | { mode: 'boss'; cls?: undefined }
  | { mode: 'theme'; set: number; cls?: undefined }
  // the player typed a request into the director panel: built to the
  // letter, with no class window, budget, hp economy or similarity gates
  | { mode: 'custom'; request: string; cls?: undefined };

function describeRequest(req: GenRequest): string {
  if (req.mode === 'boss') return 'BOSS';
  if (req.mode === 'theme') return `theme for waves ${setRange(req.set).from}-${setRange(req.set).to}`;
  if (req.mode === 'custom') return `requested enemy "${req.request.slice(0, 40)}${req.request.length > 40 ? '…' : ''}"`;
  return req.cls + ' enemy';
}

/** Player requests typed while the director is busy wait their turn here. */
const customQueue: string[] = [];
/** Designs one player request may produce (a squad, a carrier plus escorts). */
const MAX_CUSTOM_DESIGNS = 4;

/**
 * The panel's request box: design and spawn exactly what the player asked
 * for, right now. Runs when the director is free, else after the current
 * generation.
 */
export function requestCustomEnemy(request: string): void {
  const text = request.trim().slice(0, 400);
  if (!text) return;
  if (S.state === 'menu' || S.state === 'gameover') {
    debugLogEvent(null, 'start a run first — requests go to the arena');
    return;
  }
  if (active.size >= maxConcurrent()) {
    customQueue.push(text);
    debugLogEvent(null, `director busy — "${text.slice(0, 40)}" queued (${customQueue.length} waiting)`);
    return;
  }
  startGeneration({ mode: 'custom', request: text }, 'manual');
}

/**
 * Watchdog: a generation that never settles (a hung request, a stuck
 * worker) would otherwise count as in flight forever and silently end
 * auto generation for the rest of the run. Each run gets a sequence
 * number; when its timer fires the director is released, the remote
 * request aborted, the on-device template marked for a rebuild, and the
 * buffer refill resumes.
 */
const GENERATION_TIMEOUT_MS = 240_000;
let runSeq = 0;

function releaseDirector(seq: number, why: string): void {
  if (!active.has(seq)) return;
  active.delete(seq);
  if (why) debugLogEvent(false, why);
  // the player's requests come before the buffer refill
  while (customQueue.length && active.size < maxConcurrent() && S.state !== 'menu' && S.state !== 'gameover') {
    if (!startGeneration({ mode: 'custom', request: customQueue.shift()! }, 'manual')) break;
  }
  ensureBuffer();
}

/** Original regular designs so far: in the catalog or waiting in the buffer. */
function originalTypeCount(): number {
  return allEntries().filter((e) => e.success && e.def.enemyClass !== 'boss').length + regularCount();
}

/**
 * Failure backoff for the refill loop. A generation that fails before the
 * model even answers (a template that cannot be created, a dead server)
 * used to be retried the instant it failed — 5,000 failures in nine
 * minutes in one session log. Each consecutive failure doubles the wait,
 * from 15 s up to 5 min; a success resets it.
 */
let failStreak = 0;
let retryAt = 0;
let retryTimer: number | null = null;

function noteGenerationFailure(): void {
  failStreak++;
  const wait = Math.min(300_000, 15_000 * Math.pow(2, failStreak - 1));
  retryAt = performance.now() + wait;
  debugLogEvent(null, `director: ${failStreak} consecutive failure${failStreak > 1 ? 's' : ''} — next attempt in ${Math.round(wait / 1000)}s`, true);
  if (retryTimer !== null) clearTimeout(retryTimer);
  retryTimer = window.setTimeout(() => {
    retryTimer = null;
    ensureBuffer();
  }, wait + 50);
}

function noteGenerationSuccess(): void {
  failStreak = 0;
  retryAt = 0;
}

/**
 * Background refill: the director designs ahead of the waves, starting a
 * generation in every free slot (one on-device, PAR on the server) until
 * the buffer holds regularTarget() regular designs and a boss is staged.
 */
export function ensureBuffer(): void {
  if (!autoDirectorOn) return;
  if (S.state === 'menu' || S.state === 'gameover') return;
  if (performance.now() < retryAt) return; // backing off after failures
  // fill every free slot: the theme first (one at a time, invented
  // THEME_LEAD waves ahead), then regular designs up to the target counting
  // the ones in flight, then the boss once enough originals exist
  while (active.size < maxConcurrent()) {
    const due = themeDue(S.wave);
    let started = false;
    if (due !== null) {
      if (inFlight('theme')) break;
      started = startGeneration({ mode: 'theme', set: due }, 'auto');
    } else if (regularCount() + inFlight('enemy') < regularTarget()) {
      started = startGeneration({ mode: 'enemy', cls: pickEnemyClass() }, 'auto');
    } else if (!hasBoss() && !inFlight('boss') && originalTypeCount() >= BOSS_MIN_TYPES) {
      started = startGeneration({ mode: 'boss' }, 'auto');
    }
    if (!started) break;
  }
}

/**
 * The single entry point for every director request. Generations are
 * strictly serialized: the on-device conversation is single-threaded, and
 * the server conversation, the spawn counter and the panel stream are all
 * shared state — two runs at once interleave their messages and thoughts.
 * Auto requests stage their design in the buffer; a manual request (the
 * G / B keys) spawns its design immediately.
 */
function startGeneration(req: GenRequest, source: 'manual' | 'auto'): boolean {
  // the run is over only in these states — the upgrade screen and pause
  // are fine (the wave-end release lands while the upgrade picker is up)
  if (S.state === 'menu' || S.state === 'gameover') return false;
  if (active.size >= maxConcurrent()) {
    if (source === 'manual') debugLogEvent(null, 'director busy — request ignored');
    return false;
  }
  const seq = ++runSeq;
  active.set(seq, req);
  armWatchdog(seq, req);
  debugLogEvent(
    null,
    `${source === 'auto' ? 'buffer: ' : ''}${describeRequest(req)} requested (wave ${Math.max(1, S.wave)}, buffer ${regularCount()}/${regularTarget()}${hasBoss() ? ' + boss' : ''}${active.size > 1 ? `, ${active.size} in flight` : ''})`,
  );
  if (source === 'manual') aiToast(`AI DIRECTOR: DESIGNING ${describeRequest(req).toUpperCase()}...`, req.mode === 'boss' ? '#ff4dd2' : '#c9fbff');
  void runGeneration(req.mode, req.cls, source === 'manual', seq, req.mode === 'theme' ? req.set : undefined, req.mode === 'custom' ? req.request : undefined)
    .catch((err: unknown) => {
      const msg = String(err);
      if (/busy/i.test(msg)) {
        // the wasm conversation reports busy while a turn winds down; a
        // streak means it is stuck — rebuild the template between runs
        busyStreak++;
        debugLogEvent(null, 'director busy — waiting for the next request');
        if (busyStreak >= 2) {
          busyStreak = 0;
          resetPending = true;
          debugLogEvent(null, 'busy streak — template will be rebuilt on the next request');
        }
        return;
      }
      debugLogEvent(false, `${source === 'auto' ? 'buffer ' : ''}generation failed: ` + msg.slice(0, 400));
      if (source === 'auto') noteGenerationFailure();
      if (source === 'manual') aiToast('AI DIRECTOR OFFLINE', '#ff5cf4');
      console.error('[llm-director]', err);
    })
    .finally(() => {
      disarmWatchdog(seq);
      releaseDirector(seq, '');
    });
  return true;
}

/**
 * The generation watchdog. It is armed when the request is queued and
 * re-armed when its first turn actually starts (an on-device run can wait
 * minutes for the engine, which is not its generation time). When it
 * fires it stops the turn — the server stream is aborted, the on-device
 * stream cancelled, which also stops the wasm from decoding a runaway
 * reply — and the run then ends on its own and releases the director. A
 * run whose design already landed is just cut short, not failed. If the
 * run still has not ended a while later, the director is released anyway.
 */
const watchdogs = new Map<number, ReturnType<typeof setTimeout>>();
const WATCHDOG_GRACE_MS = 20_000;
function armWatchdog(seq: number, req: GenRequest): void {
  disarmWatchdog(seq);
  watchdogs.set(
    seq,
    setTimeout(() => {
      watchdogs.delete(seq);
      const run = runStates.get(seq);
      if (run) {
        run.stopTurn = true;
        run.cancelStream?.();
      }
      resetPending = true;
      const landed = (run?.spawned ?? 0) > 0;
      debugLogEvent(landed ? null : false, `generation watchdog: ${describeRequest(req)} took over ${GENERATION_TIMEOUT_MS / 1000}s — ${landed ? 'its design had landed; the rest of the turn is cut' : 'the turn is cut'}`);
      watchdogs.set(
        seq,
        setTimeout(() => {
          watchdogs.delete(seq);
          if (active.has(seq)) releaseDirector(seq, `generation watchdog: ${describeRequest(req)} did not stop — released the director`);
        }, WATCHDOG_GRACE_MS),
      );
    }, GENERATION_TIMEOUT_MS),
  );
}
function disarmWatchdog(seq: number): void {
  const t = watchdogs.get(seq);
  if (t !== undefined) clearTimeout(t);
  watchdogs.delete(seq);
}

/** Fire-and-forget: design + spawn a new enemy right now (manual key). */
export function requestLlmEnemy(): void {
  startGeneration({ mode: 'enemy', cls: pickEnemyClass() }, 'manual');
}

/** Fire-and-forget: design + spawn a BOSS right now (manual key). */
export function requestLlmBoss(): void {
  startGeneration({ mode: 'boss' }, 'manual');
}

/** User toggle: whether the director designs ahead and releases per wave. */
let autoDirectorOn = true;

export function setAutoDirectorEnabled(on: boolean): void {
  autoDirectorOn = on;
  ensureBuffer();
}

export function autoDirectorEnabled(): boolean {
  return autoDirectorOn;
}

/** Boss waves: every 5th from wave 10 (the wave-5 boss is skipped). */
function isBossWave(wave: number): boolean {
  return wave >= 10 && wave % SET_SIZE === 0; // a boss closes every 10-wave set
}

/**
 * Wave start: release one buffered regular design into the arena, and on
 * boss waves the buffered boss (or the milestone stand-in if the director
 * has fallen behind), then keep the buffer topped up in the background.
 */
export function autoQueryAfterWave(): void {
  if (!autoDirectorOn) return;
  // one design per wave
  let released = 0;
  for (let i = 0; i < releasePerWave(); i++) {
    const staged = takeRegular();
    if (!staged) break;
    spawnLlmEnemy(staged.def);
    recordLlmFingerprint(staged.def.name, staged.fingerprint);
    debugLogEvent(true, `${staged.def.name}: released from the buffer (wave ${S.wave})`);
    released++;
  }
  if (!released) debugLogEvent(null, `buffer empty at wave ${S.wave} — the director is behind`);
  if (isBossWave(S.wave)) {
    const b = takeBoss();
    if (b) {
      spawnBoss(b.def);
    } else {
      // nothing staged: the newest catalog boss (or OVERSEER) holds the milestone
      const stand = bossDef();
      spawnWorkerEnemy(stand);
      if (isCatalogDef(stand)) recordLlmSpawn(stand);
      debugLogEvent(null, `boss wave ${S.wave} with no staged boss — ${stand.name} stands in`);
    }
  }
  ensureBuffer();
}

/** Consume an AutoToolChat stream: text/thought deltas stream to the panel. */
async function consumeStream(
  stream: ReadableStream<Message>,
  messageText: (m: Message) => string,
  shouldStop: () => boolean = () => false,
  onReader?: (cancel: () => void) => void,
): Promise<{ full: string; thoughts: string; runaway?: boolean }> {
  const reader = stream.getReader();
  onReader?.(() => void reader.cancel().catch(() => undefined));
  let full = '';
  let thoughts = '';
  let runaway = false;
  for (;;) {
    if (shouldStop()) {
      await reader.cancel().catch(() => undefined);
      break;
    }
    const { done, value } = await reader.read();
    if (done) break;
    const thought = value.channels?.['thought'];
    if (thought) {
      thoughts += thought;
      emitPanelStream('thought', thought);
    }
    const delta = messageText(value);
    if (delta) {
      full += delta;
      emitPanelStream('chunk', delta);
      if (isRunaway(full)) {
        runaway = true;
        await reader.cancel().catch(() => undefined);
        break;
      }
    }
  }
  return runaway ? { full, thoughts, runaway } : { full, thoughts };
}

/**
 * A reply that is repeating itself: the last stretch of text occurs
 * several times already, or the text is far longer than any design. Checked
 * on every chunk, cheaply (one search of the tail over the whole text).
 */
const RUNAWAY_CHARS = 12_000;
const RUNAWAY_WINDOW = 160;
const RUNAWAY_REPEATS = 4;
function isRunaway(text: string): boolean {
  if (text.length > RUNAWAY_CHARS) return true;
  if (text.length < RUNAWAY_WINDOW * RUNAWAY_REPEATS) return false;
  const tail = text.slice(-RUNAWAY_WINDOW);
  let n = 0;
  for (let i = text.indexOf(tail); i >= 0 && n < RUNAWAY_REPEATS; i = text.indexOf(tail, i + 1)) n++;
  return n >= RUNAWAY_REPEATS;
}

// a thinking change is a template/conversation setting: rebuild on the next run
onThinkingChange(() => {
  resetPending = true;
  debugLogEvent(null, `thinking: ${describeThinking()} — conversation will be rebuilt`);
});

/** `name`, or the first `name 2`, `name 3`... not yet taken by the catalog or the buffer. */
function uniqueName(name: string): string {
  let n = name;
  for (let i = 2; defByName(n) || bufferedDefs().some((d) => d.name === n); i++) n = `${name} ${i}`;
  return n;
}

/** Per-run state shared by the tool executors of one generation. */
interface RunState {
  /** Designs delivered by this run (0 until the first spawn lands). */
  spawned: number;
  /** The last rejected spawn call's arguments: the next call merges over them, so a fix can resend only what changed. */
  stash: Record<string, JsonValue> | null;
  /** Why the last spawn call was rejected (feeds the correction loop); null once one lands. */
  lastRejection: string | null;
  /** FST style: the validated program of the design being created (attached to its def). */
  program: FstSpec | null;
  /** Repeat detector: the last submitted arguments (minus plan) and how many times they came back unchanged. */
  lastKey: string | null;
  repeats: number;
  /** Set when the run has told the model to stop calling the tool: the turn ends instead of looping to the round limit. */
  stopTurn: boolean;
  /** A design that failed the body-plan match twice keeps its own tree: the plan is waived for this run. */
  waivePlan: boolean;
  /** What the program validator changed in the design being created (reported with the spawn result). */
  programNotes: string[];
  /** Cancels the on-device stream being read right now (the watchdog's way to stop a runaway turn). */
  cancelStream: (() => void) | null;
  /** Structural rejections so far, by kind: the second of a kind (or the third overall) is repaired instead of rejected. */
  strikes: { plan: number; classes: number; budget: number; radius: number; snake: number };
}

/** Whether the run has failed enough that a structural fault is repaired rather than sent back. */
function lenient(run: RunState, kind: keyof RunState['strikes']): boolean {
  const total = Object.values(run.strikes).reduce((n, k) => n + k, 0);
  return run.strikes[kind] >= 1 || total >= 2;
}

/**
 * Run a generation, healing a lost template conversation: if the wasm binding
 * has dropped the shared Conversation (BindingError: cannot pass deleted
 * object), rebuild it once and retry — unless the run already spawned
 * something (a retry would create a second enemy) or the watchdog has
 * already handed the director to a newer run.
 */
/** The state of every in-flight run, for the watchdog. */
const runStates = new Map<number, RunState>();

async function runGeneration(mode: GenMode, cls: 'tiny' | 'small' | 'medium' | 'large' | undefined, immediate: boolean, seq: number, themeSet?: number, request?: string): Promise<void> {
  const run: RunState = { spawned: 0, lastRejection: null, program: null, stash: null, lastKey: null, repeats: 0, stopTurn: false, waivePlan: false, programNotes: [], cancelStream: null, strikes: { plan: 0, classes: 0, budget: 0, radius: 0, snake: 0 } };
  runStates.set(seq, run);
  try {
    await runGenerationOnce(mode, cls, immediate, run, seq, themeSet, request);
  } catch (err) {
    const msg = String(err);
    if (run.spawned === 0 && seq === runSeq && !resetPending && /BindingError|deleted object/i.test(msg)) {
      debugLogEvent(false, 'template conversation lost — rebuilding and retrying');
      resetPending = true;
      await runGenerationOnce(mode, cls, immediate, run, seq, themeSet, request);
      return;
    }
    throw err;
  } finally {
    runStates.delete(seq);
  }
}

/**
 * Hand a validated, simulated design to the game: spawn it now (manual
 * requests) or stage it in the buffer for a later wave.
 */
function deliverDesign(def: LlmEnemyDef, fingerprint: SimFingerprint | null, mode: GenMode, immediate: boolean): void {
  noteGenerationSuccess();
  // two concurrent runs can pick the same name before either lands
  const unique = uniqueName(def.name);
  if (unique !== def.name) {
    debugLogEvent(null, `${def.name} renamed ${unique}: a concurrent run took the name`);
    def.name = unique;
  }
  def.themeSet = designSetForWave(Math.max(1, S.wave));
  if (immediate) {
    if (mode === 'boss' || (mode === 'custom' && def.enemyClass === 'boss')) spawnBoss(def);
    else {
      spawnLlmEnemy(def);
      recordLlmFingerprint(def.name, fingerprint);
    }
    return;
  }
  if (mode === 'boss') stageBoss({ def, fingerprint });
  else stageRegular({ def, fingerprint });
  aiToast(`AI DIRECTOR: ${def.name} READY (${regularCount()}/${regularTarget()}${hasBoss() ? ' + BOSS' : ''})`, '#c9fbff');
}

async function runGenerationOnce(mode: GenMode, cls: 'tiny' | 'small' | 'medium' | 'large' | undefined, immediate: boolean, run: RunState, seq: number, themeSet?: number, request?: string): Promise<void> {
  const genStart = performance.now();
  void ensureRosterFingerprints();
  // a player request has no brief or body plan: the request is the brief
  const custom = mode === 'custom';
  const brief: DesignBrief | null = custom ? null : drawBrief(mode === 'boss' ? 'boss' : cls);
  if (brief) debugLogEvent(null, `brief: ${briefSummary(brief)}`);
  // some large and boss requests ask for a snake instead of a parts tree
  const snakePlan: SnakePlan | null = !custom && (mode === 'boss' || cls === 'large') && Math.random() < snakeRequestShare() ? drawSnakePlan(mode === 'boss') : null;
  const plan: BodyPlan | null = snakePlan ? null : mode === 'boss' ? drawBodyPlan('boss') : cls === 'large' ? drawBodyPlan('large') : null;
  if (plan) debugLogEvent(null, `body plan: ${planSummary(plan)}`);
  if (snakePlan) debugLogEvent(null, `snake plan: ${snakePlan.length} segments, pattern of ${snakePlan.patternLen}${snakePlan.composites ? `, up to ${snakePlan.composites} composite` : ''}`);

  const argStr = (args: Record<string, JsonValue>, key: string): string =>
    typeof args[key] === 'string' ? (args[key] as string).trim() : '';

  // pause/debug/upgrade don't end the run — the enemy just spawns once the
  // game resumes; only these states do
  const runOver = (): boolean => gameState() === 'gameover' || gameState() === 'menu';
  const RUN_OVER: JsonValue = { ok: false, error: 'the run is over; stop creating enemies' };
  // bosses may carry up to 6 parts (checkBossParts), regular designs 4;
  // a player request gets the boss allowance
  const maxParts = mode === 'boss' || custom ? 6 : 4;
  // a player request may call for several designs (a squad, a carrier and
  // its escorts); every other request is exactly one
  const maxDesigns = custom ? MAX_CUSTOM_DESIGNS : 1;
  const doneMessage = custom ? `this request's limit of ${MAX_CUSTOM_DESIGNS} designs is reached; stop calling the tool` : 'an enemy was already created; stop calling the tool';

  /**
   * Everything after sanitizeDef, shared by both spawn tools: the class
   * window (or boss finalization), the dry run, the verb / aim / similarity
   * gates, then delivery. `label` names the attempt in event logs (the file
   * path or the design name); `logDef` records it in the debug code tab.
   */
  const validateAndDeliver = async (
    def: LlmEnemyDef,
    label: string,
    logDef: (outcome: string, ok: boolean) => void,
  ): Promise<JsonValue> => {
    const reject = (error: string, outcome = error): JsonValue => {
      run.lastRejection = error;
      if (/does not match the BODY PLAN/.test(error)) run.strikes.plan++;
      else if (/cannot carry|cannot be a node hub/.test(error)) run.strikes.classes++;
      else if (/feature budget exceeded/.test(error)) run.strikes.budget++;
      else if (/far outside the .* window/.test(error)) run.strikes.radius++;
      else if (/this request is for a SNAKE/.test(error)) run.strikes.snake++;
      logDef(outcome, false);
      debugLogEvent(false, `${label}: ${outcome}`);
      return { ok: false, error };
    };
    if (brief) def.brief = brief;
    const adjusted: string[] = [...run.programNotes];
    if (snakePlan && !def.snake) {
      // asked twice for a snake and still none: the body is built from the
      // plan out of designs the head may carry
      const body = lenient(run, 'snake') ? synthesizeSnake(snakePlan, mode === 'boss' ? 'boss' : 'large', def.name) : null;
      if (!body) return reject(`this request is for a SNAKE: pass the snake argument (a pattern of existing designs, then x and the length, e.g. "MINI, MINI, SHOOTER x ${snakePlan.length}"); parts on the head are optional`);
      def.snake = body;
      adjusted.push(`snake body added: ${body.pattern.join(', ')} x ${body.length} (the request was for a snake; pass the snake argument yourself next time)`);
    }
    if (def.snake && def.snake.length < SNAKE_MIN_LENGTH && !custom) {
      // "x 5" after a five-design pattern: the model counted the pattern, not the body
      const want = snakePlan?.length ?? SNAKE_DEFAULT_LENGTH;
      adjusted.push(`snake length ${def.snake.length} -> ${want} (the number after x is the total number of segments; the pattern repeats to fill it)`);
      def.snake.length = want;
    }
    if (def.snake && !custom) {
      // (after the length fix: the composite allowance is a share of the real length)
      const tidy = tidySnakeComposites(def, mode === 'boss' ? 'boss' : 'large');
      if (tidy) adjusted.push(tidy);
    }
    if (!custom) {
      // a design that keeps failing the same structural rule is bent to it
      // here (small models never manage the exact fix): the plan is waived,
      // parts of the wrong class are swapped for allowed ones
      if (lenient(run, 'plan') && plan && !run.waivePlan) {
        run.waivePlan = true;
        debugLogEvent(null, `${def.name}: body plan waived — the design keeps its own parts tree`);
      }
      if (lenient(run, 'classes')) {
        const notes: string[] = [];
        if (repairPartClasses(def.parts, mode === 'boss' ? 'boss' : cls!, notes)) run.waivePlan = true;
        adjusted.push(...notes);
      }
    }
    if (custom) {
      // as asked: the stats stand, every verb is allowed, and the class is
      // read off the body so the runtime caps (fire rate, summon pacing)
      // fit what was built
      def.custom = true;
      def.enemyClass = customClass(def);
      def.features = [...FEATURES];
      delete def.toughness;
    } else if (mode === 'boss') {
      const bossError = finalizeBoss(def, run.waivePlan ? null : plan);
      if (bossError) return reject(bossError + (def.program && /feature budget exceeded/.test(bossError) ? ' Features are read off the behavior program: remove the enter clause (dash / blink / shield / spawn / charge) or the fire clause you are dropping, or the deathEffect argument.' : ''));
    } else {
      const fit = applyClassWindow(def, cls!, run.waivePlan ? null : plan, lenient(run, 'radius'));
      if ('error' in fit) return reject(fit.error + (def.program && /feature budget exceeded/.test(fit.error) ? ' Features are read off the behavior program: remove the enter clause (dash / blink / shield / spawn / charge) or the fire clause you are dropping, or the deathEffect argument.' : ''));
      adjusted.push(...fit.adjusted);
    }
    for (const note of adjusted) debugLogEvent(null, `${def.name}: adjusted ${note}`);
    const sim = await simulateLlmBrain(def);
    if (runOver()) {
      logDef('run ended during validation', false);
      return RUN_OVER;
    }
    if (!sim.ok) {
      const threw = /Error|exception|undefined|null/i.test(sim.reason);
      return reject(
        `brain failed the 6s movement simulation: ${sim.reason}.` +
          (sim.stateTrace
            ? ` ${describeTrace(sim.stateTrace)}`
            : threw
              ? ' The brain threw — fix the code (helpers take the arguments their docs show: blend takes [vector, weight] pairs, drive takes api and a vector).'
              : ' The enemy must actively move every tick via api.acc or api.vel.'),
        `simulation failed (${sim.reason})`,
      );
    }
    // program designs are compared by program shape (a finite move menu
    // makes movement fingerprints collide by construction); brains by fingerprint
    const gate = custom
      ? null // the player asked for it; only the dry run stands between the request and the arena
      : (checkUsedVerbs(def, sim.used) ??
        aimRejection(sim, brief, def.program as FstSpec | null) ??
        (mode === 'boss' ? null : def.program ? programShapeRejection(def) : similarityRejection(def, sim)));
    if (gate) return reject(gate);
    run.spawned++;
    run.lastRejection = null;
    deliverDesign(def, sim.fingerprint, mode, immediate);
    const status = immediate ? 'spawned' : 'staged';
    logDef(status, true);
    debugLogEvent(true, `${def.name}: ${status}${label === def.name ? '' : ` from ${label}`} (sim moved ${Math.round(sim.moved)}px)`);
    return {
      ok: true,
      name: def.name,
      class: def.enemyClass ?? null,
      radius: def.radius,
      maxHp: def.maxHp,
      ...(adjusted.length ? { adjusted } : {}),
      simMovedPx: Math.round(sim.moved),
      status: immediate ? 'spawned' : 'staged for an upcoming wave',
      ...(custom && run.spawned < maxDesigns
        ? { next: `spawned. If the player's request calls for more, design the next one now (${maxDesigns - run.spawned} left; ${def.name} can be a part of it); otherwise stop.` }
        : {}),
    };
  };

  const executeSpawnFromFile = async (argsIn: Record<string, JsonValue>): Promise<JsonValue> => {
    if (runOver()) return RUN_OVER;
    if (run.spawned >= maxDesigns) return { ok: false, error: doneMessage };
    // a rejected design is kept: the next call may resend only the fields it changes
    const args: Record<string, JsonValue> = run.stash ? { ...run.stash, ...argsIn } : argsIn;
    // identical resubmissions fail identically: say so, then stop the turn
    const { plan: _p, ...noPlan } = args;
    const key = JSON.stringify(noPlan);
    if (key === run.lastKey) {
      run.repeats++;
      // a tree the model cannot bend to the plan on the second try is
      // accepted as its own shape (small models never manage the exact match)
      if (run.repeats === 1 && !run.waivePlan && /does not match the BODY PLAN/.test(run.lastRejection ?? '')) {
        run.waivePlan = true;
        run.repeats = 0;
        debugLogEvent(null, `${argStr(args, 'name') || argStr(args, 'path')}: body plan waived — the design keeps its own parts tree`);
      } else if (run.repeats >= 2) {
        // the turn ends here (small models repeat the call until the round
        // limit); the correction pass that follows names the real fault and
        // asks for a different design, not the same one again
        run.stopTurn = true;
        run.lastRejection =
          `${run.lastRejection ?? 'the same failure'} You sent this exact design three times; it can never pass as it is. ` +
          'Change the design itself — a different move, state chain, parts or stats — not just the wording.';
        return { ok: false, error: 'STOP: this is the same design a third time; it fails the same way every time. Do not call the tool again this turn.' };
      } else return {
        ok: false,
        error:
          `you resubmitted the SAME design; it will fail the same way (${run.lastRejection ?? 'see above'}). ` +
          'Change the program — a different move in the state that holds, a different transition, or a different state chain.',
      };
    }
    run.lastKey = key;
    run.repeats = 0;
    const result = await executeSpawnFromFileInner(args);
    const failed = !!result && typeof result === 'object' && !Array.isArray(result) && (result as Record<string, JsonValue>)['ok'] === false;
    run.stash = failed ? args : null;
    if (failed && typeof (result as Record<string, JsonValue>)['error'] === 'string') {
      (result as Record<string, JsonValue>)['error'] += ' (The rest of the design is kept: resend only the fields you change.)';
    }
    return result;
  };

  const executeSpawnFromFileInner = async (args: Record<string, JsonValue>): Promise<JsonValue> => {
    const path = argStr(args, 'path');
    const src = vfsRead(path);
    if (src === null) return { ok: false, error: `no such file: ${path} — write it first with the write tool` };
    const description = argStr(args, 'description');
    const def = sanitizeDef({ ...args, code: src }, pickDesignColor(mode === 'boss'), maxParts, custom);
    if (typeof def !== 'string' && run.program) def.program = run.program;
    if (typeof def === 'string') {
      run.lastRejection = def;
      debugLogDef(path, description, src, def, false);
      debugLogEvent(false, `${path}: ${def}`);
      return { ok: false, error: def };
    }
    const logDef = (outcome: string, ok: boolean): void => debugLogDef(def.name, description, src, outcome, ok);
    return validateAndDeliver(def, path, logDef);
  };

  const onToolProgress = (e: ToolCallProgress): void => {
    emitToolProgress(e);
    if (e.status === 'started') debugLogEvent(null, `tool ${e.name} running…`);
    else if (e.status === 'error') debugLogEvent(false, `tool ${e.name} error: ${e.error ?? ''}`);
  };

  /**
   * FST style: validate the behavior program, compile its readable summary
   * into the VFS, attach the parsed FstSpec to the design, and hand off to
   * the validation pipeline (class window, budget, dry run, gates, deliver).
   * Features are read off the program, never declared by the model.
   */
  const executeDesignEnemy = async (argsIn: Record<string, JsonValue>): Promise<JsonValue> => {
    if (runOver()) return RUN_OVER;
    if (run.spawned >= maxDesigns) return { ok: false, error: doneMessage };
    const args: Record<string, JsonValue> = run.stash ? { ...run.stash, ...argsIn } : argsIn;
    const spec = parseFstSpec(args['behavior']);
    if (typeof spec === 'string') {
      run.stash = args;
      run.lastRejection = `behavior program rejected: ${spec}`;
      debugLogEvent(false, run.lastRejection);
      return { ok: false, error: run.lastRejection + ' (The rest of the design is kept: resend only the fields you change.)' };
    }
    const name = str(args['name'], 'PHANTOM').replace(/[^A-Za-z0-9 _-]/g, '').trim() || 'PHANTOM';
    const description = str(args['description'], '');
    const path = `/enemies/${name.toLowerCase().replace(/[^a-z0-9]+/g, '_')}.js`;
    const { behavior: _behavior, ...rest } = args;
    // over budget twice: the cheapest verbs go, then the death effect
    const budgetClass = mode === 'boss' ? 'boss' : cls;
    if (budgetClass && !custom && lenient(run, 'budget')) {
      const given = (v: JsonValue | undefined): boolean => (Array.isArray(v) ? v.length > 0 : typeof v === 'string' && !/^\s*(n\/a|null|none|no|false|-|0)?\s*$/i.test(v));
      const carries = given(rest['parts']) || given(rest['snake']);
      const death = String(rest['deathEffect'] ?? 'none').toLowerCase() !== 'none';
      const budget = CLASS_BUDGET[budgetClass];
      let fixed = (carries ? FEATURE_COST.parts : 0) + (death ? FEATURE_COST.death : 0);
      const dropped: string[] = trimFstToBudget(spec, budget, fixed);
      const verbs = (): number => fstFeatures(spec).reduce((n, f) => n + FEATURE_COST[f], 0);
      if (death && fixed + verbs() > budget) {
        rest['deathEffect'] = 'none';
        fixed -= FEATURE_COST.death;
        dropped.push('deathEffect');
      }
      // a class that need not carry loses its parts before it loses everything else
      if (carries && !rest['snake'] && budgetClass !== 'large' && budgetClass !== 'boss' && fixed + verbs() > budget) {
        delete rest['parts'];
        dropped.push('parts');
      }
      if (dropped.length) debugLogEvent(null, `${name}: trimmed to the ${budgetClass.toUpperCase()} budget — dropped ${dropped.join(', ')}`);
    }
    run.programNotes = spec.notes ?? [];
    delete spec.notes;
    for (const note of run.programNotes) debugLogEvent(null, `${name}: ${note}`);
    vfsWrite(path, compileFst(spec, name.toUpperCase(), description));
    run.program = spec;
    return executeSpawnFromFile({ ...rest, path, features: fstFeatures(spec) });
  };

  /** Theme request: record the set's theme (title, description, look, play). */
  const executeSetTheme = async (args: Record<string, JsonValue>): Promise<JsonValue> => {
    if (themeSet === undefined) return { ok: false, error: 'no theme was requested' };
    const title = str(args['title'], '').slice(0, 40);
    const description = str(args['description'], '').slice(0, 200);
    const look = str(args['look'], '').slice(0, 160);
    const play = str(args['play'], '').slice(0, 160);
    if (!title || !description || !look || !play) return { ok: false, error: 'set_theme needs title, description, look and play — all non-empty strings' };
    setTheme({ set: themeSet, title, description, look, play });
    run.spawned++; // the request is fulfilled
    noteGenerationSuccess();
    const r = setRange(themeSet);
    debugLogEvent(true, `theme for waves ${r.from}-${r.to}: ${title} — ${description}`);
    aiToast(`WAVES ${r.from}-${r.to}: ${title.toUpperCase()}`, '#ffd24d');
    return { ok: true, set: themeSet, title };
  };

  const executors: Record<string, (a: Record<string, JsonValue>) => Promise<JsonValue>> = {
    set_theme: executeSetTheme,
    design_enemy: executeDesignEnemy,
  };
  const tools = (mode === 'theme' ? [THEME_TOOL_DECL] : toolDecls()).map((decl) => {
    const fn = executors[decl.name];
    if (!fn) throw new Error(`no executor for tool ${decl.name}`);
    return {
      ...decl,
      execute: async (a: Record<string, JsonValue>): Promise<JsonValue> => fn(a),
    };
  });
  const { messageText } = await import('./llm');
  const { AutoToolChat } = await import('@litert-lm/core');
  const template = await getTemplate();
  // AutoToolChat runs the streaming tool loop; thought + text deltas stream
  // through its filter unharmed (only bare tool_call chunks are withheld).
  // The shim engine hands back our prepared template (tools already in
  // its prefilled preface) instead of an unprefilled conversation.
  const chat = new AutoToolChat({
    engine: { createConversation: async () => template } as unknown as Engine,
    tools,
    // correction passes across turns can accumulate tool calls; the
    // correction loop bounds the run
    recurringToolCallLimit: 12,
    onToolProgress,
  });
  const send = async (text: string): Promise<{ full: string; thoughts: string }> => {
    const r = await consumeStream(chat.sendMessageStreaming(text), messageText, () => run.stopTurn, (cancel) => (run.cancelStream = cancel));
    run.cancelStream = null;
    if (r.runaway) {
      // the model lost itself repeating lines: the turn is cut and the
      // correction pass asks for the call once
      run.stopTurn = true;
      run.lastRejection = 'your reply ran away, repeating the same lines over and over, and was cut off. Call design_enemy ONCE with the complete design — every state written a single time.';
      debugLogEvent(false, `the reply repeated itself and was cut off after ${r.full.length} characters`);
    }
    // a cut-off turn leaves the wasm conversation mid-generation: rebuild it before the next run
    if (run.stopTurn) resetPending = true;
    return r;
  };

  const prompt = mode === 'theme' ? themePrompt(themeSet ?? 0) : custom ? customPrompt(request ?? '') : buildUserPrompt(mode, cls, brief!, plan, snakePlan);
  // A turn whose tool call the engine cannot parse (the on-device model's
  // call syntax chokes on some characters inside string arguments) used to
  // throw and kill the whole generation; it is a rejection like any other
  // and goes through the correction loop.
  const sendTurn = async (text: string): Promise<{ full: string; thoughts: string }> => {
    run.stopTurn = false;
    emitPanelStream('begin', '', 0);
    try {
      return await send(text);
    } catch (err) {
      const msg = String(err);
      if (!/parse tool call/i.test(msg)) throw err;
      run.lastRejection =
        `the engine could not parse your tool call (${msg.replace(/^Error:\s*/, '').slice(0, 220)}). ` +
        'Re-issue it. Write behavior and parts in the TEXT form (one state per line, clauses separated by |, REF@MOUNT for parts) — no quotes, braces or brackets inside them — and keep name and description plain ASCII.';
      debugLogEvent(false, run.lastRejection);
      return { full: '', thoughts: '' };
    } finally {
      emitPanelStream('end', '', 0);
    }
  };
  armWatchdog(seq, active.get(seq) ?? { mode: 'enemy', cls: cls ?? 'medium' });
  let result = await sendTurn(prompt);
  busyStreak = 0;
  // bounded correction passes: if the run ended without a spawn but the
  // model was rejected, feed the rejection reason back so it can fix its
  // design — up to 5 passes
  const MAX_CORRECTIONS = 5;
  let corrections = 0;
  while (!run.spawned && run.lastRejection && corrections < MAX_CORRECTIONS) {
    corrections++;
    debugLogEvent(null, `correction pass ${corrections}/${MAX_CORRECTIONS} — feeding rejection back`);
    const correction = `Your design was rejected: ${run.lastRejection} Fix the issues and call the tool again — you may resend only the fields you change; the rest is kept.`;
    run.lastRejection = null; // a pass that ends with no tool call has nothing new to say
    result = await sendTurn(correction);
  }
  debugLogEvent(
    true,
    `generation finished in ${Math.round(performance.now() - genStart)}ms` +
      (corrections ? ` (${corrections} correction pass${corrections > 1 ? 'es' : ''})` : ''),
  );
  const thoughts = result.thoughts.trim();
  if (thoughts) {
    debugLogEvent(null, 'thought: ' + thoughts.trim().replace(/\s+/g, ' ').slice(0, 600));
  }
  // the shared conversation accumulates history: schedule a fresh prefill
  // before the context window runs out
  const used = await template.getTokenCount();
  if (used > TEMPLATE_REBUILD_TOKENS) {
    rebuildPending = true;
    debugLogEvent(null, `template context at ${used} tokens — rebuilding on next generation`);
  }
  const text = result.full.trim().replace(/\s+/g, ' ');
  if (text) aiToast(text.slice(0, 60), '#eaf6ff');
  if (!run.spawned && mode !== 'theme') {
    // a turn that talks instead of calling the tool is a failure like any
    // other: log what it said, and let the auto refill back off instead of
    // re-asking the same conversation right away
    debugLogEvent(false, text ? `no design produced — the model said: ${text.slice(0, 400)}` : 'no design produced');
    if (!immediate) noteGenerationFailure();
    aiToast('AI DIRECTOR: NO DESIGN PRODUCED', '#ff5cf4');
  }
}

/**
 * Sense of scale, in the units the brain sees (pixels, seconds). Player
 * numbers come from player.ts (accel 2600 px/s², damping 3.4, cap 520,
 * dash impulse 1050 for ~0.22 s, bullets 950 px/s every 0.15 s).
 */
function scaleText(): string {
  return [
    `SCALE (px, s): the arena is the whole viewport, ${Math.round(S.W)} x ${Math.round(S.H)} px right now`,
    '(s.arena each tick). Bodies are 8-30 px radius; the player ship ~12.',
    'PLAYER: top speed 520 px/s and quick to reach it — faster than any',
    'enemy (your speed stat is 40-260), so nothing catches a player who',
    'keeps moving; pressure comes from angles, numbers, prediction and',
    'cut-offs, not raw speed. Dash: 1050 px/s for 0.2 s (~200 px) every',
    '2.2 s. Bullets: 950 px/s, one every 0.15 s (0.075 with RAPID) — a',
    'body 300 px away is hit 0.3 s after the player fires.',
    'ENEMIES: bullets 120-420 px/s; api.dash ~150 px; api.blink lands',
    '0.3 s after the call. Roster speeds: CHASER 120, SHOOTER 105 (holds',
    '250-340 px), MINI 175, WEAVER 170, BASTION 55.',
    'SPAWN: enemies enter at the arena EDGE. A design that waits (ambush,',
    'freeze-when-watched, escort, lurk) must travel to the middle first —',
    'drive(api, toCenter(s)) until nearCenter(s) — and wait THERE; a body',
    'idle at the edge is a dud, and the engine drags it toward the center',
    'on its own, which looks worse than doing it yourself.',
    'DISTANCES: 100 px is point-blank (contact at ~25), 300 mid range,',
    '600 across half the arena. At 150 px/s an enemy crosses the arena in',
    '~8 s; the player in ~2.5 s. A 6 s dry run at 120 px/s covers ~700 px.',
  ].join('\n');
}

/** FST style: the same world, no JavaScript — the model fills in a behavior program. */
function buildFstSystemPrompt(): string {
  return [
    'You are the AI DIRECTOR of NEON VOID, an arcade shooter. You design new',
    'enemy types by calling design_enemy with stats and a BEHAVIOR PROGRAM',
    '(no code). Each design gets a class, a brief (what it must do) and,',
    'for large and boss classes, a body plan of parts to fill.',
    '',
    'Shape grammar players learn: triangles are weak fodder, squares shoot,',
    'diamonds evade, a body carrying parts shatters into exactly those',
    'parts. aspect (1-3) stretches the polygon into arms, aspectSymmetry',
    'how many; facing "player" keeps the nose (tip 0) on the player,',
    '"heading" points it along the velocity. spikes 0-1 stellates edges;',
    'spikes sit on EDGES and outreach the corners, so a pointed spiky head',
    'is nose "edge" (edge 0 and its spike lead) or spikes <= 0.3.',
    'HP tuning: the cap is a ceiling, not a target; the roster sits at hp',
    '1-10 and stays a credible threat. The engine assigns colors.',
    '',
    'Composite bodies (large/boss): sides/radius are the CORE; parts are',
    'EXISTING designs glued onto it: parts: [{ref: NAME, mount: "0"}, ...].',
    'mount: an edge index, "corner<i>", "spike<i>", "tip<i>" (e.g. tip0), or a group "all" /',
    '"corners" / "spikes" / "tips". A part keeps its own color, shape and',
    'behavior and breaks off ALIVE when the body dies; a part with its own',
    '"parts" is a node (that design as a hub carrying children). Square',
    'parts fire for free through fire kind "turrets".',
    'SNAKES (large/boss, instead of or as well as parts): snake: MINI, MINI,',
    'SHOOTER x 24 — your design is the HEAD; the named designs repeat down',
    'the body (4-40 segments, ~30 typical), each a full enemy that follows',
    'the path the head took. A dead segment frees everything behind it as',
    'loose enemies. LARGE snakes use single-shape segments; BOSS snakes may',
    'make up to 20% of segments composite. Costs 2 (like carrying).',
    '',
    scaleText(),
    '',
    budgetRulesText(),
    '',
    FST_TEXT_REFERENCE,
    '',
    'Write the plan field FIRST (one or two sentences) — it is your only',
    'place to think — then the stats, then the program. # lines inside the',
    'program are comments.',
    '',
    'Your previous design_enemy calls in this conversation built the roster;',
    'each shows one technique. New designs combine techniques into',
    'something the roster does not do yet, and must satisfy the brief.',
  ].join('\n');
}

/** Static part of the prompt — the history after it carries the roster. */
function buildSystemPrompt(): string {
  return buildFstSystemPrompt();
}

/**
 * Build the template conversation once at load time (full static prompt +
 * tool declaration, then one priming turn) so the ~4.5s GPU prefill lands
 * at the menu instead of mid-run.
 */
export function prepareLlmTemplate(): Promise<void> {
  void ensureRosterFingerprints();
  // small delay so the engine can settle right after the model-load callback
  return new Promise<void>((resolve, reject) => {
    setTimeout(() => {
      getTemplate().then(
        () => resolve(),
        (err: unknown) => {
          debugLogEvent(false, 'template prep failed: ' + String(err).slice(0, 120));
          reject(err instanceof Error ? err : new Error(String(err)));
        },
      );
    }, 250);
  });
}

/**
 * The class a player-requested design belongs to, read off what was built:
 * it sets the runtime caps (fire rate, summon pacing, ramming), nothing
 * else. A body that fires is at least medium; one that carries or summons
 * at least large; a big carrier is a boss.
 */
function customClass(def: LlmEnemyDef): EnemyClass {
  const rank: EnemyClass[] = ['tiny', 'small', 'medium', 'large', 'boss'];
  let cls: EnemyClass = def.radius >= 22 ? 'large' : def.radius >= 13 ? 'medium' : def.radius >= 10 ? 'small' : 'tiny';
  const atLeast = (c: EnemyClass): void => {
    if (rank.indexOf(c) > rank.indexOf(cls)) cls = c;
  };
  if (def.features?.includes('fire') || def.attackCooldown > 0) atLeast('medium');
  if (def.parts?.length || def.features?.includes('summon')) atLeast('large');
  if (def.parts?.length && def.radius >= 34) atLeast('boss');
  return cls;
}

/** The request for a design the player typed into the panel: their words are the whole brief. */
function customPrompt(request: string): string {
  const names = allEntries()
    .filter((e) => e.success)
    .slice(-12)
    .map((e) => e.def.name);
  const lines = [
    `PLAYER REQUEST. The player typed this into the director panel and wants exactly it, spawned right now:\n"${request}"`,
    'Build what they describe, as literally as you can. For THIS design there is NO class window, NO feature budget and NO hp economy:',
    '- any size: radius 4-80 (a body over 22 with parts is boss-scale);',
    '- any hit points: set maxHp directly (it is used as written; the engine will not rescale it)' +
      ` — the player's measured dps is ${measuredDps().toFixed(1)}, so maxHp ${Math.round(measuredDps() * 5)} lasts about five seconds of focused fire;`,
    '- any speed 20-600, any bulletSpeed 60-700, any attackCooldown 0-6, any fire pattern (the runtime fire cap follows the size: a body that fires is at least medium, 2 shots/s; large 4; boss 8);',
    '- any features: every action and fire kind is allowed;',
    `- parts: optional, up to 6, any designs, nested up to ${CUSTOM_COMPOSITE_DEPTH - 1} levels deep (a chain of segments, a tree of arms); a deathEffect if it fits;`,
    '- color: if the request names a colour, pass it (hex or a name like red); it is used as given.',
    `- snake: optional — snake: "PATTERN x LENGTH" makes this design the head of a snake whose body repeats the named designs; for a player request the length is free (${SNAKE_CUSTOM_MIN_LENGTH}-${SNAKE_CUSTOM_MAX_LENGTH}) and any designs may be segments.`,
    'If the request names something the game cannot do, do the closest thing it can and say so in the description.',
    'Each design spawns the moment it passes the 6 s dry run, so it must move on its own.',
    `If the request calls for more than one enemy (a squad, several variants, a carrier with escorts of its own), make up to ${MAX_CUSTOM_DESIGNS} designs, one tool call each, in dependency order: a design made earlier in this request can be a part of a later one. Stop when the request is met.`,
  ];
  if (names.length) lines.push(`Names already used: ${names.join(', ')}. Pick a new one unless the player named it.`);
  lines.push(partsMenuText());
  lines.push('Call design_enemy now.');
  return lines.join('\n\n');
}

/** A snake request: how long, how many designs in the repeating pattern, how many composite segments a boss may carry. */
interface SnakePlan {
  length: number;
  patternLen: number;
  composites: number;
}
/** A snake body for a plan, from single-shape designs a head of this class may carry (null when none exist). */
function synthesizeSnake(plan: SnakePlan, cls: 'large' | 'boss', headName: string): SnakeSpec | null {
  const rank: Record<string, number> = { tiny: 0, small: 1, medium: 2, large: 3, boss: 4 };
  const pool = partCandidates().filter((d) => !d.parts?.length && d.name !== headName && rank[d.enemyClass ?? 'medium']! < rank[cls]!);
  if (!pool.length) return null;
  const pattern: string[] = [];
  for (let i = 0; i < Math.max(1, plan.patternLen); i++) pattern.push(pool[Math.floor(Math.random() * pool.length)]!.name);
  return { pattern, length: plan.length };
}

/** Share of large and boss requests that ask for a snake instead of a parts tree. */
const SNAKE_REQUEST_SHARE = 0.35;
/** The offline evaluator can force snake requests (globalThis.__snakeShare). */
const snakeRequestShare = (): number => (globalThis as { __snakeShare?: number }).__snakeShare ?? SNAKE_REQUEST_SHARE;

function drawSnakePlan(boss: boolean): SnakePlan {
  const length = 18 + Math.floor(Math.random() * 15); // 18-32
  const patternLen = 1 + Math.floor(Math.random() * 3); // 1-3
  const composites = boss ? Math.floor(Math.random() * 3) : 0; // 0-2 composite segments in a boss pattern
  return { length, patternLen, composites };
}

function snakePlanText(sp: SnakePlan, boss: boolean): string {
  return [
    `SNAKE (required — this design is a snake, not a parts tree): pass snake: "PATTERN x ${sp.length}" where PATTERN names ${sp.patternLen} existing design${sp.patternLen > 1 ? 's' : ''} from PARTS AVAILABLE, separated by commas, that REPEAT down the body; the number after x is the TOTAL number of segments (${sp.length} here), not the pattern size.`,
    'A snake body counts as carrying (2) whether or not the head also carries parts, so parts on the head cost nothing extra — but they are optional.',
    'Your sides/radius/behavior describe the HEAD, which is never one of its own segments; segments are lower classes than the snake.',
    boss
      ? `A BOSS snake may put composite (multi-shape) designs in the pattern for up to 20% of the segments${sp.composites ? ` (this one: ${sp.composites} composite segment${sp.composites > 1 ? 's' : ''} in the pattern is a good target)` : ' (this one: single-shape segments are fine)'}; the head may also carry parts.`
      : 'A LARGE snake uses single-shape (non-composite) segments only.',
    'Segments trail the head along the path it took, so the head should move in sweeping curves (weave, orbit, bounce) to drag the body across the arena. A dead segment cuts the snake: everything behind it comes loose as ordinary enemies of their own designs.',
  ].join('\n');
}

function buildUserPrompt(
  mode: GenMode,
  cls: 'tiny' | 'small' | 'medium' | 'large' | undefined,
  brief: DesignBrief,
  plan: BodyPlan | null,
  snakePlan: SnakePlan | null = null,
): string {
  const successes = allEntries().filter((e) => e.success);
  const names = successes.slice(-8).map((e) => e.def.name);
  const caps = cls ? classCaps(cls) : null;
  const lines: string[] = [
    snakePlan
      ? `Create ONE ${mode === 'boss' ? 'BOSS' : 'LARGE'}-class SNAKE for an upcoming ${mode === 'boss' ? 'boss ' : ''}wave: your design is the HEAD and it MUST pass the snake argument (see SNAKE below) — about ${snakePlan.length} segments repeating a pattern of ${snakePlan.patternLen} existing design${snakePlan.patternLen > 1 ? 's' : ''}.${mode === 'boss' ? ' The engine assigns boss HP and scale itself.' : ' The class window below is enforced.'}`
      : mode === 'boss'
      ? `Create ONE BOSS-class enemy for an upcoming boss wave (around wave ${Math.max(10, Math.ceil((S.wave + 1) / 5) * 5)}). Budget 7 and it MUST carry parts (2): up to LARGE designs, built to the BODY PLAN below — fill every slot of the tree, so the fight has phases as parts break off and shatter again. The remaining 5 buys fire (2) plus abilities, or abilities alone with turrets doing the shooting for free. The engine scales your core and parts up and assigns boss HP itself (1.5x the previous boss, bounded by player dps) — do not worry about maxHp. Make it epic: this is a milestone threat.`
      : `Create ONE ${cls?.toUpperCase()}-class enemy for an upcoming wave (around wave ${Math.max(1, S.wave) + 1 + regularCount()}). The class window below is enforced: values outside it are clamped and reported, designs that ignore it (wrong size, composite parts on a small/medium request) are rejected.`,
    briefText(brief),
  ];
  const theme = themeText(designSetForWave(Math.max(1, S.wave)));
  if (theme) lines.push(theme);
  if (mode !== 'boss' && cls) {
    lines.push('WORKFLOW: one call to design_enemy with the stats and the behavior program.');
    lines.push(
      'Scale danger to the round: the built-in roster grows stronger every',
      'wave, so tune stats and aggression to feel right NOW, not forever.',
      `Last round the player averaged ${S.stats.lastRoundDps.toFixed(1)} dps and`,
      `destroyed ${S.stats.lastRoundKills} enemies. The engine sets hp from that dps (see HP): toughness 1 gives a ${cls ?? 'medium'} ${economyHp({ enemyClass: cls ?? 'medium', maxHp: 0 } as LlmEnemyDef)} hp right now.`,
      `Average enemy health over the last 200 spawns: ${averageSpawnHp().toFixed(1)} —`,
      'that is the reality baseline (most spawns are built-in fodder); a design',
      'far above it must justify itself with size, role and the wave number.',
    );
    if (cls === 'tiny') {
      lines.push(
        `TINY class: fodder — budget 0, so no features at all: no fire, no abilities, no deathEffect, no parts. Pure movement, and it comes in fives (as split shards and summons), so keep it fair: radius ${caps!.minRadius}-${caps!.maxRadius}. Make the movement itself the idea.`,
      );
    } else if (cls === 'small') {
      lines.push(
        `SMALL class: numerous and simple — budget 1, so it cannot fire, summon or carry; at most one of dash/blink/shield or a deathEffect. All of its threat is in how it moves. radius ${caps!.minRadius}-${caps!.maxRadius} (tiny is the class below 10).`,
      );
    } else if (cls === 'medium') {
      lines.push(
        `MEDIUM class: budget 3 — one real feature (fire, summon, or carry SMALL parts: 2) plus one of dash/blink/shield/deathEffect (1), or three of those. radius ${caps!.minRadius}-${caps!.maxRadius}.`,
      );
    } else {
      lines.push(
        `LARGE class: budget 5 and it MUST carry parts (2) — small or medium designs, built to the BODY PLAN below and passed as the parts argument of design_enemy (core radius ${caps!.minRadius}-${caps!.maxRadius}). That leaves 3: fire (2) + one ability, or three abilities; parts that shoot fire for free. Pick parts for what they do once they break off; at least one part should be a design of your own when you have any.`,
      );
    }
  }
  if (plan) lines.push(planText(plan, mode === 'boss' ? 'boss' : 'large', true));
  if (snakePlan) lines.push(snakePlanText(snakePlan, mode === 'boss'));
  if (mode === 'boss' || cls === 'large') lines.push(partsMenuText());
  const builtinSurv = averageBuiltinSurvival();
  if (builtinSurv > 0) {
    lines.push(
      `Under the player's current firepower, built-in enemies survive ~${builtinSurv.toFixed(1)}s`,
      'of firing on average (CHASER is hp 1, SPLITTER hp 3 + shards) — that is',
      'the credible-threat band for a non-boss design.',
    );
  }
  lines.push(`The player currently has ${S.player.hp}/${S.player.maxHp} hull. Arena ${Math.round(S.W)} x ${Math.round(S.H)} px.`);
  const ownedIds = (Object.keys(UPG) as Array<keyof typeof UPG>).filter((id) => up(id) > 0);
  const totalRanks = ownedIds.reduce((sum, id) => sum + up(id), 0);
  lines.push(
    `Player upgrades: ${totalRanks} ranks owned` +
      (ownedIds.length
        ? ' — ' + ownedIds.map((id) => `${UPG[id].name} ${up(id)}/${UPG[id].max}`).join(', ')
        : '') +
      '. Upgrades multiply player dps — account for them in hp and evasion.',
  );
  // survival stats for the two most recently generated designs that
  // have enough samples (3 instances up to medium, 2 for large, 1 boss)
  const unsampled = allEntries().filter((e) => e.spawnCount > 0 && !hasStats(e));
  const recent = allEntries()
    .filter((e) => hasStats(e))
    .sort((a, b) => b.lastSpawnAt - a.lastSpawnAt)
    .slice(0, 2);
  if (unsampled.length) {
    lines.push(
      'No stats yet (too few instances to judge): ' +
        unsampled.map((e) => `${e.def.name} ${e.samples}/${samplesNeeded(e)}`).join(', ') +
        '. Do not tune against these.',
    );
  }
  if (recent.length) {
    lines.push(
      'Survival of your recent designs (seconds alive while the player was',
      'shooting, averaged over instances): ' +
        recent
          .map(
            (e) =>
              `${e.def.name} ~${(e.fireTimeTotal / e.samples).toFixed(1)}s` +
              ` (${e.samples} instance${e.samples > 1 ? 's' : ''})`,
          )
          .join(', ') +
        '. Low survival means the design dies too fast — add hp, speed or',
      'evasion. Extremely high survival may mean too tanky — adapt.',
    );
  }
  lines.push(
    (names.length
      ? `Names already used: ${names.join(', ')}. Do not repeat or trivially rename them. `
      : 'No custom enemies exist yet. You are free to set the tone. ') +
      'A name is one or two evocative words (VESPER, GLASS WARDEN) — never the class or size (no _TINY / _SMALL / _LARGE suffixes, no "LARGE" in the name).',
  );
  const taken = successes.slice(-16).filter((e) => e.def.brief).map((e) => `${e.def.name} = ${briefSummary(e.def.brief!)}`);
  if (taken.length) {
    lines.push(
      'Behavior combinations already taken (movement / attack / gimmick): ' +
        taken.join('; ') +
        '. Your brief above is new — the brain must play differently from all of these.',
    );
  }
  lines.push(catalogText(successes.slice(-12)));
  lines.push(`Call design_enemy now${mode === 'boss' || cls === 'large' ? ' (with the parts argument)' : ''}.`);
  return lines.join('\n\n');
}

/** Failed attempts listed in a request (the catalog itself keeps every entry). */
const MAX_LISTED_FAILURES = 6;

function catalogText(successes: LlmCatalogEntry[]): string {
  const failures = allEntries().filter((e) => !e.success).slice(-MAX_LISTED_FAILURES);
  if (!successes.length && !failures.length) return '';
  const parts: string[] = [];
  if (successes.length) {
    parts.push(
      'Recent designs (contrast these, do not repeat):\n' +
        successes
          .map(
            (e) =>
              `- ${e.def.name}${e.benched ? ' (BENCHED: spent most of its time on the walls or fleeing — no longer spawns on its own)' : ''} [${e.def.brief ? briefSummary(e.def.brief) : 'no brief'}]: ` +
              `r ${e.def.radius}, toughness ${e.def.toughness ?? 1} (hp ${economyHp(e.def)} now), speed ${e.def.speed}${e.def.attackCooldown > 0 ? `, cooldown ${e.def.attackCooldown}s` : ''} ` +
              `- ${e.def.description} ` +
              (hasStats(e)
                ? `(avg life ${(e.aliveTotal / e.samples).toFixed(1)}s over ${e.samples} instances)`
                : `(no stats yet: ${e.samples}/${samplesNeeded(e)} instances)`),
          )
          .join('\n'),
    );
  }
  if (failures.length) {
    parts.push(
      'Failed attempts (avoid these mistakes):\n' +
        failures.map((e) => `- ${e.def.name}: ${e.reason || 'unknown failure'}`).join('\n'),
    );
  }
  return parts.join('\n\n');
}

/**
 * Aim gate: a brain that mostly shoots AWAY from the target has its angle
 * math backwards (swapped atan2 arguments, or s.x - s.player.x). Caught in
 * the dry run so the model gets the fix, not the player a harmless enemy.
 */
function aimRejection(sim: LlmSimResult, brief: DesignBrief | null, program: FstSpec | null = null): string | null {
  if (sim.shots < 4 || sim.aimAlign > -0.2) return null;
  // firing away from the player IS the brief for these attacks
  if (brief?.attack === 'backshot' || brief?.attack === 'mine') return null;
  // a program whose every pattern fires by direction, not at the player (spiral, ring, backshot, turrets), aims nowhere on purpose
  const kinds = program?.states.flatMap((st) => (st.fire && st.fire.kind !== 'none' ? [st.fire.kind] : [])) ?? [];
  if (kinds.length && kinds.every((k) => ['spiral', 'ring', 'backshot', 'turrets'].includes(k))) return null;
  return (
    `the brain fires away from the player (mean aim alignment ${sim.aimAlign.toFixed(2)}; 1 = at the player, -1 = directly away). ` +
    'Toward the player is Math.atan2(s.player.y - s.y, s.player.x - s.x) — or use api.aimAtPlayer() / api.shootAtPlayer(), ' +
    'or atPlayer(s) from /lib/aim.js. Only a deliberate BACKSHOT design should fire backwards, and then only while retreating.'
  );
}

/** What the dry run saw a program do: where the time went, in which order, and what those states move with. */
function describeTrace(t: SimStateTrace): string {
  const byTime = Object.entries(t.time).sort((a, b) => b[1] - a[1]);
  const stay = byTime.map(([name, secs]) => `${name} ${secs.toFixed(1)}s (move ${t.moves[name] ?? 'hold'})`).join(', ');
  const stuck = byTime[0];
  const hint =
    stuck && (t.moves[stuck[0]] === 'hold' || t.moves[stuck[0]] === undefined)
      ? ` The body spent its time in "${stuck[0]}", which does not move. A state that waits must still move (center, wander, orbit, band); ` +
        'there is no death state — the program runs while the body is alive, and "hit" means it just took damage, not that it died.'
      : '';
  return `Dry run states: ${stay}; order ${t.path.join(' -> ')}.${hint}`;
}

/** Structural signature of a program: move/fire kinds, actions and transition kinds per state, order-free. */
function programSignature(spec: FstSpec): string {
  return spec.states
    .map((st) => {
      const fire = st.fire?.kind ?? 'none';
      const enter = (st.enter ?? []).map((a) => a.action).sort().join('+');
      const next = (st.next ?? []).map((t) => t.when.replace(/[\d.]+/g, 'N')).sort().join('+');
      const move = (st.moves ?? [st.move]).map((m) => m.kind).sort().join('+');
      return `${move}/${fire}/${enter}/${next}`;
    })
    .sort()
    .join(' ');
}

/**
 * Program-shape gate: a design whose program has the same states (moves,
 * fires, actions, transition kinds) as an existing design is a re-skin.
 */
function programShapeRejection(def: LlmEnemyDef): string | null {
  const spec = def.program as FstSpec | undefined;
  if (!spec) return null;
  const sig = programSignature(spec);
  const twin = allEntries().find((e) => e.success && e.def.name !== def.name && e.def.program && programSignature(e.def.program as FstSpec) === sig);
  if (!twin) return null;
  return (
    `${def.name} has the same program shape as ${twin.def.name} (same moves, fire, actions and transitions per state). ` +
    'Change a move kind, add or remove a state, or use a different transition or action — not just the numbers.'
  );
}

/**
 * Similarity gate: a brain whose dry-run fingerprint sits on top of an
 * existing design's is sent back with the name and a description of how
 * that design moves, so the fix is concrete.
 */
function similarityRejection(def: LlmEnemyDef, sim: LlmSimResult): string | null {
  if (!sim.fingerprint) return null;
  // compare within the class: a tiny that circles like the medium SPLITTER
  // tank is not a problem, and movement-only classes have fewer axes to
  // differ on than shooters
  const match = findSimilar(sim.fingerprint, knownFingerprints(def.name, def.enemyClass));
  if (!match) return null;
  return (
    `${def.name} moves like ${match.name} (both: ${describeFingerprint(sim.fingerprint)}). ` +
    'Change the MOVEMENT so it plays differently — a different range, an orbit or band instead of a beeline, ' +
    'dashes/blinks, or a phase change — not just the stats.'
  );
}

/**
 * Fit a regular (non-boss) design into its class window. Values a little
 * outside the window are clamped and reported back in `adjusted` so the
 * model sees what changed; a design that ignores the class outright (a
 * composite body on a small/medium request, radius or hp far beyond the
 * window) is rejected with the window spelled out, because silently
 * shrinking a boss into a small slot produced a small-labelled boss.
 */
function applyClassWindow(
  def: LlmEnemyDef,
  cls: 'tiny' | 'small' | 'medium' | 'large',
  plan: BodyPlan | null,
  clampRadius = false,
): { error: string } | { adjusted: string[] } {
  const caps = classCaps(cls);
  const label = cls.toUpperCase();
  if ((cls === 'small' || cls === 'tiny') && def.parts?.length) {
    return {
      error:
        `${label} designs are single bodies — remove parts (carrying costs 2; a ${label} has a budget of ${cls === 'tiny' ? 0 : 1}). ` +
        `This request is for a ${label} enemy: radius ${caps.minRadius}-${caps.maxRadius}.`,
    };
  }
  if (def.radius > caps.maxRadius * 1.5 && !clampRadius) {
    return {
      error: `radius ${def.radius} is far outside the ${label} window (${caps.minRadius}-${caps.maxRadius}). Design to the requested class.`,
    };
  }
  const adjusted: string[] = [];
  const radius = clamp(def.radius, caps.minRadius, caps.maxRadius);
  if (radius !== def.radius) adjusted.push(`radius ${def.radius} -> ${radius} (${label} window ${caps.minRadius}-${caps.maxRadius})`);
  // the hp economy owns hit points: computed now for the record, again at every spawn
  def.enemyClass = cls;
  const hp = economyHp(def);
  def.enemyClass = cls;
  def.radius = radius;
  def.maxHp = hp;
  const budgetError = checkBudget(def, cls) ?? checkPartClasses(def.parts, cls, def.name);
  if (budgetError) return { error: budgetError };
  if (cls === 'large') {
    const partsError = def.snake ? checkSnake(def, 'large') : checkLargeParts(def, plan);
    if (partsError) return { error: partsError };
  }
  return { adjusted };
}

/** Parse a parts array (recursively) or return an error the model can act on. */
function parseParts(raw: JsonValue, selfName: string, maxParts: number, depth: number, maxDepth = MAX_COMPOSITE_DEPTH): EnemyPart[] | string {
  if (!Array.isArray(raw) || raw.length < 1) {
    return `parts must be an array of 1-${maxParts} entries {ref, mount, parts?}`;
  }
  // more parts than the class allows: the first ones stay (small models
  // pile them on; the body plan or budget says what fits)
  const out: EnemyPart[] = [];
  const taken = new Set<string>();
  for (const item of raw.slice(0, maxParts)) {
    const p = (item ?? {}) as Record<string, JsonValue>;
    const ref = str(p['ref'], '').toUpperCase();
    const refDef = defByName(ref);
    if (!refDef) {
      return `unknown part ref "${ref}" — use one of: ${partCandidates().map((d) => d.name).join(', ')}`;
    }
    if (refDef.enemyClass === 'boss') return `part ref ${ref} is a boss; bosses cannot be parts`;
    if (refDef.name === selfName) return 'a design cannot use itself as a part';
    let m = p['mount'];
    // no mount given ("PHASER@(...)"), or one a sibling already holds: the lowest free edge
    if (m === undefined || m === null || m === '' || (typeof m !== 'number' && typeof m !== 'string') || taken.has(String(m).toLowerCase())) {
      let k = 0;
      while (taken.has(String(k))) k++;
      m = k;
    }
    taken.add(String(m).toLowerCase());
    const parsedMount = parseMount(typeof m === 'number' ? m : typeof m === 'string' ? m : '0');
    if (!parsedMount) {
      return `bad mount "${String(m)}" for ${ref} — use an edge index ("0".."sides-1"), "corner2" (a vertex), "spike1" (a stellation spike), "tip0" (an arm tip), or a group: "all", "corners", "spikes", "tips"`;
    }
    const mount: number | 'all' | string = parsedMount.kind === 'edge' ? parsedMount.k : mountKey(parsedMount);
    const part: EnemyPart = { ref: refDef.name, mount };
    if (p['parts'] !== undefined && p['parts'] !== null) {
      if (depth >= maxDepth - 1) return `parts nest too deep under ${ref} (max ${maxDepth - 1} levels below the core)`;
      const children = parseParts(p['parts'], selfName, 4, depth + 1, maxDepth);
      if (typeof children === 'string') return children;
      part.parts = children;
    }
    out.push(part);
  }
  return out;
}

/** Every ref in a parts tree. */
function allRefs(parts: EnemyPart[] | undefined): string[] {
  const out: string[] = [];
  for (const p of parts ?? []) {
    out.push(p.ref);
    out.push(...allRefs(p.parts));
  }
  return out;
}

/** Large designs: at least one part, and one of the director's own designs once any exist. */
function checkLargeParts(def: LlmEnemyDef, plan: BodyPlan | null): string | null {
  if (!def.parts || !def.parts.length) {
    return (
      'LARGE designs REQUIRE a composite body. Pass them as the `parts` argument of design_enemy ' +
      'in text form, e.g. SHOOTER@0, SHOOTER@2 (1-4 existing designs glued onto your core; see PARTS AVAILABLE)'
    );
  }
  if (plan) {
    const planError = checkPlan(def.parts, plan, true);
    if (planError) return planError;
  }
  // the roster should build on itself — once there is something to build
  // on: own designs a large can actually carry (tiny/small/medium), two or more
  const own = allEntries()
    .filter((e) => e.success && (e.def.enemyClass === 'tiny' || e.def.enemyClass === 'small' || e.def.enemyClass === 'medium'))
    .map((e) => e.def.name);
  const refs = allRefs(def.parts);
  if (own.length >= 2 && !refs.some((r) => own.includes(r))) {
    return `at least one part must be one of your own designs (${own.join(', ')}) so the roster builds on itself`;
  }
  return null;
}

/**
 * Bosses bypass wave scaling (the chain sets their HP) and the survival
 * catalog — but the spawn is recorded so the bestiary lists them.
 */
function spawnBoss(def: LlmEnemyDef): void {
  const boss = spawnWorkerEnemy(def);
  recordLlmSpawn(def);
  floatText(boss.x, boss.y - 40, def.name, def.color, 20, 3);
  sfx.wave();
  debugLogEvent(true, `${def.name}: BOSS spawned (hp ${def.maxHp})`);
}

/**
 * Turn a validated design into the boss: the engine drives scale and HP
 * (1.5x chain, damage-bounded); the model designs the core, parts and
 * behavior. Core and parts scale together so the silhouette stays
 * proportional. Returns an error string when the parts do not qualify.
 */
function finalizeBoss(def: LlmEnemyDef, plan: BodyPlan | null): string | null {
  // a boss snake's body is its phases; the head may carry parts as well
  const bossError = checkBudget(def, 'boss') ?? checkPartClasses(def.parts, 'boss', def.name) ?? (def.snake ? checkSnake(def, 'boss') : checkBossParts(def, plan));
  if (bossError) return bossError;
  def.enemyClass = 'boss';
  def.radius = Math.round(def.radius * (def.snake ? 1.25 : 1.5));
  def.partScale = 1.3;
  def.points = Math.max(def.points, 1500);
  def.maxHp = nextBossHp();
  debugLogEvent(null, `boss HP assigned: ${def.maxHp}`);
  return null;
}

/** Bosses: 2-6 parts, at least one of them a composite so the fight has phases. */
function checkBossParts(def: LlmEnemyDef, plan: BodyPlan | null): string | null {
  if (!def.parts || def.parts.length < 2) {
    return (
      'bosses REQUIRE a composite body. Parts are NOT written in the brain file — pass them as the `parts` argument of the spawn call, ' +
      'e.g. parts: [{"ref": "BASTION", "mount": "0"}, {"ref": "BASTION", "mount": "3"}, {"ref": "SHOOTER", "mount": "1"}] ' +
      '(2-6 parts, at least one a composite such as BASTION)'
    );
  }
  if (plan) return checkPlan(def.parts, plan, true);
  if (!def.parts.some((p) => p.parts?.length || defByName(p.ref)?.parts)) {
    return 'a boss needs at least one COMPOSITE part (a node with its own parts, BASTION, or one of your own large designs) so the fight has phases';
  }
  return null;
}

/** The parts menu for large/boss requests: every usable design with what it does. */
function partsMenuText(): string {
  // recent catalog designs plus the roster — the whole catalog would swamp the request
  const candidates = partCandidates();
  const catalog = candidates.filter((d) => isCatalogDef(d)).slice(-16); // oldest first, so the tail is the newest
  const roster = candidates.filter((d) => !isCatalogDef(d));
  const rows = [...catalog, ...roster].map((d) => {
    const kind = (d.enemyClass ?? 'medium') + (d.parts ? ', composite' : '');
    const brief = d.brief ? briefSummary(d.brief) : 'hand-built';
    return `- ${d.name} (${kind}, r ${d.radius}, hp ${d.maxHp}, ${brief}): ${d.description}`;
  });
  return 'PARTS AVAILABLE (ref → what it does when it breaks off):\n' + rows.join('\n');
}

function num(v: JsonValue | undefined, lo: number, hi: number, dflt: number): number {
  const n = typeof v === 'number' ? v : typeof v === 'string' ? Number(v) : NaN;
  return Number.isFinite(n) ? clamp(n, lo, hi) : dflt;
}

function str(v: JsonValue | undefined, dflt: string): string {
  return typeof v === 'string' && v.trim() ? v.trim() : dflt;
}

/** Returns a clamped, safe definition — or an error string the model can fix. */
function sanitizeDef(
  args: Record<string, JsonValue>,
  colorIn: string,
  maxParts = 4,
  loose = false, // a player request: wide stat ranges instead of the design windows
): LlmEnemyDef | string {
  let color = colorIn;
  // a colour the model asked for: always for a player request, otherwise
  // only when no design already wears that hue (the palette keeps hues apart)
  if (typeof args['color'] === 'string' && args['color'].trim()) {
    const wanted = requestedColor(args['color'], !loose);
    if (wanted) color = wanted;
  }
  const code = typeof args['code'] === 'string' ? args['code'] : '';
  if (code.length < 20) return 'code too short: define function update(s, api) {...}';
  if (code.length > 6000) return `code too long (${code.length} chars, max 6000)`;
  if (!/\bupdate\b/.test(code)) return 'code must define a function named update';
  const description = str(args['description'], '');
  if (!description) {
    return 'description is missing — resend the call with just the description (one vivid line on looks and behavior); the rest of the design is kept';
  }

  // class words are not names: "GHOST_TINY" -> "GHOST"
  let name = (str(args['name'], 'PHANTOM').replace(/[^A-Za-z0-9 _-]/g, '').replace(/[_ -]*(TINY|SMALL|MEDIUM|LARGE|BOSS)$/i, '').slice(0, 20).trim() || 'PHANTOM').toUpperCase();
  // a name is an identity: the catalog, the spawn pools and part refs all
  // resolve by it, so a repeat would merge into (and hide behind) the old
  // design. Parallel runs pick the same name often enough that a clash is
  // renamed (the response carries the final name) rather than rejected.
  if (!args['__roster']) {
    const unique = uniqueName(name);
    if (unique !== name) {
      debugLogEvent(null, `${name} is taken — renamed ${unique}`);
      name = unique;
    }
  }

  // optional composite body: named parts on the core's edges (nested
  // parts make a node — that design as a hub carrying its own children)
  let parts: EnemyPart[] | undefined;
  const noParts = typeof args['parts'] === 'string' && /^\s*(n\/a|null|none|no|false|-|0)?\s*$/i.test(args['parts']);
  if (args['parts'] !== undefined && args['parts'] !== null && !noParts && !(Array.isArray(args['parts']) && !args['parts'].length)) {
    let rawParts: JsonValue = args['parts'];
    if (typeof rawParts === 'string') {
      const t = rawParts.trim();
      if (t.startsWith('[')) {
        try {
          rawParts = JSON.parse(t) as JsonValue;
        } catch {
          return 'parts looks like JSON but does not parse — use the text form: REF@MOUNT, REF@MOUNT(CHILD@MOUNT)';
        }
      } else {
        const parsed = parsePartsText(t);
        if (typeof parsed === 'string') return parsed;
        rawParts = parsed as JsonValue;
      }
    }
    const parsed = parseParts(rawParts, name, maxParts, 1, loose ? CUSTOM_COMPOSITE_DEPTH : MAX_COMPOSITE_DEPTH);
    if (typeof parsed === 'string') return parsed;
    parts = parsed;
  }

  // optional snake body: the design is the head, the pattern repeats behind it
  let snake: SnakeSpec | undefined;
  const noSnake = typeof args['snake'] === 'string' && /^\s*(null|none|no|false|n\/a|-|0)?\s*$/i.test(args['snake']);
  if (args['snake'] !== undefined && args['snake'] !== null && !noSnake) {
    const raw = args['snake'];
    if (typeof raw === 'string') {
      const parsed = parseSnakeText(raw);
      if (typeof parsed === 'string') return parsed;
      snake = parsed;
    } else if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
      const o = raw as Record<string, JsonValue>;
      const pattern = Array.isArray(o['pattern']) ? o['pattern'].map((x) => String(x).trim().toUpperCase()).filter(Boolean) : [];
      snake = { pattern, length: num(o['length'], 1, 400, 30) };
    } else return 'snake: write it as text — PATTERN x LENGTH, e.g. "MINI, MINI, SHOOTER x 24"';
    if (!snake.pattern.length) return 'snake: the pattern names at least one existing design';
    for (const ref of snake.pattern) {
      if (!defByName(ref)) return `snake: unknown design "${ref}" — use names from PARTS AVAILABLE: ${partCandidates().map((d) => d.name).slice(0, 12).join(', ')}`;
    }
  }
  // "true", "explode", "burst" mean the ring; "false", "no", "null" mean none
  const deathRaw = args['deathEffect'];
  const deathWord = (deathRaw === true ? 'ring' : deathRaw === false || deathRaw === null ? 'none' : str(deathRaw, 'none')).toLowerCase().trim();
  const deathEffect = /^(ring|true|yes|explode|explosion|burst|nova|blast|pulse|shockwave)$/.test(deathWord) ? 'ring' : /^(none|false|no|null|off|n\/a|-|0|)$/.test(deathWord) ? 'none' : deathWord;
  if (!['none', 'ring'].includes(deathEffect)) {
    return 'deathEffect must be none or ring (a body releases only what it carries — to split into pieces, carry them as parts)';
  }
  // generated designs are never greyscale — grey is the roster's uniform
  if (isGreyscale(color) && !args['__roster']) color = pickDesignColor();
  const facing = str(args['facing'], 'spin').toLowerCase();
  if (!['spin', 'player', 'heading'].includes(facing)) return 'facing must be one of spin | player | heading';
  const nose = str(args['nose'], 'corner').toLowerCase();
  if (!['corner', 'edge'].includes(nose)) return 'nose must be corner (vertex 0 leads) or edge (edge 0 and its spike lead)';
  const features: Feature[] = [];
  if (args['features'] !== undefined && args['features'] !== null) {
    if (!Array.isArray(args['features'])) return 'features must be an array of strings';
    for (const f of args['features']) {
      const id = typeof f === 'string' ? f.trim().toLowerCase() : '';
      if (!(FEATURES as string[]).includes(id)) return `unknown feature "${String(f)}" — features are: ${FEATURES.join(', ')}`;
      if (!features.includes(id as Feature)) features.push(id as Feature);
    }
  }

  const shaped: LlmEnemyDef = {
    name,
    description: description.slice(0, 90),
    deathEffect: deathEffect as DeathEffect,
    sides: Math.round(num(args['sides'], 3, 8, 4)),
    color,
    radius: num(args['radius'], loose ? 4 : 8, loose ? 80 : 30, 14),
    // an on/off switch, not a scale: irregular designs get one strong,
    // fixed deformation (see makeVertexScales); everything else is regular
    irregularity: args['irregular'] === true || num(args['irregularity'], 0, 1, 0) > 0.15 ? 0.6 : 0,
    spikes: num(args['spikes'], 0, 1, 0),
    symmetry: Math.round(num(args['symmetry'], 1, 5, 1)),
    mirror: args['mirror'] === true,
    bulletSize: num(args['bulletSize'], 2, 10, 5),
    aspect: num(args['aspect'], 1, 3, 1),
    aspectSymmetry: Math.round(num(args['aspectSymmetry'], 1, 6, 2)),
    facing: facing as Facing,
    nose: nose as 'corner' | 'edge',
    features,
    parts,
    snake,
    maxHp: Math.round(num(args['maxHp'], 1, loose ? 5000 : maxHpCap(), 8)), // bosses and player requests; regular designs get economy hp
    toughness: num(args['toughness'], 0.5, 1.5, 1),
    speed: num(args['speed'], loose ? 20 : 40, loose ? 600 : 260, 110),
    points: Math.round(num(args['points'], 50, loose ? 5000 : 600, 150)),
    // a design that does not declare fire never shoots on its own: no
    // phantom cooldown in listings (turret bodies still get a volley gap)
    attackCooldown: num(args['attackCooldown'], 0, loose ? 6 : 3, features.includes('fire') ? 1.5 : 0),
    bulletSpeed: num(args['bulletSpeed'], loose ? 60 : 120, loose ? 700 : 420, 260),
    code,
  };
  // one deformation per design, shared by every instance (roster history keeps its own)
  if (!args['__roster']) shaped.vertexScales = makeVertexScales(shaped);
  return shaped;
}
