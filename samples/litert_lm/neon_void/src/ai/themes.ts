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

// Wave sets: every 10 waves is a set (waves 1-10 are set 0, 11-20 set 1,
// ...). From set 1 on, each set has a THEME the director invents three
// waves before the set starts; every design request in the set carries
// it, and the spawn pools favor the set's own designs so the roster turns
// over with the theme. Bosses close a set (wave 10, 20, ...).

export const SET_SIZE = 10;
/** The theme for a set is requested this many waves before it starts. */
export const THEME_LEAD = 3;

export interface WaveTheme {
  set: number;
  title: string;
  description: string;
  /** What the set's bodies look like, in a phrase. */
  look: string;
  /** How the set's bodies move and fight, in a phrase. */
  play: string;
}

const themes = new Map<number, WaveTheme>();

/** Set index of a wave (waves 1-10 -> 0). */
export function setOfWave(wave: number): number {
  return Math.max(0, Math.floor((wave - 1) / SET_SIZE));
}

/** First and last wave of a set. */
export function setRange(set: number): { from: number; to: number } {
  return { from: set * SET_SIZE + 1, to: (set + 1) * SET_SIZE };
}

/**
 * The set a design requested now belongs to: the upcoming set once we are
 * within THEME_LEAD waves of it (its theme is known by then), else the
 * current one.
 */
export function designSetForWave(wave: number): number {
  const current = setOfWave(wave);
  const next = current + 1;
  return wave >= setRange(next).from - THEME_LEAD ? next : current;
}

export function themeFor(set: number): WaveTheme | null {
  return themes.get(set) ?? null;
}

export function setTheme(theme: WaveTheme): void {
  themes.set(theme.set, theme);
}

/** The set whose theme should be requested at this wave start, or null. */
export function themeDue(wave: number): number | null {
  const next = setOfWave(wave) + 1;
  if (wave < setRange(next).from - THEME_LEAD) return null;
  return themes.has(next) ? null : next;
}

/** All themes so far, oldest first (for "do not repeat" lists). */
export function allThemes(): WaveTheme[] {
  return [...themes.values()].sort((a, b) => a.set - b.set);
}

/** Prompt text for the theme a design must fit, or '' for the unthemed first set. */
export function themeText(set: number): string {
  const t = themes.get(set);
  if (!t) return '';
  const r = setRange(set);
  return [
    `THEME for waves ${r.from}-${r.to}: ${t.title}. ${t.description}`,
    `Look: ${t.look}. Play: ${t.play}.`,
    'Every design in this set must fit the theme in name, description, silhouette and behavior.',
  ].join('\n');
}
