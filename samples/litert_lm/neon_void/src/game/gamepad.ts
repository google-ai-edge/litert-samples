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

/*
 * Gamepad support via the browser Gamepad API ("standard" button mapping).
 *
 * The game loop calls pollGamepad(dt) once per frame before input is
 * consumed; everything else reads the snapshot taken there. Only the first
 * connected pad is used. The rest of the game integrates at three points:
 *   - movement: gamepadMove() feeds updatePlayer alongside WASD
 *   - aim/fire: the right stick owns the reticle (S.mouse) while it is in
 *     use, so the existing angle/reticle code needs no changes, and
 *     isFiring() is the single "trigger held" predicate shared by bullets,
 *     the laser and the survival stats
 *   - menus: gamepadPressed() gives edge-triggered buttons (with key-repeat
 *     on the four directions) for the upgrade screen and the other overlays
 */

const DEADZONE = 0.2; // radial, for both analog sticks
const MENU_AXIS = 0.5; // left stick deflection that counts as a d-pad push
const REPEAT_DELAY = 0.4; // seconds held before a direction starts repeating
const REPEAT_RATE = 0.14; // seconds between repeats

export type PadButton =
  | 'a'
  | 'b'
  | 'x'
  | 'y'
  | 'lb'
  | 'rb'
  | 'lt'
  | 'rt'
  | 'back'
  | 'start'
  | 'up'
  | 'down'
  | 'left'
  | 'right';

const BUTTON_INDEX: Record<PadButton, number> = {
  a: 0,
  b: 1,
  x: 2,
  y: 3,
  lb: 4,
  rb: 5,
  lt: 6,
  rt: 7,
  back: 8,
  start: 9,
  up: 12,
  down: 13,
  left: 14,
  right: 15,
};
const BUTTONS = Object.keys(BUTTON_INDEX) as PadButton[];

/** Left-stick axis and sign that doubles as each direction button. */
const AXIS_DIR: Partial<Record<PadButton, [axis: number, sign: number]>> = {
  up: [1, -1],
  down: [1, 1],
  left: [0, -1],
  right: [0, 1],
};

function blankButtons<T>(v: T): Record<PadButton, T> {
  const r = {} as Record<PadButton, T>;
  for (const b of BUTTONS) r[b] = v;
  return r;
}

let connected = false;
const down = blankButtons(false);
const pressed = blankButtons(false);
const heldFor = blankButtons(0);
const move = { x: 0, y: 0 };
const aim = { x: 0, y: 0, active: false };
let aimOwned = false; // stick has aimed since the mouse last moved

function firstPad(): Gamepad | null {
  if (typeof navigator.getGamepads !== 'function') return null;
  for (const p of navigator.getGamepads()) {
    if (p && p.connected) return p;
  }
  return null;
}

/** Stick reading with a radial deadzone; mag is rescaled to 0..1 past it. */
function stick(pad: Gamepad, ax: number, ay: number): { x: number; y: number; mag: number } {
  const x = pad.axes[ax] ?? 0;
  const y = pad.axes[ay] ?? 0;
  const len = Math.hypot(x, y);
  if (len < DEADZONE) return { x: 0, y: 0, mag: 0 };
  const mag = Math.min(1, (len - DEADZONE) / (1 - DEADZONE));
  return { x: x / len, y: y / len, mag };
}

/** Sample the first connected pad; call exactly once per frame. */
export function pollGamepad(dt: number): void {
  const pad = firstPad();
  connected = pad !== null;
  if (!pad) {
    for (const b of BUTTONS) {
      down[b] = false;
      pressed[b] = false;
      heldFor[b] = 0;
    }
    move.x = 0;
    move.y = 0;
    aim.active = false;
    aimOwned = false;
    return;
  }

  const ls = stick(pad, 0, 1);
  move.x = ls.x * ls.mag;
  move.y = ls.y * ls.mag;

  const rs = stick(pad, 2, 3);
  if (rs.mag > 0) {
    aim.x = rs.x;
    aim.y = rs.y;
    aim.active = true;
    aimOwned = true;
  } else {
    aim.active = false;
  }

  for (const b of BUTTONS) {
    let isDown = pad.buttons[BUTTON_INDEX[b]]?.pressed ?? false;
    const dir = AXIS_DIR[b];
    if (dir) isDown = isDown || (pad.axes[dir[0]] ?? 0) * dir[1] > MENU_AXIS;
    if (isDown && !down[b]) {
      pressed[b] = true;
      heldFor[b] = 0;
    } else if (isDown) {
      pressed[b] = false;
      heldFor[b] += dt;
      if (dir && heldFor[b] >= REPEAT_DELAY) {
        pressed[b] = true;
        heldFor[b] -= REPEAT_RATE;
      }
    } else {
      pressed[b] = false;
      heldFor[b] = 0;
    }
    down[b] = isDown;
  }
}

export function gamepadConnected(): boolean {
  return connected;
}

/** Left stick as a movement vector, magnitude 0..1 (zero inside the deadzone). */
export function gamepadMove(): { x: number; y: number } {
  return move;
}

/**
 * Right stick as a unit aim direction. `active` is true while the stick is
 * past the deadzone (the ship should fire); x/y keep the last direction after
 * release so the aim does not snap when the stick centers.
 */
export function gamepadAim(): { x: number; y: number; active: boolean } {
  return aim;
}

/** True once the right stick has aimed, until the mouse moves again. */
export function gamepadOwnsAim(): boolean {
  return aimOwned;
}

/** The mouse moved: hand aim/reticle control back to it. */
export function mouseTookAim(): void {
  aimOwned = false;
}

/** Edge-triggered: true on the frame a button goes down (directions also repeat while held). */
export function gamepadPressed(b: PadButton): boolean {
  return pressed[b];
}

/** Level-triggered: true every frame the button is held. */
export function gamepadDown(b: PadButton): boolean {
  return down[b];
}

/** Is the player holding the trigger on any device: mouse, space bar or right stick. */
export function isFiring(): boolean {
  return S.mouse.down || S.keys['Space'] === true || aim.active;
}
