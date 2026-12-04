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

// Behavior program grammar (the FST director style's text form).
// Compiled by peggy at build time (vite.config.ts, `?peggy` imports).
//
//   start approach
//   approach: move seek weave 0.4 | fire aimed range 400 | next dist<180 -> lunge
//   lunge: move seek power 1 | enter dash player | next after:0.8 -> approach
//
// A state's clauses may continue on following lines (bare clauses, or the
// state name repeated); "#" starts a comment line. The parser returns
// lines (null for comments); fst-spec.ts assembles
// states, so error positions point at the exact offending token.

{{
  const KEY = { dist: 'dist', playerdist: 'dist', distance: 'dist', range: 'dist', hp: 'hp', health: 'hp', playerhp: 'playerHp', allies: 'allies', kin: 'kin', wave: 'wave' };
  const CANON = {
    watched: 'watched', unwatched: 'unwatched', hit: 'hit', threatened: 'threatened', charged: 'charged', nearcenter: 'nearCenter', farfromcenter: 'farFromCenter',
    candash: 'canDash', canblink: 'canBlink', canshield: 'canShield', canspawn: 'canSpawn', always: 'always',
  };
}}

Program
  = Sep* lines:(l:Line Sep+ { return l; })* last:Line? Sep* EOF
    { return last ? [...lines, last] : lines; }

Line
  = CommentLine
  / StartLine
  / StateLine
  / ContLine

// "# ..." lines are the model's own notes; ignored
CommentLine "a comment (# ...)"
  = "#" [^\r\n]* { return null; }

StartLine "a start line (start NAME)"
  = "start"i Sp+ name:Ident { return { type: 'start', name, line: location().start.line }; }
  // "start: idle" with nothing after the name is the start directive, not a state
  / "start"i Sp* ":" Sp* name:Ident Sp* &(Newline / ";" / EOF) { return { type: 'start', name, line: location().start.line }; }

StateLine "a state line (NAME: move KIND ... | fire KIND ... | enter ACTION ... | next COND -> NAME)"
  = name:StateName Sp* ":" Sp* clauses:Clauses?
    { return { type: 'state', name, clauses: clauses ?? [], line: location().start.line }; }

// "seek player:" — a name of several words is joined with underscores
StateName
  = head:Ident tail:(Sp+ w:Ident { return w; })* { return [head, ...tail].join('_'); }

ContLine "a continuation line (a clause, optionally after |)"
  = ("|" Sp*)? clauses:Clauses { return { type: 'cont', clauses, line: location().start.line }; }

Clauses
  = head:Clause tail:(Sp* ClauseSep Sp* c:Clause { return c; })* (Sp* ClauseSep)? { return [head, ...tail].filter((c) => c !== null); }

// ";" separates clauses too — unless a state line (NAME:) follows, where it separates lines
ClauseSep = "|" / ";" !(Sp* Ident Sp* ":")

Clause "a clause starting with move, fire, enter or next"
  = MoveClause
  / FireClause
  / EnterClause
  / NextClause
  / BareEnterClause
  / BareMoveClause
  / BareFireClause

// "orbit radius 220" or "aimed range 400" without the move / fire keyword
BareMoveClause
  = kind:MoveWord tokens:Tokens { return { type: 'move', kind, tokens }; }
BareFireClause
  = kind:FireWord tokens:Tokens { return { type: 'fire', kind, tokens }; }
MoveWord
  = w:("seek"i / "flee"i / "intercept"i / "orbit"i / "band"i / "strafe"i / "wander"i / "center"i / "hold"i / "bounce"i / "escort"i / "boids"i
      / "chase"i / "hunt"i / "approach"i / "pursue"i / "retreat"i / "circle"i / "drift"i / "roam"i / "patrol"i / "zigzag"i / "zig"i / "weave"i / "dodge"i / "cross"i / "charge"i / "lunge"i / "swarm"i / "flock"i / "idle"i / "wait"i / "stop"i
      / "calm"i / "aggressive"i / "attack"i / "evade"i / "guard"i / "kite"i / "dash"i) !IdentChar { return w.toLowerCase(); }
FireWord
  = w:("aimed"i / "lead"i / "ring"i / "fan"i / "spiral"i / "backshot"i / "turrets"i / "burst"i / "heavy"i) !IdentChar { return w.toLowerCase(); }

// "spawn MINI" or "shield 1.5" without the enter keyword: models drop it
BareEnterClause
  = action:ActionWord tokens:Tokens { return { type: 'enter', action, tokens }; }

ActionWord
  = w:("dash"i / "blink"i / "shield"i / "spawn"i / "charge"i / "fireRate"i) !IdentChar { return w.toLowerCase() === 'firerate' ? 'fireRate' : w.toLowerCase(); }

IdentChar = [A-Za-z0-9_\-]

MoveClause
  = "move"i Sp+ kind:Ident tokens:Tokens { return { type: 'move', kind, tokens }; }

FireClause
  // "fire api.shoot speed 80": the brain-code verb names the plain pattern
  = "fire"i Sp+ ("api."i)? kind:Ident tokens:Tokens { return { type: 'fire', kind, tokens }; }

EnterClause
  // not "enter after:1 -> x" / "enter hit -> flee": those are next clauses (NextClause)
  = "enter"i Sp+ !(Cond Sp* (Arrow / ClauseSep / Newline / EOF)) action:Ident tokens:Tokens { return { type: 'enter', action, tokens }; }

NextClause
  // "next threatened -> shield 1.5": an action as the target — sugar for a
  // one-shot state that runs the action and comes back (fst-spec.ts)
  = NextWord when:Cond Sp* Arrow Sp* ("enter"i Sp+)? action:ActionWord tokens:Tokens { return { type: 'next-action', when, action, tokens }; }
  // "next unwatched -> seek player": a move as the target — a state with that move that returns after a moment
  / NextWord when:Cond Sp* Arrow Sp* ("move"i Sp+)? kind:MoveWord tokens:Tokens { return { type: 'next-move', when, kind, tokens }; }
  // "next charged -> fire heavy" / "-> ring 5": a fire pattern as the target — a state that fires it for a moment, then returns
  / NextWord when:Cond Sp* Arrow Sp* "fire"i Sp+ ("api."i)? kind:Ident tokens:Tokens { return { type: 'next-fire', when, kind, tokens }; }
  / NextWord when:Cond Sp* Arrow Sp* kind:FireWord tokens:Tokens { return { type: 'next-fire', when, kind, tokens }; }
  // "-> next hunt" repeats the keyword; "-> hide: move hold" defines the target inline
  / NextWord when:Cond Sp* Arrow Sp* ("next"i / "goto"i / "to"i)? Sp* target:Ident inline:(Sp* ":" Sp* c:Clauses { return c; })? { return inline ? { type: 'next', when, goto: target, inline } : { type: 'next', when, goto: target }; }
  // "enter after:0.2" with no target: a delay the model meant as a timer — nothing to do
  / "enter"i Sp+ Cond { return null; }
  // "next spawn MINI" with no condition or arrow: the action, on entering the state
  / "next"i Sp+ action:ActionWord tokens:Tokens { return { type: 'enter', action, tokens }; }

// "next", or the words models use instead — "enter after:1 -> x", "when hit -> flee", "if dist<200 -> lunge"; or nothing at all ("kin>2 -> seek")
NextWord
  = ("next"i / "when"i / "if"i / "on"i / "enter"i / "transition"i / "goto"i) Sp+
  / ""

Arrow "an arrow (->) or goto"
  = "->" / "=>" / "goto"i

Cond "a condition: dist<N, dist>N, hp<F, hp>F, playerHp<F, playerHp>F, allies<N, allies>N, kin<N, kin>N, wave<N, wave>N, after:S, chance:P, watched, unwatched, hit, threatened, charged, nearCenter, farFromCenter, canDash, canBlink, canShield, canSpawn, always (or !COND / not COND, A && B, A || B)"
  // "dist<200 && !threatened", "hit or watched": all of / any of several conditions
  = head:SingleCond tail:(Sp* op:("&&" / "and"i / "||" / "or"i / "&") Sp+ c:SingleCond { return [op, c]; })*
    { return tail.reduce((acc, [op, c]) => `${acc} ${op === '&&' || op === '&' || op.toLowerCase() === 'and' ? '&&' : '||'} ${c}`, head); }

SingleCond
  // "!threatened" / "not watched": the negation of a condition
  = ("!" / "not"i Sp+) Sp* c:SingleCond { return c.startsWith('!') ? c.slice(1) : `!${c}`; }
  / BareCond
  // "player !watched", "player unwatched": the player prefix says nothing
  / "player"i Sp+ c:SingleCond { return c; }

BareCond
  // "hp<50%" is the fraction 0.5
  = k:("playerDist"i / "distance"i / "dist"i / "range"i / "playerHp"i / "health"i / "hp"i / "allies"i / "kin"i / "wave"i) Sp* op:("<=" / ">=" / "==" / "<" / ">" / "=") Sp* n:Number pct:"%"? { return `${KEY[k.toLowerCase()]}${op === '==' ? '=' : op}${pct ? n / 100 : n}`; }
  / k:("after"i / "chance"i) Sp* ":" Sp* n:Number { return `${k.toLowerCase()}:${n}`; }
  // "player facing away", "player.facing==player", "player angle toward":
  // the only sense of where the player looks is watched / unwatched
  / "player"i Sp* "."? Sp* ("facing"i / "faces"i / "angle"i / "looking"i / "looks"i / "aiming"i / "aims"i) Sp* ("==" / "=")? Sp* w:$([A-Za-z_]+)?
    { return w && /^(away|off|elsewhere|not|un|other)/i.test(w) ? 'unwatched' : 'watched'; }
  / ("playerFacingAway"i / "unfacing"i / "notFacing"i / "unseen"i / "unobserved"i / "notWatched"i / "hidden"i) !IdentChar { return 'unwatched'; }
  / ("playerFacing"i / "playerWatched"i / "playerWatching"i / "facing"i / "faced"i / "seen"i / "targeted"i / "observed"i / "aimedAt"i) !IdentChar { return 'watched'; }
  / w:("watched"i / "unwatched"i / "hit"i / "threatened"i / "charged"i / "nearCenter"i / "farFromCenter"i / "canDash"i / "canBlink"i / "canShield"i / "canSpawn"i / "always"i)
    { return CANON[w.toLowerCase()]; }

// key/value words and numbers after a kind or action; paired up in fst-spec.ts
Tokens
  = (Sp+ v:Token { return v; })*

Token "a value (number or word)"
  = Number
  / Word

Number "a number"
  = n:$("-"? [0-9]+ ("." [0-9]+)?) ("/" "-"? [0-9]+ ("." [0-9]+)?)? { return Number(n); }

Word "a word"
  = $([A-Za-z_] [A-Za-z0-9_.\-]*)

Ident "a name"
  = $([A-Za-z_] [A-Za-z0-9_\-]*)

Sep "a line break"
  = Sp* Newline Sp*
  / Sp* ";" ";"? Sp*

Newline = "\r\n" / "\n" / "\r"
Sp = [ \t]
EOF = !.

