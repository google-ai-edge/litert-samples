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

// Parts tree grammar (composite bodies in the text form):
//   SHOOTER@0, SHARD@tip1, BASTION@3(SHARD@1, MINI@all)
// REF@MOUNT, comma-separated; a part's own children in parentheses.

Parts
  = _ list:List _ EOF { return list; }

List
  = head:Part tail:(_ "," _ p:Part { return p; })* { return [head, ...tail]; }

// "BASTION@tip0(PHASER@0)@tip1(MINI@all)": a second mount group on the same
// part is more children (the first mount stands)
Part "a part (REF@MOUNT, optionally followed by (children))"
  = ref:Ref _ "@" _ mount:(Mount / "" { return ''; }) groups:(_ "(" _ l:List _ ")" more:(_ "@" _ Mount _ "(" _ m:List _ ")" { return m; })* { return [l, ...more]; })?
    { const p = { ref: ref.trim().toUpperCase(), mount }; if (groups) p.parts = groups.flat(); return p; }

Ref "a design name"
  = $([A-Za-z0-9_\-]+ ([ ]+ [A-Za-z0-9_\-]+)*)

Mount "a mount (an edge index, cornerK, spikeK, tipK, all, corners, spikes or tips)"
  = $[A-Za-z0-9]+

_ = [ \t\r\n]*
EOF = !.
