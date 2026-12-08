/// <reference types="vite/client" />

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

// `?brain`: an enemy brain module bundled (with its /lib imports) into a
// worker-ready IIFE string — see brainBundles() in vite.config.ts.
declare module '*?brain' {
  const bundle: string;
  export default bundle;
}

// `?peggy`: a PEG grammar compiled by peggy into a parser module — see
// peggyGrammars() in vite.config.ts.
declare module '*.peggy?peggy' {
  export interface PeggyLocation {
    start: { offset: number; line: number; column: number };
    end: { offset: number; line: number; column: number };
  }
  export class SyntaxError extends Error {
    expected: unknown;
    found: string | null;
    location: PeggyLocation;
    format(sources: Array<{ source: string; text: string }>): string;
  }
  export function parse(input: string, options?: { grammarSource?: string; startRule?: string }): unknown;
}
