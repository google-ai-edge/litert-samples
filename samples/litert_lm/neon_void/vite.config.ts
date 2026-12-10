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

import { defineConfig, type Plugin } from 'vite';
import { build } from 'esbuild';
import peggy from 'peggy';
import path from 'node:path';
import fs from 'node:fs';

const AI_DIR = path.resolve(import.meta.dirname, 'src/ai');

/**
 * `?brain` imports: bundle a built-in enemy brain or helper module (such as
 * /lib/fst.js) and its /lib imports into a worker-ready IIFE at build time.
 * `/lib/x.js` and `/enemies/x.js` resolve against src/ai, matching the VFS.
 */
function brainBundles(): Plugin {
  return {
    name: 'neonvoid-brain-bundles',
    enforce: 'pre',
    async resolveId(source, importer) {
      if (!source.endsWith('?brain')) return null;
      const resolved = await this.resolve(source.slice(0, -'?brain'.length), importer, { skipSelf: true });
      return resolved ? resolved.id + '?brain' : null;
    },
    async load(id) {
      if (!id.endsWith('?brain')) return null;
      const file = id.slice(0, -'?brain'.length);
      const res = await build({
        entryPoints: [file],
        bundle: true,
        format: 'iife',
        globalName: '__enemyBrain',
        target: 'es2020',
        minify: false,
        write: false,
        plugins: [
          {
            name: 'vfs-absolute',
            setup(build) {
              build.onResolve({ filter: /^\/(lib|enemies)\// }, (args) => ({
                path: path.join(AI_DIR, args.path),
              }));
            },
          },
        ],
      });
      const text = res.outputFiles[0]!.text;
      return `export default ${JSON.stringify(text)};`;
    },
  };
}

/**
 * `?peggy` imports: compile a PEG grammar (src/ai/*.peggy) into an ES
 * module exporting parse and SyntaxError. The grammars are the source of
 * truth for the FST text form; their error messages carry positions.
 */
function peggyGrammars(): Plugin {
  return {
    name: 'neonvoid-peggy',
    enforce: 'pre',
    async resolveId(source, importer) {
      if (!source.endsWith('?peggy')) return null;
      const resolved = await this.resolve(source.slice(0, -'?peggy'.length), importer, { skipSelf: true });
      return resolved ? resolved.id + '?peggy' : null;
    },
    load(id) {
      if (!id.endsWith('?peggy')) return null;
      const file = id.slice(0, -'?peggy'.length);
      const grammar = fs.readFileSync(file, 'utf8');
      return peggy.generate(grammar, { output: 'source', format: 'es', grammarSource: path.basename(file) });
    },
  };
}

export default defineConfig({
  // Relative asset URLs so the built site works from any sub-path
  // (GitHub Pages serves it under /litert-samples/samples/litert_lm/neon_void/dist/).
  base: './',
  plugins: [brainBundles(), peggyGrammars()],
  server: {
    hmr: false,
  },
});
