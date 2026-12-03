# NEON VOID

A neon arena roguelite shooter whose enemies are designed live, during play,
by an on-device AI director running **Gemma 4** in the browser via
[LiteRT-LM](https://www.npmjs.com/package/@litert-lm/core) (`@litert-lm/core`)
on WebGPU. Everything runs 100% client-side as a static webpage — no server
required.

Every few waves the director is asked for a new enemy: a class (tiny to
boss), a design brief (movement, attack, gimmick), and sometimes a body plan.
The model answers with a declarative behavior program in a small
state-machine language (states with a move, a fire pattern, enter actions,
and transitions on senses such as distance, hull, being watched, or
threatened), plus a shape and stats. The program is parsed, validated,
dry-run in a Web Worker for six seconds, checked against a feature budget,
and staged for an upcoming wave. Larger designs carry earlier ones as parts
that break off alive when the body dies, or run as snakes; bosses arrive
with phases. The director panel includes a text box for requesting anything
you like.

## Models

Both on-device choices stream directly from
[Hugging Face `litert-community`](https://huggingface.co/litert-community) on
first use and are cached in the browser via Cache Storage (no model weights
are committed to this repository):

- **Gemma 4 E4B** (~3 GB) — [`litert-community/gemma-4-E4B-it-litert-lm`](https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm) (`gemma-4-E4B-it-web.litertlm`), quick to load.
- **Gemma 4 26B A4B** (~16 GB) — [`litert-community/gemma-4-26B-A4B-it-litert-lm`](https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm) (`gemma-4-26B-A4B-it-gpu.litertlm`), much smarter designs at the same decode speed, requires a large GPU.

Requires a WebGPU-capable browser (e.g. Chrome/Edge) in a secure context
(`https://` or `localhost`).

## Running and building

```sh
cd samples/litert_lm/neon_void
npm ci
npm run dev     # local dev server (http://localhost:5173/)
npm run check   # TypeScript typecheck + oxlint
npm run build   # rebuilds dist/ from src/ — commit dist/ together with src/
npm run preview # preview the built static dist/
```

`dist/` is committed because this repository's GitHub Pages site is served
directly from `main` with no build step on deploy (`base: './'` keeps all
asset paths relative so it works under
`/litert-samples/samples/litert_lm/neon_void/dist/`).

## Playing

Move with WASD or the arrow keys, aim and fire with the mouse, or use a
gamepad. Pick a director model on the title screen. Press `G` or `B` to ask
the director for an enemy or a boss right away; the panel on the right shows
its live output, the designs created so far, and the custom request box.

## Layout

- `src/game/` — simulation, weapons, upgrades, snakes, composites, and worker lifecycle.
- `src/ai/` — the director: prompts, the PEG behavior grammar (`fst.peggy`), FST interpreter (`lib/fst.js`), validator, feature budget, and LiteRT-LM Web Worker (`llm-worker.ts`).
- `src/render/` — canvas rendering, HUD, overlays, and the director side panel.
- `dist/` — built static site served by GitHub Pages.

## License

Apache-2.0; see [LICENSE](LICENSE).
