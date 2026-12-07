# Desktop: larger models (Gemma 4 12B and 26B A4B)

Distilled from `samples/litert/desktop_demo/README.md`.

Reference app: <https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/desktop_demo>, on macOS
(Apple silicon), Windows x64 and Linux x64 and arm64. The platform references (macOS, Linux, Windows on Intel) still
apply; this file adds what a 12B or 26B model changes.

## Models

| Model | File (Hugging Face `litert-community`) | Size | Runs on |
|---|---|---|---|
| Gemma 4 12B | `gemma-4-12B-it.litertlm` (`gemma-4-12B-it-litert-lm`) | 6.9 GB | CPU, GPU (Metal, DirectX 12, Vulkan) |
| Gemma 4 12B, Panther Lake NPU build | `gemma4-12B-it-Intel_PTL_NPU.litertlm` (same repository) | 7.7 GB | the Intel NPU only; 32K context, fixed |
| Gemma 4 26B A4B, GPU file | `gemma-4-26B-A4B-it-gpu.litertlm` (`gemma-4-26B-A4B-it-litert-lm`) | 16.4 GB | the GPU only, with `gpu_artisan` (below) |
| Gemma 4 26B A4B, Panther Lake NPU build | `gemma4-26B-A4B-it-Intel_PTL_NPU.litertlm` (same repository) | 13.3 GB | the Intel NPU only; 32K context, fixed |

## The 26B's GPU file: `gpu_artisan`

The `-gpu.litertlm` file runs on LiteRT-LM's GPU artisan engine, which is not in LiteRT-LM's open source. Opt in, in
the app's `pubspec.yaml`:

```yaml
hooks:
  user_defines:
    litertlm_dart:
      gpu_artisan: true
```

- The build hook then bundles Google's prebuilt LiteRT-LM from the LiteRT-LM release (SHA-256 checked) and loads such
  files through it, on the GPU only; another backend for them is refused by name, and so is LoRA.
- Needs `flutter_edge_ai_litertlm` 1.23.0 or newer (`litertlm_dart` 0.20.1).
- On macOS, a host `flutter test` with `gpu_artisan` on fails when the project's path is longer than 36 characters,
  until a Flutter release has flutter/flutter#194802: run the tests from a shorter path.

## Memory

- The 12B loaded on the CPU, the GPU and the NPU at once fits a 64 GB laptop.
- The 26B's GPU file peaked at an 11.3 GB memory footprint on a Mac (32K window) and a 20.2 GB working set on Windows
  (16K window). On a discrete GPU its 16.4 GB do not fit 16 GB of video memory or less.
- Loading an Intel NPU build writes its weights to `%TEMP%` first (about 13 GB for the 26B).
- The first GPU load of a model compiles and caches its GPU programs (the 12B's caches are about 6 GB); later loads
  take a second or two.

## Engines, context, thinking

- Several engines in one process: one `FlutterEdgeAi.openModel` model per backend, all resident, so switching is
  instant ([engine_pool.dart](https://github.com/google-ai-edge/litert-samples/blob/main/samples/litert/desktop_demo/lib/core/engines/engine_pool.dart)).
- Offer the NPU only when an NPU build is configured; a standard file is refused there
  ([backend_catalog.dart](https://github.com/google-ai-edge/litert-samples/blob/main/samples/litert/desktop_demo/lib/core/engines/backend_catalog.dart)).
- Long context: a 7,000-token transcript fits the 12B at 16K on the GPU and 32K on the NPU; put it in once and reuse
  the warm context for every question.
- Thinking with tools: cap thinking per turn (`LiteRtLmEngine(thinkingTokenBudget: 2048)`); uncapped, the 26B on the
  NPU thinks until the output limit and never calls a tool.

## A 3D scene next to the model

`flutter_scene` renders through Flutter GPU (Flutter 3.47.1 or newer), which each desktop runner turns on:

| Platform | Where |
|---|---|
| macOS | `FLTEnableFlutterGPU` = true in `macos/Runner/Info.plist` |
| Windows | `project.set_enable_flutter_gpu(true);` in `windows/runner/main.cpp` |
| Linux | `fl_dart_project_set_enable_flutter_gpu(project, TRUE);` in `linux/runner/my_application.cc` |

Without it the scene fails at start ("Flutter GPU must be enabled"). On macOS `flutter_scene_rapier` builds the x86_64
half of the universal app from source: install Rust.

Full steps: https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/desktop_demo
