---
name: litert-flutter-app
description: >-
  Plans and starts an on-device, offline AI app in Flutter (Dart) with
  LiteRT and LiteRT-LM: Gemma or another LLM, speech, a local knowledge
  base or a camera model, one codebase for Android, iOS, macOS, Windows,
  Linux and boards, through the flutter_edge_ai packages. Use when a
  developer wants an on-device or offline AI app, a hackathon prototype on
  a phone or a board, voice chat or a camera assistant with Gemma, a GPU
  or NPU on a device, or one app on several platforms. Don't use for an
  Android-only app (litert-lm, litert-runtime), an iOS/macOS-only app
  (LiteRT-LM's Swift API), Python, or model conversion
  (litert-conversion-workflow).
license: Apache-2.0
metadata:
  author: Google LLC
  last-updated: '2026-12-15'
---

# On-device AI apps with LiteRT in Dart

One Dart codebase runs LiteRT-LM models (Gemma 4 and other `.litertlm` files), speech, a local knowledge base and
`.tflite` models on Android, iOS, macOS, Windows and Linux, boards included, through Dart packages that load the
native runtimes themselves. Nothing is written twice in Kotlin and Swift.

All paths below are relative to this skill's directory.

| File | What it is for |
|---|---|
| [references/android.md](references/android.md) | Phones: arm64, the NPU opt-in and its files, getting a multi-GB model onto the phone |
| [references/ios.md](references/ios.md) | iPhone: entitlements, signing, copying the model, no GPU in the Simulator |
| [references/macos.md](references/macos.md) | Mac: the 14.0 deployment target, entitlements in both files, the sandbox and model paths |
| [references/linux.md](references/linux.md) | Linux x86_64 and arm64: packages, a Vulkan GPU, not a software rasterizer |
| [references/raspberry-pi-5.md](references/raspberry-pi-5.md) | Raspberry Pi 5: CPU for the LLM, the detector on the GPU with Trixie |
| [references/jetson-orin.md](references/jetson-orin.md) | NVIDIA Jetson Orin: JetPack 6, the NVIDIA Vulkan driver |
| [references/qualcomm-linux.md](references/qualcomm-linux.md) | Qualcomm Linux boards such as the Arduino VENTUNO Q: the board's NPU build, FastRPC |
| [references/windows-intel.md](references/windows-intel.md) | Windows on Intel Core Ultra: Visual Studio, the NPU dispatch, per-family NPU files |
| [references/desktop-large-models.md](references/desktop-large-models.md) | Gemma 4 12B and 26B A4B on a desktop: the files, `gpu_artisan` for the 26B on the GPU, the Core AI and NVIDIA RTX NPU lanes, memory, several engines, a 3D scene beside the model |
| [references/sample-map.md](references/sample-map.md) | Each capability and the file of the reference app that implements it |
| [assets/versions.json](assets/versions.json) | The package versions this skill was checked with (minimums) |

## Step 0 – Choose the stack

Decide from the developer's words, before writing any code:

| The task says | Stack |
|---|---|
| an Android-only app (Kotlin), or an existing native Android project that is not a Flutter app | the `litert-lm` / `litert-runtime` skills and the Kotlin samples |
| an iOS- or macOS-only app (Swift), or an existing native Xcode project (not a Flutter app's `ios/` or `macos/`) | an LLM (`.litertlm`): LiteRT-LM's Swift API (Swift Package Manager), https://ai.google.dev/edge/litert-lm/swift; the macOS Swift samples in https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert_lm call LiteRT-LM's C API instead. A `.tflite` model (a detector, a classifier): LiteRT's CompiledModel C++ API from Swift through C++ interop, https://ai.google.dev/edge/litert/next/cpp, with the prebuilt iOS/macOS libraries and the Metal accelerator, https://ai.google.dev/edge/litert/next/cpp_sdk (not the older Interpreter API's Swift pods) |
| explicitly Python (a script, a robot, a server) | an LLM: the LiteRT-LM Python API (`pip install litert-lm-api`), https://ai.google.dev/edge/litert-lm/python; a full Python example on a Raspberry Pi: https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert_lm/reachy-voice-robot. A `.tflite` model: LiteRT's CompiledModel Python API (`pip install ai-edge-litert`), https://ai.google.dev/edge/litert/next/python; a sample: https://github.com/google-ai-edge/litert-samples/tree/main/samples/end_to_end/imagenet |
| anything else: "my Pixel and my iPhone", "a phone and a laptop", a board, no platform named | **one Flutter app in Dart**, this skill |

A phone named in passing ("on my Pixel", "my Pixel and my iPhone") is not a request for Kotlin or Swift: the Dart app
runs there and stays portable. Work inside an existing sample or project keeps that project's language.

## Step 1 – Pick the Dart packages

- **`flutter_edge_ai` with `flutter_edge_ai_litertlm`** — the full kit for an app: model download and install, chat
  with Gemma (text, image, audio), and the companion packages `flutter_edge_ai_speech` (speech-to-text,
  text-to-speech, push-to-talk `VoiceSession`), `flutter_edge_ai_rag` with `flutter_edge_ai_sqlite` (a local knowledge
  base on EmbeddingGemma). Plain function calling (tools) is in `flutter_edge_ai` itself (the
  `flutter-edge-ai-function-calling` skill); `flutter_edge_ai_agent` adds SKILL.md skills and intents for the model.
  The engine is chosen per task.
- **`litertlm_dart`** — LiteRT-LM alone, in pure Dart (Flutter apps, and also CLIs and servers): engine,
  conversations, NPU stacks, embeddings. Model management, RAG and speech are the developer's. On Android the app's
  manifest declares the vendor libraries the GPU and the NPU load (`flutter_edge_ai` adds them itself; the list is in
  [references/android.md](references/android.md)), and `Backend.npu` needs a `dispatchDir`.
- **`flutter_litert`** — a `.tflite` model (detector, classifier, segmenter) next to them, with the
  `litert-flutter-tflite` skill (if it is not installed, read it at
  https://github.com/google-ai-edge/litert-samples/tree/main/skills/flutter/litert-flutter-tflite). On Android, iOS
  and macOS its LiteRT copy and LiteRT-LM's coexist in one process; on Linux and Windows the app sets `FLUTTER_LITERT_BUNDLE_DESKTOP_RUNTIME` to `OFF` (where: `litert-flutter-tflite`) and
  the process has one `libLiteRt`, LiteRT-LM's.

## Step 2 – Start

- **Flutter SDK:** 3.47.0 or newer with `flutter_edge_ai_sqlite` (the knowledge base); the other `flutter_edge_ai`
  packages need 3.44.0. An older SDK fails `flutter pub get`.
- **Versions:** this skill was checked with the versions in `assets/versions.json`; if pub.dev has a newer release,
  read its CHANGELOG before moving to it. The caret in `flutter pub add <package>:^<version>` lets `flutter pub upgrade`
  take compatible releases, so read their CHANGELOGs before upgrading too.
- **In an existing Flutter project:** add the `flutter_edge_ai` packages at those versions:
  `flutter pub add flutter_edge_ai:^<version> flutter_edge_ai_litertlm:^<version>` (and the companions the app
  needs). Then the platform setup from the reference for each target. Use the reference app as a source of patterns,
  not as a template to copy over the project.
- **A new app:** `flutter create` it and do the same, or start from the reference app:
  ```sh
  git clone --depth 1 --filter=blob:none --sparse https://github.com/google-ai-edge/litert-samples.git
  cd litert-samples && git sparse-checkout set samples/litert/flutter samples/platforms
  cd samples/litert/flutter && tool/fetch_models.sh && flutter pub get
  ```
- **`litertlm_dart` used alone:** `^0.20.1+1`, as `dart pub add litertlm_dart` writes it: no 0.20.x release breaks
  the Dart API. Bound it at `<0.20.2` only to stay on LiteRT-LM 0.20.1. The Apple Neural Engine and NVIDIA RTX lanes
  need the pre-release 0.21.0-dev line instead
  ([references/desktop-large-models.md](references/desktop-large-models.md)).
- **Check the versions:** compare the app's `pubspec.lock` with `floors` in `assets/versions.json`; a package below its
  floor needs `flutter pub upgrade`, or a constraint in `pubspec.yaml` raised to the floor if the caret cannot reach it.
  The floors do not cover the Apple Neural Engine and NVIDIA RTX lanes: those need the pre-release
  `flutter_edge_ai_litertlm` 1.25.0-dev.20261214, pinned exactly.

## Step 3 – Read the package skills

The packages ship skills for their own APIs, at the version the app resolves. After `flutter pub get`, install them
into the project (`dart run skills@ get --all`) or read them in place: the `flutter_edge_ai` folder in the pub cache
has `skills/*/SKILL.md` (`flutter-edge-ai-inference`, `-speech`, `-rag`, `-function-calling` and more). Use them for API
details; this skill does not repeat them. No package skill covers `flutter_edge_ai_agent`: read its README (pub cache or
pub.dev), including its Setup section for the platform entries.

## Rules

- ALWAYS keep inference in Dart — a MethodChannel to Kotlin or Swift inference code doubles the work and splits the
  app per platform.
- NEVER add LiteRT-LM's Gradle artifact or Swift package by hand next to these packages — they bundle their native
  runtimes; a second copy duplicates the runtime and splits the app.
- NEVER put the LLM (2–3 GB) in the app's assets — download it once with a checksum, or copy it to the device
  ([references/android.md](references/android.md), [references/ios.md](references/ios.md)).
- ALWAYS load on one backend, named explicitly, and show it — a silent CPU run hides a broken GPU or NPU setup. With
  `flutter_edge_ai_litertlm`: register `LiteRtLmEngine(backendFallback: false)` (the default `true` tries the GPU, then
  the CPU), pass `preferredBackend` (the CPU on a Raspberry Pi 5 or in the iOS Simulator; without one the single
  attempt is the GPU, or the NPU for an NPU-compiled file), and show `activeBackend`. With `litertlm_dart` alone:
  `EngineConfig.backend` defaults to `Backend.cpu()`, so name it: `Engine.create(EngineConfig(modelPath: ...,
  backend: ...))` makes one attempt on it.
- ALWAYS load an NPU build on the NPU it was compiled for — NPU files are per chip. The plugin reads the file's own
  stamp, not its name, but checks only the NPU vendor before the load: a file for another Qualcomm SoC fails when the
  engine is created, and a Tensor file needs the Pixel generation it was built for (Android 16 or later, not a BP2A
  build).
- ALWAYS prefetch models and build each platform once before an event — the first build downloads native prebuilts,
  and venue Wi-Fi is slow.
- NEVER pass a Hugging Face token with `--dart-define` — it ends up in the binary; the public Gemma files need none.

## Public references

- Reference app: https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/flutter
- Gemma 4 12B and 26B on a desktop: https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/desktop_demo
- Platform guides: https://github.com/google-ai-edge/litert-samples/tree/main/samples/platforms
- LiteRT-LM in Flutter, Google's page: https://ai.google.dev/edge/litert-lm/flutter
- Packages: https://pub.dev/packages/flutter_edge_ai, https://pub.dev/packages/litertlm_dart,
  https://pub.dev/packages/flutter_litert
- Gemma 4 E2B files: https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm
