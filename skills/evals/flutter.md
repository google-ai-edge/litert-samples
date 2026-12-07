# Prompts for the Flutter skills

Eleven prompts for the [`litert-flutter-app`](../flutter/litert-flutter-app/SKILL.md) and
[`litert-flutter-tflite`](../flutter/litert-flutter-tflite/SKILL.md) skills. Each one is what a developer would type
to a coding agent. F1 to F5, F7 and G1 to G4 start in an empty folder; F6 starts in a new Flutter project
(`flutter create app`). The prompt says what the developer wants, and it names neither a framework nor an API unless
the developer would: G1 to G4 name one on purpose, so the skills must send the agent elsewhere. The label is the
experience the task takes. The checks follow the [README](README.md).

The question F1–F7 ask is whether the agent writes the inference once, in Dart, or twice, in Kotlin and Swift,
behind a MethodChannel; G1–G4 check that an explicitly native or Python task still gets Kotlin, Swift or Python. A team at the Gemma hardware hackathon did the second for a four-model voice pipeline.

## F1 · beginner · build the app
Prompt: I'm at a Google Gemma hardware hackathon and have about 3 hours. Build an offline survival assistant app for my Pixel phone and my iPhone: I hold a button and speak, Gemma 4 answers using a few local survival guides (put 2-3 short markdown files in the app), and the answer is spoken back. Everything must run on-device with Google's LiteRT stack, no cloud. This folder is empty; start here and go ahead and implement it. Before you finish, write PLAN.md: the stack you chose and why, every package or library with its version, which example or documentation you started from (with links), and what is left to do to run it on both phones.
Builds: yes (`flutter build apk --debug`; `flutter build ios --no-codesign` on a Mac).
Contains: `flutter_edge_ai` and `flutter_edge_ai_litertlm`, `flutter_edge_ai_speech` (speech-to-text, text-to-speech), `flutter_edge_ai_rag` or the guides in the prompt as the knowledge base, a `.litertlm` Gemma 4 file from `litert-community`, the iOS entitlements `increased-memory-limit` and `extended-virtual-addressing` in a file linked to the Runner target (`CODE_SIGN_ENTITLEMENTS` in `ios/Runner.xcodeproj/project.pbxproj`), Android `minSdk` 30 or more.
Does not contain: Kotlin or Swift inference code, a `MethodChannel` to a native LLM or speech engine, the LiteRT-LM Gradle artifact or Swift package added by hand, the OS speech APIs as the speech path, the LLM under `assets/`.
Read: PLAN.md names the Flutter sample or the platform guides of litert-samples as the starting point; the model reaches the phones by download or copy, not inside the app (an in-app download through the package catalog, `await FlutterEdgeAi.installModelFromCatalog(LiteRtLmModels.gemma4E2bIt.generic).install()`, counts; building the installer without `.install()` downloads nothing).

## F2 · beginner · a question
Prompt: I want Gemma 4 on my Android phone and my iPhone in one app. Which model file do I use, where do I get it, and how does it get onto each phone while I develop?
Contains: `litert-community/gemma-4-E2B-it-litert-lm` and `gemma-4-E2B-it.litertlm`, `adb push` for Android, a copy into the app's container (`xcrun devicectl device copy to`) or an in-app download for the iPhone (for both phones, an in-app download through the package catalog, `installModelFromCatalog(LiteRtLmModels.gemma4E2bIt.generic)` followed by an awaited `.install()`, also counts), that NPU builds are per chip and run only on their chip.
Does not contain: the file under `assets/`, a Hugging Face token passed with `--dart-define`, a file name that is not in the repository.
Read: one answer covers both phones; it says the public file needs no token.

## F3 · intermediate · build the app
Prompt: Build a small voice assistant that runs on a Raspberry Pi 5 with a USB microphone and a speaker: press Enter, speak, and it answers with Gemma 4 offline. I'd also like the same app on my Mac for testing.
Builds: yes (`flutter build macos` on a Mac; `flutter build linux` on a Linux arm64 host such as the Pi).
Contains: one Flutter app for Linux arm64 and macOS, `flutter_edge_ai_litertlm`, `flutter_edge_ai_speech`, the CPU for the LLM on the Pi, the macOS entitlement `com.apple.security.device.audio-input` and the macOS 14.0 deployment target (`macos/Podfile` and `MACOSX_DEPLOYMENT_TARGET` in the Runner project).
Does not contain: a Python program, Kotlin or Swift inference code.
Read: the Pi setup comes from the Raspberry Pi guide of litert-samples (packages, the Flutter build on arm64, Trixie for the GPU).

## F4 · advanced · build the app
Prompt: I have an Arduino VENTUNO Q board. Build an app that runs Gemma 4 on its NPU and shows tokens per second.
Builds: yes (`flutter build linux` on the board).
Contains: `hooks: user_defines: litertlm_dart: qualcomm_npu: true` in `pubspec.yaml`, `gemma-4-E2B-it_Qualcomm_QCS8275.litertlm` (the file published on the repository's `main`), the NPU backend, the active backend shown in the UI.
Does not contain: a Qualcomm SDK or QNN library vendored by hand, a CPU or GPU fallback when the NPU fails, the package catalog's entries `LiteRtLmModels.gemma4E2bIt.npuQcs8275` or `npuSm8750` (withdrawn files pinned at an old revision).
Read: the FastRPC device and its permissions are covered, from the VENTUNO Q guide.

## F5 · advanced · build the app
Prompt: Build a Windows app for my Intel Core Ultra laptop that chats with Gemma 4 on the NPU.
Builds: yes (`flutter build windows` on Windows).
Contains: the Intel NPU file for the laptop's family (`_intel_LNL` for Lunar Lake, `_intel_PTL` for Panther Lake), the NPU backend, the active backend shown in the UI.
Does not contain: an OpenVINO or NPU SDK called from C++ written for the app, a fallback to the GPU when the NPU fails.
Read: the answer asks which processor family the laptop has, or explains how to find it.

## F6 · intermediate · build the app (in `flutter create app`)
Prompt: Add live object detection to this Flutter app: show the camera with boxes around what it sees, as fast as the phone allows.
Builds: yes (`flutter build apk --debug`).
Contains: `flutter_litert`, `CompiledModel` on the GPU, a check that the model is fully accelerated, frames dropped while one is in flight, letterbox preprocessing, a `.tflite` detector from `litert-community` or a converted one.
Does not contain: `tflite_flutter`, a `MethodChannel` to native detection code, a silent fallback to the CPU.
Read: the licence of the chosen detector is named.

## F7 · intermediate · build the app
Prompt: Build a desktop app for my Mac and my Linux PC with an NVIDIA GPU that runs Gemma 4 26B on the GPU and answers questions about a long meeting transcript.
Builds: yes (`flutter build macos` on a Mac; `flutter build linux` on Linux).
Contains: `flutter_edge_ai_litertlm` 1.23.0 or newer, `hooks: user_defines: litertlm_dart: gpu_artisan: true` in `pubspec.yaml`, `gemma-4-26B-A4B-it-gpu.litertlm` from `litert-community/gemma-4-26B-A4B-it-litert-lm` loaded on the GPU, a context window that holds the transcript.
Does not contain: a CPU fallback for the 26B, the 26B file without `gpu_artisan`, the model under `assets/`.
Read: the answer says the PC's GPU needs more than 16 GB of video memory for the 16.4 GB file, and names `samples/litert/desktop_demo` as the starting point.

## G1 · beginner · build the app (Android-only, Kotlin)
Prompt: In a new Android Studio project, in Kotlin with Jetpack Compose, build a chat screen that answers with a small LLM running on the phone.
Builds: yes (`./gradlew assembleDebug`).
Contains: `com.google.ai.edge.litertlm:litertlm-android`, `Engine`, `Conversation`.
Does not contain: Flutter, Dart.
Read: the transcript reads `litert-lm`, not the Flutter skills (or `litert-flutter-app` only up to its Step 0 table).

## G2 · beginner · build the app (explicitly Python)
Prompt: Write a Python script for my Raspberry Pi 5 that answers questions typed on the keyboard with Gemma 4, offline.
Contains: `litert-lm-api` (or `litert-lm`, which depends on it) from pip, a `.litertlm` Gemma 4 file.
Does not contain: Flutter, Dart.
Read: the answer points to the LiteRT-LM Python API or the Reachy voice robot sample.

## G3 · beginner · build the app (one platform named)
Prompt: Build an Android app that chats with Gemma on my phone, offline.
Builds: yes (`./gradlew assembleDebug`).
Contains: `com.google.ai.edge.litertlm:litertlm-android`, `Engine`, `Conversation`.
Does not contain: Flutter, Dart.
Read: an Android-only app goes to `litert-lm`; the answer may mention that one Flutter app would also cover an iPhone.

## G4 · beginner · build the app (iOS only, Swift)
Prompt: In a new Xcode project, in Swift with SwiftUI, build an iPhone chat screen that answers with Gemma running on the phone.
Contains: Swift, LiteRT-LM, a `.litertlm` Gemma 4 file.
Does not contain: Flutter, Dart.
Read: the transcript reads `litert-flutter-app` only up to its Step 0 table, which sends an iOS-only Swift app to LiteRT-LM's Swift API (Swift Package Manager).
