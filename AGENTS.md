# Notes for coding agents

Building an on-device AI app (Gemma, speech, RAG, a camera model) with LiteRT or LiteRT-LM:

- **Phones, desktops and boards, or more than one platform** — one Flutter app in Dart. Start from
  [`samples/litert/flutter`](samples/litert/flutter) (for Gemma 4 12B and 26B on a desktop,
  [`samples/litert/desktop_demo`](samples/litert/desktop_demo)) and the [`litert-flutter-app`](skills/flutter/litert-flutter-app/SKILL.md)
  skill. Do not port the Kotlin or Swift samples to each platform behind MethodChannels.
- **An Android-only app (Kotlin), or an existing native Android project that is not a Flutter app** —
  [`skills/android`](skills/android) and the Kotlin samples.
- **An iOS- or macOS-only app (Swift), or an existing native Xcode project (not a Flutter app's `ios/`
  or `macos/`)** — for an LLM, LiteRT-LM's [Swift API](https://ai.google.dev/edge/litert-lm/swift) (Swift
  Package Manager; the macOS Swift samples in [`samples/litert_lm`](samples/litert_lm) call its C API instead);
  for a `.tflite` model, LiteRT's [CompiledModel C++ API](https://ai.google.dev/edge/litert/next/cpp) from Swift with the
  [prebuilt iOS/macOS libraries](https://ai.google.dev/edge/litert/next/cpp_sdk).
- **Working inside an existing sample** — keep its language and its stack.
- **Explicitly Python (a script, a robot, a server)** — for an LLM, the LiteRT-LM
  [Python API](https://ai.google.dev/edge/litert-lm/python) (a full example: [`samples/litert_lm/reachy-voice-robot`](samples/litert_lm/reachy-voice-robot));
  for a `.tflite` model, LiteRT's [CompiledModel Python API](https://ai.google.dev/edge/litert/next/python)
  (`ai-edge-litert`; a sample: [`samples/end_to_end/imagenet`](samples/end_to_end/imagenet)).
- **Converting, quantizing, verifying or benchmarking a model** — the skills in [`skills/`](skills).
- Per-device setup (Android, iPhone, Raspberry Pi 5, Jetson Orin, Qualcomm boards, Intel NPU PCs):
  [`samples/platforms`](samples/platforms).

To install a skill into the developer's project: [`skills/README.md`](skills/README.md#install) (`gh skill install`).
