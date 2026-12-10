# Notes for coding agents

This is the reference app for on-device AI in Dart: Gemma chat with images and audio, push-to-talk voice, a local
knowledge base, agent skills and a camera detector, on Android, iOS, macOS, Linux and Windows from one codebase.

- Reuse its patterns in the developer's own Flutter project; don't copy the whole app over it.
- Not for an Android-only app (Kotlin), or an existing native Android project that is not a Flutter app (the
  Kotlin samples and [`skills/android`](../../../skills/android)), nor for an iOS- or macOS-only app (Swift), or an
  existing native Xcode project (not a Flutter app's `ios/` or `macos/`): for an LLM, LiteRT-LM's
  [Swift API](https://ai.google.dev/edge/litert-lm/swift) (Swift Package Manager; the macOS Swift
  samples in [`samples/litert_lm`](../../litert_lm) call its C API instead), for a `.tflite` model
  LiteRT's [CompiledModel C++ API](https://ai.google.dev/edge/litert/next/cpp) with the [prebuilt libraries](https://ai.google.dev/edge/litert/next/cpp_sdk).
- Keep inference in Dart (`flutter_edge_ai` with `flutter_edge_ai_litertlm`, which runs on `litertlm_dart`;
  `flutter_litert`): no Kotlin or Swift inference behind MethodChannels, no LiteRT-LM Gradle artifact or Swift package
  added by hand, no `litertlm_dart` added next to `flutter_edge_ai_litertlm`.
- Use the package versions the skill
  [`litert-flutter-app`](../../../skills/flutter/litert-flutter-app/SKILL.md) was checked with (its
  `assets/versions.json`); read a newer release's CHANGELOG before moving to it.
- The models are not in git: `tool/fetch_models.sh` fetches the built-in ones; the chat model (2–3 GB) is chosen at run
  time and never bundled.
- Per-device setup: [`samples/platforms`](../../platforms).
