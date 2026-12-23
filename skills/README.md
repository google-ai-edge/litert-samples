# Agent Skills

Custom skills, interactive demos, and automation workflow extensions for AI agents.

Each skill is a self-contained `SKILL.md` playbook covering one stage of taking a model to LiteRT on device. They chain in lifecycle order: convert → quantize → verify → benchmark → build the app. Two more skills, for app developers' agents, are listed below them.

**Start here for an app:** an on-device AI app on phones, desktops or boards, or on more than one platform, is one Flutter app in Dart: [`flutter/litert-flutter-app/`](flutter/litert-flutter-app/). Unless the task is an Android-only app (Kotlin), or an existing native Android project that is not a Flutter app ([`android/`](android/)); an iOS- or macOS-only app (Swift), or an existing native Xcode project, not a Flutter app's `ios/` or `macos/` (an LLM: LiteRT-LM's [Swift API](https://ai.google.dev/edge/litert-lm/swift), the macOS Swift samples in [`samples/litert_lm`](../samples/litert_lm) call its C API; a `.tflite` model: LiteRT's [CompiledModel C++ API](https://ai.google.dev/edge/litert/next/cpp) with the [prebuilt iOS/macOS libraries](https://ai.google.dev/edge/litert/next/cpp_sdk)); or explicitly Python, a script, a robot or a server (an LLM: the LiteRT-LM [Python API](https://ai.google.dev/edge/litert-lm/python), [`samples/litert_lm/reachy-voice-robot`](../samples/litert_lm/reachy-voice-robot); a `.tflite` model: LiteRT's [CompiledModel Python API](https://ai.google.dev/edge/litert/next/python), [`samples/end_to_end/imagenet`](../samples/end_to_end/imagenet)).

## Install

Install a skill into your project with the [GitHub CLI](https://cli.github.com/manual/gh_skill_install) (2.106 or newer), giving its folder:

```bash
gh skill install google-ai-edge/litert-samples skills/flutter/litert-flutter-app
gh skill install google-ai-edge/litert-samples skills/flutter/litert-flutter-tflite
```

In a terminal, `gh` asks which agent to install for; otherwise add `--agent <id>` (`gh skill install --help` lists the ids). `--scope user` installs for every project. Without a skill path, `gh skill install google-ai-edge/litert-samples | cat` lists every skill in the repository, including a few that sample apps ship for their own models (without the pipe, in a terminal, it asks which to install).

## Available skills

* [`litert-conversion-workflow/`](litert-conversion-workflow/) — Convert a Hugging Face LLM or vision-language model checkpoint into a `.litertlm` bundle for the LiteRT-LM runtime with verified quality: classify the architecture against known runtime walls, pick the recipe family, export, quantize, gate against the source model, and publish. The human-readable version is the [model conversion cookbook](../models/conversion.md).
* [`qwen4-litertlm-transplant/`](qwen4-litertlm-transplant/) — Convert a modified or abliterated Qwen4-35B-A3B BF16 checkpoint into an official LiteRT-LM Q4, Q3, or Q2 `.litertlm` container by transplanting only the changed transformer tensors on CPU, preserving the vision tower, PLE n-gram embeddings, tokenizer and TFLite graphs byte-for-byte with per-tensor cosine verification.
* [`gpu-clean-conversion/`](gpu-clean-conversion/) — Convert a PyTorch or Hugging Face model into a LiteRT model that runs fully on the GPU via the CompiledModel API, with verified-correct output, laid out as a model recipe.
* [`accuracy-safe-quantization/`](accuracy-safe-quantization/) — Shrink a converted LiteRT model with ai-edge-quantizer (fp16 / int8 / int4) without losing accuracy, verifying parity against the float source after every step.
* [`on-device-verification/`](on-device-verification/) — Prove a converted or quantized model on the actual device via the CompiledModel API: confirm GPU residency, compare device output against the source model, and diagnose device-only failures.
* [`benchmark-on-ddp/`](benchmark-on-ddp/) — Measure a LiteRT `.tflite` model with `benchmark_model` on Developer Device Platform (DDP) lab phones through `litert benchmark --ddp`, or on the Mac you run it from, and turn the session into rows of the performance leaderboard under `benchmark/leaderboard`: one matrix entry per model, one session per accelerator, collect, rebuild the board, commit the data.
* [`compiled-model-app-scaffolding/`](compiled-model-app-scaffolding/) — Build an Android app (Kotlin, Compose) around a verified LiteRT model using the CompiledModel API: app architecture, inference-layer lifecycle rules, model delivery, and UI traps.
* [`litert-compiled-model-migration/`](litert-compiled-model-migration/) — Rapidly migrate an existing Android application from legacy TensorFlow Lite (TFLite) to the LiteRT CompiledModel API (2.3.0): dependency swap (the TensorFlow Lite Support Library moves to LiteRT Support), `CompiledModel` rewrite with buffer reuse, optional NPU JIT acceleration, and an instrumented-test gate.
* [`omni/`](omni/) — Bring up a new LiteRT Omni multimodal model (Any-to-Any, ASR, TTS, or Text-to-Image) under `models/` with an out-of-tree `runner/` Bazel C++ pipeline (`--config=omni`), custom protobuf metadata schema, and standalone `export/` `ModelExtension` exporter without modifying upstream LiteRT-LM or `litert-torch`.

## Android skills (for app developers' agents)

[`android/`](android/) is a mirror of [`device-ai/litert`](https://github.com/android/skills/tree/main/device-ai/litert) in [android/skills](https://github.com/android/skills): two skills for an Android developer's agent that starts from a model file rather than for a conversion engineer's. Changes to them start here as pull requests and then go to android/skills.

* [`android/litert-runtime/`](android/litert-runtime/) — Create an Android app that runs a `.tflite` model on the CPU or the GPU with the CompiledModel API: the dependency, where the model file goes, the inference class, the ViewModel and screen, and checking the output on a device.
* [`android/litert-lm/`](android/litert-lm/) — Create an Android app that runs an open text LLM on the CPU or the GPU with the LiteRT-LM Kotlin API: the dependency and manifest entries, getting a `.litertlm` model from litert-community onto the device, engine initialization, a streamed multi-turn conversation, the ViewModel and screen.

[`android/tests/`](android/tests/) builds the Kotlin of these two skills into apps and runs it on a device, including the paths where a step fails.

## Flutter and Dart skills (for app developers' agents)

One Dart codebase for Android, iOS, macOS, Windows and Linux, boards included. The reference app is
[`samples/litert/flutter`](../samples/litert/flutter); for Gemma 4 12B and 26B on a desktop,
[`samples/litert/desktop_demo`](../samples/litert/desktop_demo).

* [`flutter/litert-flutter-app/`](flutter/litert-flutter-app/) — Plan and start an app that runs Gemma or another LLM, speech, a local knowledge base or a camera model on the device with LiteRT and LiteRT-LM: choosing the stack (Dart unless the task is an Android-only app (Kotlin) or an iOS- or macOS-only app (Swift), an existing native project that is not a Flutter app, or explicitly Python), the `flutter_edge_ai` packages or `litertlm_dart` alone, starting from the reference app, and the setup per platform (Android, iPhone, Mac, Linux, Raspberry Pi 5, Jetson Orin, Qualcomm boards, Intel NPU PCs).
* [`flutter/litert-flutter-tflite/`](flutter/litert-flutter-tflite/) — Run a `.tflite` model (detector, classifier, segmenter) from Dart with `flutter_litert` on the GPU or the CPU, next to a LiteRT-LM chat model in the same app.

The packages ship skills for their own APIs, matched to the version an app resolves (`flutter-edge-ai-inference`, `-speech`, `-rag`, `-function-calling` and more). After `flutter pub get`, install them into the project with `dart run skills@ get --all`.

## Skill for the Google Tensor NPU (Pixel 10 and 11)
* [`litert-google-tensor/`](litert-google-tensor/) — Take a `.tflite` model to the TPU in Pixel 10 (Tensor G5) and Pixel 11 (Tensor G6) phones: compile it ahead of time for the chip, benchmark it on a USB-connected Pixel (latency, peak memory, TPU tile time and TPU energy per inference, with an optional CPU baseline), deploy it to an Android (Gradle) app as a Google Play AI pack with the Google Tensor NPU runtime, a CPU fallback for other phones and a Kotlin loader, and validate the result by installing the app the way Google Play would and confirming the model runs on the TPU (or reporting why it fell back to the CPU). You don't need a Linux machine or VM of your own: on macOS, Windows or ARM hosts the compile runs on a Google Colab VM (`--colab`). Compiling needs [Google Tensor SDK Beta access](https://developers.google.com/edge/litert/next/tensor-sdk).