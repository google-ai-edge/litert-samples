---
title: flutter_edge_ai overview
source: https://pub.dev/packages/flutter_edge_ai/versions/2.5.1 (README.md, CHANGELOG.md, lib/fix_data.yaml, lib/genai.dart, lib/src/model.dart, lib/src/extensions.dart, lib/src/domain/model_source.dart, skills/flutter-edge-ai-inference/SKILL.md, skills/flutter-edge-ai-inference/references/platform-setup.md, example/lib/models/) ; https://pub.dev/packages/flutter_edge_ai_litertlm/versions/1.17.0 (README.md, CHANGELOG.md) ; https://pub.dev/packages/flutter_edge_ai_agent/versions/0.4.1 (README.md) ; https://pub.dev/packages/flutter_edge_ai_speech/versions/0.5.10 (README.md) ; https://github.com/DenisovAV/flutter_edge_ai/blob/d35c575ab91e078c47201131800cf33dd7630833/website/content/docs/models.md ; https://github.com/DenisovAV/flutter_edge_ai/blob/d35c575ab91e078c47201131800cf33dd7630833/packages/flutter_edge_ai/MIGRATION.md
license: MIT
---

# flutter_edge_ai overview

This document explains what the flutter_edge_ai Flutter plugin (formerly flutter_gemma) is, which packages it is split into, which engines and model families it supports, where models can be installed from, how gated Hugging Face models are authenticated, and how the feature set differs between Android, iOS, web and desktop.

## What flutter_edge_ai is

flutter_edge_ai brings on-device AI to Flutter on Android, iOS, web, macOS, Windows and Linux. It runs Gemma and other open models, or the model the operating system already ships, with text, vision, audio, function calling, embeddings, RAG and speech — no server and no cloud. The core is small: an app adds only the runtimes and stores it uses. Through version 1.11.3 the package shipped as `flutter_gemma`; it was renamed to `flutter_edge_ai` in 1.11.4.

flutter_edge_ai runs any model a registered engine supports. The models run with it so far include Gemma 4 E2B and E4B, Gemma 3n E2B and E4B, Gemma 3 1B, Gemma 3 270M, FunctionGemma 270M, TranslateGemma 4B, Qwen3 0.6B, Qwen3.5 and later, Qwen 2.5 0.5B and 1.5B, DeepSeek R1, Phi-4 Mini, Phi-4 Mini Reasoning, FastVLM, Qwen2-VL, SmolVLM2, LLaVA-OneVision, VibeVoice-ASR, SmolLM, SmolLM3, LFM2.5, Phi-3.5 Mini (ONNX) and the operating systems' own models. Gemma 4 and Gemma 3n take image and audio input; FastVLM, Qwen2-VL, SmolVLM2 and LLaVA-OneVision take images; VibeVoice-ASR takes audio, for transcription only. Desktop platforms (macOS, Windows, Linux) run LiteRT-LM `.litertlm` files, ONNX models, `.gguf` models through llama.cpp or the operating system's own model; MediaPipe `.task` files do not run on desktop.

Models run locally on the user's device, for privacy and offline use.

## Main inference features

- Pluggable engines: LiteRT-LM (`.litertlm`), MediaPipe (`.task`), ONNX Runtime, llama.cpp (`.gguf`), and the operating system's own models — Gemini Nano, Apple Foundation Models, Windows AI Foundry and the Chrome Prompt API.
- Multimodal input: images and audio with Gemma 4 and Gemma 3n, images with the other vision models, and audio for transcription with VibeVoice-ASR. Audio input works on Android, iOS and desktop, and on the web with a `.litertlm` model.
- Function calling: models can call the app's functions on the models that support them.
- Thinking mode: Gemma 4, Qwen3, DeepSeek R1 and `.litertlm` bundles with a thought channel (for example SmolLM3 and Phi-4 Mini Reasoning) can stream their reasoning separately from the answer.
- Stop generation: cancel a reply mid-stream with `stopGeneration()`.
- CPU, GPU and NPU backends per model: Qualcomm on Android and Linux arm64, Google Tensor and MediaTek on Android (all opt-in), Intel on Windows, Apple Core AI on macOS 27 (experimental), and NVIDIA RTX on Windows and Linux x64 (opt-in, experimental).
- Desktop support: LiteRT-LM is called directly from Dart through `dart:ffi` — no JVM and no separate process.
- Model management: installs from the network, app assets, bundled files or local paths, Hugging Face installs in one call, retries, typed download errors, and LoRA weights for MediaPipe `.task` models and, on native platforms, GGUF models through llama.cpp.
- Genkit integration for on-device and hybrid cloud flows.

## Speech, agent skills, embeddings and RAG features

Beyond text generation, flutter_edge_ai offers opt-in packages for the rest of an on-device AI stack:

- On-device speech-to-text with `flutter_edge_ai_speech`: transcribe audio fully offline with a selectable ASR model (moonshine, Whisper, Parakeet) via the LiteRT C API. Whisper is multilingual.
- On-device text-to-speech with `flutter_edge_ai_speech`: synthesize speech fully offline with a selectable model (Matcha, Qwen3-TTS, Inflect-Nano-v2).
- On-device voice loop: `VoiceSession` chains STT, LLM and TTS into one push-to-talk turn with barge-in (native platforms only).
- On-device agent skills with `flutter_edge_ai_agent`: give the model `SKILL.md` skills (text, JavaScript, native intent or MCP) that it invokes through function calling, fully offline. It is verified on Android, iOS, macOS and Windows and is not supported on the web.
- Embeddings: 768-dimensional vectors through the LiteRT backend in `flutter_edge_ai_litertlm`. EmbeddingGemma 2 is one `.litertlm` file that carries its own tokenizer and embeds text, images on its 440m and 740m bundles, and audio on the 740m; EmbeddingGemma 1 and Gecko are a `.tflite` model plus a tokenizer from `flutter_edge_ai_embeddings`. EmbeddingGemma 2 text embeddings from a `.gguf` run natively through `flutter_edge_ai_llama`.
- On-device RAG with `flutter_edge_ai_rag` and a storage provider: `flutter_edge_ai_qdrant` (qdrant-edge, native) or `flutter_edge_ai_sqlite` (`sqlite-vec` / `vec0` KNN inside SQLite on all six platforms including the web), with payload filters.

flutter_edge_ai also ships agent skills for coding assistants. Running `dart run skills@ get --all` installs the skills that the Flutter Edge AI packages in the app's dependencies bundle, where coding assistants look for them.

## Modular packages: a small core plus opt-in engines

`flutter_edge_ai` is a small core package plus opt-in packages for each engine or backend, so an app only pulls the native weight it actually uses. You add the core package, then the packages for the model formats and features you need:

- `flutter_edge_ai` — core, always required; it registers no engine on its own.
- `flutter_edge_ai_litertlm` — `.litertlm` models, and LiteRT embeddings from EmbeddingGemma 2 `.litertlm` files and `.tflite` models (FFI on mobile and desktop, early preview on the web).
- `flutter_edge_ai_mediapipe` — `.task` and `.bin` models (MediaPipe; mobile and web).
- `flutter_edge_ai_builtin_ai` — the model built into the OS or browser: Gemini Nano, Apple Foundation Models, Windows AI Foundry and the Chrome Prompt API.
- `flutter_edge_ai_onnx` — ONNX Runtime text generation and embeddings.
- `flutter_edge_ai_llama` — `.gguf` chat models and EmbeddingGemma 2 text embeddings through llama.cpp (via llamadart).
- Further opt-in packages for embeddings tokenizers, RAG, agent skills, speech and memory diagnostics, listed in the table below.

Moving from the old names means renaming each `flutter_gemma*` dependency and import to its `flutter_edge_ai*` counterpart (`flutter_gemma_rag_sqlite` and `flutter_gemma_rag_qdrant` became `flutter_edge_ai_sqlite` and `flutter_edge_ai_qdrant`) and running `dart fix --apply`, which renames `FlutterGemma` to `FlutterEdgeAi`, `FlutterGemmaPlugin` to `FlutterEdgeAiPlugin`, `FlutterGemmaDesktop` to `FlutterEdgeAiDesktop` and `GemmaLogLevel` to `EdgeAiLogLevel`. Version 2.0.0 removed the old aliases and moved the RAG APIs out of core into `flutter_edge_ai_rag`. Version 2.3.0 changed the embedding API and made core's internals private under `lib/src`: an app imports `package:flutter_edge_ai/flutter_edge_ai.dart` (and `package:flutter_edge_ai/genai.dart` for the genai_primitives types), an engine or tokenizer package imports `package:flutter_edge_ai/engine.dart`, and no code imports a `src/` path.

## Which flutter_edge_ai package to add for each need

| You want to | Add |
|---|---|
| Run `.litertlm` models (Gemma 4, Qwen3, FastVLM, and everything on desktop) and LiteRT embeddings | `flutter_edge_ai_litertlm` |
| Run `.task` or `.bin` models (MediaPipe; mobile and web) | `flutter_edge_ai_mediapipe` |
| Run GGUF chat and native EmbeddingGemma 2 text embeddings through llama.cpp | `flutter_edge_ai_llama` |
| Run ONNX models — text generation and embeddings | `flutter_edge_ai_onnx` |
| Use the model built into the OS or browser | `flutter_edge_ai_builtin_ai` |
| Tokenizers for text embeddings (needed for `.tflite` and `.onnx` embedders; an EmbeddingGemma 2 `.litertlm` carries its own) | `flutter_edge_ai_embeddings` |
| On-device RAG | `flutter_edge_ai_rag` plus `flutter_edge_ai_qdrant` (native) or `flutter_edge_ai_sqlite` (all six platforms) |
| Speech-to-text, text-to-speech, voice loop | `flutter_edge_ai_speech` |
| Agent skills over function calling | `flutter_edge_ai_agent` |
| Measure the memory a model costs, read from the OS | `flutter_edge_ai_diagnostics` |
| Genkit, and on-device or cloud routing | `genkit_flutter_edge_ai`, `genkit_hybrid` |

## Registering engines with FlutterEdgeAi.initialize

Call `await FlutterEdgeAi.initialize(...)` once in `main()`, after `WidgetsFlutterBinding.ensureInitialized()`, and register the opt-in packages you added to `pubspec.yaml`. Core registers no engine on its own, so without this step `getActiveModel()` throws `StateError: No inference engine can handle this model`, and the first embedding fails the same way.

Each list comes from one package: `inferenceEngines:` takes `LiteRtLmEngine()`, `MediaPipeEngine()`, `BuiltInAiEngine()`, `OnnxEngine()` or `LlamaEngineProvider()`; `embeddingBackends:` (for example `LiteRtEmbeddingBackend()`) and `embeddingTokenizers:` (for example `GemmaEmbeddingTokenizers()`, needed only for `.tflite` and `.onnx` embedders) set up embeddings; `sttBackends:` and `ttsBackends:` come from `flutter_edge_ai_speech`; `skillExecutors:` from `flutter_edge_ai_agent`; and `huggingFaceResolvers:` overrides the Hugging Face resolvers that engines bring with them. RAG is not configured here: it lives in `flutter_edge_ai_rag`.

Add only the engines you ship. Passing both `LiteRtLmEngine()` and `MediaPipeEngine()` lets one app run both formats — the registry routes each model to the engine that handles its file type. Common settings are `huggingFaceToken` for gated models, `maxDownloadRetries` (default 10), and the web-only `webStorageMode`.

## Model file types and how ModelFileType selects the engine

flutter_edge_ai groups model file formats by how chat templates are handled.

SDK-managed templates: `.task` files are the MediaPipe format for mobile and web, `.litertlm` files are the LiteRT-LM format for Android, iOS, desktop and the web preview, and ONNX models are an ORT-GenAI model directory natively or a Hugging Face repo through Transformers.js on the web. The runtime applies the chat template — MediaPipe for `.task`, LiteRT-LM for `.litertlm`, ORT-GenAI or Transformers.js for ONNX — so your code sends plain text on every platform.

Template from the model type: `.bin` and `.tflite` files get no template from the runtime. Core wraps each message in the turn markers of the `ModelType` the model was installed with, so declare the right type.

`ModelFileType` is what selects the engine — it is not inferred from the file name. `installModel` defaults it to `ModelFileType.task`, so declare it explicitly: `ModelFileType.litertlm` for `.litertlm` files (omitting it routes the model to MediaPipe, which cannot read that format), `ModelFileType.task` for `.task` files, `ModelFileType.binary` for `.bin` and `.tflite` files, `ModelFileType.onnx` for ONNX Runtime GenAI model directories, and `ModelFileType.builtIn` for OS-provided models such as Gemini Nano and Apple Foundation Models. `ModelFileType.gguf` (core 2.3.2) is for `.gguf` files, which `flutter_edge_ai_llama` runs through llama.cpp: register `LlamaEngineProvider()`, and llama.cpp applies the chat template the file carries. Without that package `getActiveModel` finds no engine for such a model.

## Engines by platform

| Engine | Android | iOS | Web | macOS | Windows | Linux |
|---|---|---|---|---|---|---|
| LiteRT-LM (`.litertlm`) | yes | yes | preview | yes | yes | yes |
| MediaPipe (`.task`) | yes | yes | yes | no | no | no |
| ONNX Runtime | yes | yes | yes | yes | yes | yes |
| llama.cpp (`.gguf`) | yes | yes (16.4+) | yes | yes (14+) | yes | yes |
| Built-in AI | yes | yes | yes | yes | yes | no |

LiteRT-LM ships `arm64` on Android, iOS and macOS, `x86_64` on Windows, and `x86_64` and `arm64` on Linux. On Android, MediaPipe `.task` also runs on `x86_64` and `armeabi-v7a`. llama.cpp runs through llamadart and needs iOS 16.4 and macOS 14 with Flutter's Swift Package Manager on; the LiteRT-LM macOS setup (CocoaPods, usually with Swift Package Manager off) is not qualified together with it, so the package advises separate apps. Web `.litertlm` takes images and audio with `supportImage` and `supportAudio`; LoRA is not supported there, while function calling and thinking work. The iOS Simulator runs on the CPU only.

## Model capabilities by model family

| Model family | ModelType | Function calling | Thinking | Vision / audio |
|---|---|---|---|---|
| Gemma 4 E2B, E4B | `gemma4` | yes | yes | yes / yes |
| Gemma 3n E2B, E4B | `gemmaIt` | E4B `.litertlm` only | no | yes / yes |
| Gemma 3 1B, Gemma 3 270M | `gemmaIt` | no | no | no |
| FunctionGemma 270M | `functionGemma` | yes | no | no |
| Qwen3 0.6B | `qwen3` | yes | yes | no |
| Qwen3.5, 3.6, 3.8 | `qwen35` | no | no | no |
| Qwen 2.5 0.5B, 1.5B | `qwen` | yes | no | no |
| DeepSeek R1 | `deepSeek` | yes | yes | no |
| Phi-4 Mini | `phi` | yes | no | no |
| FastVLM, Qwen2-VL, SmolVLM2, LLaVA-OneVision | `general` | no | no | yes / no |
| VibeVoice-ASR | `general` | no | no | no / yes (transcription) |
| SmolLM, LFM2.5 | `general` | no | no | no |
| SmolLM3 | `general` | no | yes (thought channel) | no |
| Phi-4 Mini Reasoning | `phi` | no | yes (thought channel) | no |

Gemma 4 E2B as a `.litertlm` file is 2.6 GB and needs no Hugging Face token. On the web audio input needs the `.litertlm` engine, Gemma 3n vision is native-only, and Gemma 4 thinking needs the `.litertlm` web build.

## Choosing the right ModelType

When installing a model you specify a `ModelType`. It tells flutter_edge_ai how the model writes tool calls and reasoning, and on some engines it also picks the prompt format. The full set is `general`, `gemmaIt`, `gemma4`, `deepSeek`, `qwen`, `qwen3`, `qwen35`, `llama`, `hammer`, `functionGemma` and `phi`.

Gemma 3 and Gemma 3n are `ModelType.gemmaIt` — there is no `gemma3`. A wrong type still generates text; tool calls and reasoning then arrive as raw text. Gemma 4 and FunctionGemma on a `.litertlm` route their native tool-call tokens through the LiteRT-LM SDK's chat-template path.

## Installing a model from Hugging Face, the network, assets or files

Models are installed with a builder: `FlutterEdgeAi.installModel(modelType:, fileType:)` followed by a source and `.install()`. The latest install becomes the active model that `getActiveModel` loads. `install()` skips the download when the file is already installed from the same source; installing the same file name again from another source replaces the install.

- `.fromHuggingFace(repo)` — the engine's resolver reads the repo's deployment manifest at install time and installs the right variant; pass `file:` to pin an explicit file.
- `.fromNetwork(url, token:)` — downloads from an HTTP or HTTPS URL.
- `.fromAsset(path)` — copies a model declared in `pubspec.yaml` assets.
- `.fromBundled(name)` — uses a native platform resource bundled with the app.
- `.fromFile(path)` — uses a file already on disk in place, for example one picked with a file picker; uninstalling leaves the file, and it is active again after a restart.

`FlutterEdgeAi.resolveHuggingFace(repo, fileType:)` returns the resolved file and overridable runtime defaults without installing, so you can inspect the variant and its notes first.

## Model source types compared

| Source | Platform | Progress | Resume | Authentication | Use case |
|---|---|---|---|---|---|
| NetworkSource | All | Detailed | Server-dependent | Supported | Hugging Face, CDNs, private servers |
| AssetSource | All | End only | No | Not applicable | Models bundled in app assets |
| BundledSource | All | End only | No | Not applicable | Native platform resources |
| FileSource | Native only (not on the web) | End only | No | Not applicable | User-selected files |

Network installs report progress from 0 to 100 percent through `withProgress`, retry transient errors with backoff (`maxDownloadRetries`), can be cancelled with a `CancelToken`, and on Android can opt into a foreground service with `fromNetwork(url, foreground: true)` for large downloads.

## Bundling a small model inside the app

Bundling suits small models that must be available instantly and offline, such as Gemma 3 270M at about 300 MB or LFM2.5 230M at about 170 MB. It is not for large models, because every byte adds to the app's download size; host large models for download instead, or let the user pick a file already on the device with `fromFile`.

## Handling download errors with DownloadException

`installModel(...).install()` throws a public `DownloadException` carrying a sealed `DownloadError`, so an app can react to gated Hugging Face models without matching error strings. The cases are `UnauthorizedError` (401, a missing or invalid token), `ForbiddenError` (403, the token lacks access to a gated model), `NotFoundError` (404, a wrong URL), `RateLimitedError` (429), `ServerError` (5xx), `NetworkError` (connectivity), `CanceledError` (the user cancelled) and `UnknownError`. Each `DownloadError` exposes `toUserMessage()`, `toTitle()`, `isRetryable` and `requiresUserAction` helpers for building UI.

To remove a model, call `model.close()`, then `FlutterEdgeAi.uninstallModel(fileName)`; when it was the active model, also call `FlutterEdgeAi.clearActiveInferenceIdentity()`.

## Hugging Face authentication for gated models

Some models need a Hugging Face token to download. Never commit tokens to version control. The recommended pattern is to read the token with `const String.fromEnvironment('HUGGINGFACE_TOKEN')`, build with `--dart-define=HUGGINGFACE_TOKEN=hf_...`, and pass it once to `FlutterEdgeAi.initialize(huggingFaceToken: ...)` — `null` when it is empty.

A token read this way stays out of git, not out of the app: it is compiled into the binary, and on the web into `main.dart.js`, where every visitor can read it. A shipped app should download from a repo that needs no token.

## Which models require a Hugging Face token

Gated models include Gemma 3n E2B and E4B, Gemma 3 1B and Gemma 3 270M, and EmbeddingGemma 1 (300M, `litert-community/embeddinggemma-300m`). Gemma 4 E2B and E4B, EmbeddingGemma 2, Gecko, Qwen3, Qwen 2.5, DeepSeek R1, SmolLM, SmolLM3, FastVLM, Qwen2-VL, SmolVLM2, Phi-4 Mini, Phi-4 Mini Reasoning and LFM2.5 230M download without a token. To get access to a gated repo, open the model page on Hugging Face and accept its licence; tokens are created at huggingface.co/settings/tokens.

## Logging and privacy of prompts

The plugin's internal logs are silent in release builds — model output, prompts and conversation history are never written to logcat or syslog there. In debug builds they follow `FlutterEdgeAi.logLevel`. `EdgeAiLogLevel.none` prints nothing. `EdgeAiLogLevel.info`, the default, prints lifecycle, errors and diagnostics but no model output or prompts. `EdgeAiLogLevel.verbose` adds model output, prompts and conversation history. Release builds stay silent regardless of this setting.

## Feature comparison across Android, iOS, web and desktop

| Feature | Android | iOS | Web | Desktop |
|---|---|---|---|---|
| Text generation | yes | yes | yes | yes |
| Image input | yes | yes | MediaPipe `.task` | yes |
| Audio input | yes | device only | no | `.litertlm` only |
| Speech-to-text and text-to-speech | yes | yes | no | yes |
| Function calling | yes | yes | `.litertlm` engine | yes |
| Agent skills | yes | yes | no | macOS, Windows, Linux |
| GPU acceleration | yes | yes (device) | yes | yes (Metal, Vulkan, DirectX 12) |
| NPU acceleration | Qualcomm, Google Tensor G5/G6, MediaTek; `.litertlm`, each opt-in | no | no | Windows (Intel); macOS 27 (Core AI); Linux arm64 (Qualcomm, opt-in); Windows and Linux x64 (NVIDIA RTX, opt-in) |
| Text embeddings and RAG | yes | yes | yes | yes |

On the web, the `.litertlm` engine is an early preview: function calling and thinking work, and images and audio with `supportImage` and `supportAudio`. JavaScript agent skills do not run on Linux, which has no embeddable webview.

## Web support and the early-preview web .litertlm engine

Web `.litertlm` inference runs Gemma `.litertlm` web builds in the browser through the upstream `@litert-lm/core` package, using WebGPU and WASM. It is an early preview: it supports text generation, multi-turn chat, function calling, thinking, and images and audio with `supportImage` and `supportAudio`, but no LoRA, and `activeBackend` reports `null` there. MediaPipe `.task` on the web remains supported and runs on the GPU.

## Troubleshooting multimodal and performance issues

Multimodal issues: make sure you are using a multimodal model (Gemma 4 E2B or E4B, Gemma 3n E2B or E4B, FastVLM, Qwen2-VL, SmolVLM2 or LLaVA-OneVision), pass `supportImage: true` to `getActiveModel` and to `openChat`, give the model a larger context (4096 tokens or more), and check device memory, because multimodal models need more RAM.

Performance: use the GPU backend for better performance with multimodal models, and consider the CPU backend for text-only models on lower-end devices. Read `model.activeBackend` to see which backend actually loaded.

Reasoning text: the chat API separates reasoning such as `<think>...</think>` (DeepSeek, Qwen) and a `.litertlm` bundle's thought channel (Gemma 4 and others, whatever the `modelType`) from the answer and streams it as `ThinkingResponse`; `generateChatResponse()` strips it.
