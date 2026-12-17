# macOS: your own Flutter app with on-device Gemma

Distilled from `samples/litert/flutter/README.md` (macOS sections).

## Prerequisites

| Item | Value |
|---|---|
| Mac | Apple silicon, macOS 14 or newer |
| Toolchain | Xcode 26 and CocoaPods; Flutter stable matching your project |
| Python | only if you use the sample's model scripts: 3.10 to 3.14 with `venv` (macOS ships 3.9; `brew install python@3.12`) |

## Project settings

Deployment target **macOS 14.0**: `flutter_edge_ai_litertlm`'s Swift package declares it and `flutter create` writes
12.0, so the build fails below it (`requires minimum platform version 14.0`). Set it in both places:
`platform :osx, '14.0'` in `macos/Podfile` (if the app has one) and `MACOSX_DEPLOYMENT_TARGET = 14.0` on the Runner
target (Xcode > Runner > General > Minimum Deployments, every configuration).

Entitlements: add these to **both** `macos/Runner/DebugProfile.entitlements` and `macos/Runner/Release.entitlements`
(the app is sandboxed; debug and release builds read different files):

```xml
<key>com.apple.security.app-sandbox</key><true/>
<key>com.apple.security.device.audio-input</key><true/>              <!-- microphone -->
<key>com.apple.security.device.camera</key><true/>                   <!-- camera -->
<key>com.apple.security.files.user-selected.read-only</key><true/>   <!-- file picker / image picker -->
<key>com.apple.security.network.client</key><true/>                  <!-- model download -->
```

`com.apple.security.cs.disable-library-validation` is not needed: `flutter_edge_ai_litertlm`'s LiteRT-LM library
carries the Metal accelerator and the tool-call constraints, so nothing is staged and signed ad hoc. The reference app
still has it in both files. Do not copy the iOS `com.apple.developer.kernel.*` keys here. Older versions: up to
`flutter_edge_ai_litertlm` 1.21.3 it was needed with Swift Package Manager off (a Podfile build phase signed two
companion libraries ad hoc).

The sample's `DebugProfile.entitlements` additionally has `com.apple.security.cs.allow-jit`,
`com.apple.security.network.server` and `com.apple.security.files.downloads.read-only` (debug and profile only: lets a
debug build read a model from `~/Downloads` instead of copying GBs into the container; not in Release).

Run with a release or profile build: debug builds run the Dart side of the pipelines much slower
(`flutter run -d macos --release`).

## Model file

`gemma-4-E2B-it.litertlm` (2.6 GB) from https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm, no login.
Where it goes:

- The app's Documents/models folder: `~/Library/Containers/<bundle id>/Data/Documents/models`.
- In-app **Import file...** copies a file in; **Download from URL...** takes a direct link (verify checksum).
- **Path...** uses a file where it is: a release build reads only its own container; a debug or profile build also
  `~/Downloads`.

Allow about 385 MB for embedder caches the sample writes at first launch (it fails with a message if no cache can be
written), plus the chat model and the build output.

## Backend expectations

- Chat model: GPU (Metal); vision and audio towers on the CPU. Leave `preferredVisionBackend` /
  `preferredAudioBackend` unset: the engine places the towers; read where each runs after the load
  (`activeVisionBackend` / `activeAudioBackend`). Start any file that is not NPU-compiled on the GPU, CPU as the explicit
  alternative; one load attempt with `LiteRtLmEngine(backendFallback: false)` (the default tries the GPU, then the
  CPU), no silent fallback.
- A file compiled for another vendor's NPU does not run on a Mac. A file compiled for Apple Core AI runs on the Neural
  Engine on macOS 27 or newer, with the pre-release package (desktop reference listed in SKILL.md).
- Detector (`flutter_litert`, `.tflite`): GPU (Metal); CPU by choice. The raw-head YOLO26n runs fully on the GPU; the
  first GPU load is slower (programs are compiled once and cached).
- The reference app runs embeddings, speech to text and text to speech on the CPU.
- `flutter_litert` and the LiteRT-LM bundle each carry LiteRT; they coexist as dynamic libraries.
- `flutter_litert`'s `Interpreter` (and `verifyCompiledModel`, which builds one) loads a TensorFlow Lite C library that
  needs macOS 14.5 on Apple silicon; `CompiledModel` does not.
- The first build downloads native prebuilts (LiteRT-LM runtime, sqlite-vec) from GitHub: build once before an event.

## Checks and troubleshooting

| Symptom | Cause / fix |
|---|---|
| The camera or microphone never prompts or returns nothing | entitlement missing in the file of the build mode you run: add it to both files |
| Build fails: `requires minimum platform version 14.0` or `required a higher minimum deployment target` | set the deployment target to 14.0 in the Runner target and `macos/Podfile` |
| A native library fails to load ("not valid for use in process") | `flutter_edge_ai_litertlm` older than 1.22.0 with Swift Package Manager off: upgrade, or add `com.apple.security.cs.disable-library-validation` to both files |
| Model download fails | add `com.apple.security.network.client` to both files |
| A model picked with Path... cannot be read | a release build reads only its own container: Import file... or copy it into `Documents/models` |
| Slow replies | debug build: use `--release` or `--profile` |
| `No file or variants found for asset` | the sample's built-in models were not fetched: run its `tool/fetch_models.sh` |
| Integration tests stall | the screen must be unlocked and the app window visible: a locked or covered screen stops frames |

Full steps: https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/flutter#run
