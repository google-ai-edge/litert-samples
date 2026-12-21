---
name: litert-flutter-tflite
description: >-
  Runs a .tflite model (detector, classifier, segmenter, pose) from Dart
  with flutter_litert's CompiledModel on the GPU or CPU on Android, iOS,
  macOS, Windows and Linux: a strict GPU load with no silent CPU fallback,
  a worker isolate, camera frames, box decoding, next to a LiteRT-LM chat
  model. Use when a Flutter app needs live detection or another classical
  model, or when CompiledModel fails to load, silently runs on the CPU, or
  clashes with libLiteRt on desktop. Don't use for .litertlm models
  (flutter-edge-ai-inference), native Android-only apps (litert-runtime)
  or model conversion (gpu-clean-conversion).
license: Apache-2.0
metadata:
  author: Google LLC
  last-updated: '2026-12-21'
---

# Classical .tflite models in Flutter with flutter_litert

A detector, classifier, segmenter or pose model runs from Dart through the
`flutter_litert` package (`CompiledModel`, LiteRT's current API). The same code
serves Android, iOS, macOS, Windows and Linux. This skill is the recipe the
reference app follows; the reference app holds the full code.

Reference app:
[samples/litert/flutter](https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/flutter)
(`lib/data/services/detector/`, `lib/data/repositories/live_detection/`,
`docs/architecture.md`). All paths below are relative to this skill's directory.

| File | What it is for |
|---|---|
| [references/camera-frames.md](references/camera-frames.md) | Camera frame flow: latest-frame-wins, formats per platform, rotation, a worker isolate, copying frames, the GPU hand-off with an LLM |
| [references/detector-decode.md](references/detector-decode.md) | The I/O contract, letterbox math, YUV and BGRA to NCHW, decoding a raw head, mapping boxes back |

## When this fits

- The model is a `.tflite` with float32 inputs and outputs. `CompiledModel`
  takes and returns `List<Float32List>` only. A model with quantized or integer
  I/O, named signatures or custom ops goes through flutter_litert's
  `Interpreter` class instead (same package; CPU on Android, Linux and
  Windows, Metal or Core ML delegates on iOS and macOS). `CompiledModel`'s
  `Accelerator.npu` exists on iOS 16+ and macOS 14+ (Core ML) and on Android
  API 31+ arm64 with an app-provided vendor runtime, but a strict NPU load
  places a whole detector graph rarely; prefer the GPU. The Interpreter's
  TensorFlow Lite C library needs macOS 14.5 on Apple silicon and glibc 2.38
  on Linux x86_64, and has no Linux arm64 build.
- A chat model in the same app is a `.litertlm` file handled by
  `flutter_edge_ai_litertlm`; see that package's skills. This skill covers only
  how the two share a process and a GPU.

## Steps

1. **Write the I/O contract first**: input layout (NCHW or NHWC), size, channel
   order, scale, pad value, output tensor shapes and meaning. Read the file's
   real tensors, not a README. `CompiledModel` exposes byte sizes only
   (`inputByteSizes`, `outputByteSizes`), and byte sizes are not shapes: NCHW
   and NHWC, or `[1, 84, 8400]` and `[1, 8400, 84]`, have equal sizes. Read
   the shapes with the `Interpreter` (`getInputTensor(i).shape`,
   `getOutputTensors()`) or offline, then assert the byte sizes at load. See
   `references/detector-decode.md`.
2. **Pick an accelerator and say so.** Request exactly one set:
   `{Accelerator.gpu}` or `{Accelerator.cpu}` (in the policy API,
   `CompiledModelConfig.gpu()` or `.cpu()` with `fromBufferWithConfig`).
   Avoid `CompiledModelPolicy.auto` and `fromBufferWithGpuFallback`: they
   retry the whole model on the CPU after a GPU failure (their doc comments
   say so; `didFallback` is then true). Avoid `{gpu, cpu}` sets too: the
   mixed graph puts what the GPU cannot place on the CPU while `didFallback`
   stays false. Either way the app runs slower with no error.
3. **Load strictly, on a worker isolate**, in the order below.
4. **Feed frames** through a one-slot gate (`references/camera-frames.md`).
5. **Show the backend and per-stage time** (preprocess, run, decode) in a debug
   overlay so a CPU run is visible.

### Strict load

```dart
import 'package:flutter_litert/native.dart'; // verifyCompiledModel is native-only

final model = CompiledModel.fromBuffer(
  modelBytes,
  accelerators: const {Accelerator.gpu},   // exactly this, no CPU retry
  precision: Precision.fp32,               // pixel-coordinate outputs: keep fp32
  tensorBufferMode: TensorBufferMode.managed,
);
```

`fromBuffer` and `fromFile` throw when the accelerator rejects the model. Catch
that and report it; do not rebuild on the CPU unless the user chose the CPU.

Checks after the build, in this order (the reference app's
`DetectorEngine.load` does exactly this and closes the model on any failure):

1. `model.accelerators` equals the requested set and `!model.didFallback`.
2. `model.isFullyAccelerated` is true when the request was GPU only. Read the
   getter's doc comment: for a mixed `{gpu, cpu}` set, false is ambiguous and
   is not a fallback detector. With a GPU-only request, false means part of the
   graph could not be placed, which is an error for a real-time model.
3. `model.inputByteSizes` and `model.outputByteSizes` equal the contract.
4. `verifyCompiledModel(modelBytes, model)` returns `agrees == true`. It runs
   one inference against a plain-CPU `Interpreter`, so one inference is
   consumed. It handles single-input float32 models only and otherwise returns
   `agrees: false` with `skippedReason` set. If the TFLite C library cannot
   load (Linux arm64 has no build; Linux x86_64 needs glibc 2.38, macOS needs
   14.5), compare
   against a second `CompiledModel` on `{Accelerator.cpu}` with the same ramp
   input (`verifyAgainstLiteRtCpu` in `detector_verification.dart`).
5. A warm-up `model.run(...)`.

A GPU output that is bit-identical to the CPU reference
(`absoluteDeviation == 0`) suggests the GPU did not run; log it.

### Refuse a software rasterizer

A Linux or Windows box without a GPU driver can expose a "GPU" that is a CPU
renderer (llvmpipe, lavapipe, SwiftShader, softpipe). The
model then compiles and passes the checks, and runs at CPU speed or worse.
Detect it from the accelerator's native log line and from the OS hardware probe
(Vulkan device type CPU, adapter name), and fail the GPU load with a message
that offers the CPU. The reference app does this in
`ModelRepository._softwareGpuFailure` with `lib/domain/hardware/`. The check
never picks a backend; it only refuses one.

### One worker isolate owns the model

Create, run and close the `CompiledModel` in one long-lived isolate. Send it
request messages (load, detect, close) and get replies. Reasons: preprocessing
and the run are CPU-heavy, the model's native buffers are not thread-safe, and
`run` throws a `StateError` while an async dispatch is in flight. Reuse the
single input `Float32List` for every frame. The reference app:
`detector_service.dart` (the owner) and `detector_worker.dart` (the isolate).
A `Float32List` result is copied into Dart on every `run`; keep decoding in the
same isolate and send only the small box list back.

## Next to a LiteRT-LM chat model

Both `flutter_litert` and `flutter_edge_ai_litertlm` carry a LiteRT runtime.

| Platform | What to do |
|---|---|
| Android | Nothing to set. LiteRT-LM links LiteRT and its OpenCL GPU accelerator into its own library; `flutter_litert` loads its separate `libLiteRt.so` and `libLiteRtClGlAccelerator.so`. Confirm on the phone with `adb logcat` at the detector's first GPU load |
| iOS, macOS | Nothing to set: each copy is its own framework or dylib, and LiteRT-LM links its Metal accelerator in while `flutter_litert` ships its own. Never link both statically into one image: duplicate symbols |
| Linux, Windows | In the app's `linux/CMakeLists.txt` and `windows/CMakeLists.txt`, above `include(flutter/generated_plugins.cmake)`, add `set(FLUTTER_LITERT_BUNDLE_DESKTOP_RUNTIME OFF)`. The plugin then downloads and bundles no `libLiteRt` of its own and binds to the LiteRT-LM bundle's copy (same file names): the process has one `libLiteRt`, shared by the detector and the chat model. Needs flutter_litert 4.1.0 or newer. Its custom-ops library stays bundled |

Without the option on desktop, both packages install a `libLiteRt` of the same
name, and LiteRT-LM's wins: Flutter installs native assets after plugin
libraries, so the plugin's copies are bundled for nothing.
With the option off and no `libLiteRt` in the bundle, `CompiledModel` creation
throws `UnsupportedError`. The plugin does not check the copy's version: it
must be compatible with the LiteRT 2.4.1 C API the plugin binds.

On Linux arm64 the plugin's prebuilt runtime does not exist; `CompiledModel`
works only on a `libLiteRt.so` that another package puts in the bundle (the
LiteRT-LM bundle does), and the `Interpreter` throws `UnsupportedError`. On
Linux x86_64 the `Interpreter`'s `libtensorflowlite_c-linux.so` needs glibc
2.38: on an older system the `Interpreter` fails and `verifyCompiledModel`
returns skipped.

### The GPU is shared

There is no documented GPU scheduling priority in either package. The
reference app pauses the detector while the chat model generates and resumes it
after (`GpuArbiter`, driven by a `ValueListenable<bool>` of "generating").
Finish the frame in flight, clear the drawn boxes (stale boxes over live video
mislead), and draw again after the first fresh result. Other options are
running the detector on the CPU or a smaller input; measure on the target
device before choosing.

## Licence of the model

The reference app's detector, YOLO26n, is AGPL-3.0 (Ultralytics weights and
export). An app that distributes it must be AGPL-compatible. An app that
cannot accept that should use an Apache-2.0 detector from
[litert-community on Hugging Face](https://huggingface.co/litert-community)
(check each model card), re-derive the
I/O contract from that file (channel order, scaling, layout), and
re-check it with the steps above. Read the licence on the card before shipping
any model.

## Rules

- ALWAYS request one accelerator set and check `accelerators`, `didFallback`
  and `isFullyAccelerated` after the build - the package-recommended
  `CompiledModelPolicy.auto` retries the whole model on the CPU, and the app
  would run slowly with no error.
- ALWAYS keep `Precision.fp32` for detectors that output pixel coordinates -
  the plugin's own measurements found fp16 GPU output disagreeing with the CPU
  on many detectors.
- ALWAYS verify the first GPU output against a CPU reference (`verifyCompiledModel`)
  on each platform you ship - a model can compile and still be numerically wrong.
- ALWAYS refuse a software rasterizer as the GPU - it passes every numeric
  check and is slower than the CPU backend.
- ALWAYS run the model in one worker isolate and reuse its input buffer - the
  UI isolate drops frames, and native buffers are not safe to share.
- ALWAYS drop camera frames while one is in flight (latest frame wins) - a queue
  adds latency that grows without bound.
- ALWAYS read the input and output sizes from the loaded model and compare to
  the contract - a wrong file (for example the original export instead of a
  derived one) is otherwise found only as garbage boxes.
- ALWAYS set `FLUTTER_LITERT_BUNDLE_DESKTOP_RUNTIME` to `OFF` on Linux and
  Windows when `flutter_edge_ai_litertlm` is in the app - two `libLiteRt` files
  of one name overwrite each other.
- NEVER fall back to the CPU silently - the user chose a backend, and a hidden
  switch hides a real defect; offer the CPU as an explicit choice.
- NEVER ship `CompiledModelPolicy.auto` or `fromBufferWithGpuFallback` without
  the checks above - they retry on the CPU when the GPU build fails.
- NEVER convert frames with the pure-Dart `image` package per frame - it is far
  too slow for real time; gather and convert with precomputed lookup tables or
  natively.
- NEVER treat `isFullyAccelerated == false` on a `{gpu, cpu}` build as proof of
  a CPU run, nor `true` as proof the GPU is correct - it reports placement
  only; use the CPU comparison.
- NEVER link two LiteRT copies statically into one image - duplicate symbols.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `CompiledModel.fromBuffer` throws on the GPU | An op or op version the GPU accelerator cannot place (for example an in-graph TopK, GatherND or int64 selection head) | Cut the head in the model and decode in Dart (`references/detector-decode.md`), or choose the CPU explicitly; do not retry with `{gpu, cpu}` |
| Loads, runs slowly, boxes fine | Partial placement, a software rasterizer, or a CPU retry | Check `accelerators`, `didFallback`, `isFullyAccelerated`; read the native log and hardware probe for llvmpipe, lavapipe, SwiftShader, softpipe |
| Boxes shifted or the wrong size | Letterbox, rotation or mirror applied in the wrong order or twice | Follow `references/detector-decode.md`: model pixels, then upright frame pixels, then preview |
| Colours wrong (blue faces, no detections) | RGB and BGR mixed up, or BGRA read as RGBA | Match the model's channel order; BGRA frames hold B first |
| `UnsupportedError` creating a `CompiledModel` on Linux or Windows | `FLUTTER_LITERT_BUNDLE_DESKTOP_RUNTIME` is `OFF` and no `libLiteRt` is in the bundle | Add `flutter_edge_ai_litertlm` (it supplies the library), or remove the option |
| `UnsupportedError` on first `Interpreter` use on Linux arm64 | The TFLite C library has no arm64 build in the plugin | Use `CompiledModel`, or compare against `{Accelerator.cpu}` as in `detector_verification.dart` |
| `verifyCompiledModel` skipped with `reference Interpreter failed` on Linux x86_64 | The TFLite C library needs glibc 2.38 | A newer OS, or compare against `{Accelerator.cpu}` as in `detector_verification.dart` |
| `StateError` from `run` | `runAsync` still in flight on the same model | One inference at a time per model; use one isolate and a one-slot gate |
| Verification disagrees on the GPU only | fp16, or an op the GPU computes differently | Keep `Precision.fp32`; compare `relativeDeviation` to `kDefaultBackendTolerance`; fall back to the CPU explicitly |
| Frame rate collapses while the chat model answers | One GPU shared by both | Pause the detector during generation, or run it on the CPU |
| Android build cannot find the plugin's classes | ProGuard rules or hand-written registration name the plugin's old Android package | Use `com.google.ai.edge.flutter_litert` (see the note below) |

Older versions: flutter_litert before 4.2.0 used another Android package name.

## Public references

- [flutter_litert on pub.dev](https://pub.dev/packages/flutter_litert) - README sections CompiledModel, Linux and Windows build options, camera helpers
- [Reference app](https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/flutter) - detector, worker, codec, coexistence notes in `docs/architecture.md`
- [LiteRT overview](https://ai.google.dev/edge/litert)
- [litert-community models](https://huggingface.co/litert-community)
- [litert-runtime skill](https://github.com/google-ai-edge/litert-samples/tree/main/skills/android/litert-runtime) - native Android
- [gpu-clean-conversion skill](https://github.com/google-ai-edge/litert-samples/tree/main/skills/gpu-clean-conversion) - make a model GPU-clean
- [on-device-verification skill](https://github.com/google-ai-edge/litert-samples/tree/main/skills/on-device-verification)
