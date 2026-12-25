# Larger models on a desktop (Gemma 4 12B and 26B A4B)

Distilled from `samples/litert/desktop_demo/README.md`.

## Contents

- [Models](#models)
- [`gpu_artisan` for the 26B's GPU file](#gpu_artisan-for-the-26bs-gpu-file)
- [The NPU lane on a Mac and on an RTX PC](#the-npu-lane-on-a-mac-and-on-an-rtx-pc)
- [Memory and disk](#memory-and-disk)
- [Engines, context, thinking](#engines-context-thinking)
- [A 3D scene next to the model](#a-3d-scene-next-to-the-model)
- [Checks and troubleshooting](#checks-and-troubleshooting)

Reference app: <https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/desktop_demo>, on macOS
(Apple silicon), Windows x64 and Linux x64 and arm64. The platform references (macOS, Linux, Windows on Intel) still
apply; this file adds what a 12B or 26B model changes, and the NPU lane on a Mac and on an NVIDIA RTX PC.

## Models

| Model | File (Hugging Face `litert-community`) | Size | Runs on |
|---|---|---|---|
| Gemma 4 12B | `gemma-4-12B-it.litertlm` (`gemma-4-12B-it-litert-lm`) | 6.9 GB | CPU, GPU (Metal, DirectX 12, Vulkan) |
| Gemma 4 12B, Panther Lake NPU build | `gemma4-12B-it-Intel_PTL_NPU.litertlm` (same repository) | 7.7 GB | the Intel NPU only; 32K context, fixed |
| Gemma 4 26B A4B, GPU file | `gemma-4-26B-A4B-it-gpu.litertlm` (`gemma-4-26B-A4B-it-litert-lm`) | 16.4 GB | the GPU only, with `gpu_artisan` (below) |
| Gemma 4 26B A4B, Panther Lake NPU build | `gemma4-26B-A4B-it-Intel_PTL_NPU.litertlm` (same repository) | 13.3 GB | the Intel NPU only; 32K context, fixed |
| Gemma 4 E2B for Apple Core AI | `gemma-4-E2B-it_coreai_4k.litertlm`, `gemma-4-E2B-it_coreai_4k_32k.litertlm` (`gemma-4-E2B-it-litert-lm`) | 3.2 GB each | the Neural Engine only, macOS 27 or newer; 4K, and up to 32K |

## `gpu_artisan` for the 26B's GPU file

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

## The NPU lane on a Mac and on an RTX PC

Both need `flutter_edge_ai_litertlm` 1.25.0 or newer (`litertlm_dart` 0.21.0) with `flutter_edge_ai` 2.9.4 or newer.
Load with `LiteRtLmEngine(backendFallback: false)`, so a lane that cannot run fails with its reason instead of moving
to the GPU.

### Apple Neural Engine (Core AI)

- Built into every Apple silicon build; no `user_defines` entry. Needs macOS 27 or newer and a file compiled for Core
  AI. Of Gemma 4, only E2B has one: on a Mac the NPU lane runs E2B, not the 12B or 26B. Take
  `gemma-4-E2B-it_coreai_4k.litertlm` for a 4K window and `_coreai_4k_32k` for more, up to 32K.
- Check the macOS version (`Platform.operatingSystemVersion`) before offering the lane; before 27 the load is refused.
- Turn on multi-token prediction (`enableSpeculativeDecoding: true`) only on the NPU, when `readLiteRtLmBundleInfo`
  reports `hasMtpDrafter` and `npuTarget?.vendor` is `apple` (the compiler's stamp; compare case-insensitively). Do
  not use `npuTarget.npuVendor`: it is null for Core AI.
- The first load specializes the file for the chip (up to a few minutes); later loads take seconds.
- Each load needs free space (about 900 MB for E2B) in
  `$(getconf DARWIN_USER_TEMP_DIR)com.apple.MetalPerformanceShadersGraph/`, which `TMPDIR` does not move. LiteRT
  removes its folder there when the load ends; only a process killed during the load leaves one.
- Close every engine, embedding models included, on quit (`AppLifecycleListener(onExitRequested: …)`) and before any
  `exit()`
  ([demo_app.dart](https://github.com/google-ai-edge/litert-samples/blob/main/samples/litert/desktop_demo/lib/app/demo_app.dart)):
  an Intel NPU build's copy of its weights (gigabytes in `%TEMP%`) goes with its engine; one left
  behind stays until the next Intel NPU load.
- Core AI is experimental: after the load, check the backend that runs and the answers on the device.
- EmbeddingGemma 2 has one Core AI file, the 740m's `embeddinggemma-2-740m_coreai.litertlm`; it runs on the Neural
  Engine with `preferredBackend: npu`. Its image embeddings differ from the CPU's, so fit decision thresholds and
  stored vectors on the backend that will compute them.

### NVIDIA RTX (TensorRT for RTX)

- LiteRT-LM runs the standard file as an NPU on an NVIDIA GPU of compute capability 8.6 to 8.9 or 12.x (RTX 30, 40,
  50, L4, L40; not a T4, A100 or H100), with a driver for CUDA 12.9 or newer (575.57.08 on Linux, 576.57 on Windows).
  There is no NPU build for it. Linux x64 and Windows x64 only; Windows also needs the Visual C++ 2015-2022 runtime,
  `MSVCP140.dll` 14.40 or newer.
- Opt in in the app's `pubspec.yaml`:

  ```yaml
  hooks:
    user_defines:
      litertlm_dart:
        nvidia_npu: true
  ```

  The build then downloads NVIDIA's runtimes from PyPI (`files.pythonhosted.org`) and bundles about 390 MB; setting it
  accepts the TensorRT for RTX SLA and the CUDA EULA.
- Do not publish timings from this lane: the TensorRT for RTX SLA forbids benchmarks without NVIDIA's permission.
- The first load compiles the model for the GPU (minutes for the 12B). The compiled TensorRT engines are cached in the
  app's support folder, and each compile adds a whole compiled model there with no size limit: delete old entries.
- Label the lane by the hardware: on Linux x64 or Windows x64, a file with `isCompiledForNpu` false on the NPU lane
  runs on the RTX GPU; name it RTX.
- One NPU vendor per process: do not put an Intel NPU build and a standard file on the NPU lane in one app run.
- EmbeddingGemma 2 does not run there: keep embeddings on the CPU or the GPU.

## Memory and disk

- The 12B loaded on the CPU, the GPU and the NPU at once fits a 64 GB laptop.
- The 26B's GPU file peaked at an 11.3 GB memory footprint on a Mac (32K window) and a 20.2 GB working set on Windows
  (16K window). On a discrete GPU its 16.4 GB do not fit 16 GB of video memory or less.
- Loading an Intel NPU build writes its weights to `%TEMP%` first (about 13 GB for the 26B).
- Core AI keeps about 1 GB or more per model in `~/Library/Caches/coreai-cache`.
- The first GPU load of a model compiles and caches its GPU programs (the 12B's caches are about 6 GB); later loads
  take a second or two.

## Engines, context, thinking

- Several engines in one process: one `FlutterEdgeAi.openModel` model per backend, all resident, so switching is
  instant ([engine_pool.dart](https://github.com/google-ai-edge/litert-samples/blob/main/samples/litert/desktop_demo/lib/core/engines/engine_pool.dart)).
- Offer the NPU only for an NPU build (on a Mac from macOS 27), or for the standard file on an RTX PC with
  `nvidia_npu`; elsewhere a standard file is refused on the NPU
  ([backend_catalog.dart](https://github.com/google-ai-edge/litert-samples/blob/main/samples/litert/desktop_demo/lib/core/engines/backend_catalog.dart)).
- Long context: a 7,000-token transcript fits the 12B at 16K on the GPU and 32K on the Intel NPU build; put it in once
  and reuse the warm context for every question.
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
half of the universal app from source: install Rust. On macOS 27 with Xcode 27.3 use Rust 1.100 or newer: older
releases build proc-macro libraries that macOS refuses to load (`mis-aligned LINKEDIT string pool`). The hook does
not see `RUSTUP_TOOLCHAIN`; put that toolchain's `bin` first in `PATH`.

To show what a backend costs in energy on a Mac laptop, read the battery draw without root:
`ioreg -rn AppleSmartBattery` (`Voltage` in mV × `InstantAmperage` in mA, negative while discharging, printed as an
unsigned 64-bit number). On the power adapter the battery draws nothing: measure unplugged
([battery_source.dart](https://github.com/google-ai-edge/litert-samples/blob/main/samples/litert/desktop_demo/lib/core/power/battery_source.dart)).

## Checks and troubleshooting

| Symptom | Fix |
|---|---|
| No NPU lane on a Mac or an RTX PC | `flutter_edge_ai_litertlm` older than 1.25.0 in `pubspec.lock`: raise the constraint to `^1.25.0` |
| `npu` refused on a Mac | macOS 27 or newer, and a file compiled for Core AI (`_coreai_`) |
| `Failed to load CoreAI function '…': nilError` | a broken entry in `~/Library/Caches/coreai-cache` (a full disk or a killed `ANECompilerService` leaves one): move the app's folder there aside and load again |
| The disk fills up while testing on Core AI | `mpsgraph-<pid>-*` folders left by `flutter_edge_ai_litertlm` older than 1.25.0, or by a process killed during a load: delete them with the app closed |
| `npu` refused on an RTX PC, the reason names the driver or the GPU | a driver for CUDA 12.9 or newer, a GPU of compute capability 8.6 to 8.9 or 12.x, and `nvidia_npu: true` |
| The second NPU model of the run is refused | one NPU vendor per process: the Intel NPU or the RTX |

Full steps: https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/desktop_demo
