# Android: your own Flutter app with on-device Gemma

Distilled from `samples/platforms/android/README.md`.

## Contents

- Prerequisites and project settings
- Which model file on which phone, and how it gets there
- Backends and what to expect
- Checks and troubleshooting

## Prerequisites

| Item | Value |
|---|---|
| Phone | Android 11 (API 30) or newer, 64-bit (arm64-v8a); 8 GB of RAM or more recommended |
| Free space | the chat model (2.6 GB for the generic Gemma 4 E2B file; the Tensor NPU builds are 3.2 to 3.5 GB) plus the caches the models write at their first load, plus whatever your app bundles |
| Computer | Flutter, Android SDK 36 (37 with `flutter_edge_ai_agent`), JDK 17 or newer, `adb`; run `flutter doctor --android-licenses` once. The first build installs NDK 28.2.13676358 and CMake |
| Connection | USB debugging on; Samsung One UI 6 and later: turn off Auto Blocker first, it blocks USB debugging |

## Project settings

- `minSdk 30`; `abiFilters` / target platform `arm64-v8a` only. There is no x86 emulator build: use a real phone
  (`flutter build apk --release --target-platform android-arm64`).
- The first build downloads the LiteRT-LM runtime from GitHub (prefetch before an event).
- Each NPU is opt-in in `pubspec.yaml`, under `litertlm_dart` (the package that runs the build hook; the older
  `flutter_edge_ai_litertlm:` key now fails the build). Qualcomm:

  ```yaml
  hooks:
    user_defines:
      litertlm_dart:
        qualcomm_npu: true
  ```

  With it the build also fetches Qualcomm's QNN runtime (`com.qualcomm.qti:qnn-runtime` from Maven Central, checked
  against a pinned SHA-256) under Qualcomm's licence: the first build downloads the QNN runtime AAR from Maven Central once (cached); the app gets about 23 MB larger to download and 90 MB larger installed. Without it the app
  has no NPU.
- Google Tensor (Pixel): `google_tensor_npu: true` under the same key. The build adds
  `libLiteRtDispatch_GoogleTensor.so`; the runtime it drives is part of the Pixel's system image. MediaTek Dimensity:
  `mediatek_npu: true` (no Gemma 4 build is published for it). The opt-ins can be combined: the model file's own stamp
  picks the vendor.
- With `litertlm_dart` alone (`flutter_edge_ai` adds these itself): the GPU and the NPU load vendor libraries that
  Android hands out only when the app's `AndroidManifest.xml` declares them, each as `<uses-native-library
  android:name="..." android:required="false"/>` under `<application>`: `libOpenCL.so`, `libOpenCL-car.so`,
  `libOpenCL-pixel.so` and `libvndksupport.so` for the GPU, `libcdsprpc.so` for the Qualcomm NPU,
  `libedgetpu_litert.so` and `libedgetpu_util.so` for Google Tensor (MediaTek: NeuroPilot's libraries, listed in
  `flutter_edge_ai`'s manifest). `Backend.npu` also needs a `dispatchDir` holding one vendor's dispatch libraries,
  copied out of the APK by the app (`litertlm_dart`'s README, "Where it runs today").
- Permissions: `INTERNET` (downloads), `CAMERA`, `RECORD_AUDIO` as the features need.
- With `flutter_edge_ai_agent` (its README, section Setup):
  - core-library desugaring and `compileSdk` 37 (Flutter's default is 36) in `android/app/build.gradle(.kts)`, with
    Android Gradle plugin 9.1.0 or newer, even when the app uses no intent (`flutter_local_notifications` requires
    them):

    ```kotlin
    android {
        compileSdk = maxOf(flutter.compileSdkVersion, 37)
        compileOptions { isCoreLibraryDesugaringEnabled = true }
    }
    dependencies { coreLibraryDesugaring("com.android.tools:desugar_jdk_libs:2.1.4") }
    ```

  - a `<queries>` block in `AndroidManifest.xml` (child of `<manifest>`) for the mail, SMS and calendar intents;
    without it Android 11 and later answer that no app can open them;
  - on AGP 9, `android.r8.proguardAndroidTxt.disallowed=false` in `android/gradle.properties` until its webview plugin
    stops calling `getDefaultProguardFile('proguard-android.txt')`.
- Release builds are signed with the debug key unless `android/key.properties` points to your keystore.

## Model files and getting them onto the phone

Files come from https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm (no login).

| Chip | File | Runs on |
|---|---|---|
| any recent phone | `gemma-4-E2B-it.litertlm` (2.6 GB) | GPU, or CPU; the file places its vision and audio towers on the CPU |
| Pixel 10 (Tensor G5), Android 16 or later | `gemma-4-E2B-it_Google_Tensor_G5.litertlm` | NPU only (`google_tensor_npu: true`); not yet run by the plugin |
| Pixel 11 (Tensor G6), Android 16 or later | `gemma-4-E2B-it_Google_Tensor_G6.litertlm` | NPU only (`google_tensor_npu: true`); run with debug builds — a release-signed build is not yet run; the Pixel's EdgeTPU service logged once that the app is not on its allowlist, which did not stop a debug run |
| Qualcomm Snapdragon | an NPU build compiled for that exact chip (none is published for phones at the moment) | NPU only (`qualcomm_npu: true`) |

NPU builds are compiled per chip and run only on their chip; the load is NPU-only (a device that cannot run it is
refused, never moved to the GPU). The Qualcomm stack ships the Hexagon V73–V81 libraries (the reference app names Snapdragon 8 Gen 2, 8 Gen 3, 8 Elite
and 8 Elite Gen 5);
the Tensor builds need Android 16 or later and not a BP2A build. An Intel NPU build does not run on Android.
`gemma-4-E2B-it_NPU_Uncompiled.litertlm` is not an NPU build: it has no NPU graph, these packages ship no compiler
plugin to compile one on the device, so it never runs on an NPU. Don't use the package catalog's
`LiteRtLmModels.gemma4E2bIt.npuQcs8275` or `npuSm8750`: they are pinned at an old revision of files no longer offered.

Copy options:

```sh
adb shell mkdir -p /data/local/tmp/litert-models
adb push <model>.litertlm /data/local/tmp/litert-models/
```

- Or into the app's own folder `/sdcard/Android/data/<applicationId>/files/models/` -- start the app once first: a file
  pushed before the app created that folder cannot be read by it.
- Or download inside the app from a direct URL (stay on Wi-Fi); verify the size or checksum. The reference app offers
  no import on Android: its picker would read the whole file into memory.
- `adb install -r` keeps app data; uninstalling deletes the app's models folder but not `/data/local/tmp`.
  `adb shell rm -r /data/local/tmp/litert-models` frees that space.

## Backend expectations

- Read the file with the plugin (`readLiteRtLmBundleInfo`): a file compiled for an NPU (`isCompiledForNpu`) starts on
  the NPU and is offered nowhere else; any other file starts on the GPU, CPU as the other choice.
- Make one load attempt on exactly the backend chosen: register `LiteRtLmEngine(backendFallback: false)` (the default
  tries the next backend, GPU then CPU). Show the plugin's failure reason and offer another backend as an explicit
  choice. Never switch silently.
- Context length: an NPU build has one compiled length (the sample reads it from `_ekv4096_` in the file name, else 4096
  on the NPU and 8192 on GPU or CPU).
- Towers (vision, audio): leave `preferredVisionBackend` / `preferredAudioBackend` unset; the engine places each one.
  After load read where each runs (`activeVisionBackend` / `activeAudioBackend`). Gemma 4 E2B runs both on the CPU.
- Detector (`.tflite` via `flutter_litert`) runs on the GPU, CPU as a user choice. The first GPU load is slower
  (GPU programs are compiled once and cached).
- The reference app starts with tools off for an NPU build: that is the app's own default; the packages do not turn
  tools off.

## Checks and troubleshooting

| Symptom | Cause / fix |
|---|---|
| `INSTALL_FAILED_NO_MATCHING_ABIS` | 32-bit phone or x86 emulator: needs 64-bit Arm |
| `INSTALL_FAILED_OLDER_SDK` | Android 10 or older: needs API 30 |
| `INSTALL_FAILED_UPDATE_INCOMPATIBLE` | installed with another signing key: `adb uninstall <applicationId>` first (deletes data) |
| Model file not listed | rescan; the name must end in `.litertlm` |
| "cannot be read (Permission denied)" | push to `/data/local/tmp/litert-models/`; else `adb shell chmod 644 /data/local/tmp/litert-models/*` |
| NPU not offered, or NPU load fails | the phone's NPU cannot be reached, or the file is for another chip: use a build for this chip, or the generic file on the GPU |
| GPU and CPU greyed out | the file is an NPU build and runs only there |
| NPU greyed out for generic Gemma | not compiled for an NPU: use GPU or CPU |
| "compiled for the ... NPU" refusal | file is for another device's NPU: use the generic file or a build for this chip |
| App closes while loading | not enough free memory: close other apps; 8 GB RAM recommended |
| Crash or freeze | `adb logcat -d > log.txt` |
| No voice reply | check the media volume |

Full steps: https://github.com/google-ai-edge/litert-samples/tree/main/samples/platforms/android
