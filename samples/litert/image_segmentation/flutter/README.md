# LiteRT Image Segmentation - Flutter

A standalone, cross-platform Flutter sample for multi-class selfie segmentation
using [`flutter_litert`](https://pub.dev/packages/flutter_litert) (`^4.5.0`) and
the LiteRT **`CompiledModel`** API.

## Features

- **6-class selfie segmentation** using
  [`litert-community/MediaPipe-Selfie-Segmentation`](https://huggingface.co/litert-community/MediaPipe-Selfie-Segmentation)
  (`selfie_multiclass.tflite`: `background`, `hair`, `body-skin`, `face-skin`,
  `clothes`, `others`).
- **All 6 Flutter OS targets** with one async `CompiledModel` code path
  (`fromBufferWithConfigAsync` / `runAsync`, explicit `Precision.fp32`). The
  one exception is a GPU model on Android, which uses the synchronous `run`:
  `flutter_litert` documents `runAsync` as unvalidated with thread-affine
  Android GL/CL drivers.
- **Native OpenCV + Web `dart:ui` preprocessing** via conditional imports
  (`lib/image_codec.dart`):
  - Native (Android, iOS, macOS, Windows, Linux): `opencv_dart`
    (`imdecode`, `resize`, `cvtColor`, `gaussianBlur`), limited to `imgcodecs`
    and `imgproc` (plus always-built `core`) via `hooks.user_defines.dartcv4`.
  - Web: `dart:ui` `instantiateImageCodec` + separable RGBA box blur (no
    `dart:ffi` or `opencv_dart` import).
  - On native, decoding and post-processing run in background isolates, and
    photos larger than 2048 px on the longest side are decoded at a reduced
    scale first, so large photos do not freeze the UI.
  - Like the Kotlin sample, the photo is resized to 256x256 without keeping
    its aspect ratio; the viewer stretches the 256x256 result back to the
    photo's aspect ratio.
- **Accelerator switching:** `Auto (GPU -> CPU)`, strict `GPU`, and `CPU`
  (`WebGPU` / `WASM` via LiteRT.js 2.6.0 on Web).
- **On-disk GPU kernel cache** (`GpuCompilationCache`, added in `flutter_litert`
  4.3.0) on native GPU backends, with **Reload** and **Clear cache** buttons to
  compare cold vs. warm compile times.
- **Display modes:** Overlay, Mask, Blur BG, and Original, plus per-class pixel
  coverage bars.
- **Backend verification:** Run the current image (or a deterministic ramp
  before any image is loaded) on the active GPU/WebGPU model and on a CPU/WASM
  `CompiledModel` reference, and report the largest raw output difference and
  the share of pixels that get the same class on both.

## Platform support

Requires **Flutter >= 3.47.5** (see `.fvmrc`).

| Platform | Minimum / Runtime | Supported architectures | Not bundled standalone by `flutter_litert` 4.5.0 |
| --- | --- | --- | --- |
| Android | `minSdk 24` (LiteRT 2.4.1) | `arm64-v8a`, `x86_64`, `armeabi-v7a` (CPU only) | 32-bit `x86` |
| iOS | iOS 15.0+ (LiteRT 2.4.1 + Metal) | `arm64` device, `arm64` simulator | `x86_64` simulator |
| macOS | macOS 12+ (LiteRT 2.4.1 + Metal) | `arm64`, `x86_64` | None |
| Windows | LiteRT 2.4.1 + WebGPU (Dawn/D3D12) | `x86_64` | `arm64` |
| Linux | LiteRT 2.4.1 + WebGPU | `x86_64` | `arm64` (Raspberry Pi / Jetson / VENTUNO Q)* |
| Web | LiteRT.js 2.6.0 (auto-loaded) | Modern browsers (WebGPU on Chromium 113+, WASM fallback elsewhere) | None |

\* `flutter_litert` 4.5.0 only bundles prebuilt desktop libraries for `x86_64`.
On Linux `arm64`, the app builds with a CMake warning and throws
`UnsupportedError` unless another package places a matching `libLiteRt.so` in
the bundle's `lib/` directory.

## Setup & run

1. Fetch and verify the model (`16.4 MB`, Apache-2.0, pinned in
   `tool/models.lock`):

   ```sh
   sh tool/fetch_models.sh
   ```

   On Windows, run this from Git Bash (or verify an existing copy with
   `sh tool/fetch_models.sh --check`).

2. Install Dart dependencies:

   ```sh
   flutter pub get
   ```

3. Run on your target platform:

   ```sh
   flutter run -d chrome    # Web (LiteRT.js: WebGPU / WASM)
   flutter run -d linux     # Linux x86_64
   flutter run -d macos     # macOS
   flutter run -d windows   # Windows x86_64
   flutter run              # Connected Android or iOS device
   ```

   The first native build (any platform except Web) is slow: `dartcv4`
   downloads OpenCV 4.13.0 and compiles the `core`, `imgcodecs`, and `imgproc`
   modules from source, which needs CMake (and the Iconv library on Linux).
   Later builds reuse the result.

   On Windows, clone the repository to a short path, such as
   `C:\src\litert-samples`. The OpenCV build creates deeply nested files under
   `.dart_tool`, and MSVC fails with `error FTK1011` once a path passes the
   260-character Windows limit.

   On Linux and Windows, the first CMake configure downloads the pinned
   LiteRT WebGPU accelerator (~17 MB on Linux, ~46 MB on Windows). On macOS,
   sandboxed read-only file-picker access is enabled via
   `com.apple.security.files.user-selected.read-only`.

## Tests & static analysis

```sh
flutter analyze
flutter test
```

Unit tests cover preprocessing normalization, argmax/class fractions, mask/overlay
compositing, blur, and numerical deviation comparison. The widget test injects a
fake `SegmentationRunner` so `flutter test` runs headlessly without a GPU.

## Optional: LiteRT from Google Play services (Android)

By default `flutter_litert` bundles `libLiteRt.so` and
`libLiteRtClGlAccelerator.so` inside the APK. To use the shared runtime from
Google Play services instead (smaller APK), add to `android/gradle.properties`:

```properties
flutterLitert.runtime=playServices
```

The app already calls `initializeAndroidRuntime(enableGpu: true)` on the main
isolate before the first model load (`lib/segmenter.dart`), as `flutter_litert`
requires for that build; with the default bundled runtime, and off Android, the
call returns immediately.

When distributing an Android binary that bundles the default runtime, include
the `LICENSE` and `THIRD_PARTY_NOTICE.txt` files from `flutter_litert`'s
`android/licenses/litert-2.4.1/` directory in your app's open-source notices.

## Project layout

| File | Responsibility |
| --- | --- |
| `lib/main.dart` | Responsive Material 3 UI, viewer modes, cache/accelerator controls, legend |
| `lib/segmenter.dart` | Portable async `CompiledModel` wrapper (`GpuCompilationCache`, timings, CPU check) |
| `lib/image_codec.dart` | Conditional export switching between native OpenCV and web `dart:ui` |
| `lib/image_codec_native.dart` | `opencv_dart` decode, bilinear resize, RGBA conversion, Gaussian blur |
| `lib/image_codec_web.dart` | `dart:ui` codec decode/resize + separable box blur |
| `lib/mask_postprocess.dart` | Pure-Dart normalization, argmax, mask/overlay/blur compositing, output diff |
| `lib/platform_support.dart` | Conditional export for native `path_provider` GPU cache directory |
| `lib/segmentation_types.dart` | Constants, embedded 6-class definitions, result/runner types |
| `tool/fetch_models.sh` | Downloads and SHA-256-verifies `selfie_multiclass.tflite` from `tool/models.lock` |
