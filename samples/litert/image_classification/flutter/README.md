# LiteRT Image Classification for Flutter (Live Camera & Still Image)

A standalone, cross-platform Flutter sample for **live-camera and still-image
classification** using [`flutter_litert`](https://pub.dev/packages/flutter_litert)
(`^4.5.0`), the LiteRT **`CompiledModel`** API, and `flutter_litert`'s built-in
live-camera pipeline.

## Features

- **1,000-class ImageNet classification** with `efficientnet_lite0.tflite`
  (same model as `../kotlin_cpu_gpu/`; labels extracted automatically from the
  model's embedded `labels_without_background.txt` metadata by
  `tool/fetch_models.sh`).
- **Live camera pipeline (`flutter_litert` helpers):**
  - `FrameThrottle` drops frames while inference is in flight (never wedges on
    errors).
  - `rotationForFrame` computes upright frame rotation from sensor orientation,
    lens direction, and device orientation (Android/iOS; `null` on desktop/web).
  - `prepareCameraFrameFromImage` packs Android YUV420 (NV21/I420), iOS NV12,
    desktop `camera_desktop` 3.x BGRA (and NV12 when `yuv420` is requested), and web
    `camera_web` 0.3.6 `rgba8888` into a backend-neutral `CameraFrame`.
  - `cameraFrameRpcFields` / `cameraFrameFromRpcMessage` marshal frames via
    `TransferableTypedData` into a **dedicated worker `Isolate`** on native
    platforms, keeping OpenCV preprocessing and synchronous `CompiledModel`
    compilation/inference off the UI thread, in one background isolate.
  - `CameraFrame.decodePlan()` + `PackedImageLayout.copyTo()` reconstruct
    `cv.Mat` buffers with zero element-wise Dart copy loops, handling stride
    padding, odd-size YUV visible crops, and optimal color-convert/resize
    ordering.
  - `FpsCounter` displays live throughput on the camera preview.
- **Still image mode:** bundled COCO sample image (`assets/sample_cats.jpg`) +
  `file_selector` picker, so devices without a webcam work immediately. The
  photo is from the COCO 2017 validation set: "Cats and remote controllers" by
  DocChewbacca ([Flickr](https://www.flickr.com/photos/st3f4n/210383891/)),
  [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).
- **Native OpenCV + Web fallback** via conditional imports:
  - Native (Android, iOS, macOS, Windows, Linux): `opencv_dart` (`imgcodecs`,
    `imgproc`, plus always-built `core`) + worker `Isolate`.
  - Web: `dart:ui` `instantiateImageCodec` (stills) + direct packed-RGBA frame
    resizer (live stream) on the main isolate with LiteRT.js 2.6.0 (no
    `dart:ffi` or `opencv_dart` import). The first model load fetches
    LiteRT.js from jsDelivr, so the web app needs network access unless you
    self-host it with `configureLiteRtWebLoader(...)` (see `flutter_litert`'s
    README).
- **Accelerator switching & GPU kernel cache:** `Auto`, `GPU`, `CPU` policies
  (`Precision.fp32`), on-disk `GpuCompilationCache` (4.3.0) with **Reload** and
  **Clear cache** timing comparisons, confidence threshold slider, and
  **Verify vs CPU** check.

## Platform support

Requires **Flutter >= 3.47.5** (see `.fvmrc`).

| Platform | Camera backend | Minimum / Runtime | Supported architectures | Not bundled standalone by `flutter_litert` 4.5.0 |
| --- | --- | --- | --- | --- |
| Android | `camera` (CameraX, `yuv420`) | `minSdk 24` (LiteRT 2.4.1) | `arm64-v8a`, `x86_64`, `armeabi-v7a` (CPU only) | 32-bit `x86` |
| iOS | `camera` (AVFoundation, NV12) | iOS 15.0+ (LiteRT 2.4.1 + Metal) | `arm64` device, `arm64` simulator | `x86_64` simulator |
| macOS | `camera_desktop` `^3.0.0` (AVFoundation) | macOS 12.0+ (LiteRT 2.4.1 + Metal) | `arm64`, `x86_64` | None |
| Windows | `camera_desktop` `^3.0.0` (Media Foundation) | LiteRT 2.4.1 + WebGPU (Dawn/D3D12) | `x86_64` | `arm64` |
| Linux | `camera_desktop` `^3.0.0` (GStreamer + V4L2)* | LiteRT 2.4.1 + WebGPU | `x86_64` | `arm64` (Raspberry Pi / Jetson / VENTUNO Q)† |
| Web | `camera_web` `^0.3.6` (`startImageStream`) | LiteRT.js 2.6.0 (loaded from jsDelivr at runtime) | Modern browsers (WebGPU on Chromium 113+, WASM elsewhere) | None |

\* On Debian/Ubuntu Linux, `camera_desktop` requires GStreamer development
packages at build time:

```sh
sudo apt-get install -y libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good
```

† `flutter_litert` 4.5.0 only bundles prebuilt desktop libraries for `x86_64`.
On Linux `arm64`, the app builds with a CMake warning and throws
`UnsupportedError` unless another package provides a matching `libLiteRt.so`.

## Setup & run

1. Fetch `efficientnet_lite0.tflite` (`18.6 MB`) and extract the embedded
   1,000-line `labels.txt`:

   ```sh
   sh tool/fetch_models.sh
   ```

   Verify an existing copy without network access via
   `sh tool/fetch_models.sh --check`.

2. Install dependencies:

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

   The first native build is slow: `opencv_dart`'s `dartcv4` builds OpenCV
   from source through its build hooks. Later builds reuse the result.

   On Windows, clone the repository to a short path, such as
   `C:\src\litert-samples`. The OpenCV build creates deeply nested files under
   `.dart_tool`, and MSVC fails with `error FTK1011` once a path passes the
   260-character Windows limit.

   Permissions and sandbox entitlements are pre-configured:
   - Android: `CAMERA` permission, with the camera `uses-feature` marked
     `required="false"` so devices without a camera can install the app.
   - iOS / macOS: `NSCameraUsageDescription` in `Info.plist`.
   - macOS sandbox: `com.apple.security.device.camera` and
     `com.apple.security.files.user-selected.read-only`.

## Tests & static analysis

```sh
flutter analyze
flutter test
```

Tests cover pure-Dart label parsing, normalization, packed RGBA/BGRA resizing
and rotation, softmax/top-K ranking, OpenCV `CameraFrameDecodePlan` conversion
(desktop BGRA with stride padding, `camera_web` `rgba8888`, Android NV21 +
rotation + isolate RPC round-trip, and odd-size YUV visible cropping),
`FrameThrottle`, a real `CompiledModel` smoke test on `sample_cats.jpg`, and
widget flows.

## Android runtime notices & Play services

To use the LiteRT runtime from Google Play services instead of bundling `.so`
libraries in the APK, add `flutterLitert.runtime=playServices` to
`android/gradle.properties`. The app already calls
`initializeAndroidRuntime(enableGpu: true)` on the main isolate before the
first model load (`lib/classifier_runner_native.dart`), as `flutter_litert`
requires for that build; with the default bundled runtime, and on other
platforms, the call returns immediately. When distributing an Android binary that bundles
the default runtime, include `LICENSE` and `THIRD_PARTY_NOTICE.txt` from
`flutter_litert`'s `android/licenses/litert-2.4.1/` directory.

## Project layout

| File | Responsibility |
| --- | --- |
| `lib/main.dart` | Responsive Material 3 UI, live camera stream + still image mode, controls |
| `lib/classifier_runner.dart` | Conditional export for native isolate runner vs. web async runner |
| `lib/classifier_runner_native.dart` | Worker `Isolate` using `cameraFrameRpcFields` / `cameraFrameFromRpcMessage` & `GpuCompilationCache` |
| `lib/classifier_runner_web.dart` | Main-isolate async `CompiledModel` runner (LiteRT.js WebGPU / WASM) |
| `lib/frame_preprocessor.dart` | Conditional export switching between native OpenCV and web preprocessing |
| `lib/frame_preprocessor_native.dart` | `opencv_dart` decode for stills and `CameraFrame.decodePlan()` camera frames |
| `lib/frame_preprocessor_web.dart` | `dart:ui` still decode + pure-Dart packed RGBA camera frame sampler |
| `lib/classification_postprocess.dart` | Label parsing, normalization, packed-4 resize, softmax/top-K, output diff |
| `lib/classification_types.dart` | Constants, model/result types, `ClassificationRunner` interface |
| `tool/fetch_models.sh` | Downloads, SHA-256-verifies, and extracts embedded `labels.txt` |
