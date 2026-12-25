# LiteRT Face Detection for Flutter (Live Camera)

A standalone, cross-platform Flutter sample for **live-camera face detection**
using [`flutter_litert`](https://pub.dev/packages/flutter_litert) (`^4.5.0`),
the LiteRT **`CompiledModel`** API, and `flutter_litert`'s built-in
live-camera pipeline. It runs on Android, iOS, macOS, Windows, Linux and the
web.

## Features

- **BlazeFace short-range face detector** (`face_detector.tflite`, 128x128
  float input), the detector inside MediaPipe's
  [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
  bundle. `tool/fetch_models.sh` downloads `face_landmarker.task`, and the
  app reads `face_detector.tflite` out of it at runtime (a `.task` file is a
  ZIP archive with stored entries; see `lib/task_bundle.dart`).
- **Output:** a box and a score per face, plus 6 keypoints in MediaPipe's
  order: right eye, left eye, nose tip, mouth center, right ear tragion and
  left ear tragion (the subject's right and left).
- **Same post-processing as MediaPipe's face detector graph:** 896 SSD
  anchors, score threshold 0.5 (sigmoid, raw scores clipped to +/-100),
  and weighted non-maximum suppression at IoU 0.3 that averages both boxes
  and keypoints (`lib/blazeface.dart`).
- **Live camera, front camera by default.** On Android and iOS a button flips
  between the front and back cameras; on the web it swaps the browser's
  `facingMode`. The front camera preview is mirrored.
- **Live camera pipeline (`flutter_litert` helpers, native):**
  - `FrameThrottle` drops frames while inference is in flight.
  - `rotationForFrame` computes upright frame rotation from sensor
    orientation, lens direction, and device orientation (Android/iOS).
  - `prepareCameraFrameFromImage` packs Android YUV420, iOS NV12 and
    desktop `camera_desktop` BGRA into a `CameraFrame`.
  - `cameraFrameRpcFields` / `cameraFrameFromRpcMessage` send frames to a
    **dedicated worker `Isolate`**, which converts, rotates and letterboxes
    them to 128x128 in one bilinear pass of plain Dart and runs the
    `CompiledModel` off the UI thread.
  - `CoverFitTransform` maps face coordinates onto the cover-fit preview.
- **Web:** each `<video>` frame is letterboxed onto a 128x128 canvas and run
  with LiteRT.js on the main thread (no `dart:ffi`). The
  first model load fetches LiteRT.js from jsDelivr, so the web app needs
  network access unless you self-host it with `configureLiteRtWebLoader(...)`
  (see `flutter_litert`'s README).
- **Accelerator switching:** tap the `Auto` / `GPU` / `CPU` button to reload
  the model with that policy (`Precision.fp32`). The new model loads before
  the old one closes, so a failed GPU load keeps the running model. The top
  bar shows camera FPS and the last and average detection times (on the web,
  detection FPS and the last detection time).

## Platform support

Requires Dart `^3.13.0` (tested with Flutter `3.47.9`; see `.fvmrc`).

| Platform | Camera backend | Minimum / Runtime | Supported architectures | Not bundled standalone by `flutter_litert` 4.5.0 |
| --- | --- | --- | --- | --- |
| Android | `camera` (CameraX, `yuv420`) | `minSdk 24` (LiteRT 2.4.1) | `arm64-v8a`, `x86_64`, `armeabi-v7a` (CPU only) | 32-bit `x86` |
| iOS | `camera` (AVFoundation, NV12) | iOS 15.0+ (LiteRT 2.4.1 + Metal) | `arm64` device, `arm64` simulator | `x86_64` simulator |
| macOS | `camera_desktop` `^3.0.0` (AVFoundation) | macOS 12.0+ (LiteRT 2.4.1 + Metal) | `arm64`, `x86_64` | None |
| Windows | `camera_desktop` `^3.0.0` (Media Foundation) | LiteRT 2.4.1 + WebGPU (Dawn/D3D12) | `x86_64` | `arm64` |
| Linux | `camera_desktop` `^3.0.0` (GStreamer + V4L2)* | LiteRT 2.4.1 + WebGPU | `x86_64` | `arm64` (Raspberry Pi / Jetson / VENTUNO Q)† |
| Web | `getUserMedia` + `<video>` element | LiteRT.js 2.6.0 (loaded from jsDelivr at runtime) | Modern browsers (WebGPU on Chromium 113+, WASM elsewhere) | None |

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

1. Fetch `face_landmarker.task` (`3.8 MB`, SHA-256 checked against
   `tool/models.lock`):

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
   flutter run -d macos     # macOS 12.0+
   flutter run -d windows   # Windows x86_64
   flutter run              # Connected Android or iOS device
   ```

   Permissions and sandbox entitlements are pre-configured:
   - Android: `CAMERA` permission, with the camera `uses-feature` marked
     `required="false"` so devices without a camera can install the app.
   - iOS / macOS: `NSCameraUsageDescription` in `Info.plist`.
   - macOS sandbox: `com.apple.security.device.camera`.

## Tests & static analysis

```sh
flutter analyze
flutter test
```

Tests cover reading entries from a `.task` bundle, pure-Dart camera frame
conversion (`BGRA`/`RGBA`/`NV12`/`NV21`/`I420`, rotations, letterboxing,
stride padding and odd visible dimensions), the anchor layout, box and
keypoint decoding, letterbox removal, weighted NMS, the screen's message
when no camera is found, and (once `tool/fetch_models.sh` has run) a
`CompiledModel` CPU smoke test against the real `face_detector.tflite`
extracted from `face_landmarker.task`.

## Android runtime notices & Play services

To use the LiteRT runtime from Google Play services instead of bundling `.so`
libraries in the APK, add `flutterLitert.runtime=playServices` to
`android/gradle.properties`. The app already calls
`initializeAndroidRuntime(enableGpu: true)` on the main isolate before the
first model load (`lib/native/face_detector.dart`), as `flutter_litert`
requires for that build; with the default bundled runtime, and on other
platforms, the call returns immediately. When distributing an Android binary
that bundles the default runtime, include `LICENSE` and `THIRD_PARTY_NOTICE.txt` from
`flutter_litert`'s `android/licenses/litert-2.4.1/` directory.

## Project layout

| File | Responsibility |
| --- | --- |
| `lib/main.dart` | App entry point and Material 3 theme |
| `lib/live_camera_screen.dart` | Conditional export of the native or web live camera screen |
| `lib/task_bundle.dart` | Reads `face_detector.tflite` out of the `.task` ZIP bundle |
| `lib/blazeface.dart` | Anchors, score threshold, box and keypoint decoding, weighted NMS, letterbox removal |
| `lib/detector_config.dart` | Model asset path, accelerator choices, model loading |
| `lib/live_metrics.dart` | FPS and detection-time readout |
| `lib/native/face_detector.dart` | Worker `Isolate` and `CompiledModel` inference |
| `lib/native/frame_to_tensor.dart` | Camera frame to letterboxed 128x128 input in one bilinear pass (color conversion, rotation, resize) |
| `lib/native/live_camera_screen.dart` | `package:camera` live screen with camera flip and accelerator button |
| `lib/native/face_overlay.dart` | Draws boxes and keypoints over the camera preview |
| `lib/web/face_detector.dart` | Canvas letterbox and LiteRT.js `CompiledModel` inference |
| `lib/web/live_camera_screen.dart` | `getUserMedia` live screen |
| `lib/web/detection_overlay.dart` | Detection loop and canvas drawing for the web screen |
| `tool/fetch_models.sh` | Downloads and SHA-256-verifies `face_landmarker.task` |

The live camera code is adapted from
[face_detection_tflite](https://github.com/hugocornellier/face_detection_tflite).
