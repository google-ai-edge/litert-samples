# LiteRT Face Detection Samples

This directory contains face detection samples for LiteRT. They find faces in
the live camera feed and return a box, a score and 6 keypoints (eyes, nose
tip, mouth and ear tragions) for each one, using MediaPipe's BlazeFace
short-range detector.

## Implementations

### 1. flutter (Android, iOS, macOS, Windows x64, Linux x64, Web)

A cross-platform Flutter implementation using
[`flutter_litert`](https://pub.dev/packages/flutter_litert) (`CompiledModel`
API) and its built-in live-camera pipeline (`FrameThrottle`,
`rotationForFrame`, `prepareCameraFrameFromImage`, `cameraFrameRpcFields`,
`FpsCounter`).

**Features:**
-   **Live camera**: Streams from `camera` (Android/iOS), `camera_desktop`
    (macOS/Linux/Windows) and `getUserMedia` (Web), starting on the front
    camera, with a camera flip on Android, iOS and the web.
-   **Off-thread native pipeline**: Dedicated worker `Isolate` with a
    plain-Dart letterbox on native platforms; a canvas letterbox and LiteRT.js
    on the Web (no `dart:ffi`).
-   **MediaPipe post-processing**: SSD anchors, sigmoid scores and weighted
    non-maximum suppression with the values of MediaPipe's face detector.
-   **Hardware acceleration**: Auto / GPU / CPU switching (`WebGPU` / `WASM`
    via LiteRT.js on Web).

## Getting Started

See [`flutter/README.md`](flutter/README.md) for setup, model download and
per-platform run commands.
