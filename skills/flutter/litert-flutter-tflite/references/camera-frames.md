# Camera frames to a model: flow, formats, hand-off

Part of the `litert-flutter-tflite` skill. Reference code:
[samples/litert/flutter](https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/flutter)
(`lib/data/services/frames/`, `lib/data/services/detector/frame_message.dart`,
`lib/data/repositories/live_detection/`, `lib/utils/frame_rate_gate.dart`).

## Contents

- Flow
- Formats the camera plugin delivers
- Rotation and mirroring
- Copy the planes, then hand them to the worker
- Per-frame cost
- Sharing the GPU with a chat model
- Checks on a real device

## Flow

```text
camera plugin stream -> one-slot gate (+ optional max fps) -> copy planes
  -> worker isolate: gather + letterbox -> CompiledModel.run -> decode -> boxes
  -> main isolate: ValueNotifier -> CustomPaint(repaint:)
```

Rules for the flow:

- **Latest frame wins.** Send a frame only when no inference is in flight and
  the model is live; every other frame is dropped, never queued. flutter_litert
  ships `FrameThrottle` (`run(task)` returns `null` and skips the task while
  busy; it clears the flag in a `finally`). The reference app uses its own
  `FrameRateGate` for a frame-rate cap on top of the in-flight check.
- **Watchdogs.** A worker that stops answering, or a source that stops sending,
  becomes a visible failure with Retry, not a frozen overlay.
- **High-rate results** (boxes, FPS) go through a `ValueNotifier` and
  `CustomPaint(repaint:)`, not `setState` per frame.
- **Frame rate is a measurement.** Choose the cap from the latency you measured
  on the target device, and reduce it under thermal pressure.

## Formats the camera plugin delivers

Read them from the resolved plugin version; they change between releases.
What the reference app found (`camera_frame_source.dart`, `cameraFormatGroup`):

| Platform (camera plugin) | Frame format | Notes |
|---|---|---|
| Android (`camera_android_camerax`) | `ImageFormatGroup.nv21` (or `yuv420`) | One plane for NV21: Y (`rowStride` x height), then V U interleaved |
| iOS (`camera_avfoundation`) | `bgra8888` | One plane, `bytesPerRow` can exceed `width * 4` |
| macOS, Linux (`camera_desktop`) | `bgra8888` always | The format request is ignored |
| Windows (`camera_desktop`) | `bgra8888` always | Streamed frames are not mirrored; the plugin mirrors only the preview, in Flutter (`Transform`), so map boxes onto it with `mirror: true` |

Always honour `bytesPerRow` (row stride) and, for YUV, `bytesPerPixel` of the
U and V planes. Never assume `width * 4` or a tightly packed plane.

## Rotation and mirroring

The frame is delivered in sensor orientation. Compute the clockwise rotation
(0, 90, 180, 270) that makes it upright and apply it in the same step as the
letterbox (the reference app folds it into the gather table). flutter_litert
offers `rotationForFrame(width:, height:, sensorOrientation:, isFrontCamera:,
deviceOrientation:)`, which returns a `CameraFrameRotation?` — null means the
frame is already upright (on iOS a rotation comes back only for a
landscape-shaped buffer in portrait) — and `detectionSize(width:, height:,
rotation:, maxDim:)`, the post-rotation, post-downscale size your boxes live
in.

Whether the plugin mirrors the streamed frames differs per plugin, platform
and lens; the reference app records it in `cameraMirroring(platform, lens)`
with the plugin versions it read it from, and marks the phone rows unverified.
Treat mirroring as a fact to verify on the device: point at an object on the
left and check which side its box lands on.

Map boxes to the preview last: model pixels -> upright frame pixels ->
preview, with `CoverFitTransform.cover(sourceWidth:, sourceHeight:,
viewWidth:, viewHeight:, mirror:)` and `t.map(x, y)` for a cover-fitted
preview. Use the size from `detectionSize(...)`, not the raw frame size.

## Copy the planes, then hand them to the worker

The camera plugin's buffers are valid only inside the stream callback. Copy
the planes there into a `TransferableTypedData` (one allocation, moved to the
worker isolate without a second copy), together with width, height, format,
rotation and the per-plane offset, length, `bytesPerRow`, `bytesPerPixel`:

```dart
final data = TransferableTypedData.fromList([for (final p in planes) p.bytes]);
// worker side, once:
final bytes = data.materialize().asUint8List();
```

`materialize` can be called only once, on the receiving side. See
`FrameMessage.copyOf` in `frame_message.dart`.

flutter_litert also has `prepareCameraFrame`, `prepareCameraFrameFromImage`
and `CameraFrame.decodePlan()` for the same job; its README ("Live camera")
recommends a native image library (OpenCV bindings) for resizing live video.
The reference app uses neither: it builds a lookup table once per stream shape
(see `detector-decode.md`).

## Per-frame cost

- Keep allocations per frame few: one input `Float32List`, reused, and the
  lookup tables cached per (format, size, rotation, stride) key. The frame
  copied to the worker isolate (`TransferableTypedData`) and the output lists
  `run` returns are new each frame; allocate nothing else there.
- Pure-Dart `image` package resizing is far too slow for live video.
- Measure three stages separately (preprocess, `run`, decode) and show them in
  a debug overlay with the backend, so a regression in one is visible.

## Sharing the GPU with a chat model

When a LiteRT-LM chat model generates on the same GPU:

1. Observe a "generating" signal (a `ValueListenable<bool>`).
2. Set the detector duty to paused: stop sending frames, let the frame in
   flight finish.
3. Clear the drawn boxes and ignore results that land late; static boxes over
   moving video are wrong.
4. Resume when generation ends; the first new result brings the boxes back.

Neither package exposes a GPU priority, so the choice is pause, CPU detector,
or a smaller model. The reference app's `GpuArbiter`
(`lib/domain/use_cases/gpu_arbiter.dart`) is about 40 lines.

## Checks on a real device

- Backend line in the overlay reads what actually ran (`accelerators`,
  `isFullyAccelerated`), not what was requested.
- Hold the camera still: boxes do not jitter by more than a few pixels, and
  frame ids advance.
- Rotate the device and switch lenses: boxes still land on the objects.
- Start a chat generation: the detector pauses and resumes, no crash.
- Put the app in the background and return: the camera and the worker restart
  or fail visibly.
