// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/// Detection loop and canvas drawing for the web live camera screen.
///
/// Adapted from face_detection_tflite's web example
/// (https://github.com/hugocornellier/face_detection_tflite).
library;

import 'dart:async';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:math' as math;
import 'dart:ui_web' as ui_web;

import 'package:flutter/material.dart';
import 'package:flutter_litert/flutter_litert.dart' show FpsCounter;
import 'package:web/web.dart' as web;

import '../blazeface.dart';
import '../detector_config.dart';
import 'face_detector.dart';

/// View types registered once per platform-view, mapped to the canvas that
/// should currently back them. Storing the live canvas (rather than capturing
/// it inside the factory closure) keeps revisited screens from rendering into
/// a disposed canvas.
final Map<String, web.HTMLCanvasElement> _activeCanvases =
    <String, web.HTMLCanvasElement>{};
final Set<String> _registeredViewTypes = <String>{};

/// Face detection and canvas drawing for a screen that shows a `<video>`.
///
/// After each detection, the current video frame is drawn onto
/// [displayCanvas] with the detected faces on top.
mixin DetectionOverlayMixin<T extends StatefulWidget> on State<T> {
  // ---- Detector --------------------------------------------------------
  FaceDetector? detector;
  bool isModelReady = false;
  AcceleratorChoice accelerator = AcceleratorChoice.auto;

  // ---- Video + canvas --------------------------------------------------
  web.HTMLVideoElement? video;
  web.HTMLCanvasElement? displayCanvas;
  bool supportsRvfc = false;

  // ---- Colors / sizes --------------------------------------------------
  final Color boundingBoxColor = const Color(0xFF00FFCC);
  final Color landmarkColor = const Color(0xFF89CFF0);
  final double bboxThickness = 2.0;
  final double landmarkSize = 3.0;

  // ---- Loop / FPS ------------------------------------------------------
  bool busy = false;
  bool disposed = false;
  int rafHandle = 0;
  int videoFrameHandle = 0;
  final FpsCounter fpsCounter = FpsCounter();
  double fps = 0;
  int lastDetectionMs = 0;
  int detectedFaces = 0;

  /// Set after the first per-frame detection error is shown; cleared when a
  /// model loads, so an error is reported once instead of on every frame.
  bool frameErrorReported = false;

  // ---- Hooks the host screen must provide ------------------------------

  /// Unique platform-view type for this screen's canvas.
  String get viewType;

  /// Whether the detection loop should keep scheduling frames.
  bool get loopActive;

  /// Called once the detector finishes loading. [backend] is the active
  /// accelerator string (`WebGPU` or `WASM`).
  void onDetectorReady(String backend);

  /// Called if detector creation throws.
  void onDetectorError(Object error);

  // ---- Setup -----------------------------------------------------------

  /// Creates the backing canvas and registers it as a platform view. Call
  /// from the host screen's `initState`.
  void registerCanvas() {
    displayCanvas = web.HTMLCanvasElement()
      ..style.width = '100%'
      ..style.height = '100%'
      ..style.objectFit = 'contain'
      ..style.backgroundColor = '#000';
    _activeCanvases[viewType] = displayCanvas!;
    if (_registeredViewTypes.add(viewType)) {
      ui_web.platformViewRegistry.registerViewFactory(
        viewType,
        (int _) => _activeCanvases[viewType]!,
      );
    }
  }

  bool videoPrototypeHasRvfc() {
    try {
      final JSObject? ctor = globalContext.getProperty<JSObject?>(
        'HTMLVideoElement'.toJS,
      );
      final JSObject? proto = ctor?.getProperty<JSObject?>('prototype'.toJS);
      return proto?.has('requestVideoFrameCallback') ?? false;
    } catch (_) {
      return false;
    }
  }

  Future<void> waitForMetadata(web.HTMLVideoElement v) async {
    if (v.videoWidth > 0 && v.videoHeight > 0) return;
    final Completer<void> completer = Completer<void>();
    void handler(web.Event _) {
      if (!completer.isCompleted) completer.complete();
    }

    final JSFunction handlerJs = handler.toJS;
    v.addEventListener('loadedmetadata', handlerJs);
    try {
      await completer.future.timeout(const Duration(seconds: 5));
    } finally {
      v.removeEventListener('loadedmetadata', handlerJs);
    }
  }

  String get activeAccelerator => detector?.activeBackends ?? '?';

  // ---- Detector lifecycle ---------------------------------------------

  /// Loads the model with [accelerator]. A loaded detector is replaced only
  /// once the new one is ready, so a failed GPU load keeps the old one.
  Future<void> initializeDetector() async {
    try {
      final FaceDetector next = await FaceDetector.create(accelerator);
      if (!mounted || disposed) {
        await next.dispose();
        return;
      }
      final FaceDetector? old = detector;
      detector = next;
      isModelReady = true;
      frameErrorReported = false;
      unawaited(old?.dispose());
      onDetectorReady(activeAccelerator);
    } catch (e) {
      if (!mounted) return;
      onDetectorError(e);
    }
  }

  Future<void> disposeDetector() async {
    final FaceDetector? d = detector;
    detector = null;
    isModelReady = false;
    await d?.dispose();
  }

  // ---- Detection loop --------------------------------------------------

  void scheduleFrame() {
    final web.HTMLVideoElement? v = video;
    if (v == null || disposed || !loopActive) return;
    // Drop a callback left over from before a pause or restart, so only one
    // loop runs.
    stopLoop();
    if (supportsRvfc) {
      try {
        videoFrameHandle = v
            .callMethod<JSNumber>(
              'requestVideoFrameCallback'.toJS,
              ((double now, JSObject metadata) {
                onFrame();
              }).toJS,
            )
            .toDartInt;
        return;
      } catch (_) {
        // Fall through to rAF.
      }
    }
    rafHandle = web.window.requestAnimationFrame(
      ((double _) => onFrame()).toJS,
    );
  }

  void onFrame() {
    if (disposed || !loopActive) return;
    unawaited(
      runDetection().whenComplete(() {
        if (loopActive) scheduleFrame();
      }),
    );
  }

  Future<void> runDetection() async {
    final FaceDetector? d = detector;
    final web.HTMLVideoElement? v = video;
    if (busy || d == null || v == null) return;
    if (v.videoWidth == 0 || v.videoHeight == 0) return;
    busy = true;
    try {
      final Stopwatch sw = Stopwatch()..start();
      final List<Face> faces = await d.detect(
        v,
        imageWidth: v.videoWidth,
        imageHeight: v.videoHeight,
      );
      sw.stop();
      draw(faces);
      fpsCounter.tick();
      if (mounted) {
        setState(() {
          fps = fpsCounter.fps.toDouble();
          lastDetectionMs = sw.elapsedMilliseconds;
          detectedFaces = faces.length;
        });
      }
    } catch (e, st) {
      // Keep the loop running, but report the first failure once instead of
      // per frame.
      if (!frameErrorReported) {
        frameErrorReported = true;
        debugPrint('Face detection failed: $e\n$st');
        if (mounted) {
          ScaffoldMessenger.of(
            context,
          ).showSnackBar(SnackBar(content: Text('Face detection failed: $e')));
        }
      }
    } finally {
      busy = false;
    }
  }

  void stopLoop() {
    if (rafHandle != 0) {
      web.window.cancelAnimationFrame(rafHandle);
      rafHandle = 0;
    }
    if (videoFrameHandle != 0) {
      video?.callMethod<JSAny?>(
        'cancelVideoFrameCallback'.toJS,
        videoFrameHandle.toJS,
      );
      videoFrameHandle = 0;
    }
  }

  // ---- Drawing ---------------------------------------------------------

  void draw(List<Face> faces) {
    final web.HTMLCanvasElement? canvas = displayCanvas;
    final web.HTMLVideoElement? v = video;
    if (canvas == null || v == null) return;
    final web.CanvasRenderingContext2D ctx =
        canvas.getContext('2d')! as web.CanvasRenderingContext2D;
    final int w = v.videoWidth;
    final int h = v.videoHeight;
    if (w == 0 || h == 0) return;

    // Turning a phone swaps the width and height of the running stream.
    if (canvas.width != w || canvas.height != h) {
      canvas
        ..width = w
        ..height = h;
    }
    ctx.drawImage(v, 0, 0, w, h);

    for (final Face face in faces) {
      drawFace(ctx, face);
    }
  }

  void drawFace(web.CanvasRenderingContext2D ctx, Face face) {
    ctx.strokeStyle = cssColor(boundingBoxColor).toJS;
    ctx.lineWidth = bboxThickness;
    final Rect box = face.boundingBox;
    ctx.strokeRect(box.left, box.top, box.width, box.height);
    ctx.fillStyle = cssColor(landmarkColor).toJS;
    for (final Offset p in face.keypoints) {
      ctx.beginPath();
      ctx.arc(p.dx, p.dy, landmarkSize, 0, 2 * math.pi);
      ctx.fill();
    }
  }

  String cssColor(Color c) {
    final int r = (c.r * 255).round();
    final int g = (c.g * 255).round();
    final int b = (c.b * 255).round();
    return 'rgb($r,$g,$b)';
  }
}
