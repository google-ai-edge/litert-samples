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

/// Live camera face detection on Android, iOS, macOS, Windows and Linux.
///
/// Frames from `package:camera` go to the [FaceDetector] worker isolate; the
/// faces it returns are drawn over the preview by
/// [FaceDetectionCameraOverlay].
///
/// Adapted from face_detection_tflite's example app
/// (https://github.com/hugocornellier/face_detection_tflite).
library;

import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_litert/flutter_litert.dart'
    show
        CameraFrameRotation,
        FpsCounter,
        FrameThrottle,
        barQuarterTurns,
        detectionSize,
        rotationForFrame;
import 'package:sensors_plus/sensors_plus.dart';

import '../blazeface.dart';
import '../detector_config.dart';
import '../live_metrics.dart';
import 'face_detector.dart';
import 'face_overlay.dart';

/// Full-screen live camera with face boxes and keypoints.
class LiveCameraScreen extends StatefulWidget {
  const LiveCameraScreen({super.key, this.camerasLoader});

  /// Lists the cameras; defaults to `availableCameras` (tests inject one).
  final Future<List<CameraDescription>> Function()? camerasLoader;

  @override
  State<LiveCameraScreen> createState() => _LiveCameraScreenState();
}

class _LiveCameraScreenState extends State<LiveCameraScreen> {
  static const double _mobileTopBarExtent = 84;

  CameraController? _cameraController;
  List<CameraDescription> _availableCameras = const <CameraDescription>[];
  FaceDetector? _faceDetector;
  List<Face> _faces = <Face>[];
  Size? _imageSize;
  int? _sensorOrientation;
  bool _isFrontCamera = false;
  bool _isSwitchingCamera = false;
  final FrameThrottle _throttle = FrameThrottle();
  bool _isInitialized = false;
  String? _errorMessage;
  DeviceOrientation _deviceOrientation = DeviceOrientation.portraitUp;
  StreamSubscription<AccelerometerEvent>? _accelerometerSub;
  final LiveInferenceStats _inferenceStats = LiveInferenceStats();
  final FpsCounter _fpsCounter = FpsCounter();
  int _fps = 0;
  bool _isImageStreamStarted = false;

  AcceleratorChoice _accelerator = AcceleratorChoice.auto;
  bool _isSwitchingAccelerator = false;

  /// Set after the first per-frame detection error is shown; cleared when a
  /// model loads, so an error is reported once instead of on every frame.
  bool _frameErrorReported = false;

  void _resetInferenceStats() {
    _inferenceStats.reset();
  }

  @override
  void initState() {
    super.initState();
    unawaited(_initCamera());

    if (!kIsWeb && (Platform.isAndroid || Platform.isIOS)) {
      _accelerometerSub = accelerometerEventStream().listen((
        AccelerometerEvent event,
      ) {
        // Lying flat, the phone gives no clear direction: keep the last one.
        if (event.x.abs() < 4 && event.y.abs() < 4) return;
        final DeviceOrientation next = event.x.abs() > event.y.abs()
            ? (event.x > 0
                  ? DeviceOrientation.landscapeLeft
                  : DeviceOrientation.landscapeRight)
            : (event.y > 0
                  ? DeviceOrientation.portraitUp
                  : DeviceOrientation.portraitDown);
        if (next == DeviceOrientation.portraitDown &&
            (_deviceOrientation == DeviceOrientation.landscapeLeft ||
                _deviceOrientation == DeviceOrientation.landscapeRight)) {
          return;
        }
        if (next != _deviceOrientation && mounted) {
          setState(() => _deviceOrientation = next);
        }
      }, onError: (Object e) => debugPrint('No accelerometer: $e'));
    }
  }

  /// Loads the model with [_accelerator]. The old detector is closed only
  /// after the new one has loaded, so a failed GPU load keeps it running.
  Future<void> _reinitDetectorIsolate() async {
    final FaceDetector next = await FaceDetector.create(_accelerator);
    if (!mounted) {
      await next.dispose();
      return;
    }
    final FaceDetector? old = _faceDetector;
    _faceDetector = next;
    _resetInferenceStats();
    // A new model gets a fresh try at live frames after an earlier failure.
    _frameErrorReported = false;
    await old?.dispose();
  }

  Future<void> _cycleAccelerator() async {
    if (_isSwitchingAccelerator) return;
    final AcceleratorChoice previous = _accelerator;
    setState(() {
      _isSwitchingAccelerator = true;
      _accelerator = _accelerator.next;
      _resetInferenceStats();
    });
    try {
      await _reinitDetectorIsolate();
    } catch (e) {
      debugPrint('Accelerator switch failed: $e');
      if (mounted) {
        _accelerator = previous;
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Could not load the model: $e')));
      }
    } finally {
      if (mounted) setState(() => _isSwitchingAccelerator = false);
    }
  }

  /// Builds the live-camera top bar as a plain [Material]-backed [Row] rather
  /// than an [AppBar]. AppBar doesn't play well inside a [RotatedBox] (applies
  /// rotated [MediaQuery] safe-area padding, depends on [Scaffold.appBar]-slot
  /// theming) so its `actions` would render invisibly when the phone is in
  /// landscape; a plain Row sidesteps all of that.
  Widget _buildCameraTopBar() {
    final bool isMobile = !kIsWeb && (Platform.isAndroid || Platform.isIOS);
    final LiveCameraMetrics metrics = LiveCameraMetrics(
      fps: _fps,
      latestInferenceUs: _inferenceStats.latestUs,
      averageInferenceUs: _inferenceStats.averageUs,
    );
    final String backends = _faceDetector?.activeBackends ?? '';

    final List<Widget> controls = <Widget>[
      if (_canSwitchCamera)
        IconButton(
          tooltip: _isFrontCamera
              ? 'Switch to back camera'
              : 'Switch to front camera',
          color: Colors.white,
          icon: Icon(
            Platform.isIOS ? Icons.flip_camera_ios : Icons.flip_camera_android,
          ),
          onPressed: _isSwitchingCamera ? null : _switchCamera,
        ),
      Tooltip(
        message: 'Accelerator: ${_accelerator.label}, running on $backends',
        child: TextButton(
          onPressed: _isSwitchingAccelerator ? null : _cycleAccelerator,
          style: TextButton.styleFrom(
            // Fixed width so swapping labels does not shift the row.
            minimumSize: const Size(92, 36),
            padding: const EdgeInsets.symmetric(horizontal: 4),
          ),
          child: Text(
            _accelerator.label,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(
              color: Colors.amberAccent,
              fontWeight: FontWeight.bold,
              fontSize: 14,
            ),
          ),
        ),
      ),
    ];

    return Material(
      color: Colors.black.withAlpha(179),
      elevation: 4,
      child: SizedBox(
        height: isMobile ? _mobileTopBarExtent : kToolbarHeight,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 4),
          child: isMobile
              ? Column(
                  children: <Widget>[
                    SizedBox(
                      height: 48,
                      child: Row(
                        children: <Widget>[
                          const Padding(
                            padding: EdgeInsets.symmetric(horizontal: 8),
                            child: Text(
                              'Face Detection',
                              style: TextStyle(
                                color: Colors.white,
                                fontSize: 18,
                              ),
                            ),
                          ),
                          const Spacer(),
                          ...controls,
                        ],
                      ),
                    ),
                    const Divider(height: 1, color: Colors.white12),
                    SizedBox(height: 35, child: Center(child: metrics)),
                  ],
                )
              : Row(
                  children: <Widget>[
                    const Expanded(
                      child: Padding(
                        padding: EdgeInsets.symmetric(horizontal: 8),
                        child: Text(
                          'LiteRT Face Detection',
                          style: TextStyle(color: Colors.white, fontSize: 18),
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ),
                    ...controls,
                    const SizedBox(width: 8),
                    metrics,
                  ],
                ),
        ),
      ),
    );
  }

  Future<void> _initCamera() async {
    try {
      // Cameras first: without one there is nothing to run the model on.
      final List<CameraDescription> cameras =
          await (widget.camerasLoader ?? availableCameras)();
      if (cameras.isEmpty) {
        if (mounted) setState(() => _errorMessage = 'No camera found.');
        return;
      }
      _availableCameras = cameras;

      await _reinitDetectorIsolate();
      if (!mounted) return;

      final CameraDescription camera = cameras.firstWhere(
        (CameraDescription c) => c.lensDirection == CameraLensDirection.front,
        orElse: () => cameras.first,
      );

      await _startControllerFor(camera, markInitialized: true);
    } catch (e, st) {
      debugPrint('Camera init failed: $e');
      debugPrint('$st');
      if (mounted) setState(() => _errorMessage = '$e');
    }
  }

  void _retry() {
    setState(() => _errorMessage = null);
    unawaited(_initCamera());
  }

  Future<void> _startControllerFor(
    CameraDescription camera, {
    required bool markInitialized,
  }) async {
    final CameraController controller = CameraController(
      camera,
      ResolutionPreset.medium,
      enableAudio: false,
      // yuv420 prevents the JPEG fallback on Android. On desktop,
      // camera_desktop 3.0.0 honours yuv420 too (2-plane NV12 frames), so ask
      // for BGRA there to keep the frames this sample has always used.
      imageFormatGroup: (Platform.isAndroid || Platform.isIOS)
          ? ImageFormatGroup.yuv420
          : ImageFormatGroup.bgra8888,
    );

    try {
      await controller.initialize();

      if (!mounted) {
        await controller.dispose();
        return;
      }

      setState(() {
        _cameraController = controller;
        if (markInitialized) _isInitialized = true;
        _sensorOrientation = controller.description.sensorOrientation;
        _isFrontCamera =
            controller.description.lensDirection == CameraLensDirection.front;
      });

      await controller.startImageStream(_processCameraImage);
      _isImageStreamStarted = true;
    } catch (_) {
      // Close the camera, so the error screen's retry can open it again.
      if (mounted) setState(() => _cameraController = null);
      try {
        await controller.dispose();
      } catch (_) {}
      rethrow;
    }
  }

  bool get _canSwitchCamera {
    if (kIsWeb) return false;
    if (!(Platform.isAndroid || Platform.isIOS)) return false;
    final bool hasFront = _availableCameras.any(
      (CameraDescription c) => c.lensDirection == CameraLensDirection.front,
    );
    final bool hasBack = _availableCameras.any(
      (CameraDescription c) => c.lensDirection == CameraLensDirection.back,
    );
    return hasFront && hasBack;
  }

  Future<void> _switchCamera() async {
    if (_isSwitchingCamera) return;
    if (!_canSwitchCamera) return;

    final CameraLensDirection target = _isFrontCamera
        ? CameraLensDirection.back
        : CameraLensDirection.front;
    final CameraDescription next = _availableCameras.firstWhere(
      (CameraDescription c) => c.lensDirection == target,
      orElse: () => _availableCameras.first,
    );

    final CameraController? prev = _cameraController;
    setState(() {
      _isSwitchingCamera = true;
      _cameraController = null;
      _faces = <Face>[];
      _imageSize = null;
      _resetInferenceStats();
    });
    try {
      if (prev != null) {
        if (_isImageStreamStarted) {
          try {
            await prev.stopImageStream();
          } catch (_) {}
          _isImageStreamStarted = false;
        }
        await prev.dispose();
      }

      await _startControllerFor(next, markInitialized: false);
    } catch (e, st) {
      debugPrint('Camera switch failed: $e');
      debugPrint('$st');
      if (mounted) {
        setState(() => _errorMessage = 'Error switching camera: $e');
      }
    } finally {
      if (mounted) setState(() => _isSwitchingCamera = false);
    }
  }

  DeviceOrientation _effectiveDeviceOrientation(BuildContext context) {
    final CameraController? controller = _cameraController;
    if (controller != null) {
      return controller.value.deviceOrientation;
    }

    return MediaQuery.of(context).orientation == Orientation.portrait
        ? DeviceOrientation.portraitUp
        : DeviceOrientation.landscapeLeft;
  }

  Future<void> _processCameraImage(CameraImage image) async {
    if (_fpsCounter.tick() && mounted) {
      setState(() => _fps = _fpsCounter.fps);
    }

    await _throttle.run(() async {
      try {
        final Stopwatch stopwatch = Stopwatch()..start();
        final int statsGeneration = _inferenceStats.beginSample();

        final FaceDetector? detector = _faceDetector;
        if (detector == null || !mounted) return;
        final int? sensor = _sensorOrientation;
        final CameraFrameRotation? rotation = sensor == null
            ? null
            : rotationForFrame(
                width: image.width,
                height: image.height,
                sensorOrientation: sensor,
                isFrontCamera: _isFrontCamera,
                deviceOrientation: _effectiveDeviceOrientation(context),
              );

        const int maxDim = 640;
        final Size size = detectionSize(
          width: image.width,
          height: image.height,
          rotation: rotation,
          maxDim: maxDim,
        );

        final List<Face> faces = await detector.detectFacesFromCameraImage(
          image,
          rotation: rotation,
          maxDim: maxDim,
        );

        stopwatch.stop();
        // False for a frame from before a camera or accelerator switch.
        final bool isCurrent = _inferenceStats.record(
          statsGeneration,
          stopwatch.elapsedMicroseconds,
        );

        if (mounted && isCurrent) {
          setState(() {
            _faces = faces;
            _imageSize = size;
          });
        }
      } catch (e, st) {
        // Keep the stream alive, but report the first failure once instead of
        // per frame.
        if (_frameErrorReported) return;
        _frameErrorReported = true;
        debugPrint('Face detection failed: $e\n$st');
        if (mounted) {
          ScaffoldMessenger.of(
            context,
          ).showSnackBar(SnackBar(content: Text('Face detection failed: $e')));
        }
      }
    });
  }

  @override
  void dispose() {
    unawaited(_accelerometerSub?.cancel());
    if (_isImageStreamStarted) {
      unawaited(_cameraController?.stopImageStream());
    }
    unawaited(_cameraController?.dispose());
    unawaited(_faceDetector?.dispose());
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!_isInitialized || _cameraController == null) {
      final String? error = _errorMessage;
      return Scaffold(
        appBar: AppBar(title: const Text('LiteRT Face Detection')),
        body: Center(
          child: error == null
              ? const CircularProgressIndicator()
              : Padding(
                  padding: const EdgeInsets.all(24),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      Text(error, textAlign: TextAlign.center),
                      const SizedBox(height: 16),
                      FilledButton(
                        onPressed: _retry,
                        child: const Text('Try again'),
                      ),
                    ],
                  ),
                ),
        ),
      );
    }

    final double cameraAspectRatio = _cameraController!.value.aspectRatio;
    final Orientation deviceOrientation = MediaQuery.of(context).orientation;
    final DeviceOrientation effectiveOrientation = _effectiveDeviceOrientation(
      context,
    );
    final bool isPortrait =
        effectiveOrientation == DeviceOrientation.portraitUp ||
        effectiveOrientation == DeviceOrientation.portraitDown;

    final double displayAspectRatio = isPortrait
        ? 1.0 / cameraAspectRatio
        : cameraAspectRatio;

    // The bar turns with the phone only while the screen itself stays portrait
    // (rotation lock). A screen that has turned already shows the bar upright.
    final int turns = deviceOrientation == Orientation.landscape
        ? 0
        : barQuarterTurns(_deviceOrientation);
    // Only Android front cameras need the overlay flipped. camera_desktop
    // 3.0.0 mirrors Windows frames natively and no longer flips the
    // preview, so Windows frames and preview agree, as on macOS and Linux.
    final bool mirrorOverlayHorizontally = Platform.isAndroid && _isFrontCamera;

    return Scaffold(
      body: Stack(
        fit: StackFit.expand,
        children: <Widget>[
          FaceDetectionCameraOverlay(
            cameraPreview: CameraPreview(_cameraController!),
            cameraAspectRatio: cameraAspectRatio,
            displayAspectRatio: displayAspectRatio,
            mirrorHorizontally: mirrorOverlayHorizontally,
            sensorOrientation: _sensorOrientation ?? 0,
            deviceOrientation: deviceOrientation,
            isFrontCamera: _isFrontCamera,
            faces: _faces,
            imageSize: _imageSize,
          ),
          _positionedTopBar(turns),
        ],
      ),
    );
  }

  Widget _positionedTopBar(int turns) {
    final Widget bar = _buildCameraTopBar();
    final EdgeInsets padding = MediaQuery.of(context).padding;
    final bool isMobile = !kIsWeb && (Platform.isAndroid || Platform.isIOS);
    final double barExtent = isMobile ? _mobileTopBarExtent : kToolbarHeight;
    if (turns == 0) {
      return Positioned(
        top: padding.top,
        left: padding.left,
        right: padding.right,
        child: bar,
      );
    }
    return Positioned(
      top: padding.top,
      bottom: padding.bottom,
      left: turns == 3 ? padding.left : null,
      right: turns == 1 ? padding.right : null,
      width: barExtent,
      child: RotatedBox(quarterTurns: turns, child: bar),
    );
  }
}
