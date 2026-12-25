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

/// Live camera face detection in the browser, using `getUserMedia` and a
/// `<video>` element instead of `package:camera`.
///
/// Adapted from face_detection_tflite's web example
/// (https://github.com/hugocornellier/face_detection_tflite).
library;

import 'dart:async';
import 'dart:js_interop';

import 'package:flutter/material.dart';
import 'package:web/web.dart' as web;

import '../detector_config.dart';
import 'detection_overlay.dart';

/// Live camera screen for the web.
class LiveCameraScreen extends StatefulWidget {
  const LiveCameraScreen({super.key});

  @override
  State<LiveCameraScreen> createState() => _LiveCameraScreenState();
}

enum _CameraState {
  idle,
  modelLoading,
  awaitingPermission,
  starting,
  running,
  paused,
  permissionDenied,
  noDevice,
  error,
}

class _LiveCameraScreenState extends State<LiveCameraScreen>
    with WidgetsBindingObserver, DetectionOverlayMixin {
  @override
  String get viewType => 'face-live-camera-canvas';

  @override
  bool get loopActive => _state == _CameraState.running;

  // ---- Camera stream ---------------------------------------------------
  web.MediaStream? _stream;

  _CameraState _state = _CameraState.idle;
  String _statusMessage = 'Loading model...';
  String _facingMode = 'user';
  JSFunction? _visibilityHandlerJs;
  bool _isSwitchingAccelerator = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    supportsRvfc = videoPrototypeHasRvfc();
    registerCanvas();
    video = web.HTMLVideoElement()
      ..autoplay = true
      ..muted = true
      ..playsInline = true;
    _attachVisibilityListener();
    _state = _CameraState.modelLoading;
    _statusMessage = 'Loading face detection model...';
    unawaited(initializeDetector());
  }

  @override
  void onDetectorReady(String backend) {
    if (_state == _CameraState.modelLoading) {
      setState(() {
        _state = _CameraState.idle;
        _statusMessage = 'Ready ($backend). Starting camera...';
      });
      unawaited(_startCamera());
    } else {
      setState(() {});
    }
  }

  @override
  void onDetectorError(Object error) {
    if (_state == _CameraState.modelLoading) {
      setState(() {
        _state = _CameraState.error;
        _statusMessage = 'Failed to load the model: $error';
      });
    } else {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Could not load the model: $error')),
      );
    }
  }

  /// Reloads the model with the next accelerator. The running detector keeps
  /// working until the new one is ready, and stays if the load fails.
  Future<void> _cycleAccelerator() async {
    if (_isSwitchingAccelerator) return;
    final AcceleratorChoice previous = accelerator;
    final Object? before = detector;
    setState(() {
      _isSwitchingAccelerator = true;
      accelerator = accelerator.next;
    });
    await initializeDetector();
    if (!mounted) return;
    setState(() {
      if (identical(detector, before)) accelerator = previous;
      _isSwitchingAccelerator = false;
    });
  }

  void _attachVisibilityListener() {
    _visibilityHandlerJs = ((web.Event _) {
      if (web.document.visibilityState == 'hidden') {
        _pauseLoop();
      } else if (_state == _CameraState.paused) {
        _resumeLoop();
      }
    }).toJS;
    web.document.addEventListener('visibilitychange', _visibilityHandlerJs);
  }

  Future<void> _startCamera() async {
    if (video == null || detector == null) return;
    setState(() {
      _state = _CameraState.awaitingPermission;
      _statusMessage = 'Requesting camera access...';
    });
    try {
      // Stop any previous stream first.
      _stopStream();

      final Map<String, Object> videoConstraints = <String, Object>{
        'facingMode': _facingMode,
        'width': <String, Object>{'ideal': 640},
        'height': <String, Object>{'ideal': 480},
      };
      final web.MediaStreamConstraints constraints = web.MediaStreamConstraints(
        video: videoConstraints.jsify()!,
        audio: false.toJS,
      );
      final web.MediaDevices mediaDevices = web.window.navigator.mediaDevices;
      _stream = await mediaDevices.getUserMedia(constraints).toDart;
      video!.srcObject = _stream;
      await video!.play().toDart;

      // Wait for metadata so we have non-zero videoWidth/videoHeight.
      await waitForMetadata(video!);

      if (disposed) {
        _stopStream();
        return;
      }

      // Mirror the front camera so the preview behaves like a mirror, the
      // same as the native screen. The video frame and detections are
      // composited onto this canvas, so flipping it mirrors both together.
      displayCanvas!
        ..width = video!.videoWidth
        ..height = video!.videoHeight
        ..style.transform = _facingMode == 'user' ? 'scaleX(-1)' : '';

      setState(() {
        _state = _CameraState.starting;
        _statusMessage = 'Camera ready. Detecting...';
      });
      setState(() => _state = _CameraState.running);
      scheduleFrame();
    } catch (e) {
      _stopStream();
      if (!mounted) return;
      final String msg = e.toString();
      if (msg.contains('NotAllowedError') || msg.contains('Permission')) {
        setState(() {
          _state = _CameraState.permissionDenied;
          _statusMessage =
              'Camera permission denied. Click "Start camera" to retry.';
        });
      } else if (msg.contains('NotFoundError') ||
          msg.contains('OverconstrainedError')) {
        setState(() {
          _state = _CameraState.noDevice;
          _statusMessage = 'No camera available matching constraints.';
        });
      } else {
        setState(() {
          _state = _CameraState.error;
          _statusMessage = 'Camera error: $msg';
        });
      }
    }
  }

  void _pauseLoop() {
    if (_state != _CameraState.running) return;
    setState(() {
      _state = _CameraState.paused;
      _statusMessage = 'Paused (tab in background).';
    });
  }

  void _resumeLoop() {
    if (_state != _CameraState.paused) return;
    setState(() {
      _state = _CameraState.running;
      _statusMessage = 'Detecting...';
    });
    scheduleFrame();
  }

  void _stopStream() {
    final web.MediaStream? stream = _stream;
    if (stream != null) {
      try {
        final List<web.MediaStreamTrack> tracks = stream.getTracks().toDart;
        for (final web.MediaStreamTrack t in tracks) {
          t.stop();
        }
      } catch (_) {}
      _stream = null;
    }
    video?.srcObject = null;
  }

  Future<void> _swapFacingMode() async {
    _facingMode = _facingMode == 'user' ? 'environment' : 'user';
    if (_state == _CameraState.running) {
      await _startCamera();
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    // Not on inactive: the page is still visible when only the focus is lost.
    if (state == AppLifecycleState.paused ||
        state == AppLifecycleState.hidden) {
      _pauseLoop();
    } else if (state == AppLifecycleState.resumed) {
      _resumeLoop();
    }
  }

  @override
  void dispose() {
    disposed = true;
    WidgetsBinding.instance.removeObserver(this);
    if (_visibilityHandlerJs != null) {
      web.document.removeEventListener(
        'visibilitychange',
        _visibilityHandlerJs,
      );
      _visibilityHandlerJs = null;
    }
    stopLoop();
    _stopStream();
    unawaited(detector?.dispose());
    video = null;
    displayCanvas = null;
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('LiteRT Face Detection'),
        actions: <Widget>[
          IconButton(
            tooltip: 'Switch camera',
            icon: const Icon(Icons.cameraswitch),
            onPressed: _state == _CameraState.running ? _swapFacingMode : null,
          ),
          Tooltip(
            message: 'Accelerator: ${accelerator.label}',
            child: TextButton(
              onPressed: isModelReady && !_isSwitchingAccelerator
                  ? _cycleAccelerator
                  : null,
              child: Text(accelerator.label),
            ),
          ),
        ],
      ),
      body: Column(
        children: <Widget>[
          _buildStatusBar(),
          Expanded(
            child: Padding(
              padding: const EdgeInsets.all(8.0),
              child: AspectRatio(
                aspectRatio: 4.0 / 3.0,
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(8),
                  child: HtmlElementView(viewType: viewType),
                ),
              ),
            ),
          ),
          _buildControls(),
        ],
      ),
    );
  }

  Widget _buildStatusBar() {
    final Color color = switch (_state) {
      _CameraState.running => Colors.green.shade100,
      _CameraState.paused => Colors.amber.shade100,
      _CameraState.permissionDenied ||
      _CameraState.noDevice ||
      _CameraState.error => Colors.red.shade100,
      _ => Colors.blue.shade100,
    };
    final IconData icon = switch (_state) {
      _CameraState.running => Icons.videocam,
      _CameraState.paused => Icons.pause_circle,
      _CameraState.permissionDenied => Icons.lock,
      _CameraState.noDevice => Icons.videocam_off,
      _CameraState.error => Icons.error,
      _ => Icons.hourglass_empty,
    };
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(8),
      color: color,
      // The bar is always light, so its text and icon stay dark in the dark
      // theme too.
      child: DefaultTextStyle.merge(
        style: const TextStyle(color: Colors.black87),
        child: IconTheme.merge(
          data: const IconThemeData(color: Colors.black87),
          child: _buildStatusRow(icon),
        ),
      ),
    );
  }

  Widget _buildStatusRow(IconData icon) {
    return Row(
      children: <Widget>[
        Icon(icon),
        const SizedBox(width: 8),
        Expanded(child: Text(_statusMessage)),
        if (_state == _CameraState.running) ...<Widget>[
          const SizedBox(width: 8),
          Text(
            '$activeAccelerator · '
            '${fps.toStringAsFixed(1)} fps · ${lastDetectionMs}ms · '
            '$detectedFaces face(s)',
          ),
        ],
      ],
    );
  }

  Widget _buildControls() {
    final bool canStart =
        isModelReady &&
        (_state == _CameraState.idle ||
            _state == _CameraState.permissionDenied ||
            _state == _CameraState.noDevice ||
            _state == _CameraState.error);
    final bool canStop =
        _state == _CameraState.running || _state == _CameraState.paused;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      child: Row(
        children: <Widget>[
          ElevatedButton.icon(
            onPressed: canStart ? _startCamera : null,
            icon: const Icon(Icons.play_arrow),
            label: const Text('Start camera'),
          ),
          const SizedBox(width: 8),
          OutlinedButton.icon(
            onPressed: canStop
                ? () {
                    stopLoop();
                    _stopStream();
                    setState(() {
                      _state = _CameraState.idle;
                      _statusMessage = 'Camera stopped.';
                    });
                  }
                : null,
            icon: const Icon(Icons.stop),
            label: const Text('Stop'),
          ),
        ],
      ),
    );
  }
}
