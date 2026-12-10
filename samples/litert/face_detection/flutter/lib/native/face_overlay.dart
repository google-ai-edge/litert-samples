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

/// Draws face boxes and keypoints over the native camera preview.
///
/// Adapted from face_detection_tflite's overlay painters
/// (https://github.com/hugocornellier/face_detection_tflite).
library;

import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter_litert/flutter_litert.dart' show CoverFitTransform;

import '../blazeface.dart';

/// Paints [faces] (in pixels of a [imageSize] frame) over a preview that
/// fills the canvas with cover fit.
class CameraDetectionPainter extends CustomPainter {
  CameraDetectionPainter({
    required this.faces,
    required this.imageSize,
    required this.cameraAspectRatio,
    required this.displayAspectRatio,
    required this.sensorOrientation,
    required this.deviceOrientation,
    required this.isFrontCamera,
    required this.mirrorHorizontally,
  });

  final List<Face> faces;
  final Size imageSize;
  final double cameraAspectRatio;
  final double displayAspectRatio;
  final int sensorOrientation;
  final Orientation deviceOrientation;
  final bool isFrontCamera;
  final bool mirrorHorizontally;

  @override
  void paint(Canvas canvas, Size size) {
    if (faces.isEmpty) return;

    final Paint boxPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.0
      ..color = const Color(0xFF00FFCC);

    final Paint landmarkPaint = Paint()
      ..style = PaintingStyle.fill
      ..color = const Color(0xFF89CFF0);

    final double displayWidth = size.width;
    final double displayHeight = size.height;

    final CoverFitTransform t = CoverFitTransform.cover(
      sourceWidth: imageSize.width,
      sourceHeight: imageSize.height,
      viewWidth: displayWidth,
      viewHeight: displayHeight,
      mirror: mirrorHorizontally,
    );

    for (final Face face in faces) {
      final Rect boundingBox = face.boundingBox;
      final Offset p1 = t.map(boundingBox.left, boundingBox.top);
      final Offset p2 = t.map(boundingBox.right, boundingBox.bottom);

      final Rect rect = Rect.fromLTRB(
        math.min(p1.dx, p2.dx),
        math.min(p1.dy, p2.dy),
        math.max(p1.dx, p2.dx),
        math.max(p1.dy, p2.dy),
      );
      canvas.drawRect(rect, boxPaint);

      for (final Offset landmark in face.keypoints) {
        final Offset transformed = t.map(landmark.dx, landmark.dy);
        canvas.drawCircle(transformed, 4.0, landmarkPaint);
      }
    }
  }

  @override
  bool shouldRepaint(covariant CameraDetectionPainter old) {
    return old.faces != faces ||
        old.imageSize != imageSize ||
        old.cameraAspectRatio != cameraAspectRatio ||
        old.displayAspectRatio != displayAspectRatio ||
        old.sensorOrientation != sensorOrientation ||
        old.deviceOrientation != deviceOrientation ||
        old.isFrontCamera != isFrontCamera ||
        old.mirrorHorizontally != mirrorHorizontally;
  }
}

/// Camera preview with the [CameraDetectionPainter] on top, in a box of
/// [displayAspectRatio].
class FaceDetectionCameraOverlay extends StatelessWidget {
  const FaceDetectionCameraOverlay({
    super.key,
    required this.cameraPreview,
    required this.cameraAspectRatio,
    required this.displayAspectRatio,
    required this.mirrorHorizontally,
    required this.sensorOrientation,
    required this.deviceOrientation,
    required this.isFrontCamera,
    required this.faces,
    this.imageSize,
  });

  /// The camera preview widget (typically a `CameraPreview`).
  final Widget cameraPreview;

  /// Aspect ratio of the raw camera frames (width / height).
  final double cameraAspectRatio;

  /// Aspect ratio of the display box. Often the inverse of
  /// [cameraAspectRatio] when the device is in portrait.
  final double displayAspectRatio;

  /// Whether the overlay is mirrored horizontally (usually true for front
  /// cameras on Android).
  final bool mirrorHorizontally;

  /// Sensor mount orientation in degrees (0/90/180/270).
  final int sensorOrientation;

  /// Current device orientation (portrait/landscape).
  final Orientation deviceOrientation;

  /// Whether the active camera is the front-facing camera.
  final bool isFrontCamera;

  /// Detected faces to draw.
  final List<Face> faces;

  /// Size of the image used for detection (post-rotation). The painter is
  /// skipped when null.
  final Size? imageSize;

  @override
  Widget build(BuildContext context) {
    return Center(
      child: AspectRatio(
        aspectRatio: displayAspectRatio,
        child: Stack(
          fit: StackFit.expand,
          children: <Widget>[
            cameraPreview,
            if (imageSize != null)
              CustomPaint(
                painter: CameraDetectionPainter(
                  faces: faces,
                  imageSize: imageSize!,
                  cameraAspectRatio: cameraAspectRatio,
                  displayAspectRatio: displayAspectRatio,
                  sensorOrientation: sensorOrientation,
                  deviceOrientation: deviceOrientation,
                  isFrontCamera: isFrontCamera,
                  mirrorHorizontally: mirrorHorizontally,
                ),
              ),
          ],
        ),
      ),
    );
  }
}
