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

import 'dart:typed_data';

import 'package:flutter_litert/flutter_litert.dart'
    show
        CameraFrame,
        CameraFrameConversion,
        CameraFrameDecodeOrder,
        CameraFrameRotation;
import 'package:opencv_dart/opencv.dart' as cv;

import 'classification_postprocess.dart';
import 'classification_types.dart';

/// Decodes an encoded still image with OpenCV into NHWC float32 RGB `[-1, 1]`.
Future<({Float32List tensor, int width, int height})> prepareEncodedImage(
  Uint8List encodedBytes, {
  int targetSize = kModelInputSize,
}) async {
  cv.Mat? decoded;
  cv.Mat? resized;
  cv.Mat? rgb;
  try {
    decoded = cv.imdecode(encodedBytes, cv.IMREAD_COLOR);
    if (decoded.isEmpty) {
      throw const FormatException('Could not decode image bytes with OpenCV.');
    }
    final width = decoded.cols;
    final height = decoded.rows;
    resized = cv.resize(decoded, (
      targetSize,
      targetSize,
    ), interpolation: cv.INTER_LINEAR);
    rgb = cv.cvtColor(resized, cv.COLOR_BGR2RGB);
    final tensor = normalizeRgbToFloat32(rgb.data, targetSize * targetSize);
    return (tensor: tensor, width: width, height: height);
  } finally {
    rgb?.dispose();
    resized?.dispose();
    decoded?.dispose();
  }
}

/// Converts a backend-neutral [CameraFrame] to NHWC float32 RGB `[-1, 1]` using
/// [CameraFrame.decodePlan] and OpenCV (`PackedImageLayout.copyTo`).
Float32List prepareCameraFrameTensor(
  CameraFrame frame, {
  int targetSize = kModelInputSize,
}) {
  final plan = frame.decodePlan();
  final layout = plan.sourceLayout;
  final matType = layout.channels == 4
      ? cv.MatType.CV_8UC4
      : cv.MatType.CV_8UC1;

  cv.Mat? src;
  cv.Mat? cropped;
  cv.Mat? step1;
  cv.Mat? convertedCrop;
  cv.Mat? step2;
  cv.Mat? rotated;
  try {
    src = cv.Mat.zeros(layout.rows, layout.cols, matType);
    layout.copyTo(src.data, frame.bytes);

    final cv.Mat visible;
    if (plan.hasStridePadding) {
      cropped = src.region(
        cv.Rect(0, 0, plan.visibleWidth, plan.visibleHeight),
      );
      visible = cropped;
    } else {
      visible = src;
    }

    final cvtCode = switch (plan.conversion) {
      CameraFrameConversion.bgra2bgr => cv.COLOR_BGRA2RGB,
      CameraFrameConversion.rgba2bgr => cv.COLOR_RGBA2RGB,
      CameraFrameConversion.yuv2bgrNv12 => cv.COLOR_YUV2RGB_NV12,
      CameraFrameConversion.yuv2bgrNv21 => cv.COLOR_YUV2RGB_NV21,
      CameraFrameConversion.yuv2bgrI420 => cv.COLOR_YUV2RGB_I420,
    };

    final cv.Mat rgb224;
    if (plan.order == CameraFrameDecodeOrder.resizeRotateThenColorConvert) {
      step1 = cv.resize(visible, (
        targetSize,
        targetSize,
      ), interpolation: cv.INTER_LINEAR);
      final maybeRotated = _applyRotation(step1, plan.rotation);
      if (!identical(maybeRotated, step1)) {
        rotated = maybeRotated;
      }
      step2 = cv.cvtColor(maybeRotated, cvtCode);
      rgb224 = step2;
    } else {
      step1 = cv.cvtColor(visible, cvtCode);
      // Odd-size YUV frames are packed to even dimensions by flutter_litert;
      // crop the converted RGB image back to the real visible size before
      // resizing or rotating.
      final cv.Mat visibleRgb;
      if (step1.cols != plan.visibleWidth || step1.rows != plan.visibleHeight) {
        convertedCrop = step1.region(
          cv.Rect(0, 0, plan.visibleWidth, plan.visibleHeight),
        );
        visibleRgb = convertedCrop;
      } else {
        visibleRgb = step1;
      }
      step2 = cv.resize(visibleRgb, (
        targetSize,
        targetSize,
      ), interpolation: cv.INTER_LINEAR);
      final maybeRotated = _applyRotation(step2, plan.rotation);
      if (!identical(maybeRotated, step2)) {
        rotated = maybeRotated;
      }
      rgb224 = maybeRotated;
    }

    return normalizeRgbToFloat32(rgb224.data, targetSize * targetSize);
  } finally {
    rotated?.dispose();
    step2?.dispose();
    convertedCrop?.dispose();
    step1?.dispose();
    cropped?.dispose();
    src?.dispose();
  }
}

cv.Mat _applyRotation(cv.Mat input, CameraFrameRotation? rotation) {
  return switch (rotation) {
    null => input,
    CameraFrameRotation.cw90 => cv.rotate(input, cv.ROTATE_90_CLOCKWISE),
    CameraFrameRotation.cw180 => cv.rotate(input, cv.ROTATE_180),
    CameraFrameRotation.cw270 => cv.rotate(
      input,
      cv.ROTATE_90_COUNTERCLOCKWISE,
    ),
  };
}
