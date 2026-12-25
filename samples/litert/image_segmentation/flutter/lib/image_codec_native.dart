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

import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:opencv_dart/opencv.dart' as cv;

import 'mask_postprocess.dart';
import 'segmentation_types.dart';

/// Human-readable label for the active preprocessing backend.
const String kPreprocessBackendLabel = 'opencv_dart (native)';

/// Decodes [encodedBytes] with OpenCV, resizes to `targetSize x targetSize`,
/// normalizes RGB to `[-1, 1]`, and computes a Gaussian-blurred RGBA copy.
///
/// The decode and all OpenCV work run in a background isolate so large photos
/// do not freeze the UI. Inputs whose longest side exceeds
/// [kMaxWorkingImageSide] are decoded at a reduced scale (JPEG DCT scaling via
/// `IMREAD_REDUCED_COLOR_*`) and, if still too large, downscaled once.
Future<PreparedImage> prepareImage(
  Uint8List encodedBytes, {
  int targetSize = kModelInputSize,
}) async {
  // Reading the header is cheap and only possible on this isolate (dart:ui).
  final probed = await _probeSize(encodedBytes);
  return Isolate.run(() => _prepareImageSync(encodedBytes, targetSize, probed));
}

/// Reads the encoded image's dimensions without decoding its pixels, or
/// returns null when the engine cannot parse the header.
Future<(int, int)?> _probeSize(Uint8List encodedBytes) async {
  ui.ImmutableBuffer? buffer;
  ui.ImageDescriptor? descriptor;
  try {
    buffer = await ui.ImmutableBuffer.fromUint8List(encodedBytes);
    descriptor = await ui.ImageDescriptor.encoded(buffer);
    return (descriptor.width, descriptor.height);
  } on Object {
    return null;
  } finally {
    descriptor?.dispose();
    buffer?.dispose();
  }
}

/// Picks the OpenCV decode flag (full or 1/2, 1/4, 1/8 scale) that brings
/// [longestSide] to at most [kMaxWorkingImageSide], capped at 1/8.
int _decodeFlagFor(int? longestSide) {
  if (longestSide == null || longestSide <= kMaxWorkingImageSide) {
    return cv.IMREAD_COLOR;
  }
  if ((longestSide / 2).ceil() <= kMaxWorkingImageSide) {
    return cv.IMREAD_REDUCED_COLOR_2;
  }
  if ((longestSide / 4).ceil() <= kMaxWorkingImageSide) {
    return cv.IMREAD_REDUCED_COLOR_4;
  }
  return cv.IMREAD_REDUCED_COLOR_8;
}

PreparedImage _prepareImageSync(
  Uint8List encodedBytes,
  int targetSize,
  (int, int)? probed,
) {
  cv.Mat? decoded;
  cv.Mat? working;
  cv.Mat? resizedBgr;
  cv.Mat? rgbaMat;
  cv.Mat? blurredBgr;
  cv.Mat? blurredRgbaMat;
  try {
    final flag = _decodeFlagFor(
      probed == null ? null : math.max(probed.$1, probed.$2),
    );
    decoded = cv.imdecode(encodedBytes, flag);
    if (decoded.isEmpty) {
      throw const FormatException('Could not decode image bytes with OpenCV.');
    }

    // Report the full-size dimensions. IMREAD_COLOR applies EXIF rotation, so
    // orient the header size the same way as the decoded pixels.
    var originalWidth = decoded.cols;
    var originalHeight = decoded.rows;
    if (probed != null && flag != cv.IMREAD_COLOR) {
      final (w, h) = probed;
      final swap =
          (originalWidth > originalHeight) != (w > h) &&
          originalWidth != originalHeight;
      originalWidth = swap ? h : w;
      originalHeight = swap ? w : h;
    }

    // Downscale once if the reduced decode is still above the working cap.
    working = decoded;
    final longest = math.max(decoded.cols, decoded.rows);
    if (longest > kMaxWorkingImageSide) {
      final scale = kMaxWorkingImageSide / longest;
      working = cv.resize(decoded, (
        math.max(1, (decoded.cols * scale).round()),
        math.max(1, (decoded.rows * scale).round()),
      ), interpolation: cv.INTER_AREA);
    }

    resizedBgr = cv.resize(working, (
      targetSize,
      targetSize,
    ), interpolation: cv.INTER_LINEAR);
    rgbaMat = cv.cvtColor(resizedBgr, cv.COLOR_BGR2RGBA);
    // Copy out of Mat's native buffer before disposing.
    final rgbaCopy = Uint8List.fromList(rgbaMat.data);

    blurredBgr = cv.gaussianBlur(resizedBgr, (21, 21), 0);
    blurredRgbaMat = cv.cvtColor(blurredBgr, cv.COLOR_BGR2RGBA);
    final blurredCopy = Uint8List.fromList(blurredRgbaMat.data);

    final inputTensor = normalizeRgbaToFloat32(
      rgbaCopy,
      targetSize * targetSize,
    );
    return PreparedImage(
      inputTensor: inputTensor,
      rgba256: rgbaCopy,
      blurredRgba256: blurredCopy,
      originalWidth: originalWidth,
      originalHeight: originalHeight,
      backendLabel: kPreprocessBackendLabel,
    );
  } finally {
    blurredRgbaMat?.dispose();
    blurredBgr?.dispose();
    rgbaMat?.dispose();
    resizedBgr?.dispose();
    if (!identical(working, decoded)) working?.dispose();
    decoded?.dispose();
  }
}
