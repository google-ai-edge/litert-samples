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
import 'dart:ui' as ui;

import 'package:flutter_litert/flutter_litert.dart' show CameraFrame;

import 'classification_postprocess.dart';
import 'classification_types.dart';

/// Decodes an encoded still image with the browser codec via `dart:ui`.
Future<({Float32List tensor, int width, int height})> prepareEncodedImage(
  Uint8List encodedBytes, {
  int targetSize = kModelInputSize,
}) async {
  final probeCodec = await ui.instantiateImageCodec(encodedBytes);
  final int width;
  final int height;
  try {
    final frame = await probeCodec.getNextFrame();
    width = frame.image.width;
    height = frame.image.height;
    frame.image.dispose();
  } finally {
    probeCodec.dispose();
  }

  final codec = await ui.instantiateImageCodec(
    encodedBytes,
    targetWidth: targetSize,
    targetHeight: targetSize,
  );
  try {
    final frame = await codec.getNextFrame();
    try {
      final byteData = await frame.image.toByteData(
        format: ui.ImageByteFormat.rawRgba,
      );
      if (byteData == null) {
        throw const FormatException('Could not extract RGBA pixels on web.');
      }
      final rgba = byteData.buffer.asUint8List(
        byteData.offsetInBytes,
        byteData.lengthInBytes,
      );
      final tensor = normalizeRgbaToFloat32(rgba, targetSize * targetSize);
      return (tensor: tensor, width: width, height: height);
    } finally {
      frame.image.dispose();
    }
  } finally {
    codec.dispose();
  }
}

/// Resizes a packed RGBA/BGRA [CameraFrame] directly in Dart on Flutter Web.
Float32List prepareCameraFrameTensor(
  CameraFrame frame, {
  int targetSize = kModelInputSize,
}) {
  return resizePacked4CameraFrameToFloat32(frame, targetSize: targetSize);
}
