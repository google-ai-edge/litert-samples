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

import 'mask_postprocess.dart';
import 'segmentation_types.dart';

/// Human-readable label for the active preprocessing backend.
const String kPreprocessBackendLabel = 'dart:ui (web)';

/// Decodes [encodedBytes] with the browser's image codec via `dart:ui`,
/// resizes to `targetSize × targetSize`, normalizes RGB to `[-1, 1]`, and
/// prepares a blurred RGBA copy without any native FFI dependency.
Future<PreparedImage> prepareImage(
  Uint8List encodedBytes, {
  int targetSize = kModelInputSize,
}) async {
  // Probe natural dimensions first.
  final probeCodec = await ui.instantiateImageCodec(encodedBytes);
  final int originalWidth;
  final int originalHeight;
  try {
    final probeFrame = await probeCodec.getNextFrame();
    originalWidth = probeFrame.image.width;
    originalHeight = probeFrame.image.height;
    probeFrame.image.dispose();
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
      final rgba = Uint8List.fromList(
        byteData.buffer.asUint8List(
          byteData.offsetInBytes,
          byteData.lengthInBytes,
        ),
      );
      final blurred = boxBlurRgba(
        rgba,
        width: targetSize,
        height: targetSize,
        radius: 7,
      );
      final inputTensor = normalizeRgbaToFloat32(rgba, targetSize * targetSize);
      return PreparedImage(
        inputTensor: inputTensor,
        rgba256: rgba,
        blurredRgba256: blurred,
        originalWidth: originalWidth,
        originalHeight: originalHeight,
        backendLabel: kPreprocessBackendLabel,
      );
    } finally {
      frame.image.dispose();
    }
  } finally {
    codec.dispose();
  }
}
