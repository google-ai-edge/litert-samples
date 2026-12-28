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

import 'package:flutter_test/flutter_test.dart';
import 'package:litert_image_segmentation/mask_postprocess.dart';
import 'package:litert_image_segmentation/segmentation_types.dart';

void main() {
  test('normalizeRgbaToFloat32 maps 0..255 RGB to -1..1 and drops alpha', () {
    final rgba = Uint8List.fromList([0, 128, 255, 42, 255, 0, 127, 255]);
    final out = normalizeRgbaToFloat32(rgba, 2);
    expect(out.length, 6);
    expect(out[0], closeTo(-1.0, 1e-5));
    expect(out[1], closeTo((128 - 127.5) / 127.5, 1e-5));
    expect(out[2], closeTo(1.0, 1e-5));
    expect(out[3], closeTo(1.0, 1e-5));
    expect(out[4], closeTo(-1.0, 1e-5));
    expect(out[5], closeTo((127 - 127.5) / 127.5, 1e-5));
  });

  test('normalizeRgbaToFloat32 rejects truncated buffers', () {
    expect(() => normalizeRgbaToFloat32(Uint8List(4), 2), throwsArgumentError);
  });

  test('argmaxClasses picks highest channel and computes fractions', () {
    final scores = Float32List.fromList([
      // Pixel 0 -> class 0 (background)
      0.9, 0.1, 0.0, 0.0, 0.0, 0.0,
      // Pixel 1 -> class 1 (hair)
      0.1, 0.8, 0.2, 0.0, 0.0, 0.0,
      // Pixel 2 -> class 3 (face-skin)
      0.0, 0.1, 0.2, 0.95, 0.3, 0.0,
      // Pixel 3 -> class 1 (hair)
      -1.0, 2.5, 0.0, 0.0, 0.0, 0.0,
    ]);
    final (:classMap, :fractions) = argmaxClasses(scores, pixelCount: 4);
    expect(classMap, orderedEquals([0, 1, 3, 1]));
    expect(fractions[0], closeTo(0.25, 1e-6));
    expect(fractions[1], closeTo(0.50, 1e-6));
    expect(fractions[3], closeTo(0.25, 1e-6));
    expect(fractions[2], 0.0);
    expect(fractions[4], 0.0);
    expect(fractions[5], 0.0);
  });

  test('buildMaskRgba supports transparent background option', () {
    final map = Uint8List.fromList([0, 4]);
    final mask = buildMaskRgba(
      map,
      transparentBackground: true,
      foregroundAlpha: 180,
    );
    expect(mask[3], 0);
    expect(mask[7], 180);
    final clothes = kSegmentationClasses[4].color;
    expect(mask[4], (clothes.r * 255).round());
    expect(mask[5], (clothes.g * 255).round());
    expect(mask[6], (clothes.b * 255).round());
  });

  test('compositeOverlayRgba leaves background pixels untouched', () {
    final base = Uint8List.fromList([10, 20, 30, 255, 100, 100, 100, 255]);
    final map = Uint8List.fromList([0, 1]);
    final out = compositeOverlayRgba(base, map, opacity: 0.5);
    expect(out.sublist(0, 4), orderedEquals([10, 20, 30, 255]));
    expect(out[7], 255);
    expect(out[4], isNot(100));
  });

  test('compositeBackgroundBlurRgba swaps only class 0 pixels', () {
    final sharp = Uint8List.fromList([200, 10, 10, 255, 10, 200, 10, 255]);
    final blurred = Uint8List.fromList([50, 50, 50, 255, 60, 60, 60, 255]);
    final map = Uint8List.fromList([0, 3]);
    final out = compositeBackgroundBlurRgba(sharp, blurred, map);
    expect(out.sublist(0, 4), orderedEquals([50, 50, 50, 255]));
    expect(out.sublist(4, 8), orderedEquals([10, 200, 10, 255]));
  });

  test('boxBlurRgba preserves constant image values', () {
    final solid = Uint8List(4 * 4 * 4);
    for (var i = 0; i < 16; i++) {
      solid[i * 4] = 80;
      solid[i * 4 + 1] = 120;
      solid[i * 4 + 2] = 200;
      solid[i * 4 + 3] = 255;
    }
    final blurred = boxBlurRgba(solid, width: 4, height: 4, radius: 1);
    expect(blurred, orderedEquals(solid));
  });

  test('compareOutputs detects agreement, drift, and non-finite values', () {
    final ref = Float32List.fromList([0.0, 0.5, 1.0]);
    final close = Float32List.fromList([0.001, 0.502, 0.999]);
    final bad = Float32List.fromList([0.0, 0.7, 1.0]);
    final nan = Float32List.fromList([0.0, double.nan, 1.0]);

    expect(compareOutputs(close, ref).agrees, isTrue);
    expect(compareOutputs(bad, ref).agrees, isFalse);
    expect(compareOutputs(nan, ref).agrees, isFalse);
    expect(compareOutputs(Float32List(2), ref).agrees, isFalse);
  });

  test('buildVerificationRamp stays within [-1, 1]', () {
    final ramp = buildVerificationRamp(512);
    for (final v in ramp) {
      expect(v, inInclusiveRange(-1.0, 1.0));
    }
  });
}
