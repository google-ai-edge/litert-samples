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
    show CameraFrame, CameraFrameConversion, CameraFrameRotation;
import 'package:flutter_test/flutter_test.dart';
import 'package:litert_image_classification/classification_postprocess.dart';

void main() {
  test('parseLabels handles CRLF and trims trailing blanks', () {
    expect(parseLabels('cat\r\ndog\r\nbird\r\n\r\n'), ['cat', 'dog', 'bird']);
  });

  test('normalizeRgbToFloat32 and normalizeRgbaToFloat32 map to [-1, 1]', () {
    final rgb = Uint8List.fromList([0, 128, 255]);
    final outRgb = normalizeRgbToFloat32(rgb, 1);
    expect(outRgb[0], closeTo(-1.0, 1e-5));
    expect(outRgb[1], closeTo((128 - 127.5) / 127.5, 1e-5));
    expect(outRgb[2], closeTo(1.0, 1e-5));

    final rgba = Uint8List.fromList([0, 128, 255, 77]);
    final outRgba = normalizeRgbaToFloat32(rgba, 1);
    expect(outRgba, orderedEquals(outRgb));
  });

  test(
    'resizePacked4CameraFrameToFloat32 honors BGRA, stride, and rotation',
    () {
      // 2x2 logical image with strideCols=3 (1 padded pixel per row).
      // Pixel (0,0)=red, (1,0)=green, (0,1)=blue, (1,1)=white in BGRA.
      final bytes = Uint8List.fromList([
        // Row 0: red, green, pad
        0, 0, 255, 255, 0, 255, 0, 255, 99, 99, 99, 255,
        // Row 1: blue, white, pad
        255, 0, 0, 255, 255, 255, 255, 255, 99, 99, 99, 255,
      ]);
      final upright = CameraFrame(
        bytes: bytes,
        width: 2,
        height: 2,
        strideCols: 3,
        conversion: CameraFrameConversion.bgra2bgr,
      );
      final t = resizePacked4CameraFrameToFloat32(upright, targetSize: 2);
      // (0,0) red -> [1, -1, -1]
      expect(t.sublist(0, 3), orderedEquals([1.0, -1.0, -1.0]));
      // (1,0) green -> [-1, 1, -1]
      expect(t.sublist(3, 6), orderedEquals([-1.0, 1.0, -1.0]));
      // (0,1) blue -> [-1, -1, 1]
      expect(t.sublist(6, 9), orderedEquals([-1.0, -1.0, 1.0]));
      // (1,1) white -> [1, 1, 1]
      expect(t.sublist(9, 12), orderedEquals([1.0, 1.0, 1.0]));

      // 90° clockwise puts old (0,1) blue at new (0,0).
      final cw90 = CameraFrame(
        bytes: bytes,
        width: 2,
        height: 2,
        strideCols: 3,
        conversion: CameraFrameConversion.bgra2bgr,
        rotation: CameraFrameRotation.cw90,
      );
      final tr = resizePacked4CameraFrameToFloat32(cw90, targetSize: 2);
      expect(tr.sublist(0, 3), orderedEquals([-1.0, -1.0, 1.0]));
    },
  );

  test(
    'topKPredictions preserves probabilities and applies softmax to logits',
    () {
      final labels = ['a', 'b', 'c', 'd'];
      final probs = Float32List.fromList([0.1, 0.65, 0.2, 0.05]);
      final resProbs = topKPredictions(probs, labels, topK: 2, threshold: 0.1);
      expect(resProbs.map((p) => p.label), orderedEquals(['b', 'c']));
      expect(resProbs.first.score, closeTo(0.65, 1e-5));

      final logits = Float32List.fromList([-2.0, 4.0, 1.0, -1.0]);
      final resLogits = topKPredictions(
        logits,
        labels,
        topK: 2,
        threshold: 0.01,
      );
      expect(resLogits.first.label, 'b');
      expect(resLogits.first.score, greaterThan(0.9));
    },
  );

  test('compareOutputs detects agreement, drift, and non-finite entries', () {
    final ref = Float32List.fromList([0.0, 0.25, 1.0]);
    expect(
      compareOutputs(Float32List.fromList([0.001, 0.251, 0.999]), ref).agrees,
      isTrue,
    );
    expect(
      compareOutputs(Float32List.fromList([0.0, 0.8, 1.0]), ref).agrees,
      isFalse,
    );
    expect(
      compareOutputs(Float32List.fromList([0.0, double.nan, 1.0]), ref).agrees,
      isFalse,
    );
  });
}
