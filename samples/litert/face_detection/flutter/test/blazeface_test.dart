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

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_litert/flutter_litert.dart' show generateAnchors;
import 'package:flutter_test/flutter_test.dart';
import 'package:litert_face_detection/blazeface.dart';

/// Output tensors with every score far below threshold.
({Float32List regressors, Float32List scores}) _emptyOutputs() {
  return (
    regressors: Float32List(kNumAnchors * kNumCoords),
    scores: Float32List(kNumAnchors)..fillRange(0, kNumAnchors, -10),
  );
}

/// Writes a face centered on ([cx], [cy]) (normalized model-input
/// coordinates) of size [size] into anchor [i]. Keypoint k sits at
/// (cx + 0.01 * k, cy - 0.01 * k).
void _putFace(
  Float32List regressors,
  Float32List scores,
  List<List<double>> anchors,
  int i,
  double cx,
  double cy,
  double size,
  double logit,
) {
  final int base = i * kNumCoords;
  regressors[base] = (cx - anchors[i][0]) * kInputSize;
  regressors[base + 1] = (cy - anchors[i][1]) * kInputSize;
  regressors[base + 2] = size * kInputSize;
  regressors[base + 3] = size * kInputSize;
  for (int k = 0; k < kNumKeypoints; k++) {
    regressors[base + 4 + 2 * k] = (cx + 0.01 * k - anchors[i][0]) * kInputSize;
    regressors[base + 5 + 2 * k] = (cy - 0.01 * k - anchors[i][1]) * kInputSize;
  }
  scores[i] = logit;
}

double _sigmoid(double x) => 1 / (1 + math.exp(-x));

void main() {
  final List<List<double>> anchors = generateAnchors(kShortRangeAnchors);

  test('short-range anchors match MediaPipe layout', () {
    expect(anchors.length, kNumAnchors);
    // Stride 8: 16x16 grid, 2 anchors per cell. Stride 16: 8x8 grid, 6 each.
    expect(anchors.first[0], closeTo(0.5 / 16, 1e-6));
    expect(anchors.first[1], closeTo(0.5 / 16, 1e-6));
    expect(anchors[16 * 16 * 2][0], closeTo(0.5 / 8, 1e-6));
    expect(anchors.last[0], closeTo(7.5 / 8, 1e-6));
    expect(anchors.last[1], closeTo(7.5 / 8, 1e-6));
    // fixed_anchor_size: every anchor is 1x1.
    expect(anchors.every((List<double> a) => a[2] == 1 && a[3] == 1), isTrue);
  });

  test('nothing above threshold gives no faces', () {
    final o = _emptyOutputs();
    expect(
      BlazeFaceDecoder().decode(
        o.regressors,
        o.scores,
        letterboxFor(640, 640),
        640,
        640,
      ),
      isEmpty,
    );
  });

  test('decodes one face to pixels of a square image', () {
    final o = _emptyOutputs();
    _putFace(o.regressors, o.scores, anchors, 300, 0.4, 0.6, 0.25, 3);
    final List<Face> faces = BlazeFaceDecoder().decode(
      o.regressors,
      o.scores,
      letterboxFor(640, 640),
      640,
      640,
    );
    expect(faces, hasLength(1));
    final Face f = faces.single;
    expect(f.score, closeTo(_sigmoid(3), 1e-6));
    expect(f.boundingBox.left, closeTo((0.4 - 0.125) * 640, 1e-3));
    expect(f.boundingBox.top, closeTo((0.6 - 0.125) * 640, 1e-3));
    expect(f.boundingBox.width, closeTo(0.25 * 640, 1e-3));
    expect(f.keypoints, hasLength(kNumKeypoints));
    expect(f.keypoints[2].dx, closeTo((0.4 + 0.02) * 640, 1e-3));
    expect(f.keypoints[2].dy, closeTo((0.6 - 0.02) * 640, 1e-3));
  });

  test('removes letterbox padding of a wide image', () {
    // 256x128 is scaled to 128x64 and padded by 32 rows top and bottom.
    final o = _emptyOutputs();
    _putFace(o.regressors, o.scores, anchors, 500, 0.5, 0.5, 0.25, 4);
    final Face f = BlazeFaceDecoder()
        .decode(o.regressors, o.scores, letterboxFor(256, 128), 256, 128)
        .single;
    expect(f.boundingBox.left, closeTo(0.375 * 256, 1e-3));
    expect(f.boundingBox.right, closeTo(0.625 * 256, 1e-3));
    // y: (0.375 - 0.25) / 0.5 = 0.25 of 128 rows.
    expect(f.boundingBox.top, closeTo(32, 1e-3));
    expect(f.boundingBox.bottom, closeTo(96, 1e-3));
  });

  test('weighted NMS averages overlapping boxes and keypoints', () {
    final List<Detection> kept = weightedNmsDetections(<Detection>[
      const Detection(<double>[0.1, 0.1, 0.3, 0.3], 0.6, <double>[0.2, 0.2]),
      const Detection(<double>[0.0, 0.0, 0.2, 0.2], 0.9, <double>[0.1, 0.1]),
      const Detection(<double>[0.7, 0.7, 0.9, 0.9], 0.8, <double>[0.8, 0.8]),
      const Detection(
        <double>[0.02, 0.02, 0.22, 0.22],
        0.6,
        <double>[0.3, 0.1],
      ),
    ], kMinSuppressionThreshold);
    expect(kept, hasLength(3));
    // First cluster: the 0.9 box absorbs the 0.02 box (IoU 0.68 > 0.3) but
    // not the 0.1 box (IoU 0.14).
    expect(kept[0].score, 0.9);
    expect(kept[0].box[0], closeTo(0.02 * 0.6 / 1.5, 1e-9));
    expect(
      kept[0].keypointsXY[0],
      closeTo((0.1 * 0.9 + 0.3 * 0.6) / 1.5, 1e-9),
    );
    expect(kept[1].score, 0.8);
    expect(kept[2].box, <double>[0.1, 0.1, 0.3, 0.3]);
  });
}
