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

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:litert_image_segmentation/image_codec.dart';
import 'package:litert_image_segmentation/segmentation_types.dart';

void main() {
  test('prepareImage decodes sample_portrait.jpg with opencv_dart', () async {
    final bytes = await File(kSampleImageAssetPath).readAsBytes();
    final prepared = await prepareImage(bytes);

    expect(prepared.originalWidth, greaterThan(0));
    expect(prepared.originalHeight, greaterThan(0));
    expect(prepared.rgba256.length, kModelInputSize * kModelInputSize * 4);
    expect(
      prepared.blurredRgba256.length,
      kModelInputSize * kModelInputSize * 4,
    );
    expect(prepared.inputTensor.length, kModelInputSize * kModelInputSize * 3);
    expect(prepared.backendLabel, contains('opencv_dart'));

    var minVal = double.infinity;
    var maxVal = double.negativeInfinity;
    for (final v in prepared.inputTensor) {
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
    expect(minVal, greaterThanOrEqualTo(-1.0));
    expect(maxVal, lessThanOrEqualTo(1.0));
    expect(maxVal - minVal, greaterThan(0.5));
  });
}
