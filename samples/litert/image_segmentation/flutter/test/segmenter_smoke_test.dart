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

import 'package:flutter_litert/flutter_litert.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:litert_image_segmentation/image_codec.dart';
import 'package:litert_image_segmentation/mask_postprocess.dart';
import 'package:litert_image_segmentation/segmentation_types.dart';

void main() {
  final modelFile = File(kModelAssetPath);
  final hasModel = modelFile.existsSync();

  test(
    'CompiledModel segments sample_portrait.jpg on CPU with opencv_dart',
    skip: hasModel
        ? null
        : 'Run `sh tool/fetch_models.sh` to enable model smoke test.',
    () async {
      final modelBytes = await modelFile.readAsBytes();
      final imageBytes = await File(kSampleImageAssetPath).readAsBytes();
      final prepared = await prepareImage(imageBytes);

      final model = await CompiledModel.fromBufferWithConfigAsync(
        modelBytes,
        config: const CompiledModelConfig.cpu(precision: Precision.fp32),
      );
      addTearDown(model.close);

      final outputs = await model.runAsync([prepared.inputTensor]);
      expect(outputs, hasLength(1));

      const pixelCount = kModelInputSize * kModelInputSize;
      final (:classMap, :fractions) = argmaxClasses(
        outputs.first,
        pixelCount: pixelCount,
        classCount: kClassCount,
      );
      expect(classMap.length, pixelCount);
      final sum = fractions.fold<double>(0, (acc, v) => acc + v);
      expect(sum, closeTo(1.0, 1e-5));

      // Portrait should contain both background and foreground person classes.
      final foreground = 1.0 - fractions[0];
      expect(fractions[0], greaterThan(0.05));
      expect(foreground, greaterThan(0.10));
    },
  );
}
