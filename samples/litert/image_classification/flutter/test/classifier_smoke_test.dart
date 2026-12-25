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
import 'package:litert_image_classification/classification_postprocess.dart';
import 'package:litert_image_classification/classification_types.dart';
import 'package:litert_image_classification/frame_preprocessor.dart';

void main() {
  final modelFile = File(kModelAssetPath);
  final labelsFile = File(kLabelsAssetPath);
  final hasAssets = modelFile.existsSync() && labelsFile.existsSync();

  test(
    'CompiledModel classifies sample_cats.jpg with EfficientNet-Lite0 on CPU',
    skip: hasAssets
        ? null
        : 'Run `sh tool/fetch_models.sh` to enable model smoke test.',
    () async {
      final modelBytes = await modelFile.readAsBytes();
      final labels = parseLabels(await labelsFile.readAsString());
      expect(labels.length, 1000);

      final imageBytes = await File(kSampleImageAssetPath).readAsBytes();
      final (:tensor, :width, :height) = await prepareEncodedImage(imageBytes);

      final model = await CompiledModel.fromBufferWithConfigAsync(
        modelBytes,
        config: const CompiledModelConfig.cpu(precision: Precision.fp32),
      );
      addTearDown(model.close);

      final outputs = await model.runAsync([tensor]);
      expect(outputs, hasLength(1));
      expect(outputs.first.length, 1000);

      final top5 = topKPredictions(
        outputs.first,
        labels,
        topK: 5,
        threshold: 0.01,
      );
      expect(top5, isNotEmpty);
      final topLabels = top5.map((p) => p.label.toLowerCase()).join(', ');
      expect(
        topLabels,
        anyOf(
          contains('cat'),
          contains('tabby'),
          contains('remote'),
          contains('couch'),
          contains('quilt'),
        ),
        reason: 'Unexpected top-5 labels for sample_cats.jpg: $topLabels',
      );
    },
  );
}
