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

import 'package:flutter/material.dart';
import 'package:flutter_litert/flutter_litert.dart' show CameraFrame;
import 'package:flutter_test/flutter_test.dart';
import 'package:litert_image_classification/classification_types.dart';
import 'package:litert_image_classification/main.dart';

// 1x1 transparent PNG so Image.memory decodes cleanly in widget tests.
final Uint8List _kTinyPng = Uint8List.fromList(const [
  0x89,
  0x50,
  0x4E,
  0x47,
  0x0D,
  0x0A,
  0x1A,
  0x0A,
  0x00,
  0x00,
  0x00,
  0x0D,
  0x49,
  0x48,
  0x44,
  0x52,
  0x00,
  0x00,
  0x00,
  0x01,
  0x00,
  0x00,
  0x00,
  0x01,
  0x08,
  0x06,
  0x00,
  0x00,
  0x00,
  0x1F,
  0x15,
  0xC4,
  0x89,
  0x00,
  0x00,
  0x00,
  0x0A,
  0x49,
  0x44,
  0x41,
  0x54,
  0x78,
  0x9C,
  0x63,
  0x00,
  0x01,
  0x00,
  0x00,
  0x05,
  0x00,
  0x01,
  0x0D,
  0x0A,
  0x2D,
  0xB4,
  0x00,
  0x00,
  0x00,
  0x00,
  0x49,
  0x45,
  0x4E,
  0x44,
  0xAE,
  0x42,
  0x60,
  0x82,
]);

class _FakeClassificationRunner implements ClassificationRunner {
  int loadCalls = 0;
  int clearCacheCalls = 0;
  int verifyCalls = 0;
  AcceleratorChoice? lastChoice;

  @override
  bool get supportsGpuCache => true;

  @override
  Future<LoadedModelInfo> loadModel({
    required AcceleratorChoice choice,
    required bool useGpuCache,
    bool clearCacheFirst = false,
  }) async {
    loadCalls++;
    if (clearCacheFirst) clearCacheCalls++;
    lastChoice = choice;
    return LoadedModelInfo(
      requested: choice,
      activeBackends: choice == AcceleratorChoice.cpu ? 'CPU' : 'GPU',
      didFallback: false,
      isFullyAccelerated: true,
      gpuCacheActive: useGpuCache && choice != AcceleratorChoice.cpu,
      loadTimeMs: clearCacheFirst ? 95.0 : (loadCalls == 1 ? 88.0 : 14.2),
      executionLabel: 'fake',
      labelCount: 1000,
    );
  }

  @override
  Future<ClassificationResult> classifyImageBytes(
    Uint8List encodedBytes, {
    int topK = kDefaultTopK,
    double threshold = kDefaultThreshold,
  }) async {
    return const ClassificationResult(
      predictions: [
        ClassificationPrediction(index: 281, label: 'tabby', score: 0.72),
        ClassificationPrediction(
          index: 285,
          label: 'Egyptian cat',
          score: 0.18,
        ),
      ],
      preprocessMs: 1.8,
      inferenceMs: 3.4,
      postprocessMs: 0.2,
      sourceWidth: 640,
      sourceHeight: 480,
    );
  }

  @override
  Future<ClassificationResult> classifyCameraFrame(
    CameraFrame frame, {
    int topK = kDefaultTopK,
    double threshold = kDefaultThreshold,
  }) {
    return classifyImageBytes(frame.bytes, topK: topK, threshold: threshold);
  }

  @override
  Future<VerificationSummary> verifyAgainstCpu() async {
    verifyCalls++;
    return const VerificationSummary(
      agrees: true,
      maxAbsDeviation: 2.0e-5,
      outputRange: 1.0,
      relativeDeviation: 2.0e-5,
    );
  }

  @override
  Future<void> dispose() async {}
}

void main() {
  testWidgets(
    'classifies still image, tests cache/verify, and handles no camera',
    (tester) async {
      final runner = _FakeClassificationRunner();
      await tester.binding.setSurfaceSize(const Size(1200, 900));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        ClassificationApp(
          runner: runner,
          initialImageBytes: _kTinyPng,
          camerasLoader: () async => const [],
        ),
      );
      await tester.pumpAndSettle();

      expect(runner.loadCalls, 1);
      expect(find.text('tabby'), findsOneWidget);
      expect(find.text('72.0%'), findsOneWidget);
      expect(find.text('Cache: on'), findsOneWidget);

      await tester.tap(find.text('Reload'));
      await tester.pumpAndSettle();
      expect(runner.loadCalls, 2);
      expect(find.textContaining('prev 88.0 ms'), findsOneWidget);

      await tester.tap(find.text('Clear cache'));
      await tester.pumpAndSettle();
      expect(runner.clearCacheCalls, 1);

      await tester.tap(find.text('Verify vs CPU'));
      await tester.pumpAndSettle();
      expect(runner.verifyCalls, 1);
      expect(find.textContaining('Max diff:'), findsOneWidget);

      await tester.tap(find.text('CPU'));
      await tester.pumpAndSettle();
      expect(runner.lastChoice, AcceleratorChoice.cpu);
      expect(find.text('Cache: off'), findsOneWidget);

      await tester.tap(find.text('Live camera'));
      await tester.pumpAndSettle();
      expect(find.textContaining('No camera detected'), findsOneWidget);
    },
  );
}
