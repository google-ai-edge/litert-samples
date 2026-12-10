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
import 'package:flutter_test/flutter_test.dart';
import 'package:litert_image_segmentation/main.dart';
import 'package:litert_image_segmentation/segmentation_types.dart';

class _FakeRunner implements SegmentationRunner {
  int loadCalls = 0;
  int clearCacheCalls = 0;
  int verifyCalls = 0;
  AcceleratorChoice? lastChoice;
  bool? lastUseGpuCache;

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
    lastUseGpuCache = useGpuCache;
    return LoadedModelInfo(
      requested: choice,
      activeBackends: choice == AcceleratorChoice.cpu ? 'CPU' : 'GPU',
      didFallback: false,
      isFullyAccelerated: true,
      gpuCacheActive: useGpuCache && choice != AcceleratorChoice.cpu,
      loadTimeMs: clearCacheFirst ? 120.0 : (loadCalls == 1 ? 110.0 : 18.5),
      preprocessBackend: 'fake',
    );
  }

  @override
  Future<SegmentationResult> segment(Uint8List encodedImageBytes) async {
    final rgba = Uint8List.fromList(List<int>.filled(4 * 4 * 4, 255));
    return SegmentationResult(
      width: 4,
      height: 4,
      originalWidth: 8,
      originalHeight: 8,
      originalRgba: rgba,
      maskRgba: rgba,
      overlayRgba: rgba,
      blurredBgRgba: rgba,
      classFractions: const [0.5, 0.1, 0.05, 0.15, 0.2, 0.0],
      preprocessMs: 1.2,
      inferenceMs: 4.5,
      postprocessMs: 0.8,
    );
  }

  @override
  Future<VerificationSummary> verifyAgainstCpu() async {
    verifyCalls++;
    return const VerificationSummary(
      agrees: true,
      maxAbsDeviation: 1.5e-5,
      outputRange: 1.0,
      relativeDeviation: 1.5e-5,
    );
  }

  @override
  void dispose() {}
}

/// Pumps real async engine work (`ui.decodeImageFromPixels`) until the
/// [CircularProgressIndicator] disappears.
Future<void> _waitUntilIdle(WidgetTester tester) async {
  for (var i = 0; i < 40; i++) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 20)),
    );
    await tester.pump();
    if (find.byType(CircularProgressIndicator).evaluate().isEmpty) {
      return;
    }
  }
  fail('Timed out waiting for async segmentation task to finish.');
}

void main() {
  testWidgets('loads sample, switches backend, reloads cache, and verifies', (
    tester,
  ) async {
    final runner = _FakeRunner();
    await tester.binding.setSurfaceSize(const Size(1200, 900));
    addTearDown(() => tester.binding.setSurfaceSize(null));

    await tester.pumpWidget(
      SegmentationApp(runner: runner, initialImageBytes: Uint8List(4)),
    );
    await _waitUntilIdle(tester);

    expect(runner.loadCalls, 1);
    expect(find.text('LiteRT Image Segmentation'), findsOneWidget);
    expect(find.text('Cache: on'), findsOneWidget);
    expect(find.text('Background'), findsOneWidget);
    expect(find.text('50.0%'), findsOneWidget);

    await tester.tap(find.text('Mask'));
    await tester.pump();

    await tester.tap(find.text('Reload'));
    await tester.pump();
    await _waitUntilIdle(tester);
    expect(runner.loadCalls, 2);
    expect(find.textContaining('prev 110.0 ms'), findsOneWidget);

    await tester.tap(find.text('Clear cache'));
    await tester.pump();
    await _waitUntilIdle(tester);
    expect(runner.clearCacheCalls, 1);

    await tester.tap(find.text('Verify vs CPU'));
    await tester.pump();
    await _waitUntilIdle(tester);
    expect(runner.verifyCalls, 1);
    expect(find.textContaining('Max diff:'), findsOneWidget);

    await tester.tap(find.text('CPU'));
    await tester.pump();
    await _waitUntilIdle(tester);
    expect(runner.lastChoice, AcceleratorChoice.cpu);
    expect(find.text('Cache: off'), findsOneWidget);
  });
}
