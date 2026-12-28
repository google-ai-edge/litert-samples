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

import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter_litert/flutter_litert.dart';

import 'classification_postprocess.dart';
import 'classification_types.dart';
import 'frame_preprocessor_web.dart';

/// Creates the web main-isolate async [ClassificationRunner].
ClassificationRunner createClassificationRunner() => WebAsyncClassifier();

/// Runs LiteRT.js (`CompiledModel` async API) on Flutter Web without
/// `dart:io`, `dart:isolate`, or `opencv_dart`.
class WebAsyncClassifier implements ClassificationRunner {
  CompiledModel? _model;
  Uint8List? _modelBytes;
  List<String> _labels = const [];

  /// Calls still using the model. On web everything shares the main isolate,
  /// so a camera frame can still be inside `runAsync` when [loadModel] or
  /// [dispose] wants to close the model; those wait for these first.
  final Set<Future<void>> _inFlight = {};

  Future<T> _track<T>(Future<T> Function() body) {
    final future = body();
    final done = future.then<void>((_) {}, onError: (Object _) {});
    _inFlight.add(done);
    unawaited(done.whenComplete(() => _inFlight.remove(done)));
    return future;
  }

  Future<void> _drainInFlight() async {
    while (_inFlight.isNotEmpty) {
      await Future.wait(_inFlight.toList());
    }
  }

  @override
  bool get supportsGpuCache => false;

  Future<void> _ensureAssets() async {
    if (_modelBytes != null && _labels.isNotEmpty) return;
    try {
      final data = await rootBundle.load(kModelAssetPath);
      _modelBytes = data.buffer.asUint8List(
        data.offsetInBytes,
        data.lengthInBytes,
      );
      final rawLabels = await rootBundle.loadString(kLabelsAssetPath);
      _labels = parseLabels(rawLabels);
    } on Object catch (error) {
      throw StateError(
        'Missing $kModelAssetPath or $kLabelsAssetPath. '
        'Run `sh tool/fetch_models.sh` first. ($error)',
      );
    }
  }

  @override
  Future<LoadedModelInfo> loadModel({
    required AcceleratorChoice choice,
    required bool useGpuCache,
    bool clearCacheFirst = false,
  }) async {
    await _ensureAssets();

    final config = switch (choice) {
      AcceleratorChoice.auto => const CompiledModelConfig.auto(
        precision: Precision.fp32,
      ),
      AcceleratorChoice.gpu => const CompiledModelConfig.gpu(
        precision: Precision.fp32,
      ),
      AcceleratorChoice.cpu => const CompiledModelConfig.cpu(
        precision: Precision.fp32,
      ),
    };

    final watch = Stopwatch()..start();
    final compiled = await CompiledModel.fromBufferWithConfigAsync(
      _modelBytes!,
      config: config,
    );
    watch.stop();
    // Swap only after the new model compiled, so a failed load (for example a
    // strict WebGPU request without WebGPU) keeps the previous model working.
    // Runs already started on the old model finish before it is closed.
    final previous = _model;
    _model = compiled;
    await _drainInFlight();
    previous?.close();

    final names =
        compiled.accelerators
            .map((a) => a == Accelerator.gpu ? 'WebGPU' : 'WASM')
            .toList()
          ..sort();

    return LoadedModelInfo(
      requested: choice,
      activeBackends: names.join(' + '),
      didFallback: compiled.didFallback,
      isFullyAccelerated: compiled.isFullyAccelerated,
      gpuCacheActive: false,
      loadTimeMs: watch.elapsedMicroseconds / 1000.0,
      executionLabel: 'dart:ui + LiteRT.js (web)',
      labelCount: _labels.length,
    );
  }

  @override
  Future<ClassificationResult> classifyImageBytes(
    Uint8List encodedBytes, {
    int topK = kDefaultTopK,
    double threshold = kDefaultThreshold,
  }) => _track(
    () => _classifyImageBytes(encodedBytes, topK: topK, threshold: threshold),
  );

  Future<ClassificationResult> _classifyImageBytes(
    Uint8List encodedBytes, {
    required int topK,
    required double threshold,
  }) async {
    final model = _model;
    if (model == null) {
      throw StateError('Call loadModel() before classifyImageBytes().');
    }

    final preWatch = Stopwatch()..start();
    final (:tensor, :width, :height) = await prepareEncodedImage(encodedBytes);
    preWatch.stop();

    final inferWatch = Stopwatch()..start();
    final outputs = await model.runAsync([tensor]);
    inferWatch.stop();

    final postWatch = Stopwatch()..start();
    final preds = topKPredictions(
      outputs.first,
      _labels,
      topK: topK,
      threshold: threshold,
    );
    postWatch.stop();

    return ClassificationResult(
      predictions: preds,
      preprocessMs: preWatch.elapsedMicroseconds / 1000.0,
      inferenceMs: inferWatch.elapsedMicroseconds / 1000.0,
      postprocessMs: postWatch.elapsedMicroseconds / 1000.0,
      sourceWidth: width,
      sourceHeight: height,
    );
  }

  @override
  Future<ClassificationResult> classifyCameraFrame(
    CameraFrame frame, {
    int topK = kDefaultTopK,
    double threshold = kDefaultThreshold,
  }) => _track(
    () => _classifyCameraFrame(frame, topK: topK, threshold: threshold),
  );

  Future<ClassificationResult> _classifyCameraFrame(
    CameraFrame frame, {
    required int topK,
    required double threshold,
  }) async {
    final model = _model;
    if (model == null) {
      throw StateError('Call loadModel() before classifyCameraFrame().');
    }

    final preWatch = Stopwatch()..start();
    final tensor = prepareCameraFrameTensor(frame);
    preWatch.stop();

    final inferWatch = Stopwatch()..start();
    final outputs = await model.runAsync([tensor]);
    inferWatch.stop();

    final postWatch = Stopwatch()..start();
    final preds = topKPredictions(
      outputs.first,
      _labels,
      topK: topK,
      threshold: threshold,
    );
    postWatch.stop();

    return ClassificationResult(
      predictions: preds,
      preprocessMs: preWatch.elapsedMicroseconds / 1000.0,
      inferenceMs: inferWatch.elapsedMicroseconds / 1000.0,
      postprocessMs: postWatch.elapsedMicroseconds / 1000.0,
      sourceWidth: frame.visibleWidth,
      sourceHeight: frame.visibleHeight,
    );
  }

  @override
  Future<VerificationSummary> verifyAgainstCpu() => _track(_verifyAgainstCpu);

  Future<VerificationSummary> _verifyAgainstCpu() async {
    final model = _model;
    final bytes = _modelBytes;
    if (model == null || bytes == null) {
      throw StateError('Load a model before running verification.');
    }
    if (model.accelerators.length == 1 &&
        model.accelerators.contains(Accelerator.cpu)) {
      return const VerificationSummary(
        agrees: true,
        maxAbsDeviation: 0,
        outputRange: 0,
        relativeDeviation: 0,
        note: 'Active backend is already WASM.',
      );
    }

    final ramp = buildVerificationRamp(kModelInputSize * kModelInputSize * 3);
    final actual = await model.runAsync([ramp]);
    final cpuModel = await CompiledModel.fromBufferWithConfigAsync(
      bytes,
      config: const CompiledModelConfig.cpu(precision: Precision.fp32),
    );
    try {
      final ref = await cpuModel.runAsync([ramp]);
      return compareOutputs(actual.first, ref.first);
    } finally {
      cpuModel.close();
    }
  }

  @override
  Future<void> dispose() async {
    final model = _model;
    _model = null;
    await _drainInFlight();
    model?.close();
  }
}
