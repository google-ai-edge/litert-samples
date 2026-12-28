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
import 'dart:typed_data';

import 'package:flutter/foundation.dart'
    show TargetPlatform, compute, defaultTargetPlatform, kIsWeb;
import 'package:flutter/services.dart';
import 'package:flutter_litert/flutter_litert.dart';

import 'image_codec.dart';
import 'mask_postprocess.dart';
import 'platform_support.dart';
import 'segmentation_types.dart';

/// Cross-platform `CompiledModel` runner for `selfie_multiclass.tflite`.
///
/// Uses the async `CompiledModel` factories and `runAsync` so the same code
/// path runs on Android, iOS, macOS, Windows, Linux, and Web. The one
/// exception is a GPU model on Android, where `flutter_litert` documents
/// `runAsync` as unvalidated (some GL/CL drivers are thread-affine) and
/// recommends the synchronous `run`.
class LiteRtSegmenter implements SegmentationRunner {
  Uint8List? _modelBytes;
  CompiledModel? _model;
  Float32List? _lastInput;
  Future<LiteRtRuntimeStatus>? _runtimeInit;
  bool _disposed = false;

  /// `runAsync` calls still in flight; a model is closed only after these
  /// settle, because `CompiledModel.close()` throws while a dispatch runs.
  final List<Future<void>> _inFlight = [];

  @override
  bool get supportsGpuCache => kPlatformSupportsGpuCache;

  /// Initializes the Google Play services LiteRT runtime when the Android app
  /// is built with `flutterLitert.runtime=playServices` or `auto`. Must run on
  /// the main isolate before creating a `CompiledModel`; with the default
  /// bundled runtime, and off Android, it returns immediately.
  Future<void> _ensureRuntime() async {
    final pending = _runtimeInit ??= initializeAndroidRuntime(enableGpu: true);
    final LiteRtRuntimeStatus status;
    try {
      status = await pending;
    } on Object {
      // Allow the next load to retry, as flutter_litert documents.
      _runtimeInit = null;
      rethrow;
    }
    if (!status.compiledModelReady) {
      _runtimeInit = null;
      throw StateError(
        'LiteRT runtime unavailable: ${status.compiledModelError ?? status}',
      );
    }
  }

  Future<Uint8List> _loadModelBytes() async {
    final cached = _modelBytes;
    if (cached != null) return cached;
    try {
      final data = await rootBundle.load(kModelAssetPath);
      final bytes = data.buffer.asUint8List(
        data.offsetInBytes,
        data.lengthInBytes,
      );
      _modelBytes = bytes;
      return bytes;
    } on Object catch (error) {
      throw StateError(
        'Missing $kModelAssetPath. Run `sh tool/fetch_models.sh` first. '
        '($error)',
      );
    }
  }

  /// True when [model] should use the synchronous `run` (Android GPU).
  static bool _useSyncRun(CompiledModel model) =>
      !kIsWeb &&
      defaultTargetPlatform == TargetPlatform.android &&
      model.accelerators.contains(Accelerator.gpu);

  Future<List<Float32List>> _run(
    CompiledModel model,
    List<Float32List> inputs,
  ) async {
    if (_useSyncRun(model)) {
      return model.run(inputs);
    }
    final future = model.runAsync(inputs);
    final settled = future.then<void>((_) {}, onError: (Object _) {});
    _inFlight.add(settled);
    try {
      return await future;
    } finally {
      _inFlight.remove(settled);
    }
  }

  /// Closes [model] now, or once every in-flight `runAsync` has settled.
  void _closeWhenIdle(CompiledModel model) {
    if (_inFlight.isEmpty) {
      model.close();
      return;
    }
    unawaited(Future.wait(List.of(_inFlight)).whenComplete(model.close));
  }

  @override
  Future<LoadedModelInfo> loadModel({
    required AcceleratorChoice choice,
    required bool useGpuCache,
    bool clearCacheFirst = false,
  }) async {
    await _ensureRuntime();
    final bytes = await _loadModelBytes();

    GpuCompilationCache? gpuCache;
    final wantsGpu =
        choice == AcceleratorChoice.auto || choice == AcceleratorChoice.gpu;
    if (wantsGpu && useGpuCache && kPlatformSupportsGpuCache) {
      final cacheDir = await resolveGpuCacheDirectory(
        clearFirst: clearCacheFirst,
      );
      if (cacheDir != null) {
        gpuCache = GpuCompilationCache(directory: cacheDir, key: kGpuCacheKey);
      }
    } else if (clearCacheFirst && kPlatformSupportsGpuCache) {
      await resolveGpuCacheDirectory(clearFirst: true);
    }

    // Explicit fp32 keeps precision identical across native and WebGPU.
    final config = switch (choice) {
      AcceleratorChoice.auto => CompiledModelConfig.auto(
        precision: Precision.fp32,
        gpuCache: gpuCache,
      ),
      AcceleratorChoice.gpu => CompiledModelConfig.gpu(
        precision: Precision.fp32,
        gpuCache: gpuCache,
      ),
      AcceleratorChoice.cpu => const CompiledModelConfig.cpu(
        precision: Precision.fp32,
      ),
    };

    // Compile the new model before touching the current one: if this throws
    // (for example strict GPU on a machine without one), the previous model
    // stays loaded and usable.
    final watch = Stopwatch()..start();
    final compiled = await CompiledModel.fromBufferWithConfigAsync(
      bytes,
      config: config,
    );
    watch.stop();
    if (_disposed) {
      compiled.close();
      throw StateError('The segmenter was disposed while loading.');
    }
    final previous = _model;
    _model = compiled;
    if (previous != null) {
      _closeWhenIdle(previous);
    }

    final resolvedNames = compiled.accelerators.map((acc) {
      if (kIsWeb) {
        return acc == Accelerator.gpu ? 'WebGPU' : 'WASM';
      }
      return acc.name.toUpperCase();
    }).toList()..sort();

    return LoadedModelInfo(
      requested: choice,
      activeBackends: resolvedNames.join(' + '),
      didFallback: compiled.didFallback,
      isFullyAccelerated: compiled.isFullyAccelerated,
      gpuCacheActive:
          gpuCache != null && compiled.accelerators.contains(Accelerator.gpu),
      loadTimeMs: watch.elapsedMicroseconds / 1000.0,
      preprocessBackend: kPreprocessBackendLabel,
    );
  }

  @override
  Future<SegmentationResult> segment(Uint8List encodedImageBytes) async {
    final model = _model;
    if (model == null) {
      throw StateError('Call loadModel() before segment().');
    }

    final preWatch = Stopwatch()..start();
    final prepared = await prepareImage(
      encodedImageBytes,
      targetSize: kModelInputSize,
    );
    preWatch.stop();

    final inferWatch = Stopwatch()..start();
    final outputs = await _run(model, [prepared.inputTensor]);
    inferWatch.stop();

    if (outputs.isEmpty) {
      throw StateError('Model returned no output tensors.');
    }
    _lastInput = prepared.inputTensor;

    // Argmax and compositing run in a background isolate on native
    // (compute() runs inline on the web, which has no isolates for this).
    final postWatch = Stopwatch()..start();
    final post = await compute(postprocessSegmentation, (
      scores: outputs.first,
      rgba: prepared.rgba256,
      blurredRgba: prepared.blurredRgba256,
    ));
    postWatch.stop();

    return SegmentationResult(
      width: kModelInputSize,
      height: kModelInputSize,
      originalWidth: prepared.originalWidth,
      originalHeight: prepared.originalHeight,
      originalRgba: prepared.rgba256,
      maskRgba: post.maskRgba,
      overlayRgba: post.overlayRgba,
      blurredBgRgba: post.blurredBgRgba,
      classFractions: post.fractions,
      preprocessMs: preWatch.elapsedMicroseconds / 1000.0,
      inferenceMs: inferWatch.elapsedMicroseconds / 1000.0,
      postprocessMs: postWatch.elapsedMicroseconds / 1000.0,
    );
  }

  @override
  Future<VerificationSummary> verifyAgainstCpu() async {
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
        note: 'Active backend is already CPU/WASM.',
      );
    }

    // Compare on the image the user is looking at, so class agreement
    // reflects the visible mask; fall back to a deterministic ramp.
    final input =
        _lastInput ??
        buildVerificationRamp(kModelInputSize * kModelInputSize * 3);
    final actualOutputs = await _run(model, [input]);
    final cpuModel = await CompiledModel.fromBufferWithConfigAsync(
      bytes,
      config: const CompiledModelConfig.cpu(precision: Precision.fp32),
    );
    try {
      final refOutputs = await cpuModel.runAsync([input]);
      return await compute(compareOutputPair, (
        actual: actualOutputs.first,
        reference: refOutputs.first,
      ));
    } finally {
      cpuModel.close();
    }
  }

  @override
  void dispose() {
    _disposed = true;
    final model = _model;
    _model = null;
    _lastInput = null;
    if (model != null) {
      _closeWhenIdle(model);
    }
  }
}
