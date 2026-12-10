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
import 'dart:io';
import 'dart:isolate';

import 'package:flutter/services.dart';
import 'package:flutter_litert/flutter_litert.dart';
import 'package:path_provider/path_provider.dart';

import 'classification_postprocess.dart';
import 'classification_types.dart';
import 'frame_preprocessor_native.dart';

/// Creates the native isolate-backed [ClassificationRunner].
ClassificationRunner createClassificationRunner() => NativeIsolateClassifier();

/// Runs OpenCV preprocessing and `CompiledModel` inference on a dedicated
/// background [Isolate], transferring camera frames with
/// [cameraFrameRpcFields] (`TransferableTypedData`).
class NativeIsolateClassifier implements ClassificationRunner {
  Isolate? _isolate;
  SendPort? _workerPort;
  Future<SendPort>? _workerStarting;
  Completer<SendPort>? _workerReady;
  Future<LiteRtRuntimeStatus>? _runtimeInit;
  ReceivePort? _responses;
  StreamSubscription<Object?>? _responseSub;
  final Map<int, Completer<Map<String, Object?>>> _pending = {};
  int _nextId = 1;
  bool _disposed = false;

  Uint8List? _modelBytes;
  List<String>? _labels;

  @override
  bool get supportsGpuCache => true;

  Future<SendPort> _ensureWorker() {
    final existing = _workerPort;
    if (existing != null) return Future.value(existing);
    if (_disposed) {
      return Future.error(StateError('Classifier has already been disposed.'));
    }
    // Concurrent callers share one worker start; a failed start is retried.
    return _workerStarting ??= _startWorker().catchError((
      Object error,
      StackTrace stack,
    ) {
      _workerStarting = null;
      Error.throwWithStackTrace(error, stack);
    });
  }

  Future<SendPort> _startWorker() async {
    final ready = Completer<SendPort>();
    // dispose() can fail this before anyone awaits it.
    ready.future.ignore();
    _workerReady = ready;
    final responses = ReceivePort();
    _responses = responses;
    _responseSub = responses.listen((Object? message) {
      if (!ready.isCompleted && message is SendPort) {
        ready.complete(message);
        return;
      }
      if (message is Map<Object?, Object?>) {
        final typed = message.cast<String, Object?>();
        final id = typed['id'] as int?;
        if (id == null) return;
        final completer = _pending.remove(id);
        if (completer == null || completer.isCompleted) return;
        final error = typed['error'] as String?;
        if (error != null) {
          completer.completeError(_WorkerError(error));
        } else {
          completer.complete(typed);
        }
      }
    });

    final isolate = await Isolate.spawn(
      _workerMain,
      responses.sendPort,
      debugName: 'litert_classifier_worker',
    );
    if (_disposed) {
      // dispose() ran while the isolate was spawning.
      isolate.kill(priority: Isolate.immediate);
      throw StateError('Classifier disposed.');
    }
    _isolate = isolate;
    final port = await ready.future;
    _workerPort = port;
    return port;
  }

  /// Initializes the Google Play services LiteRT runtime when the Android app
  /// is built with `flutterLitert.runtime=playServices` or `auto`. It must run
  /// on the main isolate before the worker creates a `CompiledModel`; with the
  /// default bundled runtime, and off Android, it returns immediately.
  Future<void> _ensureRuntime() async {
    final pending = _runtimeInit ??= initializeAndroidRuntime(enableGpu: true);
    final LiteRtRuntimeStatus status;
    try {
      status = await pending;
    } on Object {
      // Let the next load retry, as flutter_litert documents.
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

  Future<Map<String, Object?>> _rpc(Map<String, Object?> payload) async {
    final port = await _ensureWorker();
    final id = _nextId++;
    final completer = Completer<Map<String, Object?>>();
    _pending[id] = completer;
    port.send(<String, Object?>{'id': id, ...payload});
    return completer.future;
  }

  Future<({Uint8List modelBytes, List<String> labels})> _loadAssets() async {
    final cachedBytes = _modelBytes;
    final cachedLabels = _labels;
    if (cachedBytes != null && cachedLabels != null) {
      return (modelBytes: cachedBytes, labels: cachedLabels);
    }
    try {
      final data = await rootBundle.load(kModelAssetPath);
      final bytes = data.buffer.asUint8List(
        data.offsetInBytes,
        data.lengthInBytes,
      );
      final rawLabels = await rootBundle.loadString(kLabelsAssetPath);
      final labels = parseLabels(rawLabels);
      _modelBytes = bytes;
      _labels = labels;
      return (modelBytes: bytes, labels: labels);
    } on Object catch (error) {
      throw StateError(
        'Missing $kModelAssetPath or $kLabelsAssetPath. '
        'Run `sh tool/fetch_models.sh` first. ($error)',
      );
    }
  }

  Future<String> _resolveGpuCacheDir({required bool clearFirst}) async {
    final root = await getApplicationCacheDirectory();
    final dir = Directory(
      '${root.path}${Platform.pathSeparator}litert_classifier_gpu_cache',
    );
    if (clearFirst && dir.existsSync()) {
      await dir.delete(recursive: true);
    }
    if (!dir.existsSync()) {
      await dir.create(recursive: true);
    }
    return dir.absolute.path;
  }

  @override
  Future<LoadedModelInfo> loadModel({
    required AcceleratorChoice choice,
    required bool useGpuCache,
    bool clearCacheFirst = false,
  }) async {
    final (:modelBytes, :labels) = await _loadAssets();
    await _ensureRuntime();
    String? cacheDir;
    final wantsGpu =
        choice == AcceleratorChoice.auto || choice == AcceleratorChoice.gpu;
    if (wantsGpu && useGpuCache) {
      cacheDir = await _resolveGpuCacheDir(clearFirst: clearCacheFirst);
    } else if (clearCacheFirst) {
      await _resolveGpuCacheDir(clearFirst: true);
    }

    final response = await _rpc({
      'op': 'load',
      'modelBytes': TransferableTypedData.fromList([modelBytes]),
      'labels': labels,
      'choice': choice.index,
      'cacheDir': cacheDir,
    });

    return LoadedModelInfo(
      requested: choice,
      activeBackends: response['activeBackends']! as String,
      didFallback: response['didFallback']! as bool,
      isFullyAccelerated: response['isFullyAccelerated']! as bool,
      gpuCacheActive: response['gpuCacheActive']! as bool,
      loadTimeMs: (response['loadTimeMs']! as num).toDouble(),
      executionLabel: 'opencv_dart + isolate',
      labelCount: labels.length,
    );
  }

  @override
  Future<ClassificationResult> classifyImageBytes(
    Uint8List encodedBytes, {
    int topK = kDefaultTopK,
    double threshold = kDefaultThreshold,
  }) async {
    final response = await _rpc({
      'op': 'classifyImage',
      'bytes': TransferableTypedData.fromList([encodedBytes]),
      'topK': topK,
      'threshold': threshold,
    });
    return _decodeResult(response);
  }

  @override
  Future<ClassificationResult> classifyCameraFrame(
    CameraFrame frame, {
    int topK = kDefaultTopK,
    double threshold = kDefaultThreshold,
  }) async {
    final fields = cameraFrameRpcFields(frame, {
      'op': 'classifyFrame',
      'topK': topK,
      'threshold': threshold,
    });
    final response = await _rpc(fields.cast<String, Object?>());
    return _decodeResult(response);
  }

  @override
  Future<VerificationSummary> verifyAgainstCpu() async {
    final response = await _rpc({'op': 'verify'});
    return VerificationSummary(
      agrees: response['agrees']! as bool,
      maxAbsDeviation: (response['maxAbsDeviation']! as num).toDouble(),
      outputRange: (response['outputRange']! as num).toDouble(),
      relativeDeviation: (response['relativeDeviation']! as num).toDouble(),
      note: response['note'] as String?,
    );
  }

  @override
  Future<void> dispose() async {
    if (_disposed) return;
    _disposed = true;
    final port = _workerPort;
    _workerPort = null;
    if (port != null) {
      port.send(const <String, Object?>{'op': 'dispose'});
    }
    final ready = _workerReady;
    if (ready != null && !ready.isCompleted) {
      ready.completeError(StateError('Classifier disposed.'));
    }
    for (final completer in _pending.values) {
      if (!completer.isCompleted) {
        completer.completeError(StateError('Classifier disposed.'));
      }
    }
    _pending.clear();
    await _responseSub?.cancel();
    _responseSub = null;
    _responses?.close();
    _responses = null;
    _isolate?.kill(priority: Isolate.beforeNextEvent);
    _isolate = null;
  }

  ClassificationResult _decodeResult(Map<String, Object?> response) {
    final rawPreds = response['predictions']! as List<Object?>;
    final predictions = <ClassificationPrediction>[
      for (final item in rawPreds)
        _decodePrediction((item! as Map<Object?, Object?>).cast()),
    ];
    return ClassificationResult(
      predictions: predictions,
      preprocessMs: (response['preprocessMs']! as num).toDouble(),
      inferenceMs: (response['inferenceMs']! as num).toDouble(),
      postprocessMs: (response['postprocessMs']! as num).toDouble(),
      sourceWidth: response['sourceWidth']! as int,
      sourceHeight: response['sourceHeight']! as int,
    );
  }

  ClassificationPrediction _decodePrediction(Map<String, Object?> map) {
    return ClassificationPrediction(
      index: map['index']! as int,
      label: map['label']! as String,
      score: (map['score']! as num).toDouble(),
    );
  }
}

@pragma('vm:entry-point')
Future<void> _workerMain(SendPort mainPort) async {
  final inbox = ReceivePort();
  mainPort.send(inbox.sendPort);

  CompiledModel? model;
  Uint8List? modelBytes;
  var labels = const <String>[];

  await for (final Object? rawMessage in inbox) {
    if (rawMessage is! Map<Object?, Object?>) continue;
    final message = rawMessage.cast<String, Object?>();
    final op = message['op'] as String?;
    final id = message['id'] as int?;

    if (op == 'dispose') {
      model?.close();
      model = null;
      inbox.close();
      break;
    }

    try {
      switch (op) {
        case 'load':
          final transferred = message['modelBytes']! as TransferableTypedData;
          final loadedBytes = transferred.materialize().asUint8List();
          final loadedLabels = (message['labels']! as List<Object?>)
              .cast<String>();
          final choice = AcceleratorChoice.values[message['choice']! as int];
          final cacheDir = message['cacheDir'] as String?;

          final gpuCache = cacheDir != null
              ? GpuCompilationCache(directory: cacheDir, key: kGpuCacheKey)
              : null;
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

          // Compile and run synchronously on this worker isolate so every
          // native call stays on one thread (safe on thread-affine Android GPU
          // drivers) without spawning a second helper isolate.
          final watch = Stopwatch()..start();
          final compiled = CompiledModel.fromBufferWithConfig(
            loadedBytes,
            config: config,
          );
          watch.stop();
          // Swap only after the new model compiled, so a failed load (for
          // example a strict GPU request without a GPU) keeps the previous
          // model working.
          model?.close();
          model = compiled;
          modelBytes = loadedBytes;
          labels = loadedLabels;

          final names =
              compiled.accelerators.map((a) => a.name.toUpperCase()).toList()
                ..sort();
          mainPort.send(<String, Object?>{
            'id': id,
            'activeBackends': names.join(' + '),
            'didFallback': compiled.didFallback,
            'isFullyAccelerated': compiled.isFullyAccelerated,
            'gpuCacheActive':
                gpuCache != null &&
                compiled.accelerators.contains(Accelerator.gpu),
            'loadTimeMs': watch.elapsedMicroseconds / 1000.0,
          });

        case 'classifyImage':
          final active = model;
          if (active == null) {
            throw StateError('Call loadModel() before classifyImageBytes().');
          }
          final encoded = (message['bytes']! as TransferableTypedData)
              .materialize()
              .asUint8List();
          final topK = message['topK']! as int;
          final threshold = (message['threshold']! as num).toDouble();

          final preWatch = Stopwatch()..start();
          final (:tensor, :width, :height) = await prepareEncodedImage(encoded);
          preWatch.stop();

          final inferWatch = Stopwatch()..start();
          final outputs = active.run([tensor]);
          inferWatch.stop();

          final postWatch = Stopwatch()..start();
          final preds = topKPredictions(
            outputs.first,
            labels,
            topK: topK,
            threshold: threshold,
          );
          postWatch.stop();

          mainPort.send(
            _encodeResult(
              id: id,
              preds: preds,
              preprocessMs: preWatch.elapsedMicroseconds / 1000.0,
              inferenceMs: inferWatch.elapsedMicroseconds / 1000.0,
              postprocessMs: postWatch.elapsedMicroseconds / 1000.0,
              sourceWidth: width,
              sourceHeight: height,
            ),
          );

        case 'classifyFrame':
          final active = model;
          if (active == null) {
            throw StateError('Call loadModel() before classifyCameraFrame().');
          }
          final rawBytes = (message['bytes']! as TransferableTypedData)
              .materialize()
              .asUint8List();
          final frame = cameraFrameFromRpcMessage(message, rawBytes);
          final topK = message['topK']! as int;
          final threshold = (message['threshold']! as num).toDouble();

          final preWatch = Stopwatch()..start();
          final tensor = prepareCameraFrameTensor(frame);
          preWatch.stop();

          final inferWatch = Stopwatch()..start();
          final outputs = active.run([tensor]);
          inferWatch.stop();

          final postWatch = Stopwatch()..start();
          final preds = topKPredictions(
            outputs.first,
            labels,
            topK: topK,
            threshold: threshold,
          );
          postWatch.stop();

          mainPort.send(
            _encodeResult(
              id: id,
              preds: preds,
              preprocessMs: preWatch.elapsedMicroseconds / 1000.0,
              inferenceMs: inferWatch.elapsedMicroseconds / 1000.0,
              postprocessMs: postWatch.elapsedMicroseconds / 1000.0,
              sourceWidth: frame.visibleWidth,
              sourceHeight: frame.visibleHeight,
            ),
          );

        case 'verify':
          final active = model;
          final bytes = modelBytes;
          if (active == null || bytes == null) {
            throw StateError('Load a model before running verification.');
          }
          if (active.accelerators.length == 1 &&
              active.accelerators.contains(Accelerator.cpu)) {
            mainPort.send(<String, Object?>{
              'id': id,
              'agrees': true,
              'maxAbsDeviation': 0.0,
              'outputRange': 0.0,
              'relativeDeviation': 0.0,
              'note': 'Active backend is already CPU.',
            });
            continue;
          }
          final ramp = buildVerificationRamp(
            kModelInputSize * kModelInputSize * 3,
          );
          final actual = active.run([ramp]);
          final cpuModel = CompiledModel.fromBufferWithConfig(
            bytes,
            config: const CompiledModelConfig.cpu(precision: Precision.fp32),
          );
          try {
            final ref = cpuModel.run([ramp]);
            final summary = compareOutputs(actual.first, ref.first);
            mainPort.send(<String, Object?>{
              'id': id,
              'agrees': summary.agrees,
              'maxAbsDeviation': summary.maxAbsDeviation,
              'outputRange': summary.outputRange,
              'relativeDeviation': summary.relativeDeviation,
              'note': summary.note,
            });
          } finally {
            cpuModel.close();
          }

        default:
          throw StateError('Unknown worker op: $op');
      }
    } on Object catch (error) {
      mainPort.send(<String, Object?>{'id': id, 'error': error.toString()});
    }
  }
}

Map<String, Object?> _encodeResult({
  required int? id,
  required List<ClassificationPrediction> preds,
  required double preprocessMs,
  required double inferenceMs,
  required double postprocessMs,
  required int sourceWidth,
  required int sourceHeight,
}) {
  return <String, Object?>{
    'id': id,
    'predictions': [
      for (final p in preds)
        <String, Object?>{'index': p.index, 'label': p.label, 'score': p.score},
    ],
    'preprocessMs': preprocessMs,
    'inferenceMs': inferenceMs,
    'postprocessMs': postprocessMs,
    'sourceWidth': sourceWidth,
    'sourceHeight': sourceHeight,
  };
}

/// An error the worker isolate reported, shown with its original message
/// instead of being wrapped again (`Bad state: Bad state: ...`).
class _WorkerError implements Exception {
  const _WorkerError(this.message);

  final String message;

  @override
  String toString() => message;
}
