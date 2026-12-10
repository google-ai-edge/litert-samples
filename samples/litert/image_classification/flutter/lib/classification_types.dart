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

import 'package:flutter_litert/flutter_litert.dart' show CameraFrame;

/// Bundled model path populated by `sh tool/fetch_models.sh`.
const String kModelAssetPath = 'assets/models/efficientnet_lite0.tflite';

/// Embedded ImageNet labels extracted by `sh tool/fetch_models.sh`.
const String kLabelsAssetPath = 'assets/models/labels.txt';

/// Bundled still image (COCO 2017 val 000000039769, reused from repo).
const String kSampleImageAssetPath = 'assets/sample_cats.jpg';

/// Input resolution for `efficientnet_lite0.tflite`.
const int kModelInputSize = 224;

/// Number of top predictions displayed by default.
const int kDefaultTopK = 5;

/// Default minimum confidence threshold.
const double kDefaultThreshold = 0.05;

/// Stable key for `GpuCompilationCache` (bump if replacing the model).
const String kGpuCacheKey = 'efficientnet_lite0_6c7ab0a6';

/// Default relative deviation tolerance (1% of output range) for backend check.
const double kVerificationTolerance = 0.01;

/// Requested accelerator policy in the UI.
enum AcceleratorChoice {
  auto('Auto'),
  gpu('GPU'),
  cpu('CPU');

  const AcceleratorChoice(this.label);
  final String label;
}

/// Active input source shown in the main panel.
enum InputSourceMode {
  still('Still image'),
  camera('Live camera');

  const InputSourceMode(this.label);
  final String label;
}

/// One ranked ImageNet prediction.
class ClassificationPrediction {
  const ClassificationPrediction({
    required this.index,
    required this.label,
    required this.score,
  });

  final int index;
  final String label;
  final double score;
}

/// Metadata returned when a model finishes loading/compiling.
class LoadedModelInfo {
  const LoadedModelInfo({
    required this.requested,
    required this.activeBackends,
    required this.didFallback,
    required this.isFullyAccelerated,
    required this.gpuCacheActive,
    required this.loadTimeMs,
    required this.executionLabel,
    required this.labelCount,
  });

  final AcceleratorChoice requested;
  final String activeBackends;
  final bool didFallback;
  final bool isFullyAccelerated;
  final bool gpuCacheActive;
  final double loadTimeMs;
  final String executionLabel;
  final int labelCount;
}

/// Numerical agreement check between the active backend and CPU reference.
class VerificationSummary {
  const VerificationSummary({
    required this.agrees,
    required this.maxAbsDeviation,
    required this.outputRange,
    required this.relativeDeviation,
    this.note,
  });

  final bool agrees;
  final double maxAbsDeviation;
  final double outputRange;
  final double relativeDeviation;
  final String? note;
}

/// Predictions and stage timings for one frame or still image.
class ClassificationResult {
  const ClassificationResult({
    required this.predictions,
    required this.preprocessMs,
    required this.inferenceMs,
    required this.postprocessMs,
    required this.sourceWidth,
    required this.sourceHeight,
  });

  final List<ClassificationPrediction> predictions;
  final double preprocessMs;
  final double inferenceMs;
  final double postprocessMs;
  final int sourceWidth;
  final int sourceHeight;

  double get totalMs => preprocessMs + inferenceMs + postprocessMs;
}

/// Interface used by the UI so widget tests run without native runtimes.
abstract class ClassificationRunner {
  bool get supportsGpuCache;

  Future<LoadedModelInfo> loadModel({
    required AcceleratorChoice choice,
    required bool useGpuCache,
    bool clearCacheFirst = false,
  });

  Future<ClassificationResult> classifyImageBytes(
    Uint8List encodedBytes, {
    int topK = kDefaultTopK,
    double threshold = kDefaultThreshold,
  });

  Future<ClassificationResult> classifyCameraFrame(
    CameraFrame frame, {
    int topK = kDefaultTopK,
    double threshold = kDefaultThreshold,
  });

  Future<VerificationSummary> verifyAgainstCpu();

  Future<void> dispose();
}
