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

/// Bundled model path populated by `sh tool/fetch_models.sh`.
const String kModelAssetPath = 'assets/models/selfie_multiclass.tflite';

/// Bundled portrait photo for out-of-the-box segmentation on launch.
const String kSampleImageAssetPath = 'assets/sample_portrait.jpg';

/// Model input/output spatial resolution (`selfie_multiclass.tflite`).
const int kModelInputSize = 256;

/// Longest side, in pixels, that a picked photo is decoded or downscaled to
/// before any further work (native). The model only sees 256x256, so 2048
/// keeps plenty of detail while bounding a 48 MP photo's decoded buffer to
/// about 12 MB instead of about 144 MB. Smaller inputs are left untouched.
const int kMaxWorkingImageSide = 2048;

/// Number of output classes in `selfie_multiclass.tflite`.
const int kClassCount = 6;

/// Stable key for `GpuCompilationCache` (bump if replacing the model).
const String kGpuCacheKey = 'selfie_multiclass_d22c1f5e';

/// Default relative deviation tolerance (1% of output range) for backend check.
const double kVerificationTolerance = 0.01;

/// One semantic class from `selfie_multiclass.tflite`'s embedded `labels.txt`.
class SegmentationClass {
  const SegmentationClass({
    required this.index,
    required this.id,
    required this.label,
    required this.color,
  });

  final int index;
  final String id;
  final String label;
  final Color color;
}

/// Ordered classes matching `labels.txt` embedded in `selfie_multiclass.tflite`.
const List<SegmentationClass> kSegmentationClasses = [
  SegmentationClass(
    index: 0,
    id: 'background',
    label: 'Background',
    color: Color(0xFF1E293B),
  ),
  SegmentationClass(
    index: 1,
    id: 'hair',
    label: 'Hair',
    color: Color(0xFFE11D48),
  ),
  SegmentationClass(
    index: 2,
    id: 'body-skin',
    label: 'Body skin',
    color: Color(0xFFF59E0B),
  ),
  SegmentationClass(
    index: 3,
    id: 'face-skin',
    label: 'Face skin',
    color: Color(0xFF10B981),
  ),
  SegmentationClass(
    index: 4,
    id: 'clothes',
    label: 'Clothes',
    color: Color(0xFF2563EB),
  ),
  SegmentationClass(
    index: 5,
    id: 'others',
    label: 'Others',
    color: Color(0xFF9333EA),
  ),
];

/// Requested accelerator policy in the UI.
enum AcceleratorChoice {
  auto('Auto (GPU -> CPU)'),
  gpu('GPU only'),
  cpu('CPU only');

  const AcceleratorChoice(this.label);
  final String label;
}

/// Visual rendering mode for the segmented image.
enum DisplayMode {
  overlay('Overlay'),
  mask('Mask'),
  blurBackground('Blur BG'),
  original('Original');

  const DisplayMode(this.label);
  final String label;
}

/// Prepared model input plus RGBA preview bytes at [kModelInputSize].
class PreparedImage {
  const PreparedImage({
    required this.inputTensor,
    required this.rgba256,
    required this.blurredRgba256,
    required this.originalWidth,
    required this.originalHeight,
    required this.backendLabel,
  });

  final Float32List inputTensor;
  final Uint8List rgba256;
  final Uint8List blurredRgba256;
  final int originalWidth;
  final int originalHeight;
  final String backendLabel;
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
    required this.preprocessBackend,
  });

  final AcceleratorChoice requested;
  final String activeBackends;
  final bool didFallback;
  final bool isFullyAccelerated;
  final bool gpuCacheActive;
  final double loadTimeMs;
  final String preprocessBackend;
}

/// Numerical agreement check between the active backend and CPU reference.
class VerificationSummary {
  const VerificationSummary({
    required this.agrees,
    required this.maxAbsDeviation,
    required this.outputRange,
    required this.relativeDeviation,
    this.classAgreement,
    this.note,
  });

  final bool agrees;
  final double maxAbsDeviation;
  final double outputRange;
  final double relativeDeviation;

  /// Share of pixels (0..1) with the same argmax class on both backends, or
  /// null when it was not computed.
  final double? classAgreement;
  final String? note;
}

/// Outputs and stage timings for one segmented image.
class SegmentationResult {
  const SegmentationResult({
    required this.width,
    required this.height,
    required this.originalWidth,
    required this.originalHeight,
    required this.originalRgba,
    required this.maskRgba,
    required this.overlayRgba,
    required this.blurredBgRgba,
    required this.classFractions,
    required this.preprocessMs,
    required this.inferenceMs,
    required this.postprocessMs,
  });

  final int width;
  final int height;
  final int originalWidth;
  final int originalHeight;
  final Uint8List originalRgba;
  final Uint8List maskRgba;
  final Uint8List overlayRgba;
  final Uint8List blurredBgRgba;
  final List<double> classFractions;
  final double preprocessMs;
  final double inferenceMs;
  final double postprocessMs;

  double get totalMs => preprocessMs + inferenceMs + postprocessMs;
}

/// Interface used by the UI so widget tests can run without native runtimes.
abstract class SegmentationRunner {
  bool get supportsGpuCache;

  Future<LoadedModelInfo> loadModel({
    required AcceleratorChoice choice,
    required bool useGpuCache,
    bool clearCacheFirst = false,
  });

  Future<SegmentationResult> segment(Uint8List encodedImageBytes);

  Future<VerificationSummary> verifyAgainstCpu();

  void dispose();
}
