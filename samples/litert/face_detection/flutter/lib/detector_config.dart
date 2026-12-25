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

/// Model asset loading and accelerator choice shared by both runners.
library;

import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_litert/flutter_litert.dart'
    show CompiledModelConfig, Precision;

import 'task_bundle.dart';

/// The MediaPipe bundle fetched by `tool/fetch_models.sh`.
const String kTaskAssetPath = 'assets/models/face_landmarker.task';

/// Accelerators the app can ask `CompiledModel` for.
enum AcceleratorChoice {
  /// GPU when available, CPU otherwise (LiteRT decides).
  auto('Auto'),

  /// GPU only. Fails to load where there is no usable GPU backend.
  gpu('GPU'),

  /// CPU (XNNPACK) only.
  cpu('CPU');

  const AcceleratorChoice(this.label);

  /// Short label for the top bar button.
  final String label;

  /// The next choice, for the cycle button.
  AcceleratorChoice get next =>
      AcceleratorChoice.values[(index + 1) % AcceleratorChoice.values.length];

  /// The `CompiledModel` configuration for this choice.
  CompiledModelConfig get config => switch (this) {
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
}

/// Loads `face_detector.tflite` out of the bundled `.task` asset.
Future<Uint8List> loadFaceDetectorModel() async {
  final ByteData data;
  try {
    data = await rootBundle.load(kTaskAssetPath);
  } catch (e) {
    throw StateError(
      'Missing $kTaskAssetPath. Run `sh tool/fetch_models.sh` first. ($e)',
    );
  }
  return extractTaskEntry(Uint8List.sublistView(data), kFaceDetectorEntry);
}
