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

import 'package:flutter_edge_ai/flutter_edge_ai.dart';

enum BackendAvailability { available, unavailable }

/// What this host can *attempt*, from the OS and the configuration; whether
/// the runtime actually lands on the requested accelerator is only known
/// after load via `InferenceModel.activeBackend`.
class BackendStatus {
  const BackendStatus({
    required this.backend,
    required this.availability,
    this.reason,
  });

  final PreferredBackend backend;
  final BackendAvailability availability;

  /// Human-readable reason when unavailable (rendered in the table).
  final String? reason;

  bool get isAvailable => availability == BackendAvailability.available;
}

class BackendCatalog {
  /// [npuBuild]: `NPU_MODEL_PATH` is set: a file compiled for an NPU, or on
  /// Linux x64 and Windows x64 the standard file for an NVIDIA RTX GPU, which
  /// LiteRT-LM drives as an NPU (TensorRT for RTX, `nvidia_npu` in pubspec.yaml).
  const BackendCatalog({this.npuBuild = false, this.macOS, this.macOSMajor});

  final bool npuBuild;

  /// Stands in for the host check in tests; null asks the host.
  final bool? macOS;

  /// The macOS major version; stands in for the host in tests, null asks it.
  final int? macOSMajor;

  /// The Neural Engine runs through Apple Core AI, which starts at macOS 27.
  static const coreAiMinMacOS = 27;

  bool get _onMacOS => macOS ?? Platform.isMacOS;

  int get _macOSMajor => macOSMajor ?? hostMacOSMajor(Platform.operatingSystemVersion);

  BackendStatus status(PreferredBackend backend) {
    switch (backend) {
      case PreferredBackend.cpu:
      case PreferredBackend.gpu:
        return BackendStatus(
          backend: backend,
          availability: BackendAvailability.available,
        );
      case PreferredBackend.npu:
        if (_onMacOS && _macOSMajor < coreAiMinMacOS) {
          return BackendStatus(
            backend: backend,
            availability: BackendAvailability.unavailable,
            reason: 'the Neural Engine needs macOS $coreAiMinMacOS (Apple Core AI)',
          );
        }
        if (!npuBuild) {
          return BackendStatus(
            backend: backend,
            availability: BackendAvailability.unavailable,
            reason: 'needs NPU_MODEL_PATH',
          );
        }
        return BackendStatus(backend: backend, availability: BackendAvailability.available);
    }
  }
}

/// The major version in `Platform.operatingSystemVersion` on macOS
/// ("Version 27.0.1 (Build 26A434)"); 0 when it cannot be read.
int hostMacOSMajor(String osVersion) =>
    int.tryParse(RegExp(r'Version (\d+)').firstMatch(osVersion)?.group(1) ?? '') ?? 0;

/// What the NPU lane runs on, set once at start from the configured NPU files
/// ([npuLaneLabel]): the lane labels name the device, not LiteRT-LM's backend.
String npuLabel = 'NPU';

/// 'RTX' for a standard file on the NPU lane of Linux x64 or Windows x64
/// ([rtxHost]): only NVIDIA TensorRT for RTX compiles such a file there (the
/// app loads with no fallback, so it runs there or fails). 'NPU' for a file
/// compiled for an NPU (Intel, Apple).
String npuLaneLabel({required bool compiledForNpu, required bool rtxHost}) =>
    !compiledForNpu && rtxHost ? 'RTX' : 'NPU';

String backendLabel(PreferredBackend? b) => switch (b) {
      PreferredBackend.cpu => 'CPU',
      PreferredBackend.gpu => 'GPU',
      PreferredBackend.npu => npuLabel,
      null => '—',
    };
