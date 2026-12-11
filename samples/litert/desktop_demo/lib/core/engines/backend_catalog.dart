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
  /// [npuBuild]: `NPU_MODEL_PATH` is set. A standard file does not load on an NPU.
  const BackendCatalog({this.npuBuild = false, this.macOS});

  final bool npuBuild;

  /// Stands in for the host check in tests; null asks the host.
  final bool? macOS;

  bool get _onMacOS => macOS ?? Platform.isMacOS;

  BackendStatus status(PreferredBackend backend) {
    switch (backend) {
      case PreferredBackend.cpu:
      case PreferredBackend.gpu:
        return BackendStatus(
          backend: backend,
          availability: BackendAvailability.available,
        );
      case PreferredBackend.npu:
        if (_onMacOS) {
          return BackendStatus(
            backend: backend,
            availability: BackendAvailability.unavailable,
            reason: 'LiteRT-LM has no Neural Engine path on macOS',
          );
        }
        if (!npuBuild) {
          return BackendStatus(
            backend: backend,
            availability: BackendAvailability.unavailable,
            reason: 'needs an NPU build (NPU_MODEL_PATH)',
          );
        }
        return BackendStatus(backend: backend, availability: BackendAvailability.available);
    }
  }
}

String backendLabel(PreferredBackend? b) => switch (b) {
      PreferredBackend.cpu => 'CPU',
      PreferredBackend.gpu => 'GPU',
      PreferredBackend.npu => 'NPU',
      null => '—',
    };
