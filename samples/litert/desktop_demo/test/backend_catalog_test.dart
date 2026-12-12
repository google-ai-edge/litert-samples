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

import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:desktop_demo/core/engines/backend_catalog.dart';

void main() {
  test('the CPU and the GPU are always offered', () {
    for (final macOS in [false, true]) {
      for (final npuBuild in [false, true]) {
        final catalog = BackendCatalog(npuBuild: npuBuild, macOS: macOS);
        expect(catalog.status(PreferredBackend.cpu).isAvailable, isTrue);
        expect(catalog.status(PreferredBackend.gpu).isAvailable, isTrue);
      }
    }
  });

  test('the NPU needs an NPU build', () {
    final none = const BackendCatalog(macOS: false).status(PreferredBackend.npu);
    expect(none.isAvailable, isFalse);
    expect(none.reason, 'needs NPU_MODEL_PATH');

    final built = const BackendCatalog(npuBuild: true, macOS: false).status(PreferredBackend.npu);
    expect(built.isAvailable, isTrue);
    expect(built.reason, isNull);
  });

  test('macOS before 27 never offers the NPU, with a build or without', () {
    for (final npuBuild in [false, true]) {
      final s = BackendCatalog(npuBuild: npuBuild, macOS: true, macOSMajor: 26).status(PreferredBackend.npu);
      expect(s.isAvailable, isFalse);
      expect(s.reason, 'the Neural Engine needs macOS 27 (Apple Core AI)');
    }
  });

  test('macOS 27 offers the Neural Engine with an NPU build only', () {
    final none = const BackendCatalog(macOS: true, macOSMajor: 27).status(PreferredBackend.npu);
    expect(none.isAvailable, isFalse);
    expect(none.reason, 'needs NPU_MODEL_PATH');

    final built = const BackendCatalog(npuBuild: true, macOS: true, macOSMajor: 27).status(PreferredBackend.npu);
    expect(built.isAvailable, isTrue);
  });

  test('the macOS major version is read from the OS version string', () {
    expect(hostMacOSMajor('Version 27.0.1 (Build 26A434)'), 27);
    expect(hostMacOSMajor('Version 15.6 (Build 24G84)'), 15);
    expect(hostMacOSMajor('"Windows 10 Pro" 10.0 (Build 26200)'), 0);
  });

  test('the NPU lane is named RTX for a standard file on Linux x64 or Windows x64 only', () {
    expect(npuLaneLabel(compiledForNpu: false, rtxHost: true), 'RTX');
    expect(npuLaneLabel(compiledForNpu: true, rtxHost: true), 'NPU');
    expect(npuLaneLabel(compiledForNpu: true, rtxHost: false), 'NPU');
    expect(npuLaneLabel(compiledForNpu: false, rtxHost: false), 'NPU');
  });
}
