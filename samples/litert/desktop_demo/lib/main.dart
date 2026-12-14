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

import 'dart:ffi' show Abi;
import 'dart:io';

import 'package:flutter/widgets.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_ai_litertlm/flutter_edge_ai_litertlm.dart';

import 'app/demo_app.dart';
import 'app/demo_config.dart';
import 'core/engines/backend_catalog.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();

  // Core registers no engine on its own; .litertlm is the only desktop engine.
  // No fallback: a backend that does not load is a failed row, not a model
  // quietly reloaded on the CPU. LITERT_VERBOSE=1 turns LiteRT-LM's own log
  // (stderr) to VERBOSE. The thinking budget only matters to Act 4, the one
  // act that turns thinking on: without it the Intel 26B on the NPU spends
  // the whole turn thinking and never calls a tool. 2048 leaves the calls room
  // in the act's output cap (6144 a turn with thinking).
  await FlutterEdgeAi.initialize(
    inferenceEngines: [
      LiteRtLmEngine(
        backendFallback: false,
        thinkingTokenBudget: 2048,
        nativeLogLevel: Platform.environment['LITERT_VERBOSE'] == '1' ? LiteRtLmLogLevel.verbose : null,
      ),
    ],
    // Act 3's vision pilot (ACT3_EYES_*): image crops at 70 soft tokens.
    embeddingBackends: const [LiteRtEmbeddingBackend(visionTokensPerImage: 70)],
  );
  // Every model here is opened with openModel; none is the active one. Older
  // versions of this app made MODEL_PATH active, and the plugin restores that
  // at start, which would stop a different file with the same name from
  // registering.
  try {
    await FlutterEdgeAi.clearActiveInferenceIdentity();
  } catch (e) {
    stderr.writeln('could not clear the saved active model: $e');
  }
  FlutterEdgeAi.logLevel = EdgeAiLogLevel.info;

  final config = DemoConfig.fromEnvironment();
  for (final e in config.errors) {
    stderr.writeln('CONFIG_ERROR $e');
  }
  // Nobody is watching a headless run: a bad config must fail it, not leave
  // the app waiting on a screen.
  if (config.errors.isNotEmpty && config.headless) exit(2);
  if (config.errors.isEmpty) npuLabel = await _npuLaneLabel(config);
  runApp(DemoApp(config: config));
}

/// The NPU lane's label, from the files configured for it (Acts 1 and 3, Act 2
/// on the NPU, Act 4's NPU entries): 'RTX' when one is a standard file on
/// Linux x64 or Windows x64. A file that cannot be read keeps 'NPU'; its load
/// then fails on its row, with the reason.
Future<String> _npuLaneLabel(DemoConfig config) async {
  final abi = Abi.current();
  final rtxHost = abi == Abi.linuxX64 || abi == Abi.windowsX64;
  final paths = {
    ?config.npuModelPath,
    if (config.act2.backend == PreferredBackend.npu) config.act2.modelPathOr(config.modelPath),
    for (final m in config.act4.models)
      if (m.backend == PreferredBackend.npu) m.path,
  };
  for (final path in paths) {
    try {
      final info = await readLiteRtLmBundleInfo(path);
      if (npuLaneLabel(compiledForNpu: info.isCompiledForNpu, rtxHost: rtxHost) == 'RTX') return 'RTX';
    } catch (e) {
      stderr.writeln('could not read $path for the NPU lane label: $e');
    }
  }
  return 'NPU';
}
