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

import 'package:flutter_test/flutter_test.dart';
import 'package:litert_edge_demos/config/model_catalog.dart';
import 'package:litert_edge_demos/data/services/llm/llm_service.dart';
import 'package:litert_edge_demos/selftest/self_test_adapters.dart';
import 'package:litert_edge_demos/utils/result.dart';

import '../fakes/fake_inference_model.dart';

/// The self-test's timed generation opens its own session (`openSession`
/// stays live until it is closed): it must close it on every path, or a
/// session with its KV cache outlives the step until the model is unloaded.
void main() {
  late FakeInferenceModel model;
  late AppSelfTestGemma gemma;

  setUp(() async {
    model = FakeInferenceModel();
    final llm = LlmService(loadModel: (_) async => model);
    expect(await llm.load(kDefineChatModel), isA<Ok<LlmInfo>>());
    gemma = AppSelfTestGemma(llm: llm);
  });

  test('a generation that ends closes its session', () async {
    final generation = gemma.generate('Count to three.', 8);
    await pumpEventQueue();
    model.lastSession
      ..emit('One')
      ..finish();

    expect(await generation, isA<Ok<Object>>());
    expect(model.engineSessions, isEmpty);
  });

  test('a generation that fails closes its session', () async {
    final generation = gemma.generate('Count to three.', 8);
    await pumpEventQueue();
    model.lastSession.failWith(Exception('decode failed'));

    expect(await generation, isA<Error<Object>>());
    expect(model.engineSessions, isEmpty);
  });
}
