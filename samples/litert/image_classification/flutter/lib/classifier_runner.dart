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

/// Factory for the platform-appropriate [ClassificationRunner].
///
/// - Native (Android, iOS, macOS, Windows, Linux): dedicated worker `Isolate`
///   using `opencv_dart` and `cameraFrameRpcFields` / `cameraFrameFromRpcMessage`.
/// - Web: main-isolate async `CompiledModel` (LiteRT.js WebGPU / WASM).
library;

export 'classifier_runner_stub.dart'
    if (dart.library.io) 'classifier_runner_native.dart'
    if (dart.library.js_interop) 'classifier_runner_web.dart';
