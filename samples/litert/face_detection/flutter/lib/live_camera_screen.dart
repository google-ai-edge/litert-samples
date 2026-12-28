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

/// The live camera screen for the current platform.
///
/// - Native (Android, iOS, macOS, Windows, Linux): `package:camera` frames
///   go to a worker isolate that runs the model with `CompiledModel`.
/// - Web: a `<video>` element from `getUserMedia`; the model runs with
///   LiteRT.js (WebGPU or WASM) on the main thread.
library;

export 'native/live_camera_screen.dart'
    if (dart.library.js_interop) 'web/live_camera_screen.dart';
