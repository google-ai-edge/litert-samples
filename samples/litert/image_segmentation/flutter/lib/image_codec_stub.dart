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

import 'segmentation_types.dart';

/// Human-readable label for unsupported platforms.
const String kPreprocessBackendLabel = 'unsupported';

/// Fallback stub for unsupported platforms.
Future<PreparedImage> prepareImage(
  Uint8List encodedBytes, {
  int targetSize = kModelInputSize,
}) {
  throw UnsupportedError('Image decoding is not supported on this platform.');
}
