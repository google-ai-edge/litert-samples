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
import 'dart:typed_data';

import 'package:flutter_litert/native.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:litert_face_detection/blazeface.dart';
import 'package:litert_face_detection/detector_config.dart';
import 'package:litert_face_detection/native/frame_to_tensor.dart';
import 'package:litert_face_detection/task_bundle.dart';

void main() {
  final File task = File('assets/models/face_landmarker.task');

  test(
    'CompiledModel runs BlazeFace synchronously on CPU and decodes cleanly',
    () {
      final Uint8List modelBytes = extractTaskEntry(
        task.readAsBytesSync(),
        kFaceDetectorEntry,
      );
      final CompiledModel model = CompiledModel.fromBufferWithConfig(
        modelBytes,
        config: AcceleratorChoice.cpu.config,
      );
      try {
        expect(model.accelerators, contains(Accelerator.cpu));
        final ({int regressors, int scores}) indices = blazeFaceOutputIndices(
          model.inputByteSizes,
          model.outputByteSizes,
        );

        // Run a synthetic black frame through the full native pipeline.
        final CameraFrame blankFrame = CameraFrame(
          bytes: Uint8List(64 * 48 * 4),
          width: 64,
          height: 48,
          strideCols: 64,
          conversion: CameraFrameConversion.bgra2bgr,
        );
        final Float32List input = Float32List(kInputSize * kInputSize * 3);
        final (:LetterboxParams letterbox, :int width, :int height) =
            cameraFrameToTensor(blankFrame, input, maxDim: 640);

        final List<Float32List> outputs = model.run(<Float32List>[input]);
        final Float32List regressors = outputs[indices.regressors];
        final Float32List scores = outputs[indices.scores];

        expect(regressors.length, kNumAnchors * kNumCoords);
        expect(scores.length, kNumAnchors);
        expect(regressors.every((double v) => v.isFinite), isTrue);
        expect(scores.every((double v) => v.isFinite), isTrue);

        final List<Face> faces = BlazeFaceDecoder().decode(
          regressors,
          scores,
          letterbox,
          width,
          height,
        );
        expect(faces, isEmpty);
      } finally {
        model.close();
      }
    },
    skip: task.existsSync() ? false : 'run tool/fetch_models.sh first',
  );
}
