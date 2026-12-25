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

/// Web face detector: LiteRT.js through flutter_litert's `CompiledModel`,
/// fed from a `<video>` element through a 128x128 canvas.
///
/// Flutter web has no isolates, so the letterbox is a canvas `drawImage` and
/// the model runs with the async API on the main thread (WebGPU, or WASM on
/// CPU).
///
/// Adapted from face_detection_tflite
/// (https://github.com/hugocornellier/face_detection_tflite).
library;

import 'dart:js_interop';
import 'dart:typed_data';

import 'package:flutter_litert/flutter_litert.dart';
import 'package:web/web.dart' as web;

import '../blazeface.dart';
import '../detector_config.dart';

/// Detects faces in frames of a `<video>` element.
class FaceDetector {
  FaceDetector._(this._model, this._outputs) {
    _canvas = web.HTMLCanvasElement()
      ..width = kInputSize
      ..height = kInputSize;
    // Every frame is read back with getImageData.
    _ctx = _canvas.getContext(
      '2d',
      web.CanvasRenderingContext2DSettings(willReadFrequently: true),
    ) as web.CanvasRenderingContext2D;
  }

  final CompiledModel _model;
  final ({int regressors, int scores}) _outputs;
  final BlazeFaceDecoder _decoder = BlazeFaceDecoder();
  final Float32List _input = Float32List(kInputSize * kInputSize * 3);
  late final web.HTMLCanvasElement _canvas;
  late final web.CanvasRenderingContext2D _ctx;
  Future<List<Face>>? _running;
  bool _disposed = false;

  /// Accelerators the compiled model uses: `WebGPU` or `WASM`.
  String get activeBackends {
    final List<String> names =
        _model.accelerators
            .map((Accelerator a) => a == Accelerator.gpu ? 'WebGPU' : 'WASM')
            .toList()
          ..sort();
    return names.join(' + ');
  }

  /// Loads the model with LiteRT.js.
  static Future<FaceDetector> create(AcceleratorChoice choice) async {
    final Uint8List modelBytes = await loadFaceDetectorModel();
    final CompiledModel model = await CompiledModel.fromBufferWithConfigAsync(
      modelBytes,
      config: choice.config,
    );
    try {
      return FaceDetector._(
        model,
        blazeFaceOutputIndices(model.inputByteSizes, model.outputByteSizes),
      );
    } catch (_) {
      model.close();
      rethrow;
    }
  }

  /// Detects faces in the current frame of [source] (a `<video>` or canvas)
  /// of size [imageWidth] x [imageHeight]. Faces are in pixels of [source].
  Future<List<Face>> detect(
    JSObject source, {
    required int imageWidth,
    required int imageHeight,
  }) {
    if (_disposed) return Future<List<Face>>.value(const <Face>[]);
    final Future<List<Face>> run = _detect(source, imageWidth, imageHeight);
    _running = run;
    return run;
  }

  Future<List<Face>> _detect(
    JSObject source,
    int imageWidth,
    int imageHeight,
  ) async {
    final LetterboxParams lb = letterboxFor(imageWidth, imageHeight);
    _ctx.fillStyle = 'rgb(0,0,0)'.toJS;
    _ctx.fillRect(0, 0, kInputSize, kInputSize);
    _ctx.drawImage(
      source,
      0,
      0,
      imageWidth,
      imageHeight,
      lb.padLeft,
      lb.padTop,
      lb.newWidth,
      lb.newHeight,
    );
    final web.ImageData imageData = _ctx.getImageData(
      0,
      0,
      kInputSize,
      kInputSize,
    );
    rgbaToSignedRgbFloat32(
      Uint8List.view(imageData.data.toDart.buffer),
      _input,
    );
    final List<Float32List> out = await _model.runAsync(<Float32List>[_input]);
    return _decoder.decode(
      out[_outputs.regressors],
      out[_outputs.scores],
      lb,
      imageWidth,
      imageHeight,
    );
  }

  /// Frees the model once any running detection has finished.
  Future<void> dispose() async {
    if (_disposed) return;
    _disposed = true;
    try {
      await _running;
    } catch (_) {
      // The caller already saw this error.
    }
    _model.close();
  }
}
