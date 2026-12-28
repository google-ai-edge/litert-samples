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

/// Native face detector: a worker isolate that turns camera frames into
/// faces with Dart preprocessing and a LiteRT `CompiledModel`.
///
/// Camera frames are packed on the UI isolate with flutter_litert's
/// [prepareCameraFrameFromImage] and sent with [cameraFrameRpcFields]
/// (`TransferableTypedData`, no copy). Color conversion, rotation, resize and
/// letterbox ([cameraFrameToTensor]), inference and decoding all run in the
/// worker.
///
/// Adapted from face_detection_tflite
/// (https://github.com/hugocornellier/face_detection_tflite).
library;

import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';
import 'dart:ui' show Offset, Rect;

import 'package:flutter_litert/native.dart';

import '../blazeface.dart';
import '../detector_config.dart';
import 'frame_to_tensor.dart';

/// Floats per face in a worker reply: score, box (4), keypoints (12).
const int _kFaceStride = 5 + kNumKeypoints * 2;

/// Detects faces in live camera frames on a background isolate.
class FaceDetector {
  FaceDetector._(this._worker, this.activeBackends);

  final _FaceDetectorWorker _worker;

  /// Accelerators the compiled model actually uses, for example `GPU` or
  /// `CPU`.
  final String activeBackends;

  /// Loads the model and starts the worker isolate.
  static Future<FaceDetector> create(AcceleratorChoice choice) async {
    // Google Play services LiteRT (when the Android app is built with it)
    // must be initialized on the main isolate before the worker compiles.
    final LiteRtRuntimeStatus status = await initializeAndroidRuntime(
      enableGpu: true,
    );
    if (!status.compiledModelReady) {
      throw StateError(
        'LiteRT runtime unavailable: ${status.compiledModelError ?? status}',
      );
    }
    final Uint8List modelBytes = await loadFaceDetectorModel();
    final _FaceDetectorWorker worker = _FaceDetectorWorker();
    await worker.initWorker(
      (SendPort sendPort) => Isolate.spawn(
        _detectionIsolateEntry,
        _StartupData(
          sendPort,
          TransferableTypedData.fromList(<Uint8List>[modelBytes]),
          choice.index,
        ),
        debugName: 'FaceDetector.detection',
      ),
      timeout: const Duration(seconds: 30),
      timeoutMessage: 'Detection isolate initialization timed out',
    );
    final String backends;
    try {
      backends = await worker.sendRequest<String>(
        'backends',
        const <String, dynamic>{},
      );
    } catch (_) {
      await worker.dispose();
      rethrow;
    }
    return FaceDetector._(worker, backends);
  }

  /// Detects faces in a `CameraImage` from the `camera` plugin.
  ///
  /// [rotation] turns the frame upright before detection and [maxDim]
  /// downscales it first. The returned faces are in pixels of that rotated,
  /// downscaled image, whose size flutter_litert's [detectionSize] gives.
  Future<List<Face>> detectFacesFromCameraImage(
    Object cameraImage, {
    CameraFrameRotation? rotation,
    int maxDim = 640,
  }) async {
    final CameraFrame? frame = prepareCameraFrameFromImage(
      cameraImage,
      rotation: rotation,
    );
    if (frame == null) return const <Face>[];
    final Float64List packed = await _worker.sendRequest<Float64List>(
      'detectCameraFrame',
      cameraFrameRpcFields(frame, <String, dynamic>{'maxDim': maxDim}),
    );
    return <Face>[
      for (int i = 0; i + _kFaceStride <= packed.length; i += _kFaceStride)
        Face(
          score: packed[i],
          boundingBox: Rect.fromLTRB(
            packed[i + 1],
            packed[i + 2],
            packed[i + 3],
            packed[i + 4],
          ),
          keypoints: <Offset>[
            for (int k = 0; k < kNumKeypoints; k++)
              Offset(packed[i + 5 + 2 * k], packed[i + 6 + 2 * k]),
          ],
        ),
    ];
  }

  /// Stops the worker and frees the model.
  Future<void> dispose() => _worker.disposeGracefully();
}

class _StartupData {
  const _StartupData(this.sendPort, this.modelBytes, this.choiceIndex);

  final SendPort sendPort;
  final TransferableTypedData modelBytes;
  final int choiceIndex;
}

class _FaceDetectorWorker extends IsolateWorkerBase {
  @override
  String get workerDisposeOp => 'dispose';
}

@pragma('vm:entry-point')
void _detectionIsolateEntry(_StartupData data) {
  final SendPort mainSendPort = data.sendPort;
  final ReceivePort workerReceivePort = ReceivePort();

  final CompiledModel model;
  final ({int regressors, int scores}) outputs;
  try {
    // Compile and run synchronously on this worker isolate so every native
    // call stays on one thread (required for thread-affine Android GPU drivers)
    // without spawning a second helper isolate.
    model = CompiledModel.fromBufferWithConfig(
      data.modelBytes.materialize().asUint8List(),
      config: AcceleratorChoice.values[data.choiceIndex].config,
    );
    try {
      outputs = blazeFaceOutputIndices(
        model.inputByteSizes,
        model.outputByteSizes,
      );
    } catch (_) {
      model.close();
      rethrow;
    }
  } catch (e) {
    mainSendPort.send(<String, dynamic>{'error': 'Model load failed: $e'});
    workerReceivePort.close();
    return;
  }
  final BlazeFaceDecoder decoder = BlazeFaceDecoder();
  final Float32List input = Float32List(kInputSize * kInputSize * 3);

  mainSendPort.send(workerReceivePort.sendPort);

  serveIsolateRpc(
    mainSendPort: mainSendPort,
    receivePort: workerReceivePort,
    handlers: <String, IsolateRpcHandler>{
      'backends': (dynamic message) async {
        final List<String> names =
            model.accelerators
                .map((Accelerator a) => a.name.toUpperCase())
                .toList()
              ..sort();
        return names.join(' + ');
      },
      'detectCameraFrame': (dynamic message) async {
        final Map<dynamic, dynamic> m = message as Map<dynamic, dynamic>;
        final Uint8List bytes = (m['bytes'] as TransferableTypedData)
            .materialize()
            .asUint8List();
        final CameraFrame frame = cameraFrameFromRpcMessage(m, bytes);
        final int maxDim = m['maxDim'] as int;
        final (:LetterboxParams letterbox, :int width, :int height) =
            cameraFrameToTensor(frame, input, maxDim: maxDim);
        final List<Float32List> out = model.run(<Float32List>[input]);
        final List<Face> faces = decoder.decode(
          out[outputs.regressors],
          out[outputs.scores],
          letterbox,
          width,
          height,
        );
        return _packFaces(faces);
      },
    },
    onDispose: () async => model.close(),
  );
}

Float64List _packFaces(List<Face> faces) {
  final Float64List out = Float64List(faces.length * _kFaceStride);
  int o = 0;
  for (final Face f in faces) {
    out[o++] = f.score;
    out[o++] = f.boundingBox.left;
    out[o++] = f.boundingBox.top;
    out[o++] = f.boundingBox.right;
    out[o++] = f.boundingBox.bottom;
    for (final Offset p in f.keypoints) {
      out[o++] = p.dx;
      out[o++] = p.dy;
    }
  }
  return out;
}
