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

import 'dart:async';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:flutter_litert/flutter_litert.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:litert_image_classification/classification_types.dart';
import 'package:litert_image_classification/frame_preprocessor.dart';

class _FakeFormat {
  const _FakeFormat(this.raw);
  final Object? raw;
}

class _FakePlane {
  const _FakePlane({
    required this.bytes,
    required this.bytesPerRow,
    this.bytesPerPixel,
  });

  final Uint8List bytes;
  final int bytesPerRow;
  final int? bytesPerPixel;
}

class _FakeCameraImage {
  const _FakeCameraImage({
    required this.width,
    required this.height,
    required this.planes,
    this.format,
  });

  final int width;
  final int height;
  final List<_FakePlane> planes;
  final _FakeFormat? format;
}

void main() {
  test('prepareCameraFrameFromImage + OpenCV handles desktop BGRA stride', () {
    const width = 4;
    const height = 4;
    const strideCols = 6; // 2 padded pixels per row.
    final bytes = Uint8List(height * strideCols * 4);
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        final i = (y * strideCols + x) * 4;
        // Solid red in BGRA: B=0, G=0, R=255, A=255.
        bytes[i] = 0;
        bytes[i + 1] = 0;
        bytes[i + 2] = 255;
        bytes[i + 3] = 255;
      }
    }

    final fake = _FakeCameraImage(
      width: width,
      height: height,
      format: const _FakeFormat('BGRA'),
      planes: [
        _FakePlane(bytes: bytes, bytesPerRow: strideCols * 4, bytesPerPixel: 4),
      ],
    );
    final frame = prepareCameraFrameFromImage(fake);
    expect(frame, isNotNull);
    expect(frame!.conversion, CameraFrameConversion.bgra2bgr);
    expect(frame.strideCols, strideCols);

    final tensor = prepareCameraFrameTensor(frame, targetSize: 8);
    expect(tensor.length, 8 * 8 * 3);
    expect(tensor[0], closeTo(1.0, 1e-4)); // R
    expect(tensor[1], closeTo(-1.0, 1e-4)); // G
    expect(tensor[2], closeTo(-1.0, 1e-4)); // B
  });

  test('prepareCameraFrameFromImage auto-detects camera_web rgba8888', () {
    final rgba = Uint8List.fromList([
      // 2x2 solid blue in RGBA: R=0, G=0, B=255, A=255.
      0, 0, 255, 255, 0, 0, 255, 255,
      0, 0, 255, 255, 0, 0, 255, 255,
    ]);
    final fake = _FakeCameraImage(
      width: 2,
      height: 2,
      format: const _FakeFormat('rgba8888'),
      planes: [_FakePlane(bytes: rgba, bytesPerRow: 8, bytesPerPixel: 4)],
    );
    final frame = prepareCameraFrameFromImage(fake);
    expect(frame, isNotNull);
    expect(frame!.conversion, CameraFrameConversion.rgba2bgr);

    final tensor = prepareCameraFrameTensor(frame, targetSize: 4);
    expect(tensor[0], closeTo(-1.0, 1e-4)); // R
    expect(tensor[1], closeTo(-1.0, 1e-4)); // G
    expect(tensor[2], closeTo(1.0, 1e-4)); // B
  });

  test(
    'prepareCameraFrameFromImage + OpenCV handles Android NV21 + rotation',
    () {
      const width = 4;
      const height = 4;
      final yPlane = Uint8List.fromList(List<int>.filled(width * height, 128));
      // Semi-planar VU with pixelStride=2 (NV21).
      final uPlane = Uint8List.fromList(List<int>.filled(8, 128));
      final vPlane = Uint8List.fromList(List<int>.filled(8, 128));

      final fake = _FakeCameraImage(
        width: width,
        height: height,
        planes: [
          _FakePlane(bytes: yPlane, bytesPerRow: width, bytesPerPixel: 1),
          _FakePlane(bytes: uPlane, bytesPerRow: width, bytesPerPixel: 2),
          _FakePlane(bytes: vPlane, bytesPerRow: width, bytesPerPixel: 2),
        ],
      );
      final frame = prepareCameraFrameFromImage(
        fake,
        rotation: CameraFrameRotation.cw90,
      );
      expect(frame, isNotNull);

      // Round-trip through cameraFrameRpcFields / cameraFrameFromRpcMessage.
      final rpc = cameraFrameRpcFields(frame!, const {'op': 'classifyFrame'});
      final materialized = (rpc['bytes'] as TransferableTypedData)
          .materialize()
          .asUint8List();
      final rebuilt = cameraFrameFromRpcMessage(rpc, materialized);
      expect(rebuilt.rotation, CameraFrameRotation.cw90);

      final tensor = prepareCameraFrameTensor(rebuilt, targetSize: 8);
      expect(tensor.length, 8 * 8 * 3);
      for (final v in tensor) {
        expect(v, inInclusiveRange(-1.0, 1.0));
      }
    },
  );

  test('OpenCV crops odd-size YUV frames to visibleWidth x visibleHeight', () {
    // Packed 6x4 NV12 frame carrying a 5x3 visible image; padded col x=5 and
    // row y=3 have white luma (235) while visible pixels are black (16).
    const w = 6;
    const h = 4;
    final bytes = Uint8List(w * h + w * (h ~/ 2));
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        bytes[y * w + x] = (x >= 5 || y >= 3) ? 235 : 16;
      }
    }
    bytes.fillRange(w * h, bytes.length, 128);

    final frame = CameraFrame(
      bytes: bytes,
      width: w,
      height: h,
      visibleWidth: 5,
      visibleHeight: 3,
      strideCols: w,
      conversion: CameraFrameConversion.yuv2bgrNv12,
    );
    final rpc = cameraFrameRpcFields(frame, const {'op': 'classifyFrame'});
    final rebuilt = cameraFrameFromRpcMessage(
      rpc,
      (rpc['bytes'] as TransferableTypedData).materialize().asUint8List(),
    );
    expect(rebuilt.visibleWidth, 5);
    expect(rebuilt.visibleHeight, 3);

    final tensor = prepareCameraFrameTensor(rebuilt, targetSize: 4);
    for (final v in tensor) {
      expect(v, closeTo(-1.0, 0.05));
    }
  });

  test('FrameThrottle drops concurrent work and resets after errors', () async {
    final throttle = FrameThrottle();
    final gate = Completer<void>();
    var executed = 0;

    final first = throttle.run(() async {
      executed++;
      await gate.future;
      return 'first';
    });
    final dropped = await throttle.run(() async {
      executed++;
      return 'second';
    });
    expect(dropped, isNull);
    gate.complete();
    expect(await first, 'first');
    expect(executed, 1);

    await expectLater(
      throttle.run(() async => throw StateError('boom')),
      throwsStateError,
    );
    expect(throttle.isBusy, isFalse);
    expect(await throttle.run(() async => 'recovered'), 'recovered');
  });

  test(
    'prepareEncodedImage decodes bundled sample_cats.jpg with OpenCV',
    () async {
      final bytes = await File(kSampleImageAssetPath).readAsBytes();
      final (:tensor, :width, :height) = await prepareEncodedImage(bytes);
      expect(width, 640);
      expect(height, 480);
      expect(tensor.length, kModelInputSize * kModelInputSize * 3);
    },
  );
}
