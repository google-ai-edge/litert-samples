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

import 'package:flutter_litert/native.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:litert_face_detection/blazeface.dart';
import 'package:litert_face_detection/native/frame_to_tensor.dart';

typedef _Rgb = (int r, int g, int b);
typedef _Yuv = (int y, int u, int v);

// BT.601 limited-range (Y, U, V) triples matching the RGB primaries + white.
const _Rgb _kRedRgb = (255, 0, 0);
const _Rgb _kGreenRgb = (0, 255, 0);
const _Rgb _kBlueRgb = (0, 0, 255);
const _Rgb _kWhiteRgb = (255, 255, 255);

const _Yuv _kRedYuv = (81, 90, 240);
const _Yuv _kGreenYuv = (145, 54, 34);
const _Yuv _kBlueYuv = (41, 240, 110);
const _Yuv _kWhiteYuv = (235, 128, 128);
const _Yuv _kBlackYuv = (16, 128, 128);

/// Builds a 4-byte-per-pixel packed frame with optional trailing stride columns
/// filled with sentinel bytes (0xFF) that must never be sampled.
CameraFrame _packedFrame({
  required int width,
  required int height,
  required CameraFrameConversion conversion,
  required _Rgb Function(int x, int y) colorAt,
  int? strideCols,
  CameraFrameRotation? rotation,
}) {
  final int stride = strideCols ?? width;
  final Uint8List bytes = Uint8List(stride * height * 4)
    ..fillRange(0, stride * height * 4, 255);
  final bool isBgra = conversion == CameraFrameConversion.bgra2bgr;
  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      final (int r, int g, int b) = colorAt(x, y);
      final int o = (y * stride + x) * 4;
      bytes[o] = isBgra ? b : r;
      bytes[o + 1] = g;
      bytes[o + 2] = isBgra ? r : b;
      bytes[o + 3] = 255;
    }
  }
  return CameraFrame(
    bytes: bytes,
    width: width,
    height: height,
    strideCols: stride,
    conversion: conversion,
    rotation: rotation,
  );
}

/// Builds a tightly packed YUV 4:2:0 frame (NV12, NV21 or I420).
/// [width] and [height] must be even; [visibleWidth]/[visibleHeight] may be
/// smaller (matching flutter_litert 4.5.0's odd-dimension packing).
CameraFrame _yuvFrame({
  required int width,
  required int height,
  required CameraFrameConversion conversion,
  required _Yuv Function(int x, int y) yuvAt,
  int? visibleWidth,
  int? visibleHeight,
  CameraFrameRotation? rotation,
}) {
  final int ySize = width * height;
  final int chromaW = width >> 1;
  final int chromaH = height >> 1;
  final Uint8List bytes = Uint8List(ySize + chromaW * chromaH * 2);

  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      bytes[y * width + x] = yuvAt(x, y).$1;
    }
  }
  for (int cy = 0; cy < chromaH; cy++) {
    for (int cx = 0; cx < chromaW; cx++) {
      final (_, int u, int v) = yuvAt(cx * 2, cy * 2);
      switch (conversion) {
        case CameraFrameConversion.yuv2bgrNv12:
          final int o = ySize + cy * width + cx * 2;
          bytes[o] = u;
          bytes[o + 1] = v;
        case CameraFrameConversion.yuv2bgrNv21:
          final int o = ySize + cy * width + cx * 2;
          bytes[o] = v;
          bytes[o + 1] = u;
        case CameraFrameConversion.yuv2bgrI420:
          final int uIdx = ySize + cy * chromaW + cx;
          bytes[uIdx] = u;
          bytes[uIdx + chromaW * chromaH] = v;
        default:
          throw ArgumentError('Not a YUV conversion: $conversion');
      }
    }
  }
  return CameraFrame(
    bytes: bytes,
    width: width,
    height: height,
    visibleWidth: visibleWidth,
    visibleHeight: visibleHeight,
    strideCols: width,
    conversion: conversion,
    rotation: rotation,
  );
}

(double r, double g, double b) _pixelAt(Float32List tensor, int x, int y) {
  final int o = (y * kInputSize + x) * 3;
  return (tensor[o], tensor[o + 1], tensor[o + 2]);
}

void _expectNormalizedRgb(
  (double r, double g, double b) actual,
  _Rgb expected, {
  double tolerance = 0.05,
}) {
  expect(actual.$1, closeTo(expected.$1 / 127.5 - 1.0, tolerance));
  expect(actual.$2, closeTo(expected.$2 / 127.5 - 1.0, tolerance));
  expect(actual.$3, closeTo(expected.$3 / 127.5 - 1.0, tolerance));
}

void main() {
  test('converts BGRA and RGBA with stride padding accurately', () {
    for (final CameraFrameConversion conv in <CameraFrameConversion>[
      CameraFrameConversion.bgra2bgr,
      CameraFrameConversion.rgba2bgr,
    ]) {
      final CameraFrame frame = _packedFrame(
        width: 16,
        height: 16,
        strideCols: 24, // 8 trailing sentinel white columns
        conversion: conv,
        colorAt: (int x, int y) => x < 8 ? _kRedRgb : _kBlueRgb,
      );
      final Float32List buf = Float32List(kInputSize * kInputSize * 3);
      final result = cameraFrameToTensor(frame, buf, maxDim: 640);
      expect(result.width, 16);
      expect(result.height, 16);
      expect(result.letterbox.padLeft, 0);
      expect(result.letterbox.padTop, 0);

      // Left half is pure red, right half is pure blue (stride bytes ignored).
      _expectNormalizedRgb(_pixelAt(buf, 16, 64), _kRedRgb, tolerance: 1e-4);
      _expectNormalizedRgb(_pixelAt(buf, 112, 64), _kBlueRgb, tolerance: 1e-4);
      _expectNormalizedRgb(_pixelAt(buf, 127, 64), _kBlueRgb, tolerance: 1e-4);
    }
  });

  test('converts NV12, NV21 and I420 colors accurately', () {
    for (final CameraFrameConversion conv in <CameraFrameConversion>[
      CameraFrameConversion.yuv2bgrNv12,
      CameraFrameConversion.yuv2bgrNv21,
      CameraFrameConversion.yuv2bgrI420,
    ]) {
      final CameraFrame frame = _yuvFrame(
        width: 16,
        height: 16,
        conversion: conv,
        yuvAt: (int x, int y) {
          if (y < 8) return x < 8 ? _kRedYuv : _kGreenYuv;
          return x < 8 ? _kBlueYuv : _kWhiteYuv;
        },
      );
      final Float32List buf = Float32List(kInputSize * kInputSize * 3);
      cameraFrameToTensor(frame, buf, maxDim: 640);

      _expectNormalizedRgb(_pixelAt(buf, 24, 24), _kRedRgb);
      _expectNormalizedRgb(_pixelAt(buf, 104, 24), _kGreenRgb);
      _expectNormalizedRgb(_pixelAt(buf, 24, 104), _kBlueRgb);
      _expectNormalizedRgb(_pixelAt(buf, 104, 104), _kWhiteRgb);
    }
  });

  test('rotates 4-quadrant BGRA and NV12 frames identically for all turns', () {
    // Raw quadrants: TL=Red, TR=Green, BL=Blue, BR=White.
    final Map<CameraFrameRotation?, List<_Rgb>> expectedQuadrants =
        <CameraFrameRotation?, List<_Rgb>>{
          null: <_Rgb>[_kRedRgb, _kGreenRgb, _kBlueRgb, _kWhiteRgb],
          CameraFrameRotation.cw90: <_Rgb>[
            _kBlueRgb,
            _kRedRgb,
            _kWhiteRgb,
            _kGreenRgb,
          ],
          CameraFrameRotation.cw180: <_Rgb>[
            _kWhiteRgb,
            _kBlueRgb,
            _kGreenRgb,
            _kRedRgb,
          ],
          CameraFrameRotation.cw270: <_Rgb>[
            _kGreenRgb,
            _kWhiteRgb,
            _kRedRgb,
            _kBlueRgb,
          ],
        };

    for (final MapEntry<CameraFrameRotation?, List<_Rgb>> entry
        in expectedQuadrants.entries) {
      final CameraFrameRotation? rotation = entry.key;
      final List<_Rgb> want = entry.value;

      final List<CameraFrame> frames = <CameraFrame>[
        _packedFrame(
          width: 16,
          height: 16,
          conversion: CameraFrameConversion.bgra2bgr,
          rotation: rotation,
          colorAt: (int x, int y) {
            if (y < 8) return x < 8 ? _kRedRgb : _kGreenRgb;
            return x < 8 ? _kBlueRgb : _kWhiteRgb;
          },
        ),
        _yuvFrame(
          width: 16,
          height: 16,
          conversion: CameraFrameConversion.yuv2bgrNv12,
          rotation: rotation,
          yuvAt: (int x, int y) {
            if (y < 8) return x < 8 ? _kRedYuv : _kGreenYuv;
            return x < 8 ? _kBlueYuv : _kWhiteYuv;
          },
        ),
      ];

      for (final CameraFrame frame in frames) {
        final Float32List buf = Float32List(kInputSize * kInputSize * 3);
        cameraFrameToTensor(frame, buf, maxDim: 640);
        _expectNormalizedRgb(_pixelAt(buf, 24, 24), want[0]);
        _expectNormalizedRgb(_pixelAt(buf, 104, 24), want[1]);
        _expectNormalizedRgb(_pixelAt(buf, 24, 104), want[2]);
        _expectNormalizedRgb(_pixelAt(buf, 104, 104), want[3]);
      }
    }
  });

  test(
    'letterboxes non-square frames with -1.0 black bars and scales maxDim',
    () {
      // 32x16 (2:1 landscape) -> detectionSize scales to 16x8, letterbox is
      // 128x64 with 32 rows of black padding top and bottom.
      final CameraFrame frame = _packedFrame(
        width: 32,
        height: 16,
        conversion: CameraFrameConversion.rgba2bgr,
        colorAt: (_, _) => _kWhiteRgb,
      );
      final Float32List buf = Float32List(kInputSize * kInputSize * 3);
      final result = cameraFrameToTensor(frame, buf, maxDim: 16);
      expect(result.width, 16);
      expect(result.height, 8);
      expect(result.letterbox.newWidth, 128);
      expect(result.letterbox.newHeight, 64);
      expect(result.letterbox.padLeft, 0);
      expect(result.letterbox.padTop, 32);

      // Top and bottom letterbox bars are -1.0; active center is white (+1.0).
      expect(_pixelAt(buf, 64, 0), (-1.0, -1.0, -1.0));
      expect(_pixelAt(buf, 64, 31), (-1.0, -1.0, -1.0));
      _expectNormalizedRgb(_pixelAt(buf, 64, 64), _kWhiteRgb, tolerance: 1e-4);
      expect(_pixelAt(buf, 64, 96), (-1.0, -1.0, -1.0));
      expect(_pixelAt(buf, 64, 127), (-1.0, -1.0, -1.0));
    },
  );

  test('uses visibleWidth/visibleHeight on odd-size YUV frames', () {
    // Packed 12x10 YUV buffer carrying an 11x9 visible image. The padded last
    // column (x == 11) and last row (y == 9) are filled with white luma while
    // every visible pixel is black; none of the white border may leak into the
    // output under any rotation.
    for (final CameraFrameRotation? rotation in <CameraFrameRotation?>[
      null,
      CameraFrameRotation.cw90,
      CameraFrameRotation.cw180,
      CameraFrameRotation.cw270,
    ]) {
      final CameraFrame frame = _yuvFrame(
        width: 12,
        height: 10,
        visibleWidth: 11,
        visibleHeight: 9,
        conversion: CameraFrameConversion.yuv2bgrNv12,
        rotation: rotation,
        yuvAt: (int x, int y) => (x >= 11 || y >= 9) ? _kWhiteYuv : _kBlackYuv,
      );
      final Float32List buf = Float32List(kInputSize * kInputSize * 3);
      final result = cameraFrameToTensor(frame, buf, maxDim: 640);
      final bool swap =
          rotation == CameraFrameRotation.cw90 ||
          rotation == CameraFrameRotation.cw270;
      expect(result.width, swap ? 9 : 11);
      expect(result.height, swap ? 11 : 9);

      // Every float in the tensor must stay at black (-1.0).
      for (int i = 0; i < buf.length; i++) {
        expect(buf[i], closeTo(-1.0, 1e-4));
      }
    }
  });
}
