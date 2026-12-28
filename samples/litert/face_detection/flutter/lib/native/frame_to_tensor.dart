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

/// Pure Dart camera frame preprocessing for BlazeFace.
///
/// Turns a flutter_litert [CameraFrame] (BGRA, RGBA or YUV 4:2:0, with an
/// optional rotation) straight into the letterboxed 128x128 RGB float input,
/// in one pass: every model pixel is a bilinear sample of the rotated camera
/// image, so no intermediate color-converted, resized or rotated copy is made.
///
/// Rotation only swaps or mirrors the axes, so each raw byte offset is the sum
/// of a part that depends on the output column and a part that depends on the
/// output row. Those parts are computed once per column and row, and the
/// per-pixel loop is four table lookups and a weighted sum.
library;

import 'dart:typed_data';
import 'dart:ui' show Size;

import 'package:flutter_litert/native.dart';

import '../blazeface.dart';

/// Writes the letterboxed, `[-1, 1]`-normalized RGB model input for [frame]
/// into [buffer] (`kInputSize * kInputSize * 3` floats).
///
/// Returns the letterbox geometry for the detection image, which is the
/// upright frame scaled so its longer side is at most [maxDim] (the same size
/// [detectionSize] reports). Decode boxes with that geometry and size.
({LetterboxParams letterbox, int width, int height}) cameraFrameToTensor(
  CameraFrame frame,
  Float32List buffer, {
  required int maxDim,
}) {
  final CameraFrameRotation? rotation = frame.rotation;
  final int vw = frame.visibleWidth;
  final int vh = frame.visibleHeight;
  final Size size = detectionSize(
    width: vw,
    height: vh,
    rotation: rotation,
    maxDim: maxDim,
  );
  final int dw = size.width.toInt();
  final int dh = size.height.toInt();
  final LetterboxParams lb = letterboxFor(dw, dh);

  // Upright (rotated) image size at full visible camera resolution. For an
  // odd-size YUV frame, flutter_litert pads width/height to even dimensions
  // while visibleWidth/visibleHeight stay the real top-left image size.
  final bool swap =
      rotation == CameraFrameRotation.cw90 ||
      rotation == CameraFrameRotation.cw270;
  final int uprightW = swap ? vh : vw;
  final int uprightH = swap ? vw : vh;

  // Bilinear taps along each output axis, in upright coordinates, using the
  // half-pixel convention of OpenCV's INTER_LINEAR resize.
  final _Taps cols = _Taps(lb.newWidth, uprightW);
  final _Taps rows = _Taps(lb.newHeight, uprightH);

  // Raw frame coordinate of each tap. No rotation: x = u, y = v.
  // cw90: x = v, y = H - 1 - u. cw180: x = W - 1 - u, y = H - 1 - v.
  // cw270: x = W - 1 - v, y = u.
  final int w = frame.width;
  final int h = frame.height;
  final bool flipCols =
      rotation == CameraFrameRotation.cw180 ||
      rotation == CameraFrameRotation.cw90;
  final bool flipRows =
      rotation == CameraFrameRotation.cw180 ||
      rotation == CameraFrameRotation.cw270;
  if (flipCols) cols.flip(swap ? vh : vw);
  if (flipRows) rows.flip(swap ? vw : vh);

  buffer.fillRange(0, buffer.length, -1.0);
  switch (frame.conversion) {
    case CameraFrameConversion.bgra2bgr:
    case CameraFrameConversion.rgba2bgr:
      final int rowBytes = frame.strideCols * 4;
      // Byte offset of raw (x, y) is x * 4 + y * rowBytes.
      cols.setOffsets(swap ? rowBytes : 4);
      rows.setOffsets(swap ? 4 : rowBytes);
      final bool bgr = frame.conversion == CameraFrameConversion.bgra2bgr;
      _samplePacked(
        frame.bytes,
        cols,
        rows,
        lb,
        buffer,
        bgr ? 2 : 0,
        bgr ? 0 : 2,
      );
    case CameraFrameConversion.yuv2bgrNv12:
    case CameraFrameConversion.yuv2bgrNv21:
    case CameraFrameConversion.yuv2bgrI420:
      final bool i420 = frame.conversion == CameraFrameConversion.yuv2bgrI420;
      // Luma at x + y * w; chroma at (x >> 1) * step + (y >> 1) * chromaRow.
      final int step = i420 ? 1 : 2;
      final int chromaRow = i420 ? w >> 1 : w;
      cols.setOffsets(swap ? w : 1, swap ? chromaRow : step);
      rows.setOffsets(swap ? 1 : w, swap ? step : chromaRow);
      final int base = w * h;
      final (int uOffset, int vOffset) = switch (frame.conversion) {
        CameraFrameConversion.yuv2bgrNv21 => (base + 1, base),
        CameraFrameConversion.yuv2bgrI420 => (base, base + (w >> 1) * (h >> 1)),
        _ => (base, base + 1),
      };
      _sampleYuv(frame.bytes, cols, rows, lb, buffer, uOffset, vOffset);
  }
  return (letterbox: lb, width: dw, height: dh);
}

/// Bilinear samples of a 4-byte-per-pixel frame; [r] and [b] are the red and
/// blue byte indices within a pixel.
void _samplePacked(
  Uint8List bytes,
  _Taps cols,
  _Taps rows,
  LetterboxParams lb,
  Float32List out,
  int r,
  int b,
) {
  for (int oy = 0; oy < lb.newHeight; oy++) {
    final double fy = rows.f[oy];
    final int row0 = rows.o0[oy];
    final int row1 = rows.o1[oy];
    int o = ((oy + lb.padTop) * kInputSize + lb.padLeft) * 3;
    for (int ox = 0; ox < lb.newWidth; ox++) {
      final double fx = cols.f[ox];
      final double w00 = (1 - fx) * (1 - fy);
      final double w01 = fx * (1 - fy);
      final double w10 = (1 - fx) * fy;
      final double w11 = fx * fy;
      final int p00 = row0 + cols.o0[ox];
      final int p01 = row0 + cols.o1[ox];
      final int p10 = row1 + cols.o0[ox];
      final int p11 = row1 + cols.o1[ox];
      out[o++] = _norm(
        w00 * bytes[p00 + r] +
            w01 * bytes[p01 + r] +
            w10 * bytes[p10 + r] +
            w11 * bytes[p11 + r],
      );
      out[o++] = _norm(
        w00 * bytes[p00 + 1] +
            w01 * bytes[p01 + 1] +
            w10 * bytes[p10 + 1] +
            w11 * bytes[p11 + 1],
      );
      out[o++] = _norm(
        w00 * bytes[p00 + b] +
            w01 * bytes[p01 + b] +
            w10 * bytes[p10 + b] +
            w11 * bytes[p11 + b],
      );
    }
  }
}

/// Bilinear samples of a YUV 4:2:0 frame. Each luma tap takes the chroma of
/// its own 2x2 block (as `cvtColor` does); Y, U and V are interpolated, then
/// converted with BT.601 limited range, the conversion `cvtColor` uses.
void _sampleYuv(
  Uint8List bytes,
  _Taps cols,
  _Taps rows,
  LetterboxParams lb,
  Float32List out,
  int uOffset,
  int vOffset,
) {
  for (int oy = 0; oy < lb.newHeight; oy++) {
    final double fy = rows.f[oy];
    final int row0 = rows.o0[oy];
    final int row1 = rows.o1[oy];
    final int chromaRow0 = rows.c0[oy];
    final int chromaRow1 = rows.c1[oy];
    int o = ((oy + lb.padTop) * kInputSize + lb.padLeft) * 3;
    for (int ox = 0; ox < lb.newWidth; ox++) {
      final double fx = cols.f[ox];
      final double w00 = (1 - fx) * (1 - fy);
      final double w01 = fx * (1 - fy);
      final double w10 = (1 - fx) * fy;
      final double w11 = fx * fy;
      final int col0 = cols.o0[ox];
      final int col1 = cols.o1[ox];
      final double y =
          w00 * _luma(bytes[row0 + col0]) +
          w01 * _luma(bytes[row0 + col1]) +
          w10 * _luma(bytes[row1 + col0]) +
          w11 * _luma(bytes[row1 + col1]);
      final int c00 = chromaRow0 + cols.c0[ox];
      final int c01 = chromaRow0 + cols.c1[ox];
      final int c10 = chromaRow1 + cols.c0[ox];
      final int c11 = chromaRow1 + cols.c1[ox];
      final double u =
          w00 * bytes[c00 + uOffset] +
          w01 * bytes[c01 + uOffset] +
          w10 * bytes[c10 + uOffset] +
          w11 * bytes[c11 + uOffset] -
          128;
      final double v =
          w00 * bytes[c00 + vOffset] +
          w01 * bytes[c01 + vOffset] +
          w10 * bytes[c10 + vOffset] +
          w11 * bytes[c11 + vOffset] -
          128;
      final double luma = 1.164 * y;
      out[o++] = _norm(_clamp255(luma + 1.596 * v));
      out[o++] = _norm(_clamp255(luma - 0.391 * u - 0.813 * v));
      out[o++] = _norm(_clamp255(luma + 2.018 * u));
    }
  }
}

int _luma(int y) => y < 16 ? 0 : y - 16;

double _clamp255(double v) => v < 0 ? 0 : (v > 255 ? 255 : v);

double _norm(double v) => v / 127.5 - 1.0;

/// The two source indices, and the weight of the second, for each of
/// [outSize] output samples over a source axis of [srcSize] pixels, plus the
/// byte offset parts those indices contribute.
class _Taps {
  _Taps(int outSize, int srcSize)
    : i0 = Int32List(outSize),
      i1 = Int32List(outSize),
      f = Float64List(outSize),
      o0 = Int32List(outSize),
      o1 = Int32List(outSize),
      c0 = Int32List(outSize),
      c1 = Int32List(outSize) {
    final double scale = srcSize / outSize;
    for (int i = 0; i < outSize; i++) {
      double s = (i + 0.5) * scale - 0.5;
      if (s < 0) s = 0;
      int s0 = s.floor();
      double frac = s - s0;
      if (s0 >= srcSize - 1) {
        s0 = srcSize - 1;
        frac = 0;
      }
      i0[i] = s0;
      i1[i] = s0 + 1 < srcSize ? s0 + 1 : s0;
      f[i] = frac;
    }
  }

  final Int32List i0;
  final Int32List i1;
  final Float64List f;

  /// Offset parts for packed bytes or luma.
  final Int32List o0;
  final Int32List o1;

  /// Offset parts for chroma (YUV only).
  final Int32List c0;
  final Int32List c1;

  /// Mirrors the indices on an axis of [n] pixels.
  void flip(int n) {
    for (int i = 0; i < i0.length; i++) {
      i0[i] = n - 1 - i0[i];
      i1[i] = n - 1 - i1[i];
    }
  }

  /// Sets the offset parts: index * [stride], and (index >> 1) *
  /// [chromaStride] for chroma.
  void setOffsets(int stride, [int chromaStride = 0]) {
    for (int i = 0; i < i0.length; i++) {
      o0[i] = i0[i] * stride;
      o1[i] = i1[i] * stride;
      c0[i] = (i0[i] >> 1) * chromaStride;
      c1[i] = (i1[i] >> 1) * chromaStride;
    }
  }
}
