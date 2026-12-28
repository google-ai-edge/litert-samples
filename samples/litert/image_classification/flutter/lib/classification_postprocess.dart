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

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_litert/flutter_litert.dart'
    show CameraFrame, CameraFrameConversion, CameraFrameRotation;

import 'classification_types.dart';

/// Splits a newline-delimited label file, dropping trailing blank lines.
List<String> parseLabels(String raw) {
  final lines = raw.replaceAll('\r\n', '\n').split('\n');
  while (lines.isNotEmpty && lines.last.trim().isEmpty) {
    lines.removeLast();
  }
  return lines.map((line) => line.trim()).toList(growable: false);
}

/// Normalizes tightly packed uint8 RGB bytes to NHWC float32 in `[-1, 1]`.
Float32List normalizeRgbToFloat32(Uint8List rgb, int pixelCount) {
  if (rgb.length < pixelCount * 3) {
    throw ArgumentError.value(
      rgb.length,
      'rgb.length',
      'Expected at least ${pixelCount * 3} bytes for $pixelCount RGB pixels.',
    );
  }
  final out = Float32List(pixelCount * 3);
  const invHalf = 1.0 / 127.5;
  for (var i = 0; i < pixelCount * 3; i++) {
    out[i] = (rgb[i] - 127.5) * invHalf;
  }
  return out;
}

/// Normalizes tightly packed uint8 RGBA bytes to NHWC float32 RGB in `[-1, 1]`.
Float32List normalizeRgbaToFloat32(Uint8List rgba, int pixelCount) {
  if (rgba.length < pixelCount * 4) {
    throw ArgumentError.value(
      rgba.length,
      'rgba.length',
      'Expected at least ${pixelCount * 4} bytes for $pixelCount RGBA pixels.',
    );
  }
  final out = Float32List(pixelCount * 3);
  const invHalf = 1.0 / 127.5;
  for (var i = 0; i < pixelCount; i++) {
    final src = i * 4;
    final dst = i * 3;
    out[dst] = (rgba[src] - 127.5) * invHalf;
    out[dst + 1] = (rgba[src + 1] - 127.5) * invHalf;
    out[dst + 2] = (rgba[src + 2] - 127.5) * invHalf;
  }
  return out;
}

/// Resizes a 4-channel packed RGBA/BGRA [CameraFrame] (honoring `strideCols`
/// and optional `rotation`) directly into NHWC float32 RGB in `[-1, 1]`.
///
/// Used on Flutter Web where `camera_web` streams packed `rgba8888` frames.
Float32List resizePacked4CameraFrameToFloat32(
  CameraFrame frame, {
  int targetSize = kModelInputSize,
}) {
  final isBgra = switch (frame.conversion) {
    CameraFrameConversion.bgra2bgr => true,
    CameraFrameConversion.rgba2bgr => false,
    _ => throw UnsupportedError(
      'Web frame sampler expects RGBA/BGRA, got ${frame.conversion}.',
    ),
  };
  final srcW = frame.width;
  final srcH = frame.height;
  final strideBytes = frame.strideCols * 4;
  if (srcW <= 0 || srcH <= 0 || frame.bytes.length < srcH * strideBytes) {
    throw ArgumentError(
      'Invalid packed frame buffer (${frame.bytes.length} bytes for '
      '$srcW×$srcH, strideCols=${frame.strideCols}).',
    );
  }

  final out = Float32List(targetSize * targetSize * 3);
  final bytes = frame.bytes;
  final rOff = isBgra ? 2 : 0;
  const gOff = 1;
  final bOff = isBgra ? 0 : 2;
  const invHalf = 1.0 / 127.5;

  final rotated90 =
      frame.rotation == CameraFrameRotation.cw90 ||
      frame.rotation == CameraFrameRotation.cw270;
  final effW = rotated90 ? srcH : srcW;
  final effH = rotated90 ? srcW : srcH;

  var dst = 0;
  for (var ty = 0; ty < targetSize; ty++) {
    final fy = ((ty + 0.5) * effH / targetSize) - 0.5;
    final y0 = fy.floor().clamp(0, effH - 1);
    for (var tx = 0; tx < targetSize; tx++) {
      final fx = ((tx + 0.5) * effW / targetSize) - 0.5;
      final x0 = fx.floor().clamp(0, effW - 1);

      final (sx, sy) = switch (frame.rotation) {
        null => (x0, y0),
        CameraFrameRotation.cw90 => (y0, srcH - 1 - x0),
        CameraFrameRotation.cw180 => (srcW - 1 - x0, srcH - 1 - y0),
        CameraFrameRotation.cw270 => (srcW - 1 - y0, x0),
      };

      final idx = sy * strideBytes + sx * 4;
      out[dst++] = (bytes[idx + rOff] - 127.5) * invHalf;
      out[dst++] = (bytes[idx + gOff] - 127.5) * invHalf;
      out[dst++] = (bytes[idx + bOff] - 127.5) * invHalf;
    }
  }
  return out;
}

/// Converts raw model output to probabilities (if needed) and returns up to
/// [topK] predictions scoring at least [threshold], sorted descending.
List<ClassificationPrediction> topKPredictions(
  Float32List scores,
  List<String> labels, {
  int topK = kDefaultTopK,
  double threshold = kDefaultThreshold,
}) {
  if (scores.isEmpty || topK <= 0) return const [];

  var minVal = scores[0];
  var maxVal = scores[0];
  var sum = 0.0;
  for (var i = 0; i < scores.length; i++) {
    final v = scores[i];
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
    sum += v;
  }

  final alreadyProbabilities =
      minVal >= -1e-4 && maxVal <= 1.001 && sum >= 0.95 && sum <= 1.05;

  final List<double> probs;
  if (alreadyProbabilities) {
    probs = [for (var i = 0; i < scores.length; i++) scores[i].clamp(0.0, 1.0)];
  } else {
    var expSum = 0.0;
    final exps = List<double>.filled(scores.length, 0);
    for (var i = 0; i < scores.length; i++) {
      final e = math.exp(scores[i] - maxVal);
      exps[i] = e;
      expSum += e;
    }
    probs = expSum > 0
        ? [for (final e in exps) e / expSum]
        : List<double>.filled(scores.length, 0);
  }

  final candidates = <ClassificationPrediction>[];
  for (var i = 0; i < probs.length; i++) {
    final score = probs[i];
    if (score >= threshold) {
      candidates.add(
        ClassificationPrediction(
          index: i,
          label: i < labels.length ? labels[i] : 'Class $i',
          score: score,
        ),
      );
    }
  }
  candidates.sort((a, b) => b.score.compareTo(a.score));
  if (candidates.length <= topK) return candidates;
  return candidates.sublist(0, topK);
}

/// Deterministic non-degenerate ramp input for backend agreement checks.
Float32List buildVerificationRamp(int length) {
  final ramp = Float32List(length);
  for (var i = 0; i < length; i++) {
    ramp[i] = ((i % 251) / 125.5) - 1.0;
  }
  return ramp;
}

/// Compares [actual] against [reference] relative to the reference output span.
VerificationSummary compareOutputs(
  Float32List actual,
  Float32List reference, {
  double tolerance = kVerificationTolerance,
}) {
  if (actual.length != reference.length || reference.isEmpty) {
    return VerificationSummary(
      agrees: false,
      maxAbsDeviation: double.nan,
      outputRange: double.nan,
      relativeDeviation: double.nan,
      note: 'Shape mismatch (${actual.length} vs ${reference.length}).',
    );
  }
  var minRef = reference[0];
  var maxRef = reference[0];
  var maxAbs = 0.0;
  for (var i = 0; i < reference.length; i++) {
    final a = actual[i];
    final r = reference[i];
    if (!a.isFinite || !r.isFinite) {
      return const VerificationSummary(
        agrees: false,
        maxAbsDeviation: double.nan,
        outputRange: double.nan,
        relativeDeviation: double.nan,
        note: 'Non-finite value encountered.',
      );
    }
    if (r < minRef) minRef = r;
    if (r > maxRef) maxRef = r;
    final diff = (a - r).abs();
    if (diff > maxAbs) maxAbs = diff;
  }
  final range = maxRef - minRef;
  final relative = range > 0 ? maxAbs / range : (maxAbs == 0 ? 0.0 : 1.0);
  return VerificationSummary(
    agrees: relative <= tolerance,
    maxAbsDeviation: maxAbs,
    outputRange: range,
    relativeDeviation: relative,
  );
}
