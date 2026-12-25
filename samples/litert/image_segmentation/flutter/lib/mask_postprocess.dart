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

import 'segmentation_types.dart';

/// Normalizes interleaved uint8 RGBA bytes to NHWC float32 RGB in `[-1, 1]`.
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

/// Computes per-pixel argmax class indices and normalized class coverage.
({Uint8List classMap, List<double> fractions}) argmaxClasses(
  Float32List scores, {
  required int pixelCount,
  int classCount = kClassCount,
}) {
  if (scores.length < pixelCount * classCount) {
    throw ArgumentError.value(
      scores.length,
      'scores.length',
      'Expected at least ${pixelCount * classCount} floats.',
    );
  }
  final classMap = Uint8List(pixelCount);
  final counts = List<int>.filled(classCount, 0);

  for (var i = 0; i < pixelCount; i++) {
    final base = i * classCount;
    var bestClass = 0;
    var bestScore = scores[base];
    for (var c = 1; c < classCount; c++) {
      final value = scores[base + c];
      if (value > bestScore) {
        bestScore = value;
        bestClass = c;
      }
    }
    classMap[i] = bestClass;
    counts[bestClass]++;
  }

  final fractions = pixelCount == 0
      ? List<double>.filled(classCount, 0)
      : [for (final count in counts) count / pixelCount];
  return (classMap: classMap, fractions: fractions);
}

/// Masks and composites produced by [postprocessSegmentation].
typedef SegmentationPostprocessOutput = ({
  Uint8List maskRgba,
  Uint8List overlayRgba,
  Uint8List blurredBgRgba,
  List<double> fractions,
});

/// Runs argmax, mask, overlay, and background-blur compositing in one call.
///
/// Takes and returns only sendable values so it can run in a background
/// isolate via `compute()`.
SegmentationPostprocessOutput postprocessSegmentation(
  ({Float32List scores, Uint8List rgba, Uint8List blurredRgba}) input,
) {
  final pixelCount = input.rgba.length ~/ 4;
  final (:classMap, :fractions) = argmaxClasses(
    input.scores,
    pixelCount: pixelCount,
  );
  return (
    maskRgba: buildMaskRgba(classMap),
    overlayRgba: compositeOverlayRgba(input.rgba, classMap),
    blurredBgRgba: compositeBackgroundBlurRgba(
      input.rgba,
      input.blurredRgba,
      classMap,
    ),
    fractions: fractions,
  );
}

/// Converts a [classMap] to an RGBA image with [kSegmentationClasses] colors.
Uint8List buildMaskRgba(
  Uint8List classMap, {
  bool transparentBackground = false,
  int foregroundAlpha = 255,
}) {
  final pixelCount = classMap.length;
  final out = Uint8List(pixelCount * 4);
  for (var i = 0; i < pixelCount; i++) {
    final clsIndex = classMap[i].clamp(0, kSegmentationClasses.length - 1);
    final color = kSegmentationClasses[clsIndex].color;
    final dst = i * 4;
    out[dst] = (color.r * 255.0).round();
    out[dst + 1] = (color.g * 255.0).round();
    out[dst + 2] = (color.b * 255.0).round();
    out[dst + 3] = (clsIndex == 0 && transparentBackground)
        ? 0
        : foregroundAlpha;
  }
  return out;
}

/// Blends foreground segmentation classes over [baseRgba].
Uint8List compositeOverlayRgba(
  Uint8List baseRgba,
  Uint8List classMap, {
  double opacity = 0.55,
}) {
  final pixelCount = classMap.length;
  final out = Uint8List(pixelCount * 4);
  final clamped = opacity.clamp(0.0, 1.0);
  final inv = 1.0 - clamped;

  for (var i = 0; i < pixelCount; i++) {
    final clsIndex = classMap[i].clamp(0, kSegmentationClasses.length - 1);
    final offset = i * 4;
    if (clsIndex == 0) {
      out[offset] = baseRgba[offset];
      out[offset + 1] = baseRgba[offset + 1];
      out[offset + 2] = baseRgba[offset + 2];
      out[offset + 3] = 255;
      continue;
    }
    final color = kSegmentationClasses[clsIndex].color;
    final cr = color.r * 255.0;
    final cg = color.g * 255.0;
    final cb = color.b * 255.0;
    out[offset] = (baseRgba[offset] * inv + cr * clamped).round().clamp(0, 255);
    out[offset + 1] = (baseRgba[offset + 1] * inv + cg * clamped).round().clamp(
      0,
      255,
    );
    out[offset + 2] = (baseRgba[offset + 2] * inv + cb * clamped).round().clamp(
      0,
      255,
    );
    out[offset + 3] = 255;
  }
  return out;
}

/// Keeps foreground pixels from [sharpRgba] and swaps background (`class == 0`)
/// pixels with [blurredRgba].
Uint8List compositeBackgroundBlurRgba(
  Uint8List sharpRgba,
  Uint8List blurredRgba,
  Uint8List classMap,
) {
  final pixelCount = classMap.length;
  final out = Uint8List(pixelCount * 4);
  for (var i = 0; i < pixelCount; i++) {
    final src = classMap[i] == 0 ? blurredRgba : sharpRgba;
    final offset = i * 4;
    out[offset] = src[offset];
    out[offset + 1] = src[offset + 1];
    out[offset + 2] = src[offset + 2];
    out[offset + 3] = 255;
  }
  return out;
}

/// Lightweight separable box blur on RGBA pixels (used on the web backend).
Uint8List boxBlurRgba(
  Uint8List rgba, {
  required int width,
  required int height,
  int radius = 5,
}) {
  if (radius <= 0 || width <= 0 || height <= 0) {
    return Uint8List.fromList(rgba);
  }
  final temp = Uint8List(rgba.length);
  final out = Uint8List(rgba.length);

  // Horizontal pass.
  for (var y = 0; y < height; y++) {
    final row = y * width;
    for (var x = 0; x < width; x++) {
      var r = 0;
      var g = 0;
      var b = 0;
      var count = 0;
      final start = math.max(0, x - radius);
      final end = math.min(width - 1, x + radius);
      for (var sx = start; sx <= end; sx++) {
        final idx = (row + sx) * 4;
        r += rgba[idx];
        g += rgba[idx + 1];
        b += rgba[idx + 2];
        count++;
      }
      final dst = (row + x) * 4;
      temp[dst] = r ~/ count;
      temp[dst + 1] = g ~/ count;
      temp[dst + 2] = b ~/ count;
      temp[dst + 3] = 255;
    }
  }

  // Vertical pass.
  for (var x = 0; x < width; x++) {
    for (var y = 0; y < height; y++) {
      var r = 0;
      var g = 0;
      var b = 0;
      var count = 0;
      final start = math.max(0, y - radius);
      final end = math.min(height - 1, y + radius);
      for (var sy = start; sy <= end; sy++) {
        final idx = (sy * width + x) * 4;
        r += temp[idx];
        g += temp[idx + 1];
        b += temp[idx + 2];
        count++;
      }
      final dst = (y * width + x) * 4;
      out[dst] = r ~/ count;
      out[dst + 1] = g ~/ count;
      out[dst + 2] = b ~/ count;
      out[dst + 3] = 255;
    }
  }
  return out;
}

/// Deterministic non-degenerate ramp input for backend agreement checks.
Float32List buildVerificationRamp(int length) {
  final ramp = Float32List(length);
  for (var i = 0; i < length; i++) {
    // Prime modulus 251 prevents alignment with row or channel strides.
    ramp[i] = ((i % 251) / 125.5) - 1.0;
  }
  return ramp;
}

/// [compareOutputs] with default settings, in a form `compute()` can call.
VerificationSummary compareOutputPair(
  ({Float32List actual, Float32List reference}) pair,
) => compareOutputs(pair.actual, pair.reference);

/// Share of pixels whose argmax class is the same in [actual] and [reference],
/// or null when the lengths do not form whole pixels of [classCount] scores.
double? classAgreement(
  Float32List actual,
  Float32List reference, {
  int classCount = kClassCount,
}) {
  if (actual.length != reference.length ||
      reference.isEmpty ||
      reference.length % classCount != 0) {
    return null;
  }
  final pixelCount = reference.length ~/ classCount;
  final a = argmaxClasses(
    actual,
    pixelCount: pixelCount,
    classCount: classCount,
  );
  final r = argmaxClasses(
    reference,
    pixelCount: pixelCount,
    classCount: classCount,
  );
  var same = 0;
  for (var i = 0; i < pixelCount; i++) {
    if (a.classMap[i] == r.classMap[i]) same++;
  }
  return same / pixelCount;
}

/// Compares [actual] against [reference] relative to the reference output span,
/// and reports the per-pixel class agreement when the shapes allow it.
VerificationSummary compareOutputs(
  Float32List actual,
  Float32List reference, {
  double tolerance = kVerificationTolerance,
  int classCount = kClassCount,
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
    classAgreement: classAgreement(actual, reference, classCount: classCount),
  );
}
