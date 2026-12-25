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

/// BlazeFace short-range decoding shared by the native and web runners.
///
/// The model (`face_detector.tflite` from `face_landmarker.task`) takes a
/// 128x128 RGB letterboxed image in `[-1, 1]` and returns, for each of 896
/// SSD anchors, 16 regressors (box center, box size, 6 keypoints) and one
/// score logit. This file turns those tensors into faces in image pixels:
/// anchors, score threshold, box decode, weighted NMS and letterbox removal.
/// It is pure Dart and has no platform code, so it is unit tested directly.
///
/// The constants follow MediaPipe's `face_detection_short_range` graph
/// (mediapipe/modules/face_detection/face_detection_short_range.pbtxt and
/// face_detection.pbtxt).
///
/// Decode and post-processing are adapted from face_detection_tflite
/// (https://github.com/hugocornellier/face_detection_tflite).
library;

import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' show Offset, Rect;

import 'package:flutter_litert/flutter_litert.dart'
    show
        LetterboxParams,
        SSDAnchorOptions,
        computeLetterboxParams,
        generateAnchors,
        sigmoidClipped;

/// Model input width and height.
const int kInputSize = 128;

/// Number of SSD anchors (and output rows).
const int kNumAnchors = 896;

/// Regressors per anchor: 4 box values and 6 (x, y) keypoints.
const int kNumCoords = 16;

/// Number of face keypoints.
const int kNumKeypoints = 6;

/// MediaPipe `min_score_thresh`.
const double kMinScore = 0.5;

/// MediaPipe `min_suppression_threshold` (IoU) for weighted NMS.
const double kMinSuppressionThreshold = 0.3;

/// MediaPipe `score_clipping_thresh`.
const double kRawScoreLimit = 100.0;

/// SSD anchors of MediaPipe's short-range face detector
/// (`ssd_anchors_calculator` options in face_detection_short_range.pbtxt).
const SSDAnchorOptions kShortRangeAnchors = SSDAnchorOptions(
  numLayers: 4,
  minScale: 0.1484375,
  maxScale: 0.75,
  inputSizeHeight: kInputSize,
  inputSizeWidth: kInputSize,
  anchorOffsetX: 0.5,
  anchorOffsetY: 0.5,
  strides: [8, 16, 16, 16],
  aspectRatios: [1.0],
  reduceBoxesInLowestLayer: false,
  interpolatedScaleAspectRatio: 1.0,
  fixedAnchorSize: true,
);

/// Names of the 6 keypoints, in model output order. Same order and names as
/// MediaPipe's Face Detector (`FaceKeyPoint`): "right" and "left" are the
/// subject's, so on a non-mirrored image [rightEye] is on the left.
enum FaceKeypoint {
  /// Right eye.
  rightEye,

  /// Left eye.
  leftEye,

  /// Nose tip.
  noseTip,

  /// Mouth center.
  mouthCenter,

  /// Right ear tragion.
  rightEarTragion,

  /// Left ear tragion.
  leftEarTragion,
}

/// One detected face in image pixel coordinates.
class Face {
  /// Creates a face.
  const Face({
    required this.boundingBox,
    required this.score,
    required this.keypoints,
  });

  /// Face box in pixels of the image passed to the detector.
  final Rect boundingBox;

  /// Detection confidence in `0..1`.
  final double score;

  /// The 6 keypoints in pixels, indexed by [FaceKeypoint.index].
  final List<Offset> keypoints;
}

/// A detection in normalized (`0..1`) image coordinates.
class Detection {
  /// Creates a detection.
  const Detection(this.box, this.score, this.keypointsXY);

  /// `[xmin, ymin, xmax, ymax]`.
  final List<double> box;

  /// Score after sigmoid.
  final double score;

  /// Flattened keypoints `[x0, y0, x1, y1, ...]`.
  final List<double> keypointsXY;

  /// Converts to a [Face] in pixels of a [width] x [height] image.
  Face toFace(int width, int height) {
    final double w = width.toDouble();
    final double h = height.toDouble();
    return Face(
      boundingBox: Rect.fromLTRB(
        box[0] * w,
        box[1] * h,
        box[2] * w,
        box[3] * h,
      ),
      score: score,
      keypoints: <Offset>[
        for (int i = 0; i < keypointsXY.length; i += 2)
          Offset(keypointsXY[i] * w, keypointsXY[i + 1] * h),
      ],
    );
  }
}

/// Letterbox geometry for fitting a `srcWidth x srcHeight` image into the
/// square model input, keeping its aspect ratio and padding with black.
LetterboxParams letterboxFor(int srcWidth, int srcHeight) =>
    computeLetterboxParams(
      srcWidth: srcWidth,
      srcHeight: srcHeight,
      targetWidth: kInputSize,
      targetHeight: kInputSize,
    );

/// Decodes BlazeFace output tensors.
class BlazeFaceDecoder {
  /// Creates a decoder and its 896 anchors.
  BlazeFaceDecoder() : _anchors = generateAnchors(kShortRangeAnchors) {
    if (_anchors.length != kNumAnchors) {
      throw StateError('Expected $kNumAnchors anchors, got ${_anchors.length}');
    }
  }

  final List<List<double>> _anchors;

  /// Raw-logit equivalent of [kMinScore]: the sigmoid is monotonic, so
  /// comparing logits skips it for the anchors below threshold.
  static final double _rawScoreThreshold = math.log(
    kMinScore / (1.0 - kMinScore),
  );

  /// Turns the model outputs into faces in pixels of the source image.
  ///
  /// [regressors] is `[896, 16]` and [scores] is `[896, 1]`, both flattened.
  /// [letterbox] is the geometry used to build the input tensor.
  List<Face> decode(
    Float32List regressors,
    Float32List scores,
    LetterboxParams letterbox,
    int srcWidth,
    int srcHeight,
  ) {
    final List<Detection> candidates = <Detection>[];
    for (int i = 0; i < kNumAnchors; i++) {
      if (scores[i] < _rawScoreThreshold) continue;
      final Detection? d = _decodeAnchor(
        regressors,
        i,
        sigmoidClipped(scores[i], limit: kRawScoreLimit),
      );
      if (d != null) candidates.add(d);
    }
    final List<Detection> kept = weightedNmsDetections(
      candidates,
      kMinSuppressionThreshold,
    );
    return <Face>[
      for (final Detection d in kept)
        removeLetterbox(d, letterbox).toFace(srcWidth, srcHeight),
    ];
  }

  Detection? _decodeAnchor(Float32List raw, int i, double score) {
    const double scale = kInputSize * 1.0;
    final int base = i * kNumCoords;
    final double ax = _anchors[i][0];
    final double ay = _anchors[i][1];
    // MediaPipe reverse_output_order: the regressors are (x, y), not (y, x).
    final double xc = raw[base] / scale + ax;
    final double yc = raw[base + 1] / scale + ay;
    final double w = raw[base + 2] / scale;
    final double h = raw[base + 3] / scale;
    if (w <= 0 || h <= 0) return null;
    final List<double> kp = List<double>.filled(kNumKeypoints * 2, 0);
    for (int k = 0; k < kNumKeypoints; k++) {
      kp[2 * k] = raw[base + 4 + 2 * k] / scale + ax;
      kp[2 * k + 1] = raw[base + 5 + 2 * k] / scale + ay;
    }
    return Detection(
      <double>[xc - w * 0.5, yc - h * 0.5, xc + w * 0.5, yc + h * 0.5],
      score,
      kp,
    );
  }
}

/// MediaPipe's weighted non-max suppression.
///
/// Detections are taken by descending score. Each one absorbs every
/// remaining detection whose IoU with it is above [iouThreshold], and its box
/// and keypoints become the score-weighted average of the cluster. The score
/// stays that of the best detection.
List<Detection> weightedNmsDetections(
  List<Detection> detections,
  double iouThreshold,
) {
  final List<Detection> remaining = List<Detection>.of(detections)
    ..sort((Detection a, Detection b) => b.score.compareTo(a.score));
  final List<Detection> out = <Detection>[];
  while (remaining.isNotEmpty) {
    final Detection top = remaining.first;
    final List<Detection> cluster = <Detection>[];
    final List<Detection> rest = <Detection>[];
    for (final Detection d in remaining) {
      (_iou(top.box, d.box) > iouThreshold || identical(d, top)
              ? cluster
              : rest)
          .add(d);
    }
    double total = 0;
    final List<double> box = List<double>.filled(4, 0);
    final List<double> kp = List<double>.filled(top.keypointsXY.length, 0);
    for (final Detection d in cluster) {
      total += d.score;
      for (int j = 0; j < 4; j++) {
        box[j] += d.box[j] * d.score;
      }
      for (int j = 0; j < kp.length; j++) {
        kp[j] += d.keypointsXY[j] * d.score;
      }
    }
    for (int j = 0; j < 4; j++) {
      box[j] /= total;
    }
    for (int j = 0; j < kp.length; j++) {
      kp[j] /= total;
    }
    out.add(Detection(box, top.score, kp));
    remaining
      ..clear()
      ..addAll(rest);
  }
  return out;
}

double _iou(List<double> a, List<double> b) {
  final double iw = math.min(a[2], b[2]) - math.max(a[0], b[0]);
  final double ih = math.min(a[3], b[3]) - math.max(a[1], b[1]);
  if (iw <= 0 || ih <= 0) return 0;
  final double inter = iw * ih;
  final double union =
      (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union <= 0 ? 0 : inter / union;
}

/// Maps a detection from letterboxed model-input coordinates back to
/// normalized coordinates of the source image.
Detection removeLetterbox(Detection d, LetterboxParams lb) {
  final double pl = lb.padLeft / kInputSize;
  final double pt = lb.padTop / kInputSize;
  final double sx = lb.newWidth / kInputSize;
  final double sy = lb.newHeight / kInputSize;
  return Detection(
    <double>[
      (d.box[0] - pl) / sx,
      (d.box[1] - pt) / sy,
      (d.box[2] - pl) / sx,
      (d.box[3] - pt) / sy,
    ],
    d.score,
    <double>[
      for (int i = 0; i < d.keypointsXY.length; i += 2) ...<double>[
        (d.keypointsXY[i] - pl) / sx,
        (d.keypointsXY[i + 1] - pt) / sy,
      ],
    ],
  );
}

/// Finds the regressors and scores outputs by their byte sizes, since
/// runtimes do not all list a model's outputs in the same order.
///
/// Throws [StateError] when the model is not a BlazeFace short-range
/// detector with a 128x128 float input.
({int regressors, int scores}) blazeFaceOutputIndices(
  List<int> inputByteSizes,
  List<int> outputByteSizes,
) {
  const int regressorBytes = kNumAnchors * kNumCoords * 4;
  const int scoreBytes = kNumAnchors * 4;
  final int r = outputByteSizes.indexOf(regressorBytes);
  final int s = outputByteSizes.indexOf(scoreBytes);
  if (inputByteSizes.length != 1 ||
      inputByteSizes.single != kInputSize * kInputSize * 3 * 4 ||
      outputByteSizes.length != 2 ||
      r < 0 ||
      s < 0) {
    throw StateError(
      'Not a BlazeFace short-range model: inputs $inputByteSizes bytes, '
      'outputs $outputByteSizes bytes',
    );
  }
  return (regressors: r, scores: s);
}
