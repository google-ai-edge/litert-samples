# Detector contract, preprocessing and decoding

Part of the `litert-flutter-tflite` skill. Reference code:
[detector_codec.dart](https://github.com/google-ai-edge/litert-samples/blob/main/samples/litert/flutter/lib/data/services/detector/detector_codec.dart),
[detector_engine.dart](https://github.com/google-ai-edge/litert-samples/blob/main/samples/litert/flutter/lib/data/services/detector/detector_engine.dart),
[detector_spec.dart](https://github.com/google-ai-edge/litert-samples/blob/main/samples/litert/flutter/lib/domain/models/detector_spec.dart),
[prune_yolo26n_head.py](https://github.com/google-ai-edge/litert-samples/blob/main/samples/litert/flutter/tool/prune_yolo26n_head.py).

## Contents

- Write the contract before the code
- Why the reference file is derived
- Letterbox
- Fold rotation, letterbox and conversion into one table
- Pixel formats
- Decode (raw head, top-k in Dart)
- Class names
- Check the numbers

## Write the contract before the code

For every model, fix and write down:

| Item | The reference detector (YOLO26n, raw-head file) |
|---|---|
| Input | `[1, 3, 640, 640]` NCHW float32 |
| Channel order and scale | RGB, value / 255 |
| Resize policy | Letterbox: keep aspect, centre, pad value 114 (as 114 / 255) |
| Output | `[1, 8400, 84]`: per anchor, 4 box corners in input pixels (x1 y1 x2 y2), then 80 class scores already through a sigmoid |
| Decode | Keep every (anchor, class) with score >= threshold, sort, take the top K; no NMS because the model's one-to-one head already predicts without it |
| Back-transform | Subtract pad, divide by ratio, clamp to the upright frame |

A model from another family has another contract: a different channel order
or scaling, or grid-relative boxes that need a grid and stride decode and NMS; an SSD-style model with an in-graph NMS emits
final boxes and often quantized I/O (use `Interpreter`). Read the file's real
tensors before trusting a card: their shapes from the `Interpreter`'s input
and output tensors, or offline. `CompiledModel` gives byte sizes only
(`inputByteSizes`, `outputByteSizes`), and those cannot tell NCHW from NHWC
or `[1, 84, 8400]` from `[1, 8400, 84]`.

Assert the sizes at load (`3 * 640 * 640 * 4` input bytes, `8400 * 84 * 4`
output bytes in the reference) so a wrong file fails with a message that names
the file, not as garbage boxes.

## Why the reference file is derived

The original export ends in an in-graph selection head (TopK, GatherND, int64
ops) that the GPU accelerator cannot place. A GPU-only `CompiledModel` fails
to compile on it, and a `{gpu, cpu}` set leaves part of the graph on the CPU.
The reference app cuts the graph at the `[1, 8400, 84]` tensor with
`tool/prune_yolo26n_head.py` (and sets the `ADD` opcode to version 1, exact
since all remaining adds are float32) and does the selection in Dart. The
general lesson: when the GPU cannot place the tail of a graph, cut the tail and
decode on the host. For a conversion that keeps every op GPU-placeable, see the
`gpu-clean-conversion` skill.

Note: the `ADD` change was for the Metal accelerator of LiteRT 2.1.5
(flutter_litert 3.9.x on macOS), which rejected `ADD` above version 2; it is not
re-measured on flutter_litert 4.x (LiteRT 2.4.1 in 4.5.0).

## Letterbox

On the upright frame (after rotation):

```text
ratio = min(size / uprightW, size / uprightH)
newW = round(uprightW * ratio);  newH = round(uprightH * ratio)
padX = (size - newW) ~/ 2;       padY = (size - newH) ~/ 2
unX(x) = clamp((x - padX) / ratio, 0, uprightW)    // model px -> frame px
unY(y) = clamp((y - padY) / ratio, 0, uprightH)
```

Mapping is nearest-neighbour: the destination pixel `(x, y)` reads source
`(floor((x + 0.5) / ratio), floor((y + 0.5) / ratio))`, clamped to the frame.
Fill the whole input with the pad value first, then write the resized area.

## Fold rotation, letterbox and conversion into one table

Per stream shape (format, width, height, rotation, strides) build once:

- `dstOffset[i]`: where destination pixel `i` lands in one NCHW plane
  (`(y + padY) * size + x + padX`),
- `srcIdx[i]`: the byte offset of the source pixel (and `uvIdx[i]` for YUV).

Each frame is then one loop with no per-pixel branching on rotation. Rotation
by `rot` clockwise maps an upright `(ux, uy)` to the sensor buffer:

| rot | srcX | srcY |
|---|---|---|
| 0 | `ux` | `uy` |
| 90 | `uy` | `srcH - 1 - ux` |
| 180 | `srcW - 1 - ux` | `srcH - 1 - uy` |
| 270 | `srcW - 1 - uy` | `ux` |

(`srcW`, `srcH` are the sensor buffer's size.) Cache a few plans (the app keeps
8) keyed by the stream shape, since a camera restart or a rotation changes it.

## Pixel formats

- **BGRA** (iOS, macOS, Linux camera plugin): bytes are B G R A. Read
  `px[si + 2]` for R and `px[si]` for B. For RGBA swap those two. Index with
  `y * bytesPerRow + x * 4`.
- **NV21** (CameraX on Android): one plane, Y with `rowStride`, then V and U
  interleaved after `rowStride * height` bytes; V first, so `u = vu + 1`,
  `v = vu`, pixel stride 2.
- **YUV420, three planes**: use each plane's `bytesPerRow` and the U and V
  `bytesPerPixel`; the chroma index of pixel `(x, y)` is
  `(y >> 1) * uvRowStride + (x >> 1) * uvPixelStride`.
- **YUV to RGB**, integer BT.601 as in the reference (`yy = Y << 10`,
  `u = U - 128`, `v = V - 128`):
  `r = (yy + 1436 v) >> 10`, `g = (yy - 352 u - 731 v) >> 10`,
  `b = (yy + 1815 u) >> 10`, each clamped to 0..255. Check the range your
  camera delivers (full or limited) against your model's training pipeline.
- Use a 256-entry `Float32List` table for `value / 255`, one lookup per byte.

Write the tensor in the layout the model wants. NCHW means three planes of
`size * size` floats (R plane, G plane, B plane); NHWC interleaves them.

## Decode (raw head, top-k in Dart)

```dart
for (var a = 0; a < anchors; a++) {
  final base = a * stride;                       // stride = 4 + classes
  for (var c = 0; c < classes; c++) {
    final s = raw[base + 4 + c];
    if (s >= threshold) candidates.add((base, c, s));
  }
}
candidates.sort((p, q) => q.score.compareTo(p.score));
// take the first maxDet; box = unX(raw[base]), unY(raw[base + 1]),
//                              unX(raw[base + 2]), unY(raw[base + 3])
```

The reference keeps candidates at score 0.25 and at most 100, and its painter
draws only scores >= 0.35, so the display threshold can change without a
re-decode. Store boxes in one `Float32List` of fixed stride (x1 y1 x2 y2 score
class) to send back across the isolate boundary cheaply. For a family that
needs NMS, run it per class on the host and cap the work: sort first, cut to a
few hundred candidates, then suppress.

flutter_litert also exports `scaleFromLetterbox(box, ratio, dw, dh)` and anchor
helpers (`ssd_anchors`) for common detector families; use them if the model
matches, and check the box format they assume.

## Class names

Class ids need the training set's label list in the model's own order. Read it
from the model card or the export script, not from another model of the same
name (a different export can use a different order or spelling). The Arm
YOLO26n package uses the Darknet spellings, which differ from Ultralytics:
`motorbike`, `aeroplane`, `sofa`, `pottedplant`, `diningtable`, `tvmonitor` —
map the words a user says (`motorcycle`, `airplane`) onto them.

## Check the numbers

- Run a still photo with known objects on CPU and GPU; compare the boxes.
- `verifyCompiledModel` uses a ramp input; add a golden-image test of the
  decoded boxes per backend, so a driver or runtime update that changes the
  output is caught (the reference app's self-test does this).
- Unit-test the letterbox and rotation with a synthetic frame whose pixel at a
  known position is a distinct colour, for each of the four rotations and each
  format.
