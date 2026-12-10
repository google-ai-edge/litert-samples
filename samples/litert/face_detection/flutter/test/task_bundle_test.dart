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

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:litert_face_detection/task_bundle.dart';

/// Builds a ZIP archive whose entries are stored (method 0), like MediaPipe's
/// `.task` files. CRCs are left at zero since the reader does not check them.
Uint8List _storedZip(Map<String, List<int>> entries, {int extraLength = 0}) {
  final BytesBuilder out = BytesBuilder();
  final BytesBuilder central = BytesBuilder();
  void u16(BytesBuilder b, int v) => b.add(<int>[v & 0xFF, (v >> 8) & 0xFF]);
  void u32(BytesBuilder b, int v) {
    u16(b, v & 0xFFFF);
    u16(b, (v >> 16) & 0xFFFF);
  }

  entries.forEach((String name, List<int> data) {
    final List<int> nameBytes = ascii.encode(name);
    final int localOffset = out.length;
    u32(out, 0x04034b50);
    for (final int v in <int>[20, 0, 0, 0, 0]) {
      u16(out, v);
    }
    u32(out, 0); // crc
    u32(out, data.length);
    u32(out, data.length);
    u16(out, nameBytes.length);
    u16(out, extraLength);
    out.add(nameBytes);
    out.add(List<int>.filled(extraLength, 0));
    out.add(data);

    u32(central, 0x02014b50);
    for (final int v in <int>[20, 20, 0, 0, 0, 0]) {
      u16(central, v);
    }
    u32(central, 0); // crc
    u32(central, data.length);
    u32(central, data.length);
    for (final int v in <int>[nameBytes.length, 0, 0, 0, 0]) {
      u16(central, v);
    }
    u32(central, 0);
    u32(central, localOffset);
    central.add(nameBytes);
  });

  final int centralOffset = out.length;
  final int centralSize = central.length;
  out.add(central.takeBytes());
  u32(out, 0x06054b50);
  for (final int v in <int>[0, 0, entries.length, entries.length]) {
    u16(out, v);
  }
  u32(out, centralSize);
  u32(out, centralOffset);
  u16(out, 0);
  return out.takeBytes();
}

void main() {
  test('extracts a stored entry by name', () {
    final Uint8List zip = _storedZip(<String, List<int>>{
      'a.bin': <int>[1, 2, 3],
      kFaceDetectorEntry: <int>[9, 8, 7, 6],
    }, extraLength: 5);
    expect(extractTaskEntry(zip, kFaceDetectorEntry), <int>[9, 8, 7, 6]);
    expect(extractTaskEntry(zip, 'a.bin'), <int>[1, 2, 3]);
  });

  test('missing entry and non-ZIP input throw FormatException', () {
    final Uint8List zip = _storedZip(<String, List<int>>{
      'a.bin': <int>[1],
    });
    expect(
      () => extractTaskEntry(zip, kFaceDetectorEntry),
      throwsFormatException,
    );
    expect(
      () => extractTaskEntry(Uint8List(64), kFaceDetectorEntry),
      throwsFormatException,
    );
  });

  // Runs against the real bundle once tool/fetch_models.sh has fetched it
  // (CI always does).
  final File task = File('assets/models/face_landmarker.task');
  test('face_landmarker.task holds the BlazeFace detector', () {
    final Uint8List model = extractTaskEntry(
      task.readAsBytesSync(),
      kFaceDetectorEntry,
    );
    expect(model.length, 229746);
    // FlatBuffer file identifier of a .tflite model.
    expect(ascii.decode(model.sublist(4, 8)), 'TFL3');
  }, skip: task.existsSync() ? false : 'run tool/fetch_models.sh first');
}
