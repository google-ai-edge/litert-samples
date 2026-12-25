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

/// Reads a model out of a MediaPipe `.task` bundle.
///
/// A `.task` file is a plain ZIP archive. MediaPipe writes its entries
/// uncompressed (method 0, "stored"), so a model is a byte range inside the
/// archive and can be handed to flutter_litert as is. This reader finds the
/// entry in the ZIP central directory and returns a view of its bytes. It is
/// pure Dart, so the same code runs on every platform, web included.
///
/// `face_landmarker.task` holds:
/// - `face_detector.tflite` (BlazeFace short range, used by this sample)
/// - `face_landmarks_detector.tflite` (face mesh)
/// - `face_blendshapes.tflite`
/// - `geometry_pipeline_metadata_landmarks.binarypb`
library;

import 'dart:typed_data';

/// The BlazeFace short-range detector inside `face_landmarker.task`.
const String kFaceDetectorEntry = 'face_detector.tflite';

const int _kEndOfCentralDirSignature = 0x06054b50;
const int _kCentralDirSignature = 0x02014b50;
const int _kLocalHeaderSignature = 0x04034b50;
const int _kMethodStored = 0;

/// Returns the bytes of the stored entry [name] in the ZIP archive [archive].
///
/// Throws [FormatException] when [archive] is not a ZIP file, the entry is
/// missing, or the entry is compressed (MediaPipe never compresses models).
Uint8List extractTaskEntry(Uint8List archive, String name) {
  final ByteData data = ByteData.sublistView(archive);

  // The end-of-central-directory record is at least 22 bytes and sits at the
  // end of the file, followed by a comment of up to 65535 bytes.
  int eocd = -1;
  final int searchEnd = archive.length - 22;
  final int searchStart = searchEnd - 0xFFFF < 0 ? 0 : searchEnd - 0xFFFF;
  for (int i = searchEnd; i >= searchStart; i--) {
    if (data.getUint32(i, Endian.little) == _kEndOfCentralDirSignature) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) {
    throw const FormatException('Not a ZIP (.task) file: no central directory');
  }

  final int entryCount = data.getUint16(eocd + 10, Endian.little);
  int offset = data.getUint32(eocd + 16, Endian.little);
  final List<String> names = <String>[];
  for (int i = 0; i < entryCount; i++) {
    if (data.getUint32(offset, Endian.little) != _kCentralDirSignature) {
      throw const FormatException('Corrupt ZIP central directory');
    }
    final int method = data.getUint16(offset + 10, Endian.little);
    final int compressedSize = data.getUint32(offset + 20, Endian.little);
    final int nameLength = data.getUint16(offset + 28, Endian.little);
    final int extraLength = data.getUint16(offset + 30, Endian.little);
    final int commentLength = data.getUint16(offset + 32, Endian.little);
    final int localHeader = data.getUint32(offset + 42, Endian.little);
    final String entryName = String.fromCharCodes(
      archive,
      offset + 46,
      offset + 46 + nameLength,
    );
    names.add(entryName);

    if (entryName == name) {
      if (method != _kMethodStored) {
        throw FormatException('$name is compressed (method $method)');
      }
      if (data.getUint32(localHeader, Endian.little) !=
          _kLocalHeaderSignature) {
        throw const FormatException('Corrupt ZIP local header');
      }
      // The local header has its own name and extra field lengths.
      final int localName = data.getUint16(localHeader + 26, Endian.little);
      final int localExtra = data.getUint16(localHeader + 28, Endian.little);
      final int start = localHeader + 30 + localName + localExtra;
      return Uint8List.sublistView(archive, start, start + compressedSize);
    }
    offset += 46 + nameLength + extraLength + commentLength;
  }
  throw FormatException('$name not found in .task (entries: $names)');
}
