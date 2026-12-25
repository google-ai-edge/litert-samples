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

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:litert_face_detection/main.dart';
import 'package:litert_face_detection/native/live_camera_screen.dart';

void main() {
  testWidgets('shows a message when there is no camera', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(
      FaceDetectionApp(
        home: LiveCameraScreen(
          camerasLoader: () async => const <CameraDescription>[],
        ),
      ),
    );
    expect(find.byType(CircularProgressIndicator), findsOneWidget);

    await tester.pump();
    expect(find.text('No camera found.'), findsOneWidget);
    expect(find.byType(CircularProgressIndicator), findsNothing);
  });
}
