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

import 'package:desktop_demo/core/power/battery_source.dart';
import 'package:desktop_demo/features/act3_scene/runner/stage_hud.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

// The act's window: 1280 × 720.
Future<void> _pump(WidgetTester t, BatteryReading? battery) async {
  t.view.physicalSize = const Size(1280, 720);
  t.view.devicePixelRatio = 1;
  addTearDown(t.view.reset);
  await t.pumpWidget(_meters(battery));
}

Widget _meters(BatteryReading? battery) => MaterialApp(
  home: Scaffold(
    body: SizedBox(
      width: 1256,
      child: StageMeters(
        series: StageSeries(),
        targetFps: 60,
        sustainedFps: 60,
        frameMs: 12,
        tps: 0,
        backend: 'off',
        calibrating: false,
        calibrationStatus: '',
        battery: battery,
      ),
    ),
  ),
);

void main() {
  testWidgets('on the battery: watts, charge and hours at this rate', (t) async {
    await _pump(t, const BatteryReading(percent: 84, onAdapter: false, watts: 38, wattHoursLeft: 57));
    expect(find.text('BATTERY'), findsOneWidget);
    expect(find.text('38 W'), findsOneWidget);
    expect(find.text('84% · 1.5 h left at this rate'), findsOneWidget);
  });

  testWidgets('on the adapter: the charge, and a prompt to unplug', (t) async {
    await _pump(t, const BatteryReading(percent: 100, onAdapter: true));
    expect(find.text('100%'), findsOneWidget);
    expect(find.text('on the adapter · unplug to measure'), findsOneWidget);
  });

  testWidgets('without a battery there is no third meter', (t) async {
    await _pump(t, null);
    expect(find.text('BATTERY'), findsNothing);
    expect(find.text('FRAME BUDGET'), findsOneWidget);
  });

  test('hours left need both the draw and the energy', () {
    expect(const BatteryReading(percent: 50, onAdapter: false, watts: 20, wattHoursLeft: 40).hoursLeft, 2);
    expect(const BatteryReading(percent: 50, onAdapter: false, watts: 20).hoursLeft, isNull);
    expect(const BatteryReading(percent: 50, onAdapter: true, wattHoursLeft: 40).hoursLeft, isNull);
  });
}
