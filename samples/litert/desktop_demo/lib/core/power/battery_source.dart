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

import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';

/// What the laptop's battery says: the charge, and the power drawn from it
/// while the laptop runs on the battery. On the power adapter the battery
/// draws nothing, so [watts] is null and the meter asks to unplug.
class BatteryReading {
  const BatteryReading({required this.percent, required this.onAdapter, this.watts, this.wattHoursLeft});

  final double percent;
  final bool onAdapter;

  /// Power drawn from the battery, averaged over the last 30 seconds.
  final double? watts;

  /// Energy left in the battery, when the platform reports it.
  final double? wattHoursLeft;

  /// Hours left at the current draw.
  double? get hoursLeft {
    final w = watts, wh = wattHoursLeft;
    return w == null || wh == null || w <= 0 ? null : wh / w;
  }

  Map<String, Object?> toJson() => {
    'percent': double.parse(percent.toStringAsFixed(1)),
    'on_adapter': onAdapter,
    'watts': watts == null ? null : double.parse(watts!.toStringAsFixed(2)),
  };
}

/// Reads the battery every 2 s through `ioreg`, on a Mac laptop. Other
/// platforms have no reader yet: [forPlatform] returns null there.
class BatterySource extends ChangeNotifier {
  BatterySource._(this._read);

  /// The reader for this platform, or null where there is none.
  static BatterySource? forPlatform() {
    if (Platform.isMacOS) return BatterySource._(_readMac);
    return null;
  }

  final Future<_Raw?> Function() _read;
  final List<double> _recent = [];
  Timer? _timer;
  bool _busy = false;
  BatteryReading? latest;

  void start() {
    _timer ??= Timer.periodic(const Duration(seconds: 2), (_) => _poll());
    _poll();
  }

  Future<void> _poll() async {
    if (_busy) return;
    _busy = true;
    try {
      final raw = await _read();
      if (raw == null) return;
      if (raw.onAdapter || raw.watts == null) {
        _recent.clear();
      } else {
        _recent.add(raw.watts!);
        if (_recent.length > 15) _recent.removeAt(0); // 30 s at one reading every 2 s
      }
      latest = BatteryReading(
        percent: raw.percent,
        onAdapter: raw.onAdapter,
        watts: _recent.isEmpty ? null : _recent.reduce((a, b) => a + b) / _recent.length,
        wattHoursLeft: raw.wattHoursLeft,
      );
      notifyListeners();
    } catch (_) {
      // A failed read keeps the last one.
    } finally {
      _busy = false;
    }
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  // AppleSmartBattery in the I/O registry: millivolts, milliamps (negative
  // while discharging, printed as an unsigned 64-bit number) and mAh.
  static Future<_Raw?> _readMac() async {
    final r = await Process.run('/usr/sbin/ioreg', ['-rn', 'AppleSmartBattery']);
    if (r.exitCode != 0) return null;
    final text = r.stdout as String;
    int? field(String key) {
      final m = RegExp('"$key" = (-?\\d+)').firstMatch(text);
      if (m == null) return null;
      final v = BigInt.parse(m.group(1)!);
      return (v > BigInt.from(0x7fffffffffffffff) ? v - (BigInt.one << 64) : v).toInt();
    }

    if (!text.contains('"BatteryInstalled" = Yes')) return null;
    final mv = field('Voltage'), ma = field('InstantAmperage') ?? field('Amperage');
    final mah = field('AppleRawCurrentCapacity');
    final adapter = text.contains('"ExternalConnected" = Yes');
    // Apple silicon reports CurrentCapacity in percent, Intel Macs in mAh.
    final cur = field('CurrentCapacity') ?? 0, max = field('MaxCapacity') ?? 100;
    return _Raw(
      percent: max > 100 && max > 0 ? cur * 100 / max : cur.toDouble(),
      onAdapter: adapter,
      watts: adapter || mv == null || ma == null || ma >= 0 ? null : mv * -ma / 1e6,
      wattHoursLeft: mv == null || mah == null ? null : mv * mah / 1e6,
    );
  }
}

class _Raw {
  const _Raw({required this.percent, required this.onAdapter, this.watts, this.wattHoursLeft});
  final double percent;
  final bool onAdapter;
  final double? watts;
  final double? wattHoursLeft;
}
