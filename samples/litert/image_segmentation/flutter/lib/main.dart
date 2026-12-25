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
import 'dart:ui' as ui;

import 'package:file_selector/file_selector.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'segmentation_types.dart';
import 'segmenter.dart';

void main() {
  runApp(const SegmentationApp());
}

/// Root application widget for the LiteRT Flutter image segmentation sample.
class SegmentationApp extends StatelessWidget {
  const SegmentationApp({super.key, this.runner, this.initialImageBytes});

  /// Optional custom [SegmentationRunner] (injected by widget tests).
  final SegmentationRunner? runner;

  /// Optional initial encoded image bytes (injected by widget tests).
  final Uint8List? initialImageBytes;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'LiteRT Image Segmentation',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF1A73E8),
          brightness: Brightness.light,
        ),
        useMaterial3: true,
      ),
      darkTheme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF8AB4F8),
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: SegmentationHomePage(
        runner: runner,
        initialImageBytes: initialImageBytes,
      ),
    );
  }
}

/// Interactive single-page viewer and benchmark harness for selfie segmentation.
class SegmentationHomePage extends StatefulWidget {
  const SegmentationHomePage({super.key, this.runner, this.initialImageBytes});

  final SegmentationRunner? runner;
  final Uint8List? initialImageBytes;

  @override
  State<SegmentationHomePage> createState() => _SegmentationHomePageState();
}

class _SegmentationHomePageState extends State<SegmentationHomePage> {
  late final SegmentationRunner _runner;
  late final bool _ownsRunner;

  AcceleratorChoice _accelerator = AcceleratorChoice.auto;
  DisplayMode _displayMode = DisplayMode.overlay;
  bool _useGpuCache = true;

  bool _busy = false;
  String? _error;
  Uint8List? _imageBytes;
  String _imageLabel = 'sample_portrait.jpg';

  LoadedModelInfo? _modelInfo;
  double? _previousLoadMs;
  SegmentationResult? _result;
  VerificationSummary? _verification;

  final Map<DisplayMode, ui.Image> _renderedImages = {};

  @override
  void initState() {
    super.initState();
    _ownsRunner = widget.runner == null;
    _runner = widget.runner ?? LiteRtSegmenter();
    _useGpuCache = _runner.supportsGpuCache;
    unawaited(_bootstrap());
  }

  @override
  void dispose() {
    _disposeImages();
    try {
      if (_ownsRunner) {
        // Safe while a run is in flight: the runner closes the model once
        // the pending inference settles.
        _runner.dispose();
      }
    } finally {
      super.dispose();
    }
  }

  void _disposeImages() {
    for (final img in _renderedImages.values) {
      img.dispose();
    }
    _renderedImages.clear();
  }

  Future<void> _bootstrap() async {
    await _runBusy(() async {
      final bytes =
          widget.initialImageBytes ?? await _loadBundledSamplePortrait();
      _imageBytes = bytes;
      _imageLabel = 'sample_portrait.jpg';
      await _loadAndSegment(clearCacheFirst: false);
    });
  }

  Future<Uint8List> _loadBundledSamplePortrait() async {
    final data = await rootBundle.load(kSampleImageAssetPath);
    return data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
  }

  Future<void> _runBusy(Future<void> Function() action) async {
    if (_busy) return;
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      await action();
    } on Object catch (error) {
      if (mounted) {
        setState(() {
          _error = _describeError(error);
        });
      }
    } finally {
      if (mounted) {
        setState(() {
          _busy = false;
        });
      }
    }
  }

  /// Error text for the error card, without re-wrapping a [StateError]'s
  /// "Bad state:" prefix.
  static String _describeError(Object error) =>
      error is StateError ? error.message : error.toString();

  /// Loads the model for the current settings, then segments the image.
  ///
  /// If loading fails, the runner keeps the previous model; [onLoadFailed]
  /// restores the matching UI settings so the chips stay accurate.
  Future<void> _loadAndSegment({
    required bool clearCacheFirst,
    VoidCallback? onLoadFailed,
  }) async {
    final prevMs = _modelInfo?.loadTimeMs;
    final requested = _accelerator;
    final LoadedModelInfo info;
    try {
      info = await _runner.loadModel(
        choice: requested,
        useGpuCache: _useGpuCache,
        clearCacheFirst: clearCacheFirst,
      );
    } on Object catch (error) {
      onLoadFailed?.call();
      final kept = _modelInfo;
      throw _ModelLoadFailure(
        'Could not load the model (${requested.label}): '
        '${_describeError(error)}'
        '${kept == null ? '' : ' Still using ${kept.activeBackends}.'}',
      );
    }
    _previousLoadMs = prevMs;
    _modelInfo = info;
    _verification = null;

    final bytes = _imageBytes;
    if (bytes != null) {
      await _segmentBytes(bytes);
    }
  }

  Future<void> _segmentBytes(Uint8List bytes) async {
    final result = await _runner.segment(bytes);
    final original = await _rgbaToImage(
      result.originalRgba,
      result.width,
      result.height,
    );
    final mask = await _rgbaToImage(
      result.maskRgba,
      result.width,
      result.height,
    );
    final overlay = await _rgbaToImage(
      result.overlayRgba,
      result.width,
      result.height,
    );
    final blurred = await _rgbaToImage(
      result.blurredBgRgba,
      result.width,
      result.height,
    );

    if (!mounted) {
      original.dispose();
      mask.dispose();
      overlay.dispose();
      blurred.dispose();
      return;
    }

    _disposeImages();
    _renderedImages[DisplayMode.original] = original;
    _renderedImages[DisplayMode.mask] = mask;
    _renderedImages[DisplayMode.overlay] = overlay;
    _renderedImages[DisplayMode.blurBackground] = blurred;
    _result = result;
  }

  Future<ui.Image> _rgbaToImage(Uint8List rgba, int width, int height) {
    final completer = Completer<ui.Image>();
    ui.decodeImageFromPixels(
      rgba,
      width,
      height,
      ui.PixelFormat.rgba8888,
      completer.complete,
    );
    return completer.future;
  }

  Future<void> _pickImage() async {
    // iOS needs uniformTypeIdentifiers (file_selector_ios rejects a group
    // without them); the other platforms use the extensions. The types match
    // what the OpenCV decoder reads, so HEIC is left out.
    const typeGroup = XTypeGroup(
      label: 'Images',
      extensions: ['jpg', 'jpeg', 'png', 'webp', 'bmp'],
      uniformTypeIdentifiers: [
        'public.jpeg',
        'public.png',
        'org.webmproject.webp',
        'com.microsoft.bmp',
      ],
    );
    // The picker runs inside _runBusy so any failure is shown to the user.
    await _runBusy(() async {
      final file = await openFile(acceptedTypeGroups: const [typeGroup]);
      if (file == null) return;
      final bytes = await file.readAsBytes();
      final previousBytes = _imageBytes;
      final previousLabel = _imageLabel;
      _imageBytes = bytes;
      _imageLabel = file.name;
      try {
        if (_modelInfo == null) {
          await _loadAndSegment(clearCacheFirst: false);
        } else {
          await _segmentBytes(bytes);
        }
      } on Object {
        // A file that cannot be decoded keeps the current image.
        _imageBytes = previousBytes;
        _imageLabel = previousLabel;
        rethrow;
      }
    });
  }

  Future<void> _resetToSample() async {
    await _runBusy(() async {
      final bytes =
          widget.initialImageBytes ?? await _loadBundledSamplePortrait();
      _imageBytes = bytes;
      _imageLabel = 'sample_portrait.jpg';
      if (_modelInfo == null) {
        await _loadAndSegment(clearCacheFirst: false);
      } else {
        await _segmentBytes(bytes);
      }
    });
  }

  Future<void> _selectAccelerator(AcceleratorChoice choice) async {
    if (choice == _accelerator) return;
    final previous = _accelerator;
    setState(() {
      _accelerator = choice;
    });
    await _runBusy(
      () => _loadAndSegment(
        clearCacheFirst: false,
        onLoadFailed: () => _accelerator = previous,
      ),
    );
  }

  Future<void> _toggleGpuCache({required bool enabled}) async {
    final previous = _useGpuCache;
    setState(() {
      _useGpuCache = enabled;
    });
    await _runBusy(
      () => _loadAndSegment(
        clearCacheFirst: false,
        onLoadFailed: () => _useGpuCache = previous,
      ),
    );
  }

  Future<void> _reloadModel({required bool clearCacheFirst}) async {
    await _runBusy(() => _loadAndSegment(clearCacheFirst: clearCacheFirst));
  }

  Future<void> _verifyBackend() async {
    await _runBusy(() async {
      final summary = await _runner.verifyAgainstCpu();
      _verification = summary;
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('LiteRT Image Segmentation'),
        actions: [
          if (_busy)
            const Padding(
              padding: EdgeInsets.symmetric(horizontal: 16),
              child: SizedBox(
                width: 20,
                height: 20,
                child: CircularProgressIndicator(strokeWidth: 2),
              ),
            ),
        ],
      ),
      body: LayoutBuilder(
        builder: (context, constraints) {
          final wide = constraints.maxWidth >= 860;
          final viewer = _buildViewerCard(context);
          final sidebar = _buildControlsAndMetrics(context);
          if (wide) {
            return Padding(
              padding: const EdgeInsets.all(16),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Expanded(flex: 3, child: viewer),
                  const SizedBox(width: 16),
                  Expanded(
                    flex: 2,
                    child: SingleChildScrollView(child: sidebar),
                  ),
                ],
              ),
            );
          }
          return SingleChildScrollView(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [viewer, const SizedBox(height: 16), sidebar],
            ),
          );
        },
      ),
    );
  }

  Widget _buildViewerCard(BuildContext context) {
    final theme = Theme.of(context);
    final activeImage = _renderedImages[_displayMode];
    final result = _result;
    final aspect = result != null && result.originalHeight > 0
        ? result.originalWidth / result.originalHeight
        : 1.0;

    return Card(
      clipBehavior: Clip.antiAlias,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            SegmentedButton<DisplayMode>(
              // Four labels only fit on one line on a phone without the check
              // mark and with less padding.
              showSelectedIcon: false,
              style: SegmentedButton.styleFrom(
                padding: const EdgeInsets.symmetric(horizontal: 4),
              ),
              segments: [
                for (final mode in DisplayMode.values)
                  ButtonSegment(value: mode, label: Text(mode.label)),
              ],
              selected: {_displayMode},
              onSelectionChanged: (selection) {
                setState(() {
                  _displayMode = selection.first;
                });
              },
            ),
            const SizedBox(height: 16),
            ConstrainedBox(
              constraints: const BoxConstraints(maxHeight: 460, minHeight: 240),
              child: Center(
                child: activeImage != null
                    ? AspectRatio(
                        aspectRatio: aspect.clamp(0.4, 2.5),
                        child: ClipRRect(
                          borderRadius: BorderRadius.circular(12),
                          child: RawImage(
                            image: activeImage,
                            fit: BoxFit.fill,
                            filterQuality: FilterQuality.medium,
                          ),
                        ),
                      )
                    : Container(
                        height: 260,
                        decoration: BoxDecoration(
                          color: theme.colorScheme.surfaceContainerHighest,
                          borderRadius: BorderRadius.circular(12),
                        ),
                        alignment: Alignment.center,
                        child: Text(
                          _busy ? 'Loading model…' : 'No image segmented yet.',
                          style: theme.textTheme.bodyMedium,
                        ),
                      ),
              ),
            ),
            const SizedBox(height: 12),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              alignment: WrapAlignment.spaceBetween,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                Text(
                  result == null
                      ? _imageLabel
                      : '$_imageLabel (${result.originalWidth}×${result.originalHeight} -> ${result.width}×${result.height})',
                  style: theme.textTheme.bodySmall,
                ),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    OutlinedButton.icon(
                      onPressed: _busy
                          ? null
                          : () => unawaited(_resetToSample()),
                      icon: const Icon(Icons.portrait),
                      label: const Text('Sample'),
                    ),
                    FilledButton.icon(
                      onPressed: _busy ? null : () => unawaited(_pickImage()),
                      icon: const Icon(Icons.photo_library_outlined),
                      label: const Text('Pick image'),
                    ),
                  ],
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildControlsAndMetrics(BuildContext context) {
    final theme = Theme.of(context);
    final info = _modelInfo;
    final result = _result;
    final verification = _verification;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (_error != null) ...[
          Card(
            color: theme.colorScheme.errorContainer,
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Text(
                _error!,
                style: TextStyle(color: theme.colorScheme.onErrorContainer),
              ),
            ),
          ),
          const SizedBox(height: 12),
        ],
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text('CompiledModel', style: theme.textTheme.titleMedium),
                const SizedBox(height: 10),
                SegmentedButton<AcceleratorChoice>(
                  segments: const [
                    ButtonSegment(
                      value: AcceleratorChoice.auto,
                      label: Text('Auto'),
                    ),
                    ButtonSegment(
                      value: AcceleratorChoice.gpu,
                      label: Text('GPU'),
                    ),
                    ButtonSegment(
                      value: AcceleratorChoice.cpu,
                      label: Text('CPU'),
                    ),
                  ],
                  selected: {_accelerator},
                  onSelectionChanged: _busy
                      ? null
                      : (selection) =>
                            unawaited(_selectAccelerator(selection.first)),
                ),
                const SizedBox(height: 8),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('GPU kernel cache'),
                  subtitle: Text(
                    _runner.supportsGpuCache
                        ? 'Persists compiled GPU programs across loads'
                        : 'Native GPU only (ignored on web)',
                  ),
                  value: _runner.supportsGpuCache && _useGpuCache,
                  onChanged: _busy || !_runner.supportsGpuCache
                      ? null
                      : (value) => unawaited(_toggleGpuCache(enabled: value)),
                ),
                const SizedBox(height: 4),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    OutlinedButton.icon(
                      onPressed: _busy
                          ? null
                          : () =>
                                unawaited(_reloadModel(clearCacheFirst: false)),
                      icon: const Icon(Icons.refresh, size: 18),
                      label: const Text('Reload'),
                    ),
                    if (_runner.supportsGpuCache)
                      OutlinedButton.icon(
                        onPressed: _busy
                            ? null
                            : () => unawaited(
                                _reloadModel(clearCacheFirst: true),
                              ),
                        icon: const Icon(Icons.delete_outline, size: 18),
                        label: const Text('Clear cache'),
                      ),
                    OutlinedButton.icon(
                      onPressed: _busy || info == null
                          ? null
                          : () => unawaited(_verifyBackend()),
                      icon: const Icon(Icons.verified_outlined, size: 18),
                      label: const Text('Verify vs CPU'),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),
        if (info != null)
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text('Runtime & timings', style: theme.textTheme.titleMedium),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      Chip(
                        label: Text(
                          info.didFallback
                              ? '${info.activeBackends} (fallback)'
                              : info.activeBackends,
                        ),
                      ),
                      Chip(label: Text(info.preprocessBackend)),
                      Chip(
                        label: Text(
                          info.gpuCacheActive ? 'Cache: on' : 'Cache: off',
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 10),
                  _MetricRow(
                    label: 'Model load',
                    value: _formatLoadMetric(info.loadTimeMs, _previousLoadMs),
                  ),
                  if (result != null) ...[
                    _MetricRow(
                      label: 'Preprocess',
                      value: '${result.preprocessMs.toStringAsFixed(1)} ms',
                    ),
                    _MetricRow(
                      label: 'Inference',
                      value: '${result.inferenceMs.toStringAsFixed(1)} ms',
                    ),
                    _MetricRow(
                      label: 'Postprocess',
                      value: '${result.postprocessMs.toStringAsFixed(1)} ms',
                    ),
                    _MetricRow(
                      label: 'Total frame',
                      value: '${result.totalMs.toStringAsFixed(1)} ms',
                      bold: true,
                    ),
                  ],
                  if (verification != null) ...[
                    const Divider(height: 20),
                    Row(
                      children: [
                        Icon(
                          verification.agrees
                              ? Icons.check_circle_outline
                              : Icons.error_outline,
                          size: 18,
                          color: verification.agrees
                              ? Colors.green
                              : theme.colorScheme.error,
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: Text(
                            verification.note ??
                                'Max diff: ${(verification.relativeDeviation * 100).toStringAsFixed(3)}% of range '
                                    '(abs ${verification.maxAbsDeviation.toStringAsExponential(2)})'
                                    '${verification.classAgreement == null ? '' : ', same class: ${(verification.classAgreement! * 100).toStringAsFixed(2)}% of pixels'}',
                            style: theme.textTheme.bodySmall,
                          ),
                        ),
                      ],
                    ),
                  ],
                ],
              ),
            ),
          ),
        if (result != null) ...[
          const SizedBox(height: 12),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Text('Classes (6)', style: theme.textTheme.titleMedium),
                  const SizedBox(height: 8),
                  for (final cls in kSegmentationClasses)
                    _ClassLegendRow(
                      cls: cls,
                      fraction: cls.index < result.classFractions.length
                          ? result.classFractions[cls.index]
                          : 0,
                    ),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }

  String _formatLoadMetric(double currentMs, double? prevMs) {
    final base = '${currentMs.toStringAsFixed(1)} ms';
    if (prevMs == null) return base;
    return '$base (prev ${prevMs.toStringAsFixed(1)} ms)';
  }
}

/// A model load failure, reported once with the backend still in use.
class _ModelLoadFailure implements Exception {
  const _ModelLoadFailure(this.message);

  final String message;

  @override
  String toString() => message;
}

class _MetricRow extends StatelessWidget {
  const _MetricRow({
    required this.label,
    required this.value,
    this.bold = false,
  });

  final String label;
  final String value;
  final bool bold;

  @override
  Widget build(BuildContext context) {
    final baseStyle = Theme.of(context).textTheme.bodyMedium;
    final style = bold
        ? baseStyle?.copyWith(fontWeight: FontWeight.w600)
        : baseStyle;
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 2),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label, style: style),
          const SizedBox(width: 12),
          Flexible(
            child: Text(
              value,
              style: style,
              textAlign: TextAlign.end,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ],
      ),
    );
  }
}

class _ClassLegendRow extends StatelessWidget {
  const _ClassLegendRow({required this.cls, required this.fraction});

  final SegmentationClass cls;
  final double fraction;

  @override
  Widget build(BuildContext context) {
    final percent = (fraction * 100).toStringAsFixed(1);
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        children: [
          Container(
            width: 14,
            height: 14,
            decoration: BoxDecoration(
              color: cls.color,
              borderRadius: BorderRadius.circular(4),
            ),
          ),
          const SizedBox(width: 8),
          SizedBox(width: 88, child: Text(cls.label)),
          Expanded(
            child: LinearProgressIndicator(
              value: fraction.clamp(0.0, 1.0),
              color: cls.color,
              minHeight: 8,
              borderRadius: BorderRadius.circular(4),
            ),
          ),
          const SizedBox(width: 8),
          SizedBox(
            width: 48,
            child: Text('$percent%', textAlign: TextAlign.end),
          ),
        ],
      ),
    );
  }
}
