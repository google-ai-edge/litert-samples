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

import 'package:camera/camera.dart';
import 'package:file_selector/file_selector.dart';
import 'package:flutter/foundation.dart'
    show TargetPlatform, debugPrint, defaultTargetPlatform, kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_litert/flutter_litert.dart'
    show
        CameraFrame,
        FpsCounter,
        FrameThrottle,
        prepareCameraFrameFromImage,
        rotationForFrame;

import 'classification_types.dart';
import 'classifier_runner.dart';

void main() {
  runApp(const ClassificationApp());
}

/// Root application widget for the LiteRT Flutter image classification sample.
class ClassificationApp extends StatelessWidget {
  const ClassificationApp({
    super.key,
    this.runner,
    this.initialImageBytes,
    this.camerasLoader,
  });

  /// Optional custom [ClassificationRunner] (injected by widget tests).
  final ClassificationRunner? runner;

  /// Optional initial encoded image bytes (injected by widget tests).
  final Uint8List? initialImageBytes;

  /// Optional camera enumeration callback (injected by widget tests).
  final Future<List<CameraDescription>> Function()? camerasLoader;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'LiteRT Image Classification',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF0F766E),
          brightness: Brightness.light,
        ),
        useMaterial3: true,
      ),
      darkTheme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF5EEAD4),
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: ClassificationHomePage(
        runner: runner,
        initialImageBytes: initialImageBytes,
        camerasLoader: camerasLoader,
      ),
    );
  }
}

/// Single-page live-camera and still-image classifier using `flutter_litert`.
class ClassificationHomePage extends StatefulWidget {
  const ClassificationHomePage({
    super.key,
    this.runner,
    this.initialImageBytes,
    this.camerasLoader,
  });

  final ClassificationRunner? runner;
  final Uint8List? initialImageBytes;
  final Future<List<CameraDescription>> Function()? camerasLoader;

  @override
  State<ClassificationHomePage> createState() => _ClassificationHomePageState();
}

class _ClassificationHomePageState extends State<ClassificationHomePage>
    with WidgetsBindingObserver {
  late final ClassificationRunner _runner;
  late final bool _ownsRunner;

  final FrameThrottle _frameThrottle = FrameThrottle();
  final FpsCounter _fpsCounter = FpsCounter();

  InputSourceMode _sourceMode = InputSourceMode.still;
  AcceleratorChoice _accelerator = AcceleratorChoice.auto;
  bool _useGpuCache = true;
  double _threshold = kDefaultThreshold;

  bool _busy = false;
  String? _error;
  String? _cameraStatus;

  Uint8List? _stillBytes;
  String _stillLabel = 'sample_cats.jpg';

  List<CameraDescription> _cameras = const [];
  int _cameraIndex = 0;
  CameraController? _cameraController;
  bool _streaming = false;
  int _fps = 0;
  int _droppedFrames = 0;
  int _processedFrames = 0;

  /// Bumped by every camera start and stop, so a start that an overlapping
  /// start or stop has superseded backs out instead of leaking a controller.
  int _cameraGeneration = 0;

  /// Runs camera starts and stops one at a time. Phones drive one camera, so
  /// disposing an outdated controller while a newer one opens would take the
  /// newer one down too.
  Future<void> _cameraQueue = Future<void>.value();

  /// Consecutive frames `prepareCameraFrameFromImage` could not convert.
  int _unconvertedFrames = 0;
  bool _reportedUnconvertedFrames = false;

  /// Set when a live frame failed to classify; stops classifying until the
  /// camera is restarted or a model reloads, so the error is reported once
  /// instead of per frame.
  bool _frameErrorReported = false;

  LoadedModelInfo? _modelInfo;
  double? _previousLoadMs;
  ClassificationResult? _result;
  VerificationSummary? _verification;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _ownsRunner = widget.runner == null;
    _runner = widget.runner ?? createClassificationRunner();
    _useGpuCache = _runner.supportsGpuCache;
    unawaited(_bootstrap());
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    unawaited(_stopCamera(updateState: false));
    if (_ownsRunner) {
      unawaited(_runner.dispose());
    }
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (_sourceMode != InputSourceMode.camera) return;
    // Mobile apps go inactive when covered (calls, control center), so the
    // camera is released then. Desktop and web windows go inactive whenever
    // they lose focus, so there the camera only stops once hidden.
    final isMobile =
        !kIsWeb &&
        (defaultTargetPlatform == TargetPlatform.android ||
            defaultTargetPlatform == TargetPlatform.iOS);
    if (state == AppLifecycleState.paused ||
        state == AppLifecycleState.hidden ||
        (isMobile && state == AppLifecycleState.inactive)) {
      unawaited(_stopCamera(updateState: true));
    } else if (state == AppLifecycleState.resumed &&
        _cameraController == null) {
      unawaited(_startCamera());
    }
  }

  Future<void> _bootstrap() async {
    await _runBusy(() async {
      final bytes = widget.initialImageBytes ?? await _loadBundledSampleImage();
      _stillBytes = bytes;
      _stillLabel = 'sample_cats.jpg';
      await _loadModelInternal(clearCacheFirst: false);
      await _classifyStillInternal(bytes);
    });
  }

  Future<Uint8List> _loadBundledSampleImage() async {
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
          _error = error.toString();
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

  Future<void> _loadModelInternal({required bool clearCacheFirst}) async {
    final prevMs = _modelInfo?.loadTimeMs;
    final info = await _runner.loadModel(
      choice: _accelerator,
      useGpuCache: _useGpuCache,
      clearCacheFirst: clearCacheFirst,
    );
    _previousLoadMs = prevMs;
    _modelInfo = info;
    _verification = null;
    // A new model gets a fresh try at live frames after an earlier failure.
    _frameErrorReported = false;
  }

  Future<void> _classifyStillInternal(Uint8List bytes) async {
    final result = await _runner.classifyImageBytes(
      bytes,
      topK: kDefaultTopK,
      threshold: _threshold,
    );
    if (mounted) {
      _result = result;
    }
  }

  Future<void> _switchSourceMode(InputSourceMode mode) async {
    if (mode == _sourceMode) return;
    setState(() {
      _sourceMode = mode;
      _cameraStatus = null;
      _result = null;
      // Without a model, the error says why nothing is classified.
      if (_modelInfo != null) _error = null;
    });
    if (mode == InputSourceMode.camera) {
      await _startCamera();
    } else {
      await _stopCamera(updateState: true);
      final bytes = _stillBytes;
      if (bytes != null && _modelInfo != null) {
        await _runBusy(() => _classifyStillInternal(bytes));
      }
    }
  }

  Future<void> _startCamera() {
    unawaited(_stopCamera(updateState: true));
    final generation = _cameraGeneration;
    return _cameraQueue = _cameraQueue.then((_) => _openCamera(generation));
  }

  Future<void> _openCamera(int generation) async {
    if (!mounted || generation != _cameraGeneration) return;
    _unconvertedFrames = 0;
    _reportedUnconvertedFrames = false;
    _frameErrorReported = false;
    setState(() {
      _cameraStatus = 'Starting camera…';
      if (_modelInfo != null) _error = null;
      _fps = 0;
      _droppedFrames = 0;
      _processedFrames = 0;
    });

    try {
      final loader = widget.camerasLoader ?? availableCameras;
      final cameras = await loader();
      if (!mounted || generation != _cameraGeneration) return;
      if (cameras.isEmpty) {
        setState(() {
          _cameras = const [];
          _cameraStatus =
              'No camera detected on this device. Switch to Still image mode '
              'to classify bundled or picked photos.';
        });
        return;
      }

      _cameras = cameras;
      if (_cameraIndex >= cameras.length) {
        _cameraIndex = 0;
      }
      final description = cameras[_cameraIndex];
      final isMobile =
          !kIsWeb &&
          (defaultTargetPlatform == TargetPlatform.android ||
              defaultTargetPlatform == TargetPlatform.iOS);
      final controller = CameraController(
        description,
        ResolutionPreset.medium,
        enableAudio: false,
        // YUV420 on Android (avoids slow JPEG stream fallback) and NV12 on
        // iOS. Desktop and web keep their plugin's default BGRA/RGBA stream.
        imageFormatGroup: isMobile ? ImageFormatGroup.yuv420 : null,
      );
      await controller.initialize();
      if (!mounted ||
          generation != _cameraGeneration ||
          _sourceMode != InputSourceMode.camera) {
        await controller.dispose();
        return;
      }

      _frameThrottle.reset();
      _fpsCounter.reset();
      _cameraController = controller;

      await controller.startImageStream((CameraImage image) {
        _onCameraImage(image, description, controller);
      });
      // A newer start or stop already took this controller down.
      if (!mounted || generation != _cameraGeneration) return;
      setState(() {
        _streaming = true;
        _cameraStatus = null;
      });
    } on Object catch (error) {
      if (!mounted || generation != _cameraGeneration) return;
      setState(() {
        _streaming = false;
        _cameraStatus = 'Camera unavailable: $error';
      });
    }
  }

  Future<void> _stopCamera({required bool updateState}) {
    _cameraGeneration++;
    final controller = _cameraController;
    _cameraController = null;
    _streaming = false;
    _frameThrottle.reset();
    _fpsCounter.reset();
    // Take the preview out of the tree before the controller is disposed, so
    // no frame builds CameraPreview on a disposed controller.
    if (updateState && mounted) {
      setState(() {
        _fps = 0;
      });
    }
    if (controller == null) return _cameraQueue;
    return _cameraQueue = _cameraQueue.then((_) => _closeCamera(controller));
  }

  Future<void> _closeCamera(CameraController controller) async {
    try {
      if (controller.value.isStreamingImages) {
        await controller.stopImageStream();
      }
    } on Object {
      // Ignore teardown races when switching cameras or backgrounding.
    }
    try {
      await controller.dispose();
    } on Object {
      // Ignore teardown races on dispose.
    }
  }

  void _onCameraImage(
    CameraImage image,
    CameraDescription description,
    CameraController controller,
  ) {
    if (_modelInfo == null || _busy || !_streaming || _frameErrorReported) {
      return;
    }
    if (_frameThrottle.isBusy) {
      _droppedFrames++;
      return;
    }

    final deviceOrientation = controller.value.deviceOrientation;
    final rotation = rotationForFrame(
      width: image.width,
      height: image.height,
      sensorOrientation: description.sensorOrientation,
      isFrontCamera: description.lensDirection == CameraLensDirection.front,
      deviceOrientation: deviceOrientation,
    );

    CameraFrame? frame;
    Object? conversionError;
    try {
      frame = prepareCameraFrameFromImage(image, rotation: rotation);
    } on Object catch (error) {
      conversionError = error;
    }
    if (frame == null) {
      _onUnconvertedFrame(image, conversionError);
      return;
    }
    _unconvertedFrames = 0;
    final readyFrame = frame;

    unawaited(
      _frameThrottle.run(() async {
        try {
          final result = await _runner.classifyCameraFrame(
            readyFrame,
            topK: kDefaultTopK,
            threshold: _threshold,
          );
          _processedFrames++;
          _fpsCounter.tick();
          if (mounted && _sourceMode == InputSourceMode.camera) {
            setState(() {
              _result = result;
              _fps = _fpsCounter.fps;
            });
          }
        } on Object catch (error, stack) {
          if (_frameErrorReported) return;
          _frameErrorReported = true;
          debugPrint('Live classification failed: $error\n$stack');
          if (mounted && _sourceMode == InputSourceMode.camera) {
            setState(() {
              _error =
                  'Live classification failed: $error. Press Restart or '
                  'Reload to try again.';
            });
          }
        }
      }),
    );
  }

  /// Reports once per camera start when frames keep arriving in a layout
  /// `prepareCameraFrameFromImage` cannot convert, instead of dropping them
  /// silently forever.
  void _onUnconvertedFrame(CameraImage image, Object? error) {
    _droppedFrames++;
    _unconvertedFrames++;
    if (_reportedUnconvertedFrames || _unconvertedFrames < 30) return;
    _reportedUnconvertedFrames = true;
    final planes = image.planes
        .map((p) => '${p.bytesPerRow}/${p.bytesPerPixel}')
        .join(', ');
    final message =
        'Camera frames cannot be converted for classification (format '
        '${image.format.group.name}, raw ${image.format.raw}, '
        '${image.planes.length} plane(s) with bytesPerRow/bytesPerPixel '
        '$planes)${error == null ? '' : ': $error'}.';
    debugPrint(message);
    if (mounted) {
      setState(() {
        _error = message;
      });
    }
  }

  Future<void> _cycleCamera() async {
    if (_cameras.length < 2) return;
    _cameraIndex = (_cameraIndex + 1) % _cameras.length;
    await _startCamera();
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
    final XFile file;
    final Uint8List bytes;
    try {
      final picked = await openFile(acceptedTypeGroups: const [typeGroup]);
      if (picked == null) return;
      file = picked;
      bytes = await picked.readAsBytes();
    } on Object catch (error) {
      if (mounted) {
        setState(() {
          _error = 'Could not open the image: $error';
        });
      }
      return;
    }
    await _runBusy(() async {
      if (_modelInfo == null) {
        await _loadModelInternal(clearCacheFirst: false);
      }
      await _classifyStillInternal(bytes);
      // Set last, so a file that cannot be decoded keeps the current image.
      _stillBytes = bytes;
      _stillLabel = file.name;
    });
  }

  Future<void> _resetToSample() async {
    await _runBusy(() async {
      final bytes = widget.initialImageBytes ?? await _loadBundledSampleImage();
      _stillBytes = bytes;
      _stillLabel = 'sample_cats.jpg';
      if (_modelInfo == null) {
        await _loadModelInternal(clearCacheFirst: false);
      }
      await _classifyStillInternal(bytes);
    });
  }

  Future<void> _reloadWithCurrentOptions({
    required bool clearCacheFirst,
  }) async {
    await _runBusy(() async {
      await _loadModelInternal(clearCacheFirst: clearCacheFirst);
      if (_sourceMode == InputSourceMode.still && _stillBytes != null) {
        await _classifyStillInternal(_stillBytes!);
      }
    });
  }

  Future<void> _selectAccelerator(AcceleratorChoice choice) async {
    if (choice == _accelerator) return;
    final previous = _accelerator;
    final previousModel = _modelInfo;
    setState(() {
      _accelerator = choice;
    });
    await _reloadWithCurrentOptions(clearCacheFirst: false);
    // A failed load keeps the previous model, so show its accelerator again.
    if (mounted &&
        previousModel != null &&
        identical(_modelInfo, previousModel)) {
      setState(() {
        _accelerator = previous;
      });
    }
  }

  Future<void> _toggleGpuCache({required bool enabled}) async {
    final previous = _useGpuCache;
    final previousModel = _modelInfo;
    setState(() {
      _useGpuCache = enabled;
    });
    await _reloadWithCurrentOptions(clearCacheFirst: false);
    if (mounted &&
        previousModel != null &&
        identical(_modelInfo, previousModel)) {
      setState(() {
        _useGpuCache = previous;
      });
    }
  }

  Future<void> _verifyBackend() async {
    await _runBusy(() async {
      _verification = await _runner.verifyAgainstCpu();
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('LiteRT Image Classification'),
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
          final stage = _buildStageCard(context);
          final sidebar = _buildControlsAndResults(context);
          if (wide) {
            return Padding(
              padding: const EdgeInsets.all(16),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Expanded(flex: 3, child: stage),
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
              children: [stage, const SizedBox(height: 16), sidebar],
            ),
          );
        },
      ),
    );
  }

  Widget _buildStageCard(BuildContext context) {
    final theme = Theme.of(context);
    final isCamera = _sourceMode == InputSourceMode.camera;
    final controller = _cameraController;
    final result = _result;

    return Card(
      clipBehavior: Clip.antiAlias,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            SegmentedButton<InputSourceMode>(
              segments: const [
                ButtonSegment(
                  value: InputSourceMode.still,
                  icon: Icon(Icons.image_outlined),
                  label: Text('Still image'),
                ),
                ButtonSegment(
                  value: InputSourceMode.camera,
                  icon: Icon(Icons.videocam_outlined),
                  label: Text('Live camera'),
                ),
              ],
              selected: {_sourceMode},
              onSelectionChanged: _busy
                  ? null
                  : (selection) =>
                        unawaited(_switchSourceMode(selection.first)),
            ),
            const SizedBox(height: 16),
            ConstrainedBox(
              constraints: const BoxConstraints(maxHeight: 440, minHeight: 240),
              child: ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: Container(
                  color: theme.colorScheme.surfaceContainerHighest,
                  alignment: Alignment.center,
                  child: isCamera
                      ? _buildCameraViewport(context, controller)
                      : _buildStillViewport(context),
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
                  isCamera
                      ? 'Processed: $_processedFrames  •  Dropped: $_droppedFrames'
                      : (result == null
                            ? _stillLabel
                            : '$_stillLabel (${result.sourceWidth}×${result.sourceHeight} -> $kModelInputSize×$kModelInputSize)'),
                  style: theme.textTheme.bodySmall,
                ),
                if (isCamera)
                  Wrap(
                    spacing: 8,
                    children: [
                      if (_cameras.length >= 2)
                        OutlinedButton.icon(
                          onPressed: () => unawaited(_cycleCamera()),
                          icon: const Icon(Icons.cameraswitch_outlined),
                          label: const Text('Switch camera'),
                        ),
                      OutlinedButton.icon(
                        onPressed: () => unawaited(_startCamera()),
                        icon: const Icon(Icons.refresh),
                        label: const Text('Restart'),
                      ),
                    ],
                  )
                else
                  Wrap(
                    spacing: 8,
                    children: [
                      OutlinedButton.icon(
                        onPressed: _busy
                            ? null
                            : () => unawaited(_resetToSample()),
                        icon: const Icon(Icons.pets_outlined),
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

  Widget _buildCameraViewport(
    BuildContext context,
    CameraController? controller,
  ) {
    final theme = Theme.of(context);
    if (controller == null || !controller.value.isInitialized) {
      return Padding(
        padding: const EdgeInsets.all(24),
        child: Text(
          _cameraStatus ?? 'Camera stopped.',
          textAlign: TextAlign.center,
          style: theme.textTheme.bodyMedium,
        ),
      );
    }
    return Stack(
      alignment: Alignment.center,
      children: [
        CameraPreview(controller),
        Positioned(
          top: 10,
          left: 10,
          child: DecoratedBox(
            decoration: BoxDecoration(
              color: Colors.black.withValues(alpha: 0.65),
              borderRadius: BorderRadius.circular(8),
            ),
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
              child: Text(
                _fps > 0 ? '$_fps FPS' : 'Streaming…',
                style: const TextStyle(
                  color: Colors.white,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildStillViewport(BuildContext context) {
    final bytes = _stillBytes;
    if (bytes == null) {
      return Text(
        _busy ? 'Loading…' : 'No image selected.',
        style: Theme.of(context).textTheme.bodyMedium,
      );
    }
    return Image.memory(
      bytes,
      fit: BoxFit.contain,
      errorBuilder: (context, error, stackTrace) {
        return Padding(
          padding: const EdgeInsets.all(16),
          child: Text('Preview unavailable ($error)'),
        );
      },
    );
  }

  Widget _buildControlsAndResults(BuildContext context) {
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
                Text(
                  'Top-$kDefaultTopK predictions',
                  style: theme.textTheme.titleMedium,
                ),
                const SizedBox(height: 8),
                if (result == null)
                  Text(
                    _busy ? 'Running inference…' : 'No predictions yet.',
                    style: theme.textTheme.bodySmall,
                  )
                else if (result.predictions.isEmpty)
                  Text(
                    'No class met the ${(_threshold * 100).toStringAsFixed(0)}% threshold.',
                    style: theme.textTheme.bodySmall,
                  )
                else
                  for (final pred in result.predictions)
                    _PredictionRow(prediction: pred),
                const SizedBox(height: 8),
                Row(
                  children: [
                    Text(
                      'Min score: ${(_threshold * 100).toStringAsFixed(0)}%',
                      style: theme.textTheme.bodySmall,
                    ),
                    Expanded(
                      child: Slider(
                        value: _threshold,
                        min: 0.0,
                        max: 0.5,
                        divisions: 10,
                        onChanged: (value) {
                          setState(() {
                            _threshold = value;
                          });
                        },
                        onChangeEnd: (_) {
                          if (_sourceMode == InputSourceMode.still &&
                              _stillBytes != null &&
                              _modelInfo != null) {
                            unawaited(
                              _runBusy(
                                () => _classifyStillInternal(_stillBytes!),
                              ),
                            );
                          }
                        },
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 12),
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text('CompiledModel', style: theme.textTheme.titleMedium),
                const SizedBox(height: 10),
                SegmentedButton<AcceleratorChoice>(
                  segments: [
                    for (final c in AcceleratorChoice.values)
                      ButtonSegment(value: c, label: Text(c.label)),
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
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    OutlinedButton.icon(
                      onPressed: _busy
                          ? null
                          : () => unawaited(
                              _reloadWithCurrentOptions(clearCacheFirst: false),
                            ),
                      icon: const Icon(Icons.refresh, size: 18),
                      label: const Text('Reload'),
                    ),
                    if (_runner.supportsGpuCache)
                      OutlinedButton.icon(
                        onPressed: _busy
                            ? null
                            : () => unawaited(
                                _reloadWithCurrentOptions(
                                  clearCacheFirst: true,
                                ),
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
        if (info != null) ...[
          const SizedBox(height: 12),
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
                      Chip(label: Text(info.executionLabel)),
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
                    value: _previousLoadMs == null
                        ? '${info.loadTimeMs.toStringAsFixed(1)} ms'
                        : '${info.loadTimeMs.toStringAsFixed(1)} ms '
                              '(prev ${_previousLoadMs!.toStringAsFixed(1)} ms)',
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
                                    '(abs ${verification.maxAbsDeviation.toStringAsExponential(2)})',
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
        ],
      ],
    );
  }
}

class _PredictionRow extends StatelessWidget {
  const _PredictionRow({required this.prediction});

  final ClassificationPrediction prediction;

  @override
  Widget build(BuildContext context) {
    final pct = (prediction.score * 100).toStringAsFixed(1);
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  prediction.label,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(fontWeight: FontWeight.w500),
                ),
              ),
              const SizedBox(width: 8),
              Text('$pct%'),
            ],
          ),
          const SizedBox(height: 3),
          LinearProgressIndicator(
            value: prediction.score.clamp(0.0, 1.0),
            minHeight: 7,
            borderRadius: BorderRadius.circular(4),
          ),
        ],
      ),
    );
  }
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
