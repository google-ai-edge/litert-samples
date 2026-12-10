# LiteRT Image Segmentation Samples

This directory contains Android image segmentation samples demonstrating how to
use LiteRT (Google's new runtime for TensorFlow Lite) with different hardware
accelerators. The samples perform multi-class image segmentation to identify and
classify objects in images.

## Overview

Image segmentation is a computer vision task that involves partitioning an image
into multiple segments or regions, where each pixel is assigned to a specific
class. These samples demonstrate real-time segmentation on Android devices using
optimized neural network models.

## Available Implementations

### 1. kotlin_cpu_gpu

A standard implementation supporting CPU and GPU acceleration for broad device
compatibility.

**Features:**

-   CPU and GPU delegate support

-   Real-time camera and gallery image segmentation

-   21-class segmentation (person, car, bicycle, etc.)

-   Compatible with a wide range of Android devices

**Performance on Samsung S25 ULtra:**

-   CPU: 120-140ms per frame

-   GPU: 40-50ms per frame

**Google Play services version**

-   `android_play_services`: same sample using the LiteRT runtime from Google
Play services instead of bundling it in the APK

### 2. kotlin_npu

An advanced implementation with Neural Processing Unit (NPU) support for
significantly faster inference on compatible devices.

**Features:**

-   CPU, GPU, and NPU delegate support

-   Optimized for Qualcomm and MediaTek NPU hardware

-   Same 21-class segmentation as CPU/GPU version

**Performance on Samsung S25 Ultra:**

-   CPU: 120-140ms per frame

-   GPU: 40-50ms per frame

-   NPU: 6-12ms per frame (10-20x faster than CPU!)

### 3. swift_litert (iOS)

An iOS SwiftUI implementation using the **LiteRT `CompiledModel` Swift API** (`import LiteRT`).

**Features:**

-   Native Swift `Environment`, `CompiledModel`, and `TensorBuffer` APIs
-   CPU (XNNPACK delegate) and GPU (`LiteRtMetalAccelerator`) backend switching
-   Real-time camera and gallery image segmentation

### 4. swift_tflite (iOS)

An iOS SwiftUI implementation using the **TensorFlow Lite `Interpreter` Swift API** (`import TensorFlowLite`) integrated into the `LiteRT` Swift Package.

**Features:**

-   Native Swift `Interpreter` API from the `LiteRT` Swift Package (`TensorFlowLite` product)
-   High-performance CPU inference powered by **XNNPACK**
-   Real-time camera and gallery image segmentation

### 5. flutter (Android, iOS, macOS, Windows x64, Linux x64, Web)

A cross-platform Flutter implementation using [`flutter_litert`](https://pub.dev/packages/flutter_litert) (`CompiledModel` async API). Unlike the Android and iOS native implementations above, the Flutter sample runs on still images (a bundled portrait plus file picker) rather than a live camera feed.

**Features:**

-   6-class selfie segmentation (`selfie_multiclass.tflite`) with Overlay, Mask, Blur BG, and Original views
-   Auto / GPU / CPU backend switching (`WebGPU` / `WASM` via LiteRT.js on Web)
-   On-disk `GpuCompilationCache` on native GPU backends with reload / clear-cache timing controls
-   `opencv_dart` preprocessing on native platforms and `dart:ui` on Web via conditional imports
-   Optional numerical verification against a CPU/WASM `CompiledModel` reference

## Technical Details

### Model Architecture

-   Input: 256x256x3 RGB image

-   Output: 256x256x6 segmentation mask

-   Model format: TensorFlow Lite (.tflite)

### Key Dependencies

-   LiteRT (`com.google.ai.edge.litert`)

-   Android CameraX: For camera functionality

-   Jetpack Compose: For modern UI

-   Kotlin Coroutines: For asynchronous operations

> [!NOTE]
> The LiteRT runtime and dependency versions in these samples are pinned as a baseline reference. When testing newer releases, nightly builds, or custom-built binaries, update the corresponding project configurations to match your requirements.


### Architecture Components

-   **ImageSegmentationHelper**: Core segmentation logic and model management

-   **MainActivity**: UI orchestration with camera/gallery tabs

-   **MainViewModel**: State management and data flow

-   **TensorUtils**: Utilities for tensor inspection and debugging

## Contributing

When contributing to these samples:

1.  Follow existing code style and patterns

2.  Test on multiple devices and accelerators

3.  Update documentation for any new features

4.  Include performance metrics for optimizations
