#!/bin/bash
#
# Copyright 2025 The Google AI Edge Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

# build_prebuilt.sh — Download the LiteRT C++ SDK, set up dependencies, and
# build the segmentation binaries for Android arm64-v8a using CMake + NDK.
#
# Usage:
#   bash build_prebuilt.sh \
#       --litert_version=2.1.4 \
#       --ndk_path=/path/to/android-ndk \
#       --litert_so=/path/to/libLiteRt.so \
#       [--gpu_accel_so=/path/to/libLiteRtClGlAccelerator.so] \
#       [--build_dir=build] \
#       [--sdk_dir=litert_cc_sdk]

set -euo pipefail

# ── Defaults ─────────────────────────────────────────────────────────────────
LITERT_VERSION=""
NDK_PATH="${ANDROID_NDK:-}"
LITERT_SO=""
GPU_ACCEL_SO=""
BUILD_DIR="build"
SDK_DIR="litert_cc_sdk"
ANDROID_ABI="arm64-v8a"
ANDROID_PLATFORM="android-26"

# ── Argument parsing ──────────────────────────────────────────────────────────
usage() {
  echo "Usage: $0 \\"
  echo "    --litert_version=<version>   e.g. 2.1.4 (or v2.1.4)"
  echo "    --ndk_path=<path>            Path to Android NDK root"
  echo "    --litert_so=<path>           Path to libLiteRt.so from Maven .aar"
  echo "    [--gpu_accel_so=<path>]      Path to GPU accelerator .so, e.g. libLiteRtClGlAccelerator.so (optional)"
  echo "    [--build_dir=<dir>]          CMake build output dir (default: build)"
  echo "    [--sdk_dir=<dir>]            Where to extract the SDK zip (default: litert_cc_sdk)"
  exit 1
}

download_file() {
  local url="$1"
  local dest="$2"
  if command -v wget >/dev/null 2>&1; then
    wget -q --show-progress -O "${dest}" "${url}"
  elif command -v curl >/dev/null 2>&1; then
    curl -fSL --progress-bar -o "${dest}" "${url}"
  else
    echo "Error: Neither 'wget' nor 'curl' is installed. Please install one of them." >&2
    exit 1
  fi
}

for arg in "$@"; do
  case "$arg" in
    --litert_version=*) LITERT_VERSION="${arg#*=}" ;;
    --ndk_path=*)       NDK_PATH="${arg#*=}" ;;
    --litert_so=*)      LITERT_SO="${arg#*=}" ;;
    --gpu_accel_so=*)   GPU_ACCEL_SO="${arg#*=}" ;;
    --build_dir=*)      BUILD_DIR="${arg#*=}" ;;
    --sdk_dir=*)        SDK_DIR="${arg#*=}" ;;
    *) echo "Unknown argument: $arg"; usage ;;
  esac
done

# ── Validate required arguments ───────────────────────────────────────────────
[[ -z "$LITERT_VERSION" ]] && { echo "Error: --litert_version is required."; usage; }
[[ -z "$NDK_PATH" ]]       && { echo "Error: --ndk_path is required (or set ANDROID_NDK)."; usage; }
[[ -z "$LITERT_SO" ]]      && { echo "Error: --litert_so is required."; usage; }

if [[ ! -d "$NDK_PATH" ]]; then
  echo "Error: NDK path does not exist: $NDK_PATH"
  exit 1
fi
if [[ ! -f "$LITERT_SO" ]]; then
  echo "Error: libLiteRt.so not found at: $LITERT_SO"
  exit 1
fi
if [[ -n "$GPU_ACCEL_SO" && ! -f "$GPU_ACCEL_SO" ]]; then
  echo "Error: GPU accelerator library not found at: $GPU_ACCEL_SO"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "$SDK_DIR" != /* ]]; then
  SDK_DIR="${SCRIPT_DIR}/${SDK_DIR}"
fi
if [[ "$BUILD_DIR" != /* ]]; then
  BUILD_DIR="${SCRIPT_DIR}/${BUILD_DIR}"
fi

# ── Step 1: Download and extract the LiteRT C++ SDK ──────────────────────────
SDK_TAG="v${LITERT_VERSION#v}"
SDK_ZIP="litert_cc_sdk_${SDK_TAG}.zip"
SDK_URL="https://github.com/google-ai-edge/LiteRT/releases/download/${SDK_TAG}/litert_cc_sdk.zip"

if [[ ! -f "${SDK_DIR}/CMakeLists.txt" ]]; then
  echo "==> Downloading LiteRT C++ SDK ${SDK_TAG}..."
  mkdir -p "${SDK_DIR}"
  download_file "${SDK_URL}" "${SDK_DIR}/${SDK_ZIP}"
  echo "==> Extracting SDK..."
  # The zip contains a single 'litert_cc_sdk/' subfolder; extract its contents
  # directly into SDK_DIR so we get a flat layout (no double nesting).
  unzip -q "${SDK_DIR}/${SDK_ZIP}" -d "${SDK_DIR}/tmp_extract"
  mv "${SDK_DIR}/tmp_extract/litert_cc_sdk/"* "${SDK_DIR}/"
  rm -rf "${SDK_DIR}/tmp_extract" "${SDK_DIR}/${SDK_ZIP}"
  echo "==> SDK extracted to ${SDK_DIR}/"
else
  echo "==> SDK already present at ${SDK_DIR}/ — skipping download."
fi

# ── Step 2: Copy libLiteRt.so (and optional GPU accelerator) into SDK dir ────
DEST_SO="${SDK_DIR}/libLiteRt.so"
if [[ ! "${LITERT_SO}" -ef "${DEST_SO}" ]]; then
  echo "==> Copying libLiteRt.so into SDK..."
  cp -f "${LITERT_SO}" "${DEST_SO}"
  echo "    Done: ${DEST_SO}"
else
  echo "==> libLiteRt.so is already in the SDK directory — skipping copy."
fi

if [[ -n "$GPU_ACCEL_SO" ]]; then
  GPU_ACCEL_NAME="$(basename "${GPU_ACCEL_SO}")"
  DEST_GPU_SO="${SDK_DIR}/${GPU_ACCEL_NAME}"
  if [[ ! "${GPU_ACCEL_SO}" -ef "${DEST_GPU_SO}" ]]; then
    echo "==> Copying ${GPU_ACCEL_NAME} into SDK..."
    cp -f "${GPU_ACCEL_SO}" "${DEST_GPU_SO}"
    echo "    Done: ${DEST_GPU_SO}"
  else
    echo "==> ${GPU_ACCEL_NAME} is already in the SDK directory — skipping copy."
  fi
fi

# ── Step 3: Download STB headers (header-only) ───────────────────────────────
STB_DIR="${SCRIPT_DIR}/third_party/stb"
STB_BASE_URL="https://raw.githubusercontent.com/nothings/stb/master"

if [[ ! -f "${STB_DIR}/stb_image.h" ]]; then
  echo "==> Downloading STB headers..."
  mkdir -p "${STB_DIR}"
  download_file "${STB_BASE_URL}/stb_image.h"        "${STB_DIR}/stb_image.h"
  download_file "${STB_BASE_URL}/stb_image_write.h"  "${STB_DIR}/stb_image_write.h"
  download_file "${STB_BASE_URL}/stb_image_resize.h" "${STB_DIR}/stb_image_resize.h"
  echo "    STB headers downloaded to ${STB_DIR}/"
else
  echo "==> STB headers already present — skipping download."
fi

# ── Step 4: Configure and build with CMake ───────────────────────────────────
TOOLCHAIN="${NDK_PATH}/build/cmake/android.toolchain.cmake"
if [[ ! -f "$TOOLCHAIN" ]]; then
  echo "Error: Android CMake toolchain not found at: $TOOLCHAIN"
  exit 1
fi

SDK_ABS="$(cd "${SDK_DIR}" && pwd)"

echo "==> Configuring CMake..."
# Auto-detect GPU accelerator if present in the SDK dir and not explicitly set.
if [[ -z "$GPU_ACCEL_SO" ]]; then
  for gpu_lib in \
    libLiteRtGpuAccelerator.so \
    libLiteRtClGlAccelerator.so \
    libLiteRtOpenClAccelerator.so \
    libLiteRtWebGpuAccelerator.so \
    libLiteRtVulkanAccelerator.so; do
    if [[ -f "${SDK_ABS}/${gpu_lib}" ]]; then
      GPU_ACCEL_SO="${SDK_ABS}/${gpu_lib}"
      echo "==> Auto-detected GPU accelerator: ${GPU_ACCEL_SO}"
      break
    fi
  done
fi

cmake -S "${SCRIPT_DIR}" \
      -B "${BUILD_DIR}" \
      -DCMAKE_TOOLCHAIN_FILE="${TOOLCHAIN}" \
      -DANDROID_ABI="${ANDROID_ABI}" \
      -DANDROID_PLATFORM="${ANDROID_PLATFORM}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DLITERT_CC_SDK_DIR="${SDK_ABS}"

echo "==> Building..."
NUM_JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
cmake --build "${BUILD_DIR}" --parallel "${NUM_JOBS}"

echo ""
echo "Build complete. Binaries are in: ${BUILD_DIR}/"
ls -lh "${BUILD_DIR}/cpp_segmentation_cpu" \
       "${BUILD_DIR}/cpp_segmentation_gpu" \
       "${BUILD_DIR}/cpp_segmentation_npu" 2>/dev/null || true
