#!/usr/bin/env bash
# Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# Builds app/public/wasm/sam2_mldrift.{mjs,wasm}: direct Tensor API -> ML Drift
# WebGPU full pipeline (preprocess, encode, prompt, track/trackb, Depth Anything
# V2, composite_*, pack) using emdawnwebgpu + JSPI. Zero .tflite
# serialization, zero @litertjs/core.
#
#   wasm/build_mldrift.sh    (needs third_party/emsdk and Bazel 7)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PROJ="$(dirname "$HERE")"
SAMPLES="${LITERT_SAMPLES:-$(cd "$PROJ/../../../.." && pwd)}"
if [ ! -f "$PROJ/third_party/emsdk/emsdk_env.sh" ]; then
  echo "error: emsdk not found at third_party/emsdk (see README: Setup from a fresh clone)" >&2
  exit 1
fi
source "$PROJ/third_party/emsdk/emsdk_env.sh" >/dev/null 2>&1

# Ensure external repos + generated flatbuffer headers exist via Bazel.
(cd "$SAMPLES" && bazel build --noenable_platform_specific_config --copt=-w \
  @litert_archive//tflite/schema:schema_fbs_with_mutable \
  @ml_drift//ml_drift/common:gpu_model_cc_fbs_srcs \
  @ml_drift//ml_drift/common/task:serialization_base_cc_fbs_srcs \
  @ml_drift//ml_drift/webgpu:serialization_cc_fbs_srcs \
  @farmhash_archive//:farmhash \
  @FP16//:FP16)

EXT="$(cd "$SAMPLES" && bazel info output_base 2>/dev/null)/external"
BIN="$SAMPLES/bazel-bin"
LITERT="$EXT/litert_archive"
MLDRIFT="$EXT/ml_drift"
GEN="$HERE/build_mldrift/gen"
mkdir -p "$GEN/tflite/schema/mutable" "$GEN/litert/build_common" \
  "$GEN/ml_drift/common/task" "$GEN/ml_drift/webgpu"

printf '#ifndef LITERT_BUILD_COMMON_BUILD_CONFIG_H_\n#define LITERT_BUILD_COMMON_BUILD_CONFIG_H_\n#endif\n' \
  > "$GEN/litert/build_common/build_config.h"

cp -f "$BIN/external/litert_archive/tflite/schema/mutable/schema_generated.h" \
  "$GEN/tflite/schema/mutable/schema_generated.h"
cp -f "$BIN/external/ml_drift/ml_drift/common/gpu_model_generated.h" \
  "$GEN/ml_drift/common/gpu_model_generated.h"
cp -f "$BIN/external/ml_drift/ml_drift/common/task/serialization_base_generated.h" \
  "$GEN/ml_drift/common/task/serialization_base_generated.h"
cp -f "$BIN/external/ml_drift/ml_drift/webgpu/serialization_generated.h" \
  "$GEN/ml_drift/webgpu/serialization_generated.h"

python3 "$HERE/patch_tflite_conversion.py" \
  "$LITERT/tensor/backends/tflite/tflite_flatbuffer_conversion.cc" \
  "$GEN/tflite_flatbuffer_conversion.cc"
python3 "$HERE/gen_runtime_stubs.py" \
  "$LITERT/litert/c/internal/litert_runtime_c_api.h" \
  "$GEN/runtime_stubs.inc"

GEN_FLAG=()
command -v ninja >/dev/null 2>&1 && GEN_FLAG=(-G Ninja)
emcmake cmake -S "$HERE" -B "$HERE/build_mldrift" "${GEN_FLAG[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSAM2_MLDRIFT_WEBGPU=ON \
  -DLITERT_ROOT="$LITERT" \
  -DSAMPLES_ROOT="$SAMPLES" \
  -DABSL_ROOT="$EXT/com_google_absl" \
  -DFLATBUFFERS_ROOT="$EXT/flatbuffers" \
  -DMLDRIFT_ROOT="$MLDRIFT" \
  -DFP16_ROOT="$EXT/FP16" \
  -DFARMHASH_ROOT="$EXT/farmhash_archive" \
  -DGEN_DIR="$GEN" >/dev/null
cmake --build "$HERE/build_mldrift" --target sam2_mldrift -j 8

OUT="$PROJ/app/public/wasm"
mkdir -p "$OUT"
cp -f "$HERE/build_mldrift/sam2_mldrift.mjs" "$HERE/build_mldrift/sam2_mldrift.wasm" "$OUT/"
ls -la "$OUT/sam2_mldrift"*
