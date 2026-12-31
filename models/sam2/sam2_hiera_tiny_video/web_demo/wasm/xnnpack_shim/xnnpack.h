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
// ==============================================================================

// Minimal XNNPACK shim header for ML Drift WebGPU WASM builds.
// Implements only the weight-rearrangement helpers called by
// ml_drift/common/task/weights_conversion.cc and ml_drift/webgpu/environment.cc
// without pulling full XNNPACK into Emscripten.

#ifndef SAM2_WEB_TENSORAPI_WASM_XNNPACK_SHIM_H_
#define SAM2_WEB_TENSORAPI_WASM_XNNPACK_SHIM_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XNN_EXTRA_BYTES 16
#define XNN_FLAG_DONT_SPIN_WORKERS 0x00000001

enum xnn_status {
  xnn_status_success = 0,
  xnn_status_invalid_parameter = 2,
};

struct xnn_allocator;
enum xnn_status xnn_initialize(const struct xnn_allocator* allocator);

#ifdef __cplusplus
}
#endif

#endif  // SAM2_WEB_TENSORAPI_WASM_XNNPACK_SHIM_H_
