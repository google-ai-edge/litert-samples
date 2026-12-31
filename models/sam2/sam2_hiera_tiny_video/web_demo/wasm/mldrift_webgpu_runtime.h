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

// Direct Tensor API -> ML Drift WebGPU runtime implementing
// LiteRtRuntimeCApiStruct with zero .tflite serialization and zero LiteRT.js.

#ifndef SAM2_WEB_TENSORAPI_WASM_MLDRIFT_WEBGPU_RUNTIME_H_
#define SAM2_WEB_TENSORAPI_WASM_MLDRIFT_WEBGPU_RUNTIME_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "chain_graphs.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"

namespace sam2_chain {

struct MlDriftProfileRecord {
  std::string key;
  double run_ms = 0.0;
  double gpu_ms = -1.0;
};

// Initializes the shared ml_drift::webgpu::Environment from an imported
// emdawnwebgpu WGPUDevice handle.
absl::Status MlDriftWebGpuInit(uintptr_t raw_device, const std::string& vendor,
                               const std::string& architecture,
                               const std::string& device_name,
                               const std::string& description, bool fp16);

// Returns true if the WebGPU environment is running in fp16 storage/compute.
bool MlDriftWebGpuIsFp16();

// Lowers all signatures emitted by `author` straight from Tensor API TfTensors
// into ml_drift::GpuModels (zero .tflite) and wraps them in a
// litert::CompiledModel whose signatures execute on ML Drift WebGPU with
// zero-copy external_mutable_tensors (WGPUBuffers).
absl::StatusOr<std::shared_ptr<litert::CompiledModel>> MlDriftBuildCompiledModel(
    const std::shared_ptr<litert::Environment>& env,
    const std::function<absl::Status(const SignatureSink&)>& author,
    bool fp16, const std::vector<std::string>& eager_signatures = {});

// Returns the emdawnwebgpu WGPUBuffer handle as an integer ID so JS can obtain
// the underlying GPUBuffer via `Module.WebGPU.getJsObject(id)`.
int MlDriftBufferJsId(LiteRtTensorBuffer b);

// Submits any queued ML Drift WebGPU command buffers in a single queue.Submit.
void MlDriftFlush();

// Copies and reads multiple float32/fp16 WebGPU tensor buffers in a single
// CommandEncoder + single reusable MAP_READ staging buffer + single mapAsync.
absl::StatusOr<std::vector<std::vector<float>>> MlDriftReadFloatBuffersBatch(
    const std::vector<LiteRtTensorBuffer>& bufs);

// Waits for all submitted WebGPU queue work to finish (JSPI-suspending).
void MlDriftWaitQueueDone();

// Tiled GEMM mode: 0=off, 1=all (default), 2=no_conv1x1, 3=no_res_fusion,
// 4=encode_only, 5=track_only.
void MlDriftSetTiledGemmMode(int mode);

// Profiling control: "" / "cpu" / "gpu" / "ops".
void MlDriftSetProfileMode(const std::string& mode);
std::vector<MlDriftProfileRecord> MlDriftTakeProfiles();

struct MlDriftOpTiming {
  std::string name;
  int count = 0;
  double ms = 0.0;
};
struct MlDriftNodeTiming {
  int idx = 0;
  std::string name;
  double ms = 0.0;
};
struct MlDriftSigOpProfile {
  std::string sig;
  double total_ms = 0.0;
  std::vector<MlDriftOpTiming> by_op;
  std::vector<MlDriftNodeTiming> top_nodes;
};
std::vector<MlDriftSigOpProfile> MlDriftTakeOpProfiles();

struct MlDriftBufferStats {
  int count = 0;
  double mb = 0.0;
};
MlDriftBufferStats MlDriftGpuBufferStats();

}  // namespace sam2_chain

#endif  // SAM2_WEB_TENSORAPI_WASM_MLDRIFT_WEBGPU_RUNTIME_H_
