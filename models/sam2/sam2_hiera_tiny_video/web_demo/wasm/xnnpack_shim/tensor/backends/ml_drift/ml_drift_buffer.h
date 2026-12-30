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

// WebGPU-only WASM stub for tensor/backends/ml_drift/ml_drift_buffer.h.
// Avoids pulling OpenCL headers (<CL/cl.h>) into Emscripten builds;
// ml_drift_helpers.cc only checks `info.buffer->As<MlDriftBuffer>()` for
// OpenCL-backed buffers (never instantiated in WebGPU mode).

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_ML_DRIFT_BUFFER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_ML_DRIFT_BUFFER_H_

#include "ml_drift/common/model.h"  // from @ml_drift
#include "tensor/buffer.h"
#include "tensor/internal/type_id.h"

namespace litert::tensor {

class MlDriftBuffer : public Buffer {
 public:
  ~MlDriftBuffer() override = default;
  internal::TypeId GetTypeId() const override {
    return internal::TypeId::Get<MlDriftBuffer>();
  }
  bool IsA(internal::TypeId id) const override {
    return id == internal::TypeId::Get<MlDriftBuffer>();
  }
  ml_drift::ValueId value_id() const { return 0; }
};

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_ML_DRIFT_BUFFER_H_
