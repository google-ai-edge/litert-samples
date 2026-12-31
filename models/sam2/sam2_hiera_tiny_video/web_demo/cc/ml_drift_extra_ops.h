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

// Extra ML Drift backend OpMixin lowerings required by the SAM 2 Tensor API
// graphs (Pad, Minimum, and a compile-time stub for StableHLOComposite).

#ifndef SAM2_WEB_TENSORAPI_CC_ML_DRIFT_EXTRA_OPS_H_
#define SAM2_WEB_TENSORAPI_CC_ML_DRIFT_EXTRA_OPS_H_

#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "tensor/arithmetic_graph.h"
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"

namespace litert::tensor {

// Pre-packs constant weights consumed by FullyConnected / EmbeddingLookup ops
// into the ML Drift kernel's rearranged weights layout (O4I4 / OGroupI4O4) and
// registers them in `ctx.graph_tensor_to_handle` before `AppendGpuModelBuilder`.
// Without this step, `GetTensorHandle` falls back to a plain 1D linear tensor
// sized to `shape[0]` instead of `GetTotalElementsCountForLayout`, which breaks
// both numerical correctness and WebGPU minBindingSize validation.
absl::Status PrepareMlDriftFullyConnectedWeights(
    MlDriftBuildContext& ctx, absl::Span<const TensorHandle> outputs);

// WebGPU FP16 lowering that intercepts eligible large FullyConnected and 1x1
// Conv2D ops (M >= 128, K >= 64, K % 32 == 0, N >= 32, N % 4 == 0) and lowers
// them to a workgroup-shared-memory tiled FP16 GEMM (`sam2_tiled_gemm`,
// BM=64, BN=64, BK=32) with fused bias, activation (relu/gelu), and optional
// residual add. Remaining ops use standard ML Drift lowering.
// `tiled_mode`: 0=off, 1=all (default), 2=no_conv1x1, 3=no_res_fusion.
absl::StatusOr<
    absl::flat_hash_map<graph::Tensor, ::ml_drift::GpuModelBuilder::TensorHandle>>
AppendGpuModelBuilderWebGpuTiled(MlDriftBuildContext& ctx,
                                 std::vector<TensorHandle> outputs,
                                 int tiled_mode = 1);

}  // namespace litert::tensor

namespace litert::tensor::graph {

template <>
class OpMixin<PadOperation, MlDriftMixinTag> : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<MinimumOperation, MlDriftMixinTag> : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

template <>
class OpMixin<StableHLOCompositeOperation, MlDriftMixinTag>
    : public MlDriftOperation {
 public:
  absl::Status ToMlDrift(const graph::Operation& op,
                         MlDriftBuildContext& ctx) const override;
};

}  // namespace litert::tensor::graph

#endif  // SAM2_WEB_TENSORAPI_CC_ML_DRIFT_EXTRA_OPS_H_
