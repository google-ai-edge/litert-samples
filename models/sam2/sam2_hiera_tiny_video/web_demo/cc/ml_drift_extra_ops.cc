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

#include "models/sam2/sam2_hiera_tiny_video/web_demo/cc/ml_drift_extra_ops.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/kernels/elementwise.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/compiler_options.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/task/weights_conversion.h"  // from @ml_drift
#include "ml_drift/common/task/weights_layout.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "tensor/backends/ml_drift/ml_drift_conversion.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/graph_traversal.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {
namespace {

absl::StatusOr<::ml_drift::OHWI> FcShapeToOHWI(const std::vector<int>& shape) {
  switch (shape.size()) {
    case 2:
      return ::ml_drift::OHWI(shape[0], 1, 1, shape[1]);
    case 3:
      return ::ml_drift::OHWI(shape[1], shape[0], 1, shape[2]);
    case 4:
      return ::ml_drift::OHWI(shape[0], shape[1], shape[2], shape[3]);
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported FC weight rank: ", shape.size()));
  }
}

}  // namespace

absl::Status PrepareMlDriftFullyConnectedWeights(
    MlDriftBuildContext& ctx, absl::Span<const TensorHandle> outputs) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::vector<const graph::Operation*> execution_plan,
      GetExecutionPlan(outputs));
  for (const graph::Operation* op : execution_plan) {
    if (op->GetTypeId() !=
            internal::TypeId::Get<graph::FullyConnectedOperation>() &&
        op->GetTypeId() !=
            internal::TypeId::Get<graph::EmbeddingLookupOperation>()) {
      continue;
    }
    const auto& weights_tensor = op->inputs[1];
    if (ctx.graph_tensor_to_handle.contains(weights_tensor)) continue;
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& info,
                                graph::GetInfo(weights_tensor));
    if (info.buffer == nullptr) continue;
    if (ctx.external_weight_names.contains(info.name)) continue;

    // Namespace packed FC weights separately from plain tensor constants so
    // the same safetensor name can never collide if also read by a non-FC op.
    const std::string cache_key =
        info.name.empty() ? std::string()
                          : absl::StrCat("__fc_packed:", info.name);
    if (!cache_key.empty() && ctx.shared_weight_descriptors != nullptr) {
      auto shared_it = ctx.shared_weight_descriptors->find(cache_key);
      if (shared_it != ctx.shared_weight_descriptors->end()) {
        auto handle = ctx.gpu_model_builder->AddConstantTensor(
            CopyDescriptorWithoutData(shared_it->second));
        ctx.graph_tensor_to_handle.insert({weights_tensor, handle});
        ctx.weight_name_to_handle.insert({cache_key, handle});
        continue;
      }
    }

    if (info.type != Type::kFP32) {
      return absl::UnimplementedError(absl::StrCat(
          "PrepareMlDriftFullyConnectedWeights: unsupported weight type ",
          ToString(info.type), " for '", info.name, "'"));
    }

    LRT_TENSOR_ASSIGN_OR_RETURN(
        ::ml_drift::DataType mld_data_type,
        GetMlDriftDataType(info.type, ctx.default_float_type));
    LRT_TENSOR_ASSIGN_OR_RETURN(::ml_drift::OHWI ohwi, FcShapeToOHWI(info.shape));
    ::ml_drift::WeightsDescription desc =
        ctx.gpu_model_builder->GetFullyConnectedWeightsDesc(mld_data_type,
                                                            ohwi);

    ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32> weights;
    weights.shape = ohwi;
    {
      auto locked = info.buffer->Lock();
      auto floats = std::move(locked).As<const float>();
      const size_t n = static_cast<size_t>(ohwi.DimensionsProduct());
      if (floats.size() < n) {
        return absl::InvalidArgumentError(absl::StrCat(
            "FC weight buffer too small for '", info.name, "': got ",
            floats.size(), ", expected ", n));
      }
      weights.data.assign(floats.data(), floats.data() + n);
      // Small safety tail matching MlDriftDummyWeightCreator.
      weights.data.resize(n + 16, 0.0f);
    }

    const int elements_count =
        ::ml_drift::GetTotalElementsCountForLayout(desc, weights.shape);
    const size_t data_size =
        (static_cast<size_t>(elements_count) *
             ::ml_drift::SizeInBitsOf(desc.type) +
         7) /
        8;
    std::vector<uint8_t> packed(data_size, 0);
    ::ml_drift::RearrangeWeights(weights, desc, absl::MakeSpan(packed));

    ::ml_drift::TensorDescriptor weights_td;
    if (desc.IsLinearLayout()) {
      weights_td = ::ml_drift::TensorDescriptor(
          desc.type, ::ml_drift::TensorStorageType::kBuffer,
          ::ml_drift::Layout::kLinear);
      weights_td.SetBHWDCShape(::ml_drift::BHWDC(1, 1, 1, 1, elements_count));
    } else {
      weights_td = ::ml_drift::TensorDescriptor(
          ::ml_drift::DataType::kUint32, ::ml_drift::TensorStorageType::kTexture2D,
          ::ml_drift::Layout::kHW);
      ::ml_drift::uint2 tex_size =
          ::ml_drift::Get2dResourceSize(desc, weights.shape);
      weights_td.SetBHWDCShape(
          ::ml_drift::BHWDC(1, tex_size.y, tex_size.x / 4, 1, 4));
    }
    const size_t mld_mem_size = weights_td.GetMemorySizeInBytes();
    if (packed.size() < mld_mem_size) {
      packed.resize(mld_mem_size, 0);
    }
    weights_td.UploadDataRaw<uint8_t>(
        absl::MakeConstSpan(packed).first(mld_mem_size));

    ::ml_drift::GpuModelBuilder::TensorHandle handle;
    if (!cache_key.empty() && ctx.shared_weight_descriptors != nullptr) {
      auto [shared_it, _] = ctx.shared_weight_descriptors->emplace(
          cache_key, std::move(weights_td));
      handle = ctx.gpu_model_builder->AddConstantTensor(
          CopyDescriptorWithoutData(shared_it->second));
      ctx.weight_name_to_handle.insert({cache_key, handle});
    } else {
      handle = ctx.gpu_model_builder->AddConstantTensor(std::move(weights_td));
      if (!cache_key.empty()) {
        ctx.weight_name_to_handle.insert({cache_key, handle});
      }
    }
    ctx.graph_tensor_to_handle.insert({weights_tensor, handle});
  }
  return absl::OkStatus();
}

namespace {

// Workgroup-shared-memory 2D-tiled FP16 GEMM (BM=64, BN=64, BK=32) for WebGPU.
// Reads kDCHWBC4 input [B, H, W, K] directly as [K/4, M] vec4<f16> (coalesced
// along m), reads pre-packed [K, N/4] vec4<f16> weights (coalesced along n/4),
// accumulates 4x2 vec4<f16> tiles per thread in a 16x8 (128-thread) workgroup,
// and fuses bias + activation (none/relu/gelu) + optional residual add.
class TiledFp16GemmOp : public ::ml_drift::GPUOperation {
 public:
  TiledFp16GemmOp(int m_tiles, int n_tiles)
      : m_tiles_(m_tiles), n_tiles_(n_tiles) {
    work_group_size_ = ::ml_drift::int3(16, 8, 1);
  }
  ::ml_drift::int3 GetGridSize() const override {
    return ::ml_drift::int3(m_tiles_ * work_group_size_.x,
                            n_tiles_ * work_group_size_.y, 1);
  }
  std::vector<::ml_drift::int3> GetPossibleKernelWorkGroups(
      ::ml_drift::TuningType, const ::ml_drift::GpuInfo&,
      const ::ml_drift::KernelInfo&) const override {
    return {work_group_size_};
  }

 private:
  int m_tiles_ = 0;
  int n_tiles_ = 0;
};

absl::StatusOr<::ml_drift::GpuModelBuilder::TensorHandle>
GetOrCreatePackedTiledWeights(MlDriftBuildContext& ctx,
                              graph::Tensor weights_tensor, int n_out,
                              int k_in) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& info, graph::GetInfo(weights_tensor));
  if (info.buffer == nullptr) {
    return absl::InvalidArgumentError("Tiled GEMM weights must be constant");
  }
  auto locked = info.buffer->Lock();
  auto floats = std::move(locked).As<const float>();
  const size_t expected = static_cast<size_t>(n_out) * k_in;
  if (floats.size() < expected) {
    return absl::InvalidArgumentError("Tiled GEMM weight buffer too small");
  }
  const float* w_ptr = floats.data();
  // Mix tensor name + shape + content sample so identically-named scaled
  // variants (e.g. ScaleConst) never alias.
  uint64_t sig_hash = 14695981039346656037ULL;
  const size_t step = std::max<size_t>(1, expected / 32);
  for (size_t i = 0; i < expected; i += step) {
    uint32_t bits = 0;
    std::memcpy(&bits, &w_ptr[i], sizeof(bits));
    sig_hash ^= bits;
    sig_hash *= 1099511628211ULL;
  }
  const std::string cache_key =
      info.name.empty()
          ? std::string()
          : absl::StrCat("tgemm_w:", info.name, "|", n_out, "x", k_in, "|",
                         sig_hash);
  // Two ops of one graph can use the same weights: bind both to one handle, as
  // only the handle registered under the name gets its data uploaded.
  if (auto it = ctx.weight_name_to_handle.find(cache_key);
      !cache_key.empty() && it != ctx.weight_name_to_handle.end()) {
    return it->second;
  }
  if (!cache_key.empty() && ctx.shared_weight_descriptors != nullptr) {
    auto it = ctx.shared_weight_descriptors->find(cache_key);
    if (it != ctx.shared_weight_descriptors->end()) {
      auto handle = ctx.gpu_model_builder->AddConstantTensor(
          CopyDescriptorWithoutData(it->second));
      ctx.weight_name_to_handle.insert({cache_key, handle});
      return handle;
    }
  }

  const int ns_total = n_out / 4;
  std::vector<::ml_drift::half> packed(expected);
  for (int k = 0; k < k_in; ++k) {
    for (int ns = 0; ns < ns_total; ++ns) {
      const size_t dst_off = (static_cast<size_t>(k) * ns_total + ns) * 4;
      for (int c = 0; c < 4; ++c) {
        const float v = w_ptr[static_cast<size_t>(ns * 4 + c) * k_in + k];
        packed[dst_off + c] = ::ml_drift::half(v);
      }
    }
  }

  ::ml_drift::TensorDescriptor w_td(::ml_drift::DataType::kFloat16,
                                    ::ml_drift::TensorStorageType::kBuffer,
                                    ::ml_drift::Layout::kLinear);
  w_td.SetBHWDCShape(::ml_drift::BHWDC(1, 1, 1, 1, k_in * n_out));
  w_td.UploadDataRaw<uint8_t>(absl::MakeConstSpan(
      reinterpret_cast<const uint8_t*>(packed.data()),
      packed.size() * sizeof(::ml_drift::half)));

  if (!cache_key.empty() && ctx.shared_weight_descriptors != nullptr) {
    auto [shared_it, _] =
        ctx.shared_weight_descriptors->emplace(cache_key, std::move(w_td));
    auto handle = ctx.gpu_model_builder->AddConstantTensor(
        CopyDescriptorWithoutData(shared_it->second));
    ctx.weight_name_to_handle.insert({cache_key, handle});
    return handle;
  }
  auto handle = ctx.gpu_model_builder->AddConstantTensor(std::move(w_td));
  if (!cache_key.empty()) {
    ctx.weight_name_to_handle.insert({cache_key, handle});
  }
  return handle;
}

absl::StatusOr<::ml_drift::GpuModelBuilder::TensorHandle>
GetOrCreatePackedTiledBias(MlDriftBuildContext& ctx, graph::Tensor bias_tensor,
                           int n_out) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& info, graph::GetInfo(bias_tensor));
  if (info.buffer == nullptr) {
    return absl::InvalidArgumentError("Tiled GEMM bias must be constant");
  }
  auto locked = info.buffer->Lock();
  auto floats = std::move(locked).As<const float>();
  if (static_cast<int>(floats.size()) < n_out) {
    return absl::InvalidArgumentError("Tiled GEMM bias buffer too small");
  }
  const float* b_ptr = floats.data();
  uint64_t sig_hash = 14695981039346656037ULL;
  const int step = std::max(1, n_out / 32);
  for (int i = 0; i < n_out; i += step) {
    uint32_t bits = 0;
    std::memcpy(&bits, &b_ptr[i], sizeof(bits));
    sig_hash ^= bits;
    sig_hash *= 1099511628211ULL;
  }
  const std::string cache_key =
      info.name.empty()
          ? std::string()
          : absl::StrCat("tgemm_b:", info.name, "|", n_out, "|", sig_hash);
  if (auto it = ctx.weight_name_to_handle.find(cache_key);
      !cache_key.empty() && it != ctx.weight_name_to_handle.end()) {
    return it->second;
  }
  if (!cache_key.empty() && ctx.shared_weight_descriptors != nullptr) {
    auto it = ctx.shared_weight_descriptors->find(cache_key);
    if (it != ctx.shared_weight_descriptors->end()) {
      auto handle = ctx.gpu_model_builder->AddConstantTensor(
          CopyDescriptorWithoutData(it->second));
      ctx.weight_name_to_handle.insert({cache_key, handle});
      return handle;
    }
  }

  std::vector<::ml_drift::half> packed(n_out);
  for (int i = 0; i < n_out; ++i) packed[i] = ::ml_drift::half(b_ptr[i]);

  ::ml_drift::TensorDescriptor b_td(::ml_drift::DataType::kFloat16,
                                    ::ml_drift::TensorStorageType::kBuffer,
                                    ::ml_drift::Layout::kLinear);
  b_td.SetBHWDCShape(::ml_drift::BHWDC(1, 1, 1, 1, n_out));
  b_td.UploadDataRaw<uint8_t>(absl::MakeConstSpan(
      reinterpret_cast<const uint8_t*>(packed.data()),
      packed.size() * sizeof(::ml_drift::half)));

  if (!cache_key.empty() && ctx.shared_weight_descriptors != nullptr) {
    auto [shared_it, _] =
        ctx.shared_weight_descriptors->emplace(cache_key, std::move(b_td));
    auto handle = ctx.gpu_model_builder->AddConstantTensor(
        CopyDescriptorWithoutData(shared_it->second));
    ctx.weight_name_to_handle.insert({cache_key, handle});
    return handle;
  }
  auto handle = ctx.gpu_model_builder->AddConstantTensor(std::move(b_td));
  if (!cache_key.empty()) {
    ctx.weight_name_to_handle.insert({cache_key, handle});
  }
  return handle;
}

absl::StatusOr<::ml_drift::GpuModelBuilder::TensorHandle> EmitTiledFp16Gemm(
    MlDriftBuildContext& ctx,
    const ::ml_drift::GpuModelBuilder::TensorHandle& src,
    graph::Tensor weights_tensor, std::optional<graph::Tensor> bias_tensor,
    const ::ml_drift::GpuModelBuilder::TensorHandle* res, int n_out,
    int act_kind) {
  // act_kind: 0 = none, 1 = relu, 2 = gelu
  const ::ml_drift::BHWC src_bhwc = src.tensor_desc.GetBHWCShape();
  const int m = src_bhwc.b * src_bhwc.h * src_bhwc.w;
  const int k_in = src_bhwc.c;
  const int ks_total = k_in / 4;
  const int ns_total = n_out / 4;
  const int m_tiles = (m + 63) / 64;
  const int n_tiles = (ns_total + 15) / 16;

  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto w_handle,
      GetOrCreatePackedTiledWeights(ctx, weights_tensor, n_out, k_in));
  std::optional<::ml_drift::GpuModelBuilder::TensorHandle> b_handle;
  if (bias_tensor.has_value()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        b_handle, GetOrCreatePackedTiledBias(ctx, *bias_tensor, n_out));
  }

  ::ml_drift::BHWC dst_bhwc = src_bhwc;
  dst_bhwc.c = n_out;
  auto dst = ctx.gpu_model_builder->AddTensor(dst_bhwc,
                                              ::ml_drift::DataType::kFloat16);

  TiledFp16GemmOp op(m_tiles, n_tiles);
  op.AddSrcTensor("src", src.tensor_desc);
  op.AddSrcTensor("weights", w_handle.tensor_desc);
  if (b_handle.has_value()) op.AddSrcTensor("bias", b_handle->tensor_desc);
  if (res != nullptr) op.AddSrcTensor("res", res->tensor_desc);
  op.AddDstTensor("dst", dst.tensor_desc);

  const std::string zero_h4 = "ucl::Convert<half4>(ucl::Init<float4>(0.0f))";
  std::string code;
  absl::StrAppend(
      &code,
      "MAIN_FUNCTION($0) {\n"
      "  __local half4 As[512];\n"
      "  __local half4 Bs[512];\n"
      "  int lx = ucl::GetLocalId<0>();\n"
      "  int ly = ucl::GetLocalId<1>();\n"
      "  int tid = ly * 16 + lx;\n"
      "  int m_base = ucl::GetGroupId<0>() * 64;\n"
      "  int ns_base = ucl::GetGroupId<1>() * 16;\n"
      "  int m_load = tid & 63;\n"
      "  int ks_load0 = tid >> 6;\n"
      "  int ns_load = tid & 15;\n"
      "  int k_load0 = tid >> 4;\n"
      "  int gm_load = m_base + m_load;\n"
      "  int gns_load = ns_base + ns_load;\n"
      "  half4 z0 = ", zero_h4, ";\n"
      "  half4 c00 = z0; half4 c01 = z0;\n"
      "  half4 c10 = z0; half4 c11 = z0;\n"
      "  half4 c20 = z0; half4 c21 = z0;\n"
      "  half4 c30 = z0; half4 c31 = z0;\n"
      "  for (int ks_tile = 0; ks_tile < ", ks_total, "; ks_tile += 8) {\n"
      "    int k_tile = ks_tile * 4;\n"
      "    if (gm_load < ", m, ") {\n"
      "      As[(ks_load0 + 0) * 64 + m_load] = args.src.Read((ks_tile + ks_load0 + 0) * ", m, " + gm_load);\n"
      "      As[(ks_load0 + 2) * 64 + m_load] = args.src.Read((ks_tile + ks_load0 + 2) * ", m, " + gm_load);\n"
      "      As[(ks_load0 + 4) * 64 + m_load] = args.src.Read((ks_tile + ks_load0 + 4) * ", m, " + gm_load);\n"
      "      As[(ks_load0 + 6) * 64 + m_load] = args.src.Read((ks_tile + ks_load0 + 6) * ", m, " + gm_load);\n"
      "    } else {\n"
      "      As[(ks_load0 + 0) * 64 + m_load] = z0;\n"
      "      As[(ks_load0 + 2) * 64 + m_load] = z0;\n"
      "      As[(ks_load0 + 4) * 64 + m_load] = z0;\n"
      "      As[(ks_load0 + 6) * 64 + m_load] = z0;\n"
      "    }\n"
      "    if (gns_load < ", ns_total, ") {\n"
      "      Bs[(k_load0 + 0) * 16 + ns_load] = args.weights.Read((k_tile + k_load0 + 0) * ", ns_total, " + gns_load);\n"
      "      Bs[(k_load0 + 8) * 16 + ns_load] = args.weights.Read((k_tile + k_load0 + 8) * ", ns_total, " + gns_load);\n"
      "      Bs[(k_load0 + 16) * 16 + ns_load] = args.weights.Read((k_tile + k_load0 + 16) * ", ns_total, " + gns_load);\n"
      "      Bs[(k_load0 + 24) * 16 + ns_load] = args.weights.Read((k_tile + k_load0 + 24) * ", ns_total, " + gns_load);\n"
      "    } else {\n"
      "      Bs[(k_load0 + 0) * 16 + ns_load] = z0;\n"
      "      Bs[(k_load0 + 8) * 16 + ns_load] = z0;\n"
      "      Bs[(k_load0 + 16) * 16 + ns_load] = z0;\n"
      "      Bs[(k_load0 + 24) * 16 + ns_load] = z0;\n"
      "    }\n"
      "    ucl::SyncThreads<WorkGroup, Local>();\n"
      "    for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {\n"
      "      int a_off = ks_loc * 64 + lx;\n"
      "      half4 a0 = As[a_off];\n"
      "      half4 a1 = As[a_off + 16];\n"
      "      half4 a2 = As[a_off + 32];\n"
      "      half4 a3 = As[a_off + 48];\n"
      "      int b_off = ks_loc * 64 + ly;\n"
      "      half4 b0 = Bs[b_off];\n"
      "      half4 b1 = Bs[b_off + 8];\n"
      "      c00 += b0 * a0.x; c01 += b1 * a0.x;\n"
      "      c10 += b0 * a1.x; c11 += b1 * a1.x;\n"
      "      c20 += b0 * a2.x; c21 += b1 * a2.x;\n"
      "      c30 += b0 * a3.x; c31 += b1 * a3.x;\n"
      "      b0 = Bs[b_off + 16]; b1 = Bs[b_off + 24];\n"
      "      c00 += b0 * a0.y; c01 += b1 * a0.y;\n"
      "      c10 += b0 * a1.y; c11 += b1 * a1.y;\n"
      "      c20 += b0 * a2.y; c21 += b1 * a2.y;\n"
      "      c30 += b0 * a3.y; c31 += b1 * a3.y;\n"
      "      b0 = Bs[b_off + 32]; b1 = Bs[b_off + 40];\n"
      "      c00 += b0 * a0.z; c01 += b1 * a0.z;\n"
      "      c10 += b0 * a1.z; c11 += b1 * a1.z;\n"
      "      c20 += b0 * a2.z; c21 += b1 * a2.z;\n"
      "      c30 += b0 * a3.z; c31 += b1 * a3.z;\n"
      "      b0 = Bs[b_off + 48]; b1 = Bs[b_off + 56];\n"
      "      c00 += b0 * a0.w; c01 += b1 * a0.w;\n"
      "      c10 += b0 * a1.w; c11 += b1 * a1.w;\n"
      "      c20 += b0 * a2.w; c21 += b1 * a2.w;\n"
      "      c30 += b0 * a3.w; c31 += b1 * a3.w;\n"
      "    }\n"
      "    ucl::SyncThreads<WorkGroup, Local>();\n"
      "  }\n");

  auto emit_store = [&](const char* reg, const char* ns_expr, int row_off) {
    const std::string m_expr = absl::StrCat("(m_base + lx + ", row_off, ")");
    const std::string addr = absl::StrCat("(", ns_expr, " * ", m, " + ", m_expr, ")");
    absl::StrAppend(&code, "    if (", m_expr, " < ", m, ") {\n");
    if (b_handle.has_value()) {
      absl::StrAppend(&code, "      ", reg, " += bv;\n");
    }
    if (act_kind == 1) {
      absl::StrAppend(&code, "      ", reg, " = max(", reg, ", z0);\n");
    } else if (act_kind == 2) {
      // Exact Abramowitz-Stegun erf GELU matching ML Drift OperationType::kGelu.
      absl::StrAppend(
          &code,
          "      {\n"
          "        float4 xf = ucl::Convert<float4>(", reg, ");\n"
          "        float4 erf_in = xf * 0.707106781186548f;\n"
          "        float4 sign_val = sign(erf_in);\n"
          "        float4 abs_val = abs(erf_in);\n"
          "        float4 t = ucl::Init<float4>(1.0f) / (ucl::Init<float4>(1.0f) + 0.3275911f * abs_val);\n"
          "        float4 y = ucl::Init<float4>(1.0f) - ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-abs_val * abs_val);\n"
          "        ", reg, " = ucl::Convert<half4>(0.5f * xf * (ucl::Init<float4>(1.0f) + y * sign_val));\n"
          "      }\n");
    }
    if (res != nullptr) {
      absl::StrAppend(&code, "      ", reg, " += args.res.Read(", addr, ");\n");
    }
    // Coordinates, not WriteLinear: ML Drift may fuse the next elementwise op
    // into this write, and it can only do that for Write(x, y, s). They map to
    // the same address, since M runs over [H, W, B].
    const std::string mi = absl::StrCat("mi_", reg);
    std::string x = mi, y = "0";
    absl::StrAppend(&code, "      int ", mi, " = ", m_expr, ";\n");
    if (dst.tensor_desc.HasAxis(::ml_drift::Axis::kBatch)) {
      absl::StrAppend(&code, "      args.dst.SetBatchRef(", mi, " % ",
                      dst_bhwc.b, ");\n");
      x = absl::StrCat("(", mi, " / ", dst_bhwc.b, ")");
    }
    if (dst_bhwc.h > 1) {
      y = absl::StrCat(x, " / ", dst_bhwc.w);
      x = absl::StrCat(x, " % ", dst_bhwc.w);
    }
    absl::StrAppend(&code, "      args.dst.Write(", reg, ", ", x, ", ", y, ", ",
                    ns_expr, ");\n");
    absl::StrAppend(&code, "    }\n");
  };

  absl::StrAppend(&code, "  int ns0 = ns_base + ly;\n"
                         "  if (ns0 < ", ns_total, ") {\n");
  if (b_handle.has_value()) {
    absl::StrAppend(&code, "    half4 bv = args.bias.Read(ns0);\n");
  }
  emit_store("c00", "ns0", 0);
  emit_store("c10", "ns0", 16);
  emit_store("c20", "ns0", 32);
  emit_store("c30", "ns0", 48);
  absl::StrAppend(&code, "  }\n"
                         "  int ns1 = ns_base + ly + 8;\n"
                         "  if (ns1 < ", ns_total, ") {\n");
  if (b_handle.has_value()) {
    absl::StrAppend(&code, "    half4 bv = args.bias.Read(ns1);\n");
  }
  emit_store("c01", "ns1", 0);
  emit_store("c11", "ns1", 16);
  emit_store("c21", "ns1", 32);
  emit_store("c31", "ns1", 48);
  absl::StrAppend(&code, "  }\n}\n");

  op.code_ = std::move(code);
  std::vector<::ml_drift::GpuModelBuilder::TensorHandle> inputs = {src,
                                                                   w_handle};
  if (b_handle.has_value()) inputs.push_back(*b_handle);
  if (res != nullptr) inputs.push_back(*res);

  std::string op_name = "sam2_tiled_gemm";
  if (act_kind == 1) op_name += "_relu";
  else if (act_kind == 2) op_name += "_gelu";
  if (res != nullptr) op_name += "_add";

  ctx.gpu_model_builder->AddGpuOperation(
      inputs, {dst}, std::make_unique<TiledFp16GemmOp>(std::move(op)), op_name);
  return dst;
}

}  // namespace

absl::StatusOr<
    absl::flat_hash_map<graph::Tensor, ::ml_drift::GpuModelBuilder::TensorHandle>>
AppendGpuModelBuilderWebGpuTiled(MlDriftBuildContext& ctx,
                                 std::vector<TensorHandle> outputs,
                                 int tiled_mode) {
  const bool enable_tiled =
      tiled_mode != 0 &&
      ctx.gpu_model_builder->gpu_info().IsApiWebGpu() &&
      ctx.default_float_type == ::ml_drift::DataType::kFloat16;
  if (!enable_tiled) {
    LRT_TENSOR_RETURN_IF_ERROR(
        PrepareMlDriftFullyConnectedWeights(ctx, outputs));
    return AppendGpuModelBuilder(ctx, std::move(outputs));
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::vector<const graph::Operation*> execution_plan,
      GetExecutionPlan(outputs));

  absl::flat_hash_set<graph::Tensor> graph_outs;
  for (const auto& h : outputs) graph_outs.insert(h.GetRaw());

  // Count how many ops consume each tensor so we only fuse single-use outputs.
  absl::flat_hash_map<graph::Tensor, int> use_count;
  absl::flat_hash_map<graph::Tensor, const graph::Operation*> single_consumer;
  for (const graph::Operation* op : execution_plan) {
    for (graph::Tensor in : op->inputs) {
      const int c = ++use_count[in];
      if (c == 1) single_consumer[in] = op;
      else single_consumer.erase(in);
    }
  }

  struct TiledCandidate {
    int n_out = 0;
    int k_in = 0;
    int act_kind = 0;  // 0 = none, 1 = relu
    bool is_conv1x1 = false;
  };
  absl::flat_hash_map<const graph::Operation*, TiledCandidate> tiled_ops;

  for (const graph::Operation* op : execution_plan) {
    const auto tid = op->GetTypeId();
    const bool is_fc =
        (tid == internal::TypeId::Get<graph::FullyConnectedOperation>());
    const bool is_conv =
        (tiled_mode != 2) &&
        (tid == internal::TypeId::Get<graph::Conv2DOperation>());
    if (!is_fc && !is_conv) continue;
    if (op->inputs.size() < 2) continue;

    auto x_info_or = graph::GetInfo(op->inputs[0]);
    auto w_info_or = graph::GetInfo(op->inputs[1]);
    if (!x_info_or.ok() || !w_info_or.ok()) continue;
    if (w_info_or->type != Type::kFP32 || w_info_or->buffer == nullptr) continue;
    if (op->inputs.size() >= 3) {
      auto b_info_or = graph::GetInfo(op->inputs[2]);
      if (!b_info_or.ok() || b_info_or->type != Type::kFP32 ||
          b_info_or->buffer == nullptr) {
        continue;
      }
    }
    auto x_bhwc_or = ShapeToBHWC(x_info_or->shape);
    if (!x_bhwc_or.ok()) continue;
    const int m = x_bhwc_or->b * x_bhwc_or->h * x_bhwc_or->w;
    const int k_in = x_bhwc_or->c;
    if (m < 128 || k_in < 64 || (k_in % 32) != 0) continue;

    int n_out = 0;
    int act_kind = 0;
    if (is_fc) {
      auto fc_or = op->As<graph::FullyConnectedOperation>();
      if (!fc_or.ok()) continue;
      if (fc_or->activation == kActNone) act_kind = 0;
      else if (fc_or->activation == kActRelu) act_kind = 1;
      else continue;
      if (w_info_or->shape.size() != 2 || w_info_or->shape[1] != k_in) continue;
      n_out = w_info_or->shape[0];
    } else {
      auto cv_or = op->As<graph::Conv2DOperation>();
      if (!cv_or.ok()) continue;
      if (cv_or->stride_h != 1 || cv_or->stride_w != 1 ||
          cv_or->dilation_h_factor != 1 || cv_or->dilation_w_factor != 1) {
        continue;
      }
      if (cv_or->activation == kActNone) act_kind = 0;
      else if (cv_or->activation == kActRelu) act_kind = 1;
      else continue;
      if (w_info_or->shape.size() != 4 || w_info_or->shape[1] != 1 ||
          w_info_or->shape[2] != 1 || w_info_or->shape[3] != k_in) {
        continue;
      }
      n_out = w_info_or->shape[0];
    }
    if (n_out < 32 || (n_out % 4) != 0) continue;
    tiled_ops.emplace(op, TiledCandidate{n_out, k_in, act_kind, is_conv});
  }

  // Pack ML Drift standard FC weights ONLY for non-tiled FC / EmbeddingLookup
  // ops so we never allocate duplicate unused fc_packed buffers.
  for (const graph::Operation* op : execution_plan) {
    if (tiled_ops.contains(op)) continue;
    if (op->GetTypeId() !=
            internal::TypeId::Get<graph::FullyConnectedOperation>() &&
        op->GetTypeId() !=
            internal::TypeId::Get<graph::EmbeddingLookupOperation>()) {
      continue;
    }
    const auto& weights_tensor = op->inputs[1];
    if (ctx.graph_tensor_to_handle.contains(weights_tensor)) continue;
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& info,
                                graph::GetInfo(weights_tensor));
    if (info.type != Type::kFP32 || info.buffer == nullptr) continue;

    const std::string cache_key =
        info.name.empty() ? std::string() : absl::StrCat("fc_packed:", info.name);
    if (!cache_key.empty() && ctx.shared_weight_descriptors != nullptr) {
      auto shared_it = ctx.shared_weight_descriptors->find(cache_key);
      if (shared_it != ctx.shared_weight_descriptors->end()) {
        auto handle = ctx.gpu_model_builder->AddConstantTensor(
            CopyDescriptorWithoutData(shared_it->second));
        ctx.weight_name_to_handle.insert({cache_key, handle});
        ctx.graph_tensor_to_handle.insert({weights_tensor, handle});
        continue;
      }
    }

    LRT_TENSOR_ASSIGN_OR_RETURN(const auto ohwi, FcShapeToOHWI(info.shape));
    const auto mld_data_type = ctx.default_float_type;
    ::ml_drift::WeightsDescription desc =
        ctx.gpu_model_builder->GetFullyConnectedWeightsDesc(mld_data_type,
                                                            ohwi);
    ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32>
        weights;
    weights.shape = ohwi;
    {
      auto locked = info.buffer->Lock();
      auto floats = std::move(locked).As<const float>();
      const size_t n = static_cast<size_t>(ohwi.DimensionsProduct());
      weights.data.assign(floats.data(), floats.data() + n);
      weights.data.resize(n + 16, 0.0f);
    }
    const int elements_count =
        ::ml_drift::GetTotalElementsCountForLayout(desc, weights.shape);
    const size_t data_size =
        (static_cast<size_t>(elements_count) *
             ::ml_drift::SizeInBitsOf(desc.type) +
         7) /
        8;
    std::vector<uint8_t> packed(data_size, 0);
    ::ml_drift::RearrangeWeights(weights, desc, absl::MakeSpan(packed));

    ::ml_drift::TensorDescriptor weights_td;
    if (desc.IsLinearLayout()) {
      weights_td = ::ml_drift::TensorDescriptor(
          desc.type, ::ml_drift::TensorStorageType::kBuffer,
          ::ml_drift::Layout::kLinear);
      weights_td.SetBHWDCShape(::ml_drift::BHWDC(1, 1, 1, 1, elements_count));
    } else {
      weights_td = ::ml_drift::TensorDescriptor(
          ::ml_drift::DataType::kUint32,
          ::ml_drift::TensorStorageType::kTexture2D, ::ml_drift::Layout::kHW);
      ::ml_drift::uint2 tex_size =
          ::ml_drift::Get2dResourceSize(desc, weights.shape);
      weights_td.SetBHWDCShape(
          ::ml_drift::BHWDC(1, tex_size.y, tex_size.x / 4, 1, 4));
    }
    const size_t mld_mem_size = weights_td.GetMemorySizeInBytes();
    if (packed.size() < mld_mem_size) packed.resize(mld_mem_size, 0);
    weights_td.UploadDataRaw<uint8_t>(
        absl::MakeConstSpan(packed).first(mld_mem_size));

    ::ml_drift::GpuModelBuilder::TensorHandle handle;
    if (!cache_key.empty() && ctx.shared_weight_descriptors != nullptr) {
      auto [shared_it, _] = ctx.shared_weight_descriptors->emplace(
          cache_key, std::move(weights_td));
      handle = ctx.gpu_model_builder->AddConstantTensor(
          CopyDescriptorWithoutData(shared_it->second));
      ctx.weight_name_to_handle.insert({cache_key, handle});
    } else {
      handle = ctx.gpu_model_builder->AddConstantTensor(std::move(weights_td));
      if (!cache_key.empty()) {
        ctx.weight_name_to_handle.insert({cache_key, handle});
      }
    }
    ctx.graph_tensor_to_handle.insert({weights_tensor, handle});
  }

  absl::flat_hash_set<const graph::Operation*> skipped;
  for (const graph::Operation* op : execution_plan) {
    if (skipped.contains(op)) continue;
    auto t_it = tiled_ops.find(op);
    if (t_it != tiled_ops.end()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(auto op_outs, graph::GetOutputs(*op));
      LRT_TENSOR_ASSIGN_OR_RETURN(auto src, GetTensorHandle(ctx, op->inputs[0]));
      const bool src_ok =
          src.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16 &&
          src.tensor_desc.GetStorageType() ==
              ::ml_drift::TensorStorageType::kBuffer &&
          !src.tensor_desc.IsCC4Layout();
      if (src_ok) {
        const TiledCandidate& cand = t_it->second;
        int act_kind = cand.act_kind;
        graph::Tensor final_out = op_outs[0];
        const ::ml_drift::GpuModelBuilder::TensorHandle* res_ptr = nullptr;
        ::ml_drift::GpuModelBuilder::TensorHandle res_copy;

        // Fuse single-use Relu / Gelu / same-shape residual Add into epilogue.
        if (!graph_outs.contains(final_out)) {
          auto c_it = single_consumer.find(final_out);
          if (c_it != single_consumer.end()) {
            const graph::Operation* cons = c_it->second;
            const auto ctid = cons->GetTypeId();
            if (act_kind == 0 &&
                (ctid == internal::TypeId::Get<graph::ReluOperation>() ||
                 ctid == internal::TypeId::Get<graph::GeluOperation>())) {
              LRT_TENSOR_ASSIGN_OR_RETURN(auto c_outs,
                                          graph::GetOutputs(*cons));
              act_kind =
                  (ctid == internal::TypeId::Get<graph::ReluOperation>()) ? 1
                                                                          : 2;
              final_out = c_outs[0];
              skipped.insert(cons);
            } else if (tiled_mode != 3 && act_kind == 0 &&
                       ctid == internal::TypeId::Get<graph::AddOperation>() &&
                       cons->inputs.size() == 2) {
              graph::Tensor other = (cons->inputs[0] == final_out)
                                        ? cons->inputs[1]
                                        : cons->inputs[0];
              auto r_it = ctx.graph_tensor_to_handle.find(other);
              if (r_it != ctx.graph_tensor_to_handle.end()) {
                ::ml_drift::BHWC dst_bhwc = src.tensor_desc.GetBHWCShape();
                dst_bhwc.c = cand.n_out;
                const auto& rtd = r_it->second.tensor_desc;
                if (rtd.GetBHWCShape() == dst_bhwc &&
                    rtd.GetDataType() == ::ml_drift::DataType::kFloat16 &&
                    rtd.GetStorageType() ==
                        ::ml_drift::TensorStorageType::kBuffer &&
                    !rtd.IsCC4Layout()) {
                  LRT_TENSOR_ASSIGN_OR_RETURN(auto c_outs,
                                              graph::GetOutputs(*cons));
                  res_copy = r_it->second;
                  res_ptr = &res_copy;
                  final_out = c_outs[0];
                  skipped.insert(cons);
                }
              }
            }
          }
        }

        std::optional<graph::Tensor> bias_t;
        if (op->inputs.size() >= 3) bias_t = op->inputs[2];
        LRT_TENSOR_ASSIGN_OR_RETURN(
            auto out_h, EmitTiledFp16Gemm(ctx, src, op->inputs[1], bias_t,
                                          res_ptr, cand.n_out, act_kind));
        ctx.graph_tensor_to_handle.insert({final_out, out_h});
        continue;
      }
    }

    auto mld_op = op->GetExtension<MlDriftOperation>();
    if (mld_op == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Operation ", op->GetName(),
                       " does not implement MlDriftOperation."));
    }
    LRT_TENSOR_RETURN_IF_ERROR(mld_op->ToMlDrift(*op, ctx));
  }
  return std::move(ctx.graph_tensor_to_handle);
}

}  // namespace litert::tensor

namespace litert::tensor::graph {

absl::Status OpMixin<PadOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& input_info,
                              graph::GetInfo(op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& pad_info,
                              graph::GetInfo(op.inputs[1]));
  if (pad_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        "Pad paddings must be a constant tensor in ML Drift.");
  }
  auto pad_data = pad_info.buffer->Lock().As<const int32_t>();
  const int rank = static_cast<int>(input_info.shape.size());
  if (static_cast<int>(pad_data.size()) != rank * 2) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Pad paddings size mismatch: got ", pad_data.size(), " for rank ", rank));
  }

  // Map logical rank (1..4) onto ML Drift's BHWC axes, matching ShapeToBHWC:
  //   rank 1: [C]          rank 2: [B, C]
  //   rank 3: [H, W, C]    rank 4: [B, H, W, C]
  ::ml_drift::PadAttributes attr;
  attr.type = ::ml_drift::PaddingContentType::kZeros;
  attr.prepended = ::ml_drift::BHWC(0, 0, 0, 0);
  attr.appended = ::ml_drift::BHWC(0, 0, 0, 0);
  auto set_axis = [&](int logical_axis, int* pre, int* app) {
    *pre = pad_data.data()[logical_axis * 2];
    *app = pad_data.data()[logical_axis * 2 + 1];
  };
  switch (rank) {
    case 1:
      set_axis(0, &attr.prepended.c, &attr.appended.c);
      break;
    case 2:
      set_axis(0, &attr.prepended.b, &attr.appended.b);
      set_axis(1, &attr.prepended.c, &attr.appended.c);
      break;
    case 3:
      set_axis(0, &attr.prepended.h, &attr.appended.h);
      set_axis(1, &attr.prepended.w, &attr.appended.w);
      set_axis(2, &attr.prepended.c, &attr.appended.c);
      break;
    case 4:
      set_axis(0, &attr.prepended.b, &attr.appended.b);
      set_axis(1, &attr.prepended.h, &attr.appended.h);
      set_axis(2, &attr.prepended.w, &attr.appended.w);
      set_axis(3, &attr.prepended.c, &attr.appended.c);
      break;
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported Pad rank in ML Drift: ", rank));
  }

  auto out = ctx.gpu_model_builder->Padding(input, attr);
  ctx.graph_tensor_to_handle.insert({outputs[0], out});
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<MinimumOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto lhs, GetTensorHandle(ctx, op.inputs[0]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto rhs, GetTensorHandle(ctx, op.inputs[1]));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));
  const auto& gpu_info = ctx.gpu_model_builder->gpu_info();

  if (lhs.tensor_desc.GetDataType() != rhs.tensor_desc.GetDataType()) {
    if (lhs.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat32 &&
        rhs.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16) {
      lhs = ctx.gpu_model_builder->Cast(lhs, ::ml_drift::DataType::kFloat16);
    } else if (lhs.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16 &&
               rhs.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat32) {
      rhs = ctx.gpu_model_builder->Cast(rhs, ::ml_drift::DataType::kFloat16);
    }
  }

  ::ml_drift::OperationDef op_def = {.src_tensors = {lhs.tensor_desc, rhs.tensor_desc},
                                     .dst_tensors = {out.tensor_desc}};
  ::ml_drift::GPUOperation elementwise;
  if (lhs.tensor_desc.GetBHWCShape() == rhs.tensor_desc.GetBHWCShape()) {
    elementwise = ::ml_drift::CreateElementwiseTwoInput(
        gpu_info, op_def, ::ml_drift::OperationType::kMinimum,
        rhs.tensor_desc.GetBHWCShape(), out.tensor_desc.GetBHWCShape());
  } else {
    elementwise = ::ml_drift::CreateElementwiseTwoInputWithBroadcast(
        gpu_info, op_def, ::ml_drift::OperationType::kMinimum,
        lhs.tensor_desc.GetBHWCShape(), rhs.tensor_desc.GetBHWCShape(),
        out.tensor_desc.GetBHWCShape(), ::ml_drift::ElementwiseAttributes());
  }
  ctx.gpu_model_builder->AddGpuOperation(
      {lhs.id, rhs.id}, {out.id},
      std::make_unique<::ml_drift::GPUOperation>(std::move(elementwise)),
      "minimum");
  return CheckGpuOpOk(ctx, op);
}

absl::Status OpMixin<StableHLOCompositeOperation, MlDriftMixinTag>::ToMlDrift(
    const graph::Operation& op, MlDriftBuildContext& ctx) const {
  LRT_TENSOR_ASSIGN_OR_RETURN(const StableHLOCompositeOperation& data,
                              op.As<StableHLOCompositeOperation>());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto outputs, graph::GetOutputs(op));

  auto lower_decomposition = [&]() -> absl::Status {
    if (data.decomposition_inputs.size() != op.inputs.size() ||
        data.decomposition_outputs.size() != outputs.size()) {
      return absl::UnimplementedError(absl::StrCat(
          "StableHLOComposite '", data.name,
          "' has no valid decomposition fallback."));
    }
    // Use an isolated sub-context because AppendGpuModelBuilder moves out
    // `sub_ctx.graph_tensor_to_handle` upon return.
    MlDriftBuildContext sub_ctx;
    sub_ctx.gpu_model_builder = ctx.gpu_model_builder;
    sub_ctx.default_float_type = ctx.default_float_type;
    sub_ctx.shared_weight_descriptors = ctx.shared_weight_descriptors;
    sub_ctx.external_weight_names = ctx.external_weight_names;
    for (size_t i = 0; i < op.inputs.size(); ++i) {
      LRT_TENSOR_ASSIGN_OR_RETURN(auto h, GetTensorHandle(ctx, op.inputs[i]));
      sub_ctx.graph_tensor_to_handle.insert_or_assign(
          data.decomposition_inputs[i], h);
    }
    std::vector<TensorHandle> decomp_outs;
    decomp_outs.reserve(data.decomposition_outputs.size());
    for (const auto& t : data.decomposition_outputs) {
      decomp_outs.push_back(TensorHandle(t));
    }
    LRT_TENSOR_RETURN_IF_ERROR(
        PrepareMlDriftFullyConnectedWeights(sub_ctx, decomp_outs));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto mapped,
                                AppendGpuModelBuilder(sub_ctx, decomp_outs));
    for (const auto& kv : sub_ctx.weight_name_to_handle) {
      ctx.weight_name_to_handle.insert(kv);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
      auto it = mapped.find(data.decomposition_outputs[i]);
      if (it == mapped.end()) {
        return absl::InternalError(absl::StrCat(
            "StableHLOComposite '", data.name, "' decomposition missing output"));
      }
      ctx.graph_tensor_to_handle.insert_or_assign(outputs[i], it->second);
    }
    return absl::OkStatus();
  };

  if (data.name == "odml.layer_norm" && op.inputs.size() == 3 &&
      outputs.size() == 1) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& w_info, graph::GetInfo(op.inputs[1]));
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& b_info, graph::GetInfo(op.inputs[2]));
    if (w_info.buffer != nullptr && b_info.buffer != nullptr &&
        w_info.type == Type::kFP32 && b_info.type == Type::kFP32) {
      LRT_TENSOR_ASSIGN_OR_RETURN(auto src, GetTensorHandle(ctx, op.inputs[0]));
      auto read_linear = [](const graph::TensorInformation& info) {
        ::ml_drift::Tensor<::ml_drift::Linear, ::ml_drift::DataType::kFloat32> t;
        auto locked = info.buffer->Lock();
        auto floats = std::move(locked).As<const float>();
        t.shape = ::ml_drift::Linear(static_cast<int>(floats.size()));
        t.data.assign(floats.data(), floats.data() + floats.size());
        return t;
      };
      auto gamma = read_linear(w_info);
      auto beta = read_linear(b_info);
      float eps = 1e-6f;
      if (!data.composite_attributes.empty()) {
        auto m = flexbuffers::GetRoot(data.composite_attributes).AsMap();
        if (!m["epsilon"].IsNull()) eps = m["epsilon"].AsFloat();
      }
      auto out =
          ctx.gpu_model_builder->LayerNormalization(src, gamma, beta, eps);
      ctx.graph_tensor_to_handle.insert_or_assign(outputs[0], out);
      return CheckGpuOpOk(ctx, op);
    }
    return lower_decomposition();
  }

  if (data.name == "sam2.rope" && op.inputs.size() == 3 && outputs.size() == 1) {
    LRT_TENSOR_ASSIGN_OR_RETURN(auto src, GetTensorHandle(ctx, op.inputs[0]));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto cos_h, GetTensorHandle(ctx, op.inputs[1]));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto sin_h, GetTensorHandle(ctx, op.inputs[2]));
    LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));
    const auto ss = src.tensor_desc.GetBHWCShape();
    const auto cs = cos_h.tensor_desc.GetBHWCShape();
    const auto ns = sin_h.tensor_desc.GetBHWCShape();
    const auto ds = out.tensor_desc.GetBHWCShape();
    if (ss.b == 1 && cs.b == 1 && ns.b == 1 && ds.b == 1 && cs.h == 1 &&
        ns.h == 1 && ss == ds && ss.c == cs.c && ss.c == ns.c &&
        ss.c > 0 && ss.c % 8 == 0 && cs.w > 0 && cs.w == ns.w) {
      const int slices = ss.c / 4;
      const int half_slices = slices / 2;
      auto rope_op = std::make_unique<::ml_drift::GPUOperation>();
      rope_op->AddSrcTensor("src", src.tensor_desc);
      rope_op->AddSrcTensor("cos", cos_h.tensor_desc);
      rope_op->AddSrcTensor("sin", sin_h.tensor_desc);
      rope_op->AddDstTensor("dst", out.tensor_desc);
      rope_op->tensor_to_grid_ = ::ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;
      rope_op->code_ = absl::StrCat(
          "MAIN_FUNCTION($0) {\n"
          "  int X = ucl::GetGlobalId<0>();\n"
          "  int Y = ucl::GetGlobalId<1>();\n"
          "  int S = ucl::GetGlobalId<2>();\n"
          "  if (X >= args.dst.Width() || Y >= args.dst.Height() || "
          "S >= args.dst.Slices()) { return; }\n"
          "  int s_swap = (S + ", half_slices, ") % ", slices, ";\n"
          "  int cx = X % args.cos.Width();\n"
          "  float4 xv = ucl::Convert<float4>(args.src.Read(X, Y, S));\n"
          "  float4 xw = ucl::Convert<float4>(args.src.Read(X, Y, s_swap));\n"
          "  float4 cv = ucl::Convert<float4>(args.cos.Read(cx, 0, S));\n"
          "  float4 sv = ucl::Convert<float4>(args.sin.Read(cx, 0, S));\n"
          "  args.dst::type res = ucl::Convert<args.dst::type>(xv * cv + xw * sv);\n"
          "  args.dst.Write(res, X, Y, S);\n"
          "}\n");
      ctx.gpu_model_builder->AddGpuOperation(
          {src, cos_h, sin_h}, {out}, std::move(rope_op), "sam2_rope");
      return CheckGpuOpOk(ctx, op);
    }
    ctx.graph_tensor_to_handle.erase(outputs[0]);
    return lower_decomposition();
  }

  if ((data.name == "sam2.pad_conv2d" || data.name == "sam2.pad_dwconv2d") &&
      op.inputs.size() == 3 && outputs.size() == 1) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& w_info, graph::GetInfo(op.inputs[1]));
    LRT_TENSOR_ASSIGN_OR_RETURN(const auto& b_info, graph::GetInfo(op.inputs[2]));
    if (w_info.buffer != nullptr && b_info.buffer != nullptr &&
        w_info.type == Type::kFP32 && b_info.type == Type::kFP32 &&
        !data.composite_attributes.empty()) {
      auto m = flexbuffers::GetRoot(data.composite_attributes).AsMap();
      const int sh = m["stride_h"].AsInt32();
      const int sw = m["stride_w"].AsInt32();
      const int ph = m["pad_h"].AsInt32();
      const int pw = m["pad_w"].AsInt32();
      LRT_TENSOR_ASSIGN_OR_RETURN(auto input, GetTensorHandle(ctx, op.inputs[0]));
      ::ml_drift::Tensor<::ml_drift::OHWI, ::ml_drift::DataType::kFloat32> fw;
      fw.shape = ::ml_drift::OHWI(w_info.shape[0], w_info.shape[1],
                                  w_info.shape[2], w_info.shape[3]);
      const size_t n_w = static_cast<size_t>(fw.shape.DimensionsProduct());
      const size_t extra = 16 / sizeof(float);
      fw.data.resize(n_w + extra, 0.0f);
      {
        auto locked = w_info.buffer->Lock();
        std::memcpy(fw.data.data(), locked.data(), n_w * sizeof(float));
      }
      ::ml_drift::Tensor<::ml_drift::Linear, ::ml_drift::DataType::kFloat32> fb;
      fb.shape.v = b_info.shape[0];
      fb.data.resize(static_cast<size_t>(b_info.shape[0]) + extra, 0.0f);
      {
        auto locked = b_info.buffer->Lock();
        std::memcpy(fb.data.data(), locked.data(),
                    static_cast<size_t>(b_info.shape[0]) * sizeof(float));
      }
      ::ml_drift::GpuModelBuilder::TensorHandle out_h;
      if (data.name == "sam2.pad_conv2d") {
        ::ml_drift::Convolution2DAttributes attr;
        attr.strides = ::ml_drift::HW(sh, sw);
        attr.dilations = ::ml_drift::HW(1, 1);
        attr.padding.prepended = ::ml_drift::HW(ph, pw);
        attr.padding.appended = ::ml_drift::HW(ph, pw);
        attr.weights = std::move(fw);
        attr.bias = std::move(fb);
        out_h = ctx.gpu_model_builder->Convolution(input, attr);
      } else {
        ::ml_drift::DepthwiseConvolution2DAttributes attr;
        attr.strides = ::ml_drift::HW(sh, sw);
        attr.dilations = ::ml_drift::HW(1, 1);
        attr.padding.prepended = ::ml_drift::HW(ph, pw);
        attr.padding.appended = ::ml_drift::HW(ph, pw);
        attr.groups = fw.shape.o;
        attr.weights = std::move(fw);
        attr.bias = std::move(fb);
        out_h = ctx.gpu_model_builder->DepthwiseConvolution(input, attr);
      }
      ctx.graph_tensor_to_handle.insert_or_assign(outputs[0], out_h);
      return CheckGpuOpOk(ctx, op);
    }
    return lower_decomposition();
  }

  if ((data.name == "sam2.mha_3d" && op.inputs.size() == 3 &&
       outputs.size() == 1) ||
      (data.name == "sam2.mha_4d" && op.inputs.size() == 3 &&
       outputs.size() == 1) ||
      (data.name == "sam2.mha_4d_qkv" && op.inputs.size() == 1 &&
       outputs.size() == 1)) {
    const bool is_3d = (data.name == "sam2.mha_3d");
    const bool is_4d_qkv = (data.name == "sam2.mha_4d_qkv");
    auto m = flexbuffers::GetRoot(data.composite_attributes).AsMap();
    const int heads = m["heads"].AsInt32();
    const float scale = m["scale"].IsNull() ? 1.0f : m["scale"].AsFloat();
    const int n_w = is_3d ? 1 : m["n_w"].AsInt32();
    const int q_ws = is_3d ? 0 : m["q_ws"].AsInt32();
    const int k_ws = is_3d ? 0 : m["k_ws"].AsInt32();

    std::vector<uint32_t> input_ids;
    for (const auto& inp : op.inputs) {
      LRT_TENSOR_ASSIGN_OR_RETURN(auto h, GetTensorHandle(ctx, inp));
      input_ids.push_back(h.id);
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

    auto build_packed_mha = [&]() -> absl::Status {
      auto* mb = ctx.gpu_model_builder;
      const auto& gpu_info = mb->gpu_info();
      if (!gpu_info.IsApiOpenCl() && !gpu_info.IsApiMetal() &&
          !gpu_info.IsApiWebGpu()) {
        return absl::UnimplementedError("Unsupported GPU API");
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(auto q, mb->GetTensor(input_ids[0]));
      LRT_TENSOR_ASSIGN_OR_RETURN(auto out_ref, mb->GetTensor(out.id));
      ::ml_drift::GpuModelBuilder::TensorHandle k = q, v = q;
      if (!is_4d_qkv) {
        LRT_TENSOR_ASSIGN_OR_RETURN(k, mb->GetTensor(input_ids[1]));
        LRT_TENSOR_ASSIGN_OR_RETURN(v, mb->GetTensor(input_ids[2]));
      }
      auto is_float = [](::ml_drift::DataType dt) {
        return dt == ::ml_drift::DataType::kFloat16 ||
               dt == ::ml_drift::DataType::kFloat32;
      };
      if (!is_float(q.tensor_desc.GetDataType()) ||
          !is_float(k.tensor_desc.GetDataType()) ||
          !is_float(v.tensor_desc.GetDataType()) ||
          !is_float(out_ref.tensor_desc.GetDataType())) {
        return absl::UnimplementedError("Non-float packed MHA");
      }
      const auto qs = q.tensor_desc.GetBHWCShape();
      const auto ks = k.tensor_desc.GetBHWCShape();
      const auto ds = out_ref.tensor_desc.GetBHWCShape();
      if (heads <= 0 || ds.c <= 0 || ds.c % heads != 0) {
        return absl::UnimplementedError("Invalid heads");
      }
      const int head_dim = ds.c / heads;
      if (head_dim <= 0 || head_dim % 4 != 0 || head_dim > 128) {
        return absl::UnimplementedError("Unsupported head_dim");
      }
      const int q_T = is_3d ? ds.w : (q_ws * q_ws);
      const int k_S = is_3d ? ks.w : (k_ws * k_ws);
      if (q_T <= 1 || k_S <= 0) {
        return absl::UnimplementedError("Unsupported seq_len");
      }
      const bool use_f32_accum =
          mb->GetConvPrecision(q.tensor_desc.GetDataType()) !=
          ::ml_drift::CalculationsPrecision::kF16;
      const bool use_fp16 =
          (q.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16) &&
          !use_f32_accum && gpu_info.SupportsFP16();
      const int local_mem_bytes =
          gpu_info.IsApiWebGpu()
              ? (gpu_info.webgpu_info.max_compute_workgroup_storage_size > 0
                     ? gpu_info.webgpu_info.max_compute_workgroup_storage_size
                     : 16 * 1024)
              : 32 * 1024;
      const int slices = head_dim / 4;
      const int dim_slices = heads * slices;
      const int max_block_s = use_fp16 ? 16 : 8;
      int s_splits = 1;
      while (s_splits < 8 && slices > s_splits * max_block_s) s_splits *= 2;
      if (slices > s_splits * max_block_s) {
        return absl::UnimplementedError("head_dim too large");
      }
      const int block_s = (slices + s_splits - 1) / s_splits;
      int b_r = (s_splits == 1) ? 64
                : (s_splits == 2) ? 32
                : (s_splits == 4 && slices <= 32) ? 32
                : 16;
      const int max_wg = gpu_info.GetMaxWorkGroupTotalSize();
      if (max_wg > 0) {
        while (b_r > 1 && s_splits * b_r > max_wg) b_r /= 2;
      }
      auto sram_bytes = [&](int try_br, int try_bc) {
        const int th = s_splits * try_br;
        const int vec_b = use_fp16 ? 8 : 16;
        const int kv_sz = slices * try_bc + (s_splits - 1);
        int bytes = 2 * kv_sz * vec_b;
        if (s_splits > 1) bytes += ((try_bc > 4) ? 2 : 1) * th * 16;
        return bytes;
      };
      int b_c = 16;
      if (sram_bytes(b_r, 16) <= local_mem_bytes) {
        b_c = 16;
      } else if (s_splits >= 4 && b_r > 16 &&
                 sram_bytes(16, 16) <= local_mem_bytes) {
        b_r = 16;
        b_c = 16;
      } else if (sram_bytes(b_r, 8) <= local_mem_bytes) {
        b_c = 8;
      } else {
        b_c = 4;
        while (b_r > 1 && sram_bytes(b_r, b_c) > local_mem_bytes) b_r /= 2;
        if (sram_bytes(b_r, b_c) > local_mem_bytes) {
          return absl::UnimplementedError("Local memory exceeded");
        }
      }
      const int threads = s_splits * b_r;
      const int total_heads = is_3d ? (heads * ds.h) : (heads * ds.b * n_w);
      const int num_q_tiles = (q_T + b_r - 1) / b_r;

      class PackedFlashMhaOp : public ::ml_drift::GPUOperation {
       public:
        PackedFlashMhaOp(int th, int q_tiles, int tot_heads)
            : q_tiles_(q_tiles), tot_heads_(tot_heads) {
          work_group_size_ = ::ml_drift::int3(th, 1, 1);
        }
        ::ml_drift::int3 GetGridSize() const override {
          return ::ml_drift::int3(work_group_size_.x, q_tiles_, tot_heads_);
        }
        std::vector<::ml_drift::int3> GetPossibleKernelWorkGroups(
            ::ml_drift::TuningType, const ::ml_drift::GpuInfo&,
            const ::ml_drift::KernelInfo&) const override {
          return {work_group_size_};
        }
       private:
        int q_tiles_ = 0;
        int tot_heads_ = 0;
      };

      PackedFlashMhaOp mha_op(threads, num_q_tiles, total_heads);
      mha_op.args_.AddFloat("scale", scale);
      mha_op.AddSrcTensor("q", q.tensor_desc);
      if (!is_4d_qkv) {
        mha_op.AddSrcTensor("k", k.tensor_desc);
        mha_op.AddSrcTensor("v", v.tensor_desc);
      }
      mha_op.AddDstTensor("dst", out_ref.tensor_desc);

      const bool has_batch = !is_3d && q.tensor_desc.HasAxis(::ml_drift::Axis::kBatch);
      const int floor_s = slices / s_splits;
      const int rem_s = slices % s_splits;
      const int first_tail_s = (rem_s == 0) ? block_s : floor_s;
      const int kv_local_size = slices * b_c + (s_splits - 1);
      const absl::string_view vec_type = use_fp16 ? "half4" : "float4";
      auto splat_vec = [&](absl::string_view f32_expr) -> std::string {
        if (use_fp16) {
          return absl::StrCat("ucl::Convert<half4>(ucl::Init<float4>(",
                              f32_expr, "))");
        }
        return absl::StrCat("ucl::Init<float4>(", f32_expr, ")");
      };
      const std::string zero_vec = splat_vec("0.0f");
      auto repeat_s = [block_s, first_tail_s](absl::string_view pat,
                                              absl::string_view tail_pat) {
        std::string r;
        for (int s = 0; s < block_s; ++s) {
          absl::StrAppend(&r, absl::StrReplaceAll(
                                  (s >= first_tail_s) ? tail_pat : pat,
                                  {{"$s", absl::StrCat(s)}}));
        }
        return r;
      };

      std::string code;
      if (gpu_info.IsApiOpenCl()) {
        absl::StrAppend(&code, "__attribute__((reqd_work_group_size(", threads,
                        ", 1, 1)))\n");
      }
      absl::StrAppend(&code, R"(MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int q_tile = ucl::GetGroupId<1>();
  int head_batch = ucl::GetGroupId<2>();
)");
      absl::StrAppend(&code, "  int q_head = head_batch % ", heads, ";\n",
                      "  int grp_id = head_batch / ", heads, ";\n",
                      "  int head_s = q_head * ", slices, ";\n");
      if (!is_3d) {
        if (has_batch) {
          absl::StrAppend(&code, "  int B = grp_id / ", n_w, ";\n",
                          "  args.q.SetBatchRef(B);\n");
          if (!is_4d_qkv) {
            absl::StrAppend(&code, "  args.k.SetBatchRef(B);\n",
                            "  args.v.SetBatchRef(B);\n");
          }
          absl::StrAppend(&code, "  args.dst.SetBatchRef(B);\n");
        }
        absl::StrAppend(&code, "  int win_x = grp_id % ", n_w, ";\n",
                        "  int q_ybase = win_x * ", q_ws, ";\n",
                        "  int k_ybase = win_x * ", k_ws, ";\n");
      }
      const std::string s_base_expr =
          (rem_s > 0 && rem_s < s_splits - 1)
              ? absl::StrCat("s_grp * ", floor_s, " + min(s_grp, ", rem_s, ")")
              : absl::StrCat("s_grp * ", block_s);
      absl::StrAppend(
          &code, "  int s_grp = ",
          (s_splits > 1 ? absl::StrCat("tid % ", s_splits) : "0"), ";\n",
          "  int q_grp = ",
          (s_splits > 1 ? absl::StrCat("tid / ", s_splits) : "tid"), ";\n",
          "  int s_base = ", s_base_expr, ";\n", "  int q_idx = q_tile * ", b_r,
          " + q_grp;\n", "  int qr = min(q_idx, ", q_T - 1, ");\n",
          "  float q_scale = args.scale * 1.4426950408889634f;\n",
          "  __local ", vec_type, " k_local[", kv_local_size, "];\n",
          "  __local ", vec_type, " v_local[", kv_local_size, "];\n");

      std::string q_read;
      if (is_3d) {
        q_read = "args.q.Read(qr, grp_id, head_s + s_base + $s)";
      } else {
        absl::StrAppend(&code, "  int qx = qr % ", q_ws, ";\n",
                        "  int qy = q_ybase + qr / ", q_ws, ";\n");
        q_read = "args.q.Read(qx, qy, head_s + s_base + $s)";
      }
      absl::StrAppend(
          &code,
          repeat_s(absl::StrCat("  ", vec_type, " q_$s = ucl::Convert<",
                                vec_type, ">(ucl::Convert<float4>(", q_read,
                                ") * q_scale);\n"),
                   absl::StrCat("  ", vec_type, " q_$s = (s_grp < ", rem_s,
                                ") ? ucl::Convert<", vec_type,
                                ">(ucl::Convert<float4>(", q_read,
                                ") * q_scale) : ", zero_vec, ";\n")));
      absl::StrAppend(
          &code,
          repeat_s(absl::StrCat("  ", vec_type, " acc_$s = ", zero_vec, ";\n"),
                   absl::StrCat("  ", vec_type, " acc_$s = ", zero_vec, ";\n")),
          "  float m_i = -1.0e30f;\n  float l_i = 0.0f;\n");
      if (s_splits > 1) {
        const int red_buffers = (b_c > 4) ? 2 : 1;
        absl::StrAppend(&code, "  __local float4 red_local[",
                        red_buffers * threads, "];\n\n");
      }

      const std::string kv_grp_skew = (s_splits > 1) ? " + s_grp" : "";
      auto emit_substep = [&](bool is_interior, int kv_stride,
                              absl::string_view cur_key_expr,
                              absl::string_view kv_sub_offset) {
        absl::StrAppend(&code, "      float4 d = ucl::Init<float4>(0.0f);\n");
        const std::string k_block = absl::StrCat(
            "      {\n"
            "        int kv_idx = (s_base + $s) * ",
            kv_stride, kv_sub_offset, kv_grp_skew,
            ";\n"
            "        d.x += ucl::Convert<float>(dot(q_$s, k_local[kv_idx + 0]));\n"
            "        d.y += ucl::Convert<float>(dot(q_$s, k_local[kv_idx + 1]));\n"
            "        d.z += ucl::Convert<float>(dot(q_$s, k_local[kv_idx + 2]));\n"
            "        d.w += ucl::Convert<float>(dot(q_$s, k_local[kv_idx + 3]));\n"
            "      }\n");
        const std::string k_tail = absl::StrCat(
            "      if (s_grp < ", rem_s, ") {\n", k_block, "      }\n");
        absl::StrAppend(&code, repeat_s(k_block, k_tail));
        if (s_splits > 1) {
          if (is_interior && b_c > 4) {
            absl::StrAppend(&code, "      int red_base = ((sub >> 2) & 1) * ",
                            threads, ";\n",
                            "      red_local[red_base + tid] = d;\n",
                            "      ucl::SyncThreads<WorkGroup, Local>();\n",
                            "      int red_row = red_base + q_grp * ", s_splits,
                            ";\n", "      d = red_local[red_row]");
            for (int sp = 1; sp < s_splits; ++sp) {
              absl::StrAppend(&code, " + red_local[red_row + ", sp, "]");
            }
            absl::StrAppend(&code, ";\n");
          } else {
            absl::StrAppend(&code, "      red_local[tid] = d;\n",
                            "      ucl::SyncThreads<WorkGroup, Local>();\n",
                            "      d = red_local[q_grp * ", s_splits, "]");
            for (int sp = 1; sp < s_splits; ++sp) {
              absl::StrAppend(&code, " + red_local[q_grp * ", s_splits, " + ",
                              sp, "]");
            }
            absl::StrAppend(&code, ";\n");
          }
        }
        if (!is_interior) {
          absl::StrAppend(
              &code,
              "      if ((", cur_key_expr, ") + 0 >= ", k_S, ") d.x = -1.0e30f;\n",
              "      if ((", cur_key_expr, ") + 1 >= ", k_S, ") d.y = -1.0e30f;\n",
              "      if ((", cur_key_expr, ") + 2 >= ", k_S, ") d.z = -1.0e30f;\n",
              "      if ((", cur_key_expr, ") + 3 >= ", k_S, ") d.w = -1.0e30f;\n");
        }
        if (is_interior) {
          absl::StrAppend(&code, R"(      float row_max = max(max(d.x, d.y), max(d.z, d.w));
      float m_new = max(m_i, row_max);
      float alpha = exp2(m_i - m_new);
      float4 p = exp2(d - m_new);
      float p_sum = (p.x + p.y) + (p.z + p.w);
      float l_new = l_i * alpha + p_sum;
      float inv_l = l_new > 0.0f ? (1.0f / l_new) : 0.0f;
      float acc_scale = (l_i * alpha) * inv_l;
      p *= inv_l;
      l_i = l_new;
      m_i = m_new;
)");
        } else {
          absl::StrAppend(&code, R"(      float row_max = max(max(d.x, d.y), max(d.z, d.w));
      float m_new = max(m_i, row_max);
      float alpha = exp2(m_i - m_new);
      float4 p;
      p.x = d.x > -1.0e29f ? exp2(d.x - m_new) : 0.0f;
      p.y = d.y > -1.0e29f ? exp2(d.y - m_new) : 0.0f;
      p.z = d.z > -1.0e29f ? exp2(d.z - m_new) : 0.0f;
      p.w = d.w > -1.0e29f ? exp2(d.w - m_new) : 0.0f;
      float p_sum = (p.x + p.y) + (p.z + p.w);
      float l_new = l_i * alpha + p_sum;
      float inv_l = l_new > 0.0f ? (1.0f / l_new) : 0.0f;
      float acc_scale = (l_i * alpha) * inv_l;
      p *= inv_l;
      l_i = l_new;
      m_i = m_new;
)");
        }
        absl::StrAppend(&code, "      ", vec_type, " p_v = ucl::Convert<",
                        vec_type, ">(p);\n", "      ", vec_type,
                        " acc_scale_v = ", splat_vec("acc_scale"), ";\n");
        const std::string v_block = absl::StrCat(
            "      {\n"
            "        int kv_idx = (s_base + $s) * ",
            kv_stride, kv_sub_offset, kv_grp_skew,
            ";\n"
            "        acc_$s = acc_$s * acc_scale_v + p_v.x * v_local[kv_idx + 0];\n"
            "        acc_$s += p_v.y * v_local[kv_idx + 1];\n"
            "        acc_$s += p_v.z * v_local[kv_idx + 2];\n"
            "        acc_$s += p_v.w * v_local[kv_idx + 3];\n"
            "      }\n");
        const std::string v_tail = absl::StrCat(
            "      if (s_grp < ", rem_s, ") {\n", v_block, "      }\n");
        absl::StrAppend(&code, repeat_s(v_block, v_tail));
      };

      const std::string kv_dst_expr = [&]() -> std::string {
        if (s_splits <= 1) return "idx";
        if (rem_s > 0 && rem_s < s_splits - 1) {
          const int split_sl = rem_s * block_s;
          return absl::StrCat("idx + min(sl / ", block_s, ", ", rem_s,
                              ") + max(0, sl - ", split_sl, ") / ", floor_s);
        }
        return absl::StrCat("idx + sl / ", block_s);
      }();

      const absl::string_view k_src = is_4d_qkv ? "args.q" : "args.k";
      const absl::string_view v_src = is_4d_qkv ? "args.q" : "args.v";
      const std::string k_sl_expr =
          is_4d_qkv ? absl::StrCat(dim_slices, " + head_s + sl")
                    : "head_s + sl";
      const std::string v_sl_expr =
          is_4d_qkv ? absl::StrCat(2 * dim_slices, " + head_s + sl")
                    : "head_s + sl";

      absl::StrAppend(&code, "  int key_base = 0;\n",
                      "  for (; key_base + ", b_c, " <= ", k_S,
                      "; key_base += ", b_c, ") {\n",
                      "    for (int idx = tid; idx < ", slices * b_c,
                      "; idx += ", threads, ") {\n",
                      "      int k_off = idx % ", b_c, ";\n",
                      "      int sl = idx / ", b_c, ";\n",
                      "      int k_pos = key_base + k_off;\n");
      if (is_3d) {
        absl::StrAppend(&code, "      k_local[", kv_dst_expr,
                        "] = ucl::Convert<", vec_type, ">(", k_src,
                        ".Read(k_pos, grp_id, ", k_sl_expr, "));\n",
                        "      v_local[", kv_dst_expr, "] = ucl::Convert<",
                        vec_type, ">(", v_src, ".Read(k_pos, grp_id, ",
                        v_sl_expr, "));\n");
      } else {
        absl::StrAppend(&code, "      int kx = k_pos % ", k_ws, ";\n",
                        "      int ky = k_ybase + k_pos / ", k_ws, ";\n",
                        "      k_local[", kv_dst_expr, "] = ucl::Convert<",
                        vec_type, ">(", k_src, ".Read(kx, ky, ", k_sl_expr,
                        "));\n", "      v_local[", kv_dst_expr,
                        "] = ucl::Convert<", vec_type, ">(", v_src,
                        ".Read(kx, ky, ", v_sl_expr, "));\n");
      }
      absl::StrAppend(&code, "    }\n",
                      "    ucl::SyncThreads<WorkGroup, Local>();\n",
                      "    for (int sub = 0; sub < ", b_c, "; sub += 4) {\n");
      emit_substep(/*is_interior=*/true, b_c, "key_base + sub", " + sub");
      absl::StrAppend(&code, "    }\n",
                      "    ucl::SyncThreads<WorkGroup, Local>();\n", "  }\n");

      if (k_S % b_c != 0) {
        absl::StrAppend(&code, "  for (; key_base < ", k_S,
                        "; key_base += 4) {\n",
                        "    for (int idx = tid; idx < ", slices * 4,
                        "; idx += ", threads, ") {\n",
                        "      int k_off = idx % 4;\n",
                        "      int sl = idx / 4;\n",
                        "      int k_idx = key_base + k_off;\n",
                        "      int kc = min(k_idx, ", k_S - 1, ");\n");
        if (is_3d) {
          absl::StrAppend(&code, "      k_local[", kv_dst_expr,
                          "] = (k_idx < ", k_S, ") ? ucl::Convert<", vec_type,
                          ">(", k_src, ".Read(kc, grp_id, ", k_sl_expr,
                          ")) : ", zero_vec, ";\n", "      v_local[",
                          kv_dst_expr, "] = (k_idx < ", k_S,
                          ") ? ucl::Convert<", vec_type, ">(", v_src,
                          ".Read(kc, grp_id, ", v_sl_expr, ")) : ", zero_vec,
                          ";\n");
        } else {
          absl::StrAppend(&code, "      int kx = kc % ", k_ws, ";\n",
                          "      int ky = k_ybase + kc / ", k_ws, ";\n",
                          "      k_local[", kv_dst_expr, "] = (k_idx < ", k_S,
                          ") ? ucl::Convert<", vec_type, ">(", k_src,
                          ".Read(kx, ky, ", k_sl_expr, ")) : ", zero_vec,
                          ";\n", "      v_local[", kv_dst_expr, "] = (k_idx < ",
                          k_S, ") ? ucl::Convert<", vec_type, ">(", v_src,
                          ".Read(kx, ky, ", v_sl_expr, ")) : ", zero_vec,
                          ";\n");
        }
        absl::StrAppend(&code, "    }\n",
                        "    ucl::SyncThreads<WorkGroup, Local>();\n");
        emit_substep(/*is_interior=*/false, 4, "key_base", "");
        absl::StrAppend(&code, "    ucl::SyncThreads<WorkGroup, Local>();\n",
                        "  }\n");
      }

      absl::StrAppend(&code, "\n  if (q_idx < ", q_T, ") {\n");
      std::string dst_write;
      if (is_3d) {
        dst_write = "args.dst.Write(res, q_idx, grp_id, head_s + s_base + $s)";
      } else {
        absl::StrAppend(&code, "    int dx = q_idx % ", q_ws, ";\n",
                        "    int dy = q_ybase + q_idx / ", q_ws, ";\n");
        dst_write = "args.dst.Write(res, dx, dy, head_s + s_base + $s)";
      }
      absl::StrAppend(
          &code,
          repeat_s(
              absl::StrCat("    {\n"
                           "      args.dst::type res = ucl::Convert<args.dst::type>(acc_$s);\n"
                           "      ", dst_write, ";\n"
                           "    }\n"),
              absl::StrCat(
                  "    if (s_grp < ", rem_s,
                  ") {\n"
                  "      args.dst::type res = ucl::Convert<args.dst::type>(acc_$s);\n"
                  "      ", dst_write, ";\n"
                  "    }\n")),
          "  }\n}\n");

      mha_op.code_ = std::move(code);
      std::vector<::ml_drift::GpuModelBuilder::TensorHandle> src_tensors;
      if (is_4d_qkv) {
        src_tensors = {q};
      } else {
        src_tensors = {q, k, v};
      }
      mb->AddGpuOperation(
          src_tensors, {out_ref},
          std::make_unique<PackedFlashMhaOp>(std::move(mha_op)), "flash_sdpa");
      return absl::OkStatus();
    };

    if (build_packed_mha().ok()) {
      return CheckGpuOpOk(ctx, op);
    }
    ctx.graph_tensor_to_handle.erase(outputs[0]);
    return lower_decomposition();
  }

  if ((data.name == "odml.scaled_dot_product_attention" ||
       data.name == "sam2.flash_sdpa_bnhd") &&
      (op.inputs.size() == 3 || op.inputs.size() == 4) && outputs.size() == 1) {
    const bool already_bnhd = (data.name == "sam2.flash_sdpa_bnhd");
    ::ml_drift::ScaledDotProductAttentionAttributes attr;
    if (!data.composite_attributes.empty()) {
      auto m = flexbuffers::GetRoot(data.composite_attributes).AsMap();
      if (!m["scale"].IsNull()) attr.scale = m["scale"].AsFloat();
    }
    std::vector<uint32_t> input_ids;
    input_ids.reserve(op.inputs.size());
    for (const auto& inp : op.inputs) {
      LRT_TENSOR_ASSIGN_OR_RETURN(auto h, GetTensorHandle(ctx, inp));
      input_ids.push_back(h.id);
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(auto out, GetTensorHandle(ctx, outputs[0]));

    // Self-contained FlashAttention lowering supporting:
    //   1. Native FP16 (`half4`) on WebGPU, Metal, and OpenCL (using WGSL-safe
    //      `ucl::Convert<half4>(ucl::Init<float4>(...))` broadcasts).
    //   2. `head_dim` up to 256 (covers SAM 2 BuildMemCond `hd=256` with
    //      `s_splits=4, block_s=16, b_r=16, b_c=16` in 18 KB SRAM on 32 KB
    //      Apple GPUs or `b_c=8` in 10 KB on 16 KB devices).
    //   3. Zero-transpose `[B, N, T, H]` layout (`sam2.flash_sdpa_bnhd`) as
    //      well as standard `[B, T, N, H]` (`odml.scaled_dot_product_attention`).
    auto build_fast_flash_sdpa = [&]() -> absl::Status {
      auto* mb = ctx.gpu_model_builder;
      const auto& gpu_info = mb->gpu_info();
      if (!gpu_info.IsApiOpenCl() && !gpu_info.IsApiMetal() &&
          !gpu_info.IsApiWebGpu()) {
        return absl::UnimplementedError("Unsupported GPU API for FlashSDPA");
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(auto q, mb->GetTensor(input_ids[0]));
      LRT_TENSOR_ASSIGN_OR_RETURN(auto k, mb->GetTensor(input_ids[1]));
      LRT_TENSOR_ASSIGN_OR_RETURN(auto v, mb->GetTensor(input_ids[2]));
      LRT_TENSOR_ASSIGN_OR_RETURN(auto out_ref, mb->GetTensor(out.id));

      const ::ml_drift::TensorDescriptor* mask_desc = nullptr;
      ::ml_drift::GpuModelBuilder::TensorHandle mask_h;
      if (input_ids.size() == 4) {
        LRT_TENSOR_ASSIGN_OR_RETURN(mask_h, mb->GetTensor(input_ids[3]));
        mask_desc = &mask_h.tensor_desc;
      }

      auto is_float = [](::ml_drift::DataType dt) {
        return dt == ::ml_drift::DataType::kFloat16 ||
               dt == ::ml_drift::DataType::kFloat32;
      };
      if (!is_float(q.tensor_desc.GetDataType()) ||
          !is_float(k.tensor_desc.GetDataType()) ||
          !is_float(v.tensor_desc.GetDataType()) ||
          !is_float(out_ref.tensor_desc.GetDataType())) {
        return absl::UnimplementedError("Non-float SDPA input");
      }

      const auto qs = q.tensor_desc.GetBHWCShape();
      const auto ks = k.tensor_desc.GetBHWCShape();
      const auto vs = v.tensor_desc.GetBHWCShape();
      const auto ds = out_ref.tensor_desc.GetBHWCShape();

      const int q_T = already_bnhd ? qs.w : qs.h;
      const int q_N = already_bnhd ? qs.h : qs.w;
      const int k_S = already_bnhd ? ks.w : ks.h;
      const int k_N = already_bnhd ? ks.h : ks.w;
      const int v_S = already_bnhd ? vs.w : vs.h;
      const int v_N = already_bnhd ? vs.h : vs.w;
      const int d_T = already_bnhd ? ds.w : ds.h;
      const int d_N = already_bnhd ? ds.h : ds.w;
      const int head_dim = qs.c;

      if (qs.b <= 0 || q_T <= 1 || k_S <= 0 || qs.b != ks.b || qs.b != vs.b ||
          qs.b != ds.b || head_dim != ks.c || head_dim != vs.c ||
          head_dim != ds.c || q_T != d_T || q_N != d_N || k_S != v_S ||
          k_N != v_N || k_N <= 0 || q_N < k_N || q_N % k_N != 0 ||
          head_dim <= 0 || head_dim % 4 != 0) {
        return absl::UnimplementedError("Unsupported FlashSDPA shape");
      }

      // For large head_dim (> 128, e.g. BuildMemCond hd=256), scalar dot()
      // FlashAttention loses to ML Drift's tiled BatchedMatMul (mat4x4 on
      // WebGPU, hardware simdgroup_matrix on Apple Metal) due to high register
      // pressure, 18+ KB SRAM, and s_splits=4 barriers every 4 keys.
      // Instead, fuse `Add(mask)` into the QK^T epilogue and fuse `Softmax`
      // into the PV BatchedMatMul via `SoftmaxBatchedMatMul` (zero full
      // Softmax DRAM materialization while keeping tiled matrix hardware!).
      if (head_dim > 128) {
        if (!already_bnhd || qs.b != 1 || q_N != k_N) {
          return absl::UnimplementedError("Fallback for non-BNHD large hd");
        }
        ::ml_drift::BatchedMatMulAttributes qk_attr;
        qk_attr.transpose_right = true;
        LRT_TENSOR_ASSIGN_OR_RETURN(auto scores, mb->BatchedMatMul(q, k, qk_attr));
        if (mask_desc != nullptr) {
          scores = mb->Add(scores, mask_h);
        }
        LRT_TENSOR_ASSIGN_OR_RETURN(auto attn_out,
                                    mb->SoftmaxBatchedMatMul(scores, v));
        return mb->UpdateOutputTensor(attn_out, out.id);
      }

      if (mask_desc != nullptr) {
        const auto mdt = mask_desc->GetDataType();
        if (mdt != ::ml_drift::DataType::kBool && !is_float(mdt)) {
          return absl::UnimplementedError("Unsupported FlashSDPA mask type");
        }
        const auto ms = mask_desc->GetBHWCShape();
        if ((ms.b != 1 && ms.b != qs.b) || (ms.h != 1 && ms.h != q_N) ||
            (ms.w != 1 && ms.w != q_T) || ms.c != k_S) {
          return absl::UnimplementedError("Unsupported FlashSDPA mask shape");
        }
      }

      const bool use_f32_accum =
          mb->GetConvPrecision(q.tensor_desc.GetDataType()) !=
          ::ml_drift::CalculationsPrecision::kF16;
      const bool use_fp16 =
          (q.tensor_desc.GetDataType() == ::ml_drift::DataType::kFloat16) &&
          !use_f32_accum && gpu_info.SupportsFP16();
      const int local_mem_bytes =
          gpu_info.IsApiWebGpu()
              ? (gpu_info.webgpu_info.max_compute_workgroup_storage_size > 0
                     ? gpu_info.webgpu_info.max_compute_workgroup_storage_size
                     : 16 * 1024)
              : 32 * 1024;

      const int slices = head_dim / 4;
      const int max_block_s = use_fp16 ? 16 : 8;
      int s_splits = 1;
      while (s_splits < 8 && slices > s_splits * max_block_s) {
        s_splits *= 2;
      }
      if (slices > s_splits * max_block_s) {
        return absl::UnimplementedError("head_dim too large for FlashSDPA");
      }
      const int block_s = (slices + s_splits - 1) / s_splits;
      int b_r = (s_splits == 1) ? 64
                : (s_splits == 2) ? 32
                : (s_splits == 4 && slices <= 32) ? 32
                : 16;
      const int max_wg = gpu_info.GetMaxWorkGroupTotalSize();
      if (max_wg > 0) {
        while (b_r > 1 && s_splits * b_r > max_wg) b_r /= 2;
        if (s_splits * b_r > max_wg) {
          return absl::UnimplementedError("WG size exceeded");
        }
      }

      auto sram_bytes = [&](int try_br, int try_bc) {
        const int th = s_splits * try_br;
        const int vec_b = use_fp16 ? 8 : 16;
        const int kv_sz = slices * try_bc + (s_splits - 1);
        int bytes = 2 * kv_sz * vec_b;
        if (s_splits > 1) {
          bytes += ((try_bc > 4) ? 2 : 1) * th * 16;
        }
        return bytes;
      };

      int b_c = 16;
      if (sram_bytes(b_r, 16) <= local_mem_bytes) {
        b_c = 16;
      } else if (s_splits >= 4 && b_r > 16 &&
                 sram_bytes(16, 16) <= local_mem_bytes) {
        b_r = 16;
        b_c = 16;
      } else if (sram_bytes(b_r, 8) <= local_mem_bytes) {
        b_c = 8;
      } else {
        b_c = 4;
        while (b_r > 1 && sram_bytes(b_r, b_c) > local_mem_bytes) b_r /= 2;
        if (sram_bytes(b_r, b_c) > local_mem_bytes) {
          return absl::UnimplementedError("Local memory exceeded");
        }
      }
      const int threads = s_splits * b_r;

      // Operate directly on [B, T, N, H] (when !already_bnhd) or [B, N, T, H]
      // (when already_bnhd) with ZERO Transpose kernels before or after SDPA.
      class FastFlashSdpaOp : public ::ml_drift::GPUOperation {
       public:
        FastFlashSdpaOp(int th, int br, bool bnhd)
            : b_r_(br), bnhd_(bnhd) {
          work_group_size_ = ::ml_drift::int3(th, 1, 1);
        }
        ::ml_drift::int3 GetGridSize() const override {
          const int seq_len = bnhd_ ? dst_[0]->Width() : dst_[0]->Height();
          const int num_heads = bnhd_ ? dst_[0]->Height() : dst_[0]->Width();
          const int num_q_tiles = (seq_len + b_r_ - 1) / b_r_;
          const int total_heads = num_heads * dst_[0]->Batch();
          return ::ml_drift::int3(work_group_size_.x, num_q_tiles, total_heads);
        }
        std::vector<::ml_drift::int3> GetPossibleKernelWorkGroups(
            ::ml_drift::TuningType, const ::ml_drift::GpuInfo&,
            const ::ml_drift::KernelInfo&) const override {
          return {work_group_size_};
        }
       private:
        int b_r_ = 0;
        bool bnhd_ = false;
      };

      FastFlashSdpaOp sdpa_op(threads, b_r, already_bnhd);
      sdpa_op.args_.AddFloat("scale", attr.scale.value_or(1.0f));
      sdpa_op.AddSrcTensor("q", q.tensor_desc);
      sdpa_op.AddSrcTensor("k", k.tensor_desc);
      sdpa_op.AddSrcTensor("v", v.tensor_desc);
      const bool has_mask = (mask_desc != nullptr);
      const bool is_bool_mask =
          has_mask && (mask_desc->GetDataType() == ::ml_drift::DataType::kBool);
      const bool mask_has_batch =
          has_mask && mask_desc->HasAxis(::ml_drift::Axis::kBatch);
      if (has_mask) sdpa_op.AddSrcTensor("mask", *mask_desc);
      sdpa_op.AddDstTensor("dst", out_ref.tensor_desc);

      const int gqa_ratio = q_N / k_N;
      const bool has_batch = q.tensor_desc.HasAxis(::ml_drift::Axis::kBatch);
      const absl::string_view q_seq =
          already_bnhd ? "args.q.Width()" : "args.q.Height()";
      const absl::string_view k_seq =
          already_bnhd ? "args.k.Width()" : "args.k.Height()";
      const absl::string_view v_seq =
          already_bnhd ? "args.v.Width()" : "args.v.Height()";
      const absl::string_view dst_seq =
          already_bnhd ? "args.dst.Width()" : "args.dst.Height()";
      const absl::string_view q_heads =
          already_bnhd ? "args.q.Height()" : "args.q.Width()";
      auto read_t = [&](absl::string_view name, absl::string_view seq_expr,
                        absl::string_view head_expr, absl::string_view sl_expr) {
        if (already_bnhd) {
          return absl::StrCat("args.", name, ".Read(", seq_expr, ", ",
                              head_expr, ", ", sl_expr, ")");
        }
        return absl::StrCat("args.", name, ".Read(", head_expr, ", ", seq_expr,
                            ", ", sl_expr, ")");
      };
      auto write_dst = [&](absl::string_view val_expr,
                           absl::string_view seq_expr,
                           absl::string_view head_expr,
                           absl::string_view sl_expr) {
        if (already_bnhd) {
          return absl::StrCat("args.dst.Write(", val_expr, ", ", seq_expr, ", ",
                              head_expr, ", ", sl_expr, ")");
        }
        return absl::StrCat("args.dst.Write(", val_expr, ", ", head_expr, ", ",
                            seq_expr, ", ", sl_expr, ")");
      };
      const int floor_s = slices / s_splits;
      const int rem_s = slices % s_splits;
      const int first_tail_s = (rem_s == 0) ? block_s : floor_s;
      const int kv_local_size = slices * b_c + (s_splits - 1);
      const absl::string_view vec_type = use_fp16 ? "half4" : "float4";
      // WGSL-safe vector splat: `vec4<f16>(vec4<f32>(x,x,x,x))` avoids
      // invalid `vec4<f16>(f32, ...)` casts in Tint.
      auto splat_vec = [&](absl::string_view f32_expr) -> std::string {
        if (use_fp16) {
          return absl::StrCat("ucl::Convert<half4>(ucl::Init<float4>(",
                              f32_expr, "))");
        }
        return absl::StrCat("ucl::Init<float4>(", f32_expr, ")");
      };
      const std::string zero_vec = splat_vec("0.0f");

      auto repeat_s = [block_s, first_tail_s](absl::string_view pat,
                                              absl::string_view tail_pat) {
        std::string r;
        for (int s = 0; s < block_s; ++s) {
          absl::StrAppend(&r, absl::StrReplaceAll(
                                  (s >= first_tail_s) ? tail_pat : pat,
                                  {{"$s", absl::StrCat(s)}}));
        }
        return r;
      };

      std::string code;
      if (gpu_info.IsApiOpenCl()) {
        absl::StrAppend(&code, "__attribute__((reqd_work_group_size(", threads,
                        ", 1, 1)))\n");
      }
      absl::StrAppend(&code, R"(MAIN_FUNCTION($0) {
  int tid = ucl::GetLocalId<0>();
  int q_tile = ucl::GetGroupId<1>();
  int head_batch = ucl::GetGroupId<2>();
)");
      if (has_batch) {
        absl::StrAppend(&code, "  int q_head = head_batch % ", q_heads, ";\n",
                        "  int B = head_batch / ", q_heads, ";\n",
                        "  args.q.SetBatchRef(B);\n",
                        "  args.k.SetBatchRef(B);\n",
                        "  args.v.SetBatchRef(B);\n",
                        "  args.dst.SetBatchRef(B);\n");
        if (has_mask && mask_has_batch) {
          absl::StrAppend(&code, R"(  int mask_b = min(B, args.mask.Batch() - 1);
  args.mask.SetBatchRef(mask_b);
)");
        }
      } else {
        absl::StrAppend(&code, "  int q_head = head_batch;\n");
        if (has_mask && mask_has_batch) {
          absl::StrAppend(&code, "  args.mask.SetBatchRef(0);\n");
        }
      }

      const std::string s_base_expr =
          (rem_s > 0 && rem_s < s_splits - 1)
              ? absl::StrCat("s_grp * ", floor_s, " + min(s_grp, ", rem_s, ")")
              : absl::StrCat("s_grp * ", block_s);
      absl::StrAppend(
          &code, "  int kv_head = ",
          (gqa_ratio > 1 ? absl::StrCat("q_head / ", gqa_ratio) : "q_head"),
          ";\n", "  int s_grp = ",
          (s_splits > 1 ? absl::StrCat("tid % ", s_splits) : "0"), ";\n",
          "  int q_grp = ",
          (s_splits > 1 ? absl::StrCat("tid / ", s_splits) : "tid"), ";\n",
          "  int s_base = ", s_base_expr, ";\n", "  int q_idx = q_tile * ", b_r,
          " + q_grp;\n", "  int qr = min(q_idx, ", q_seq, " - 1);\n",
          "  float q_scale = args.scale * 1.4426950408889634f;\n",
          "  __local ", vec_type, " k_local[", kv_local_size, "];\n",
          "  __local ", vec_type, " v_local[", kv_local_size, "];\n");

      const std::string q_read = read_t("q", "qr", "q_head", "s_base + $s");
      absl::StrAppend(
          &code,
          repeat_s(absl::StrCat("  ", vec_type, " q_$s = ucl::Convert<",
                                vec_type, ">(ucl::Convert<float4>(", q_read,
                                ") * q_scale);\n"),
                   absl::StrCat("  ", vec_type, " q_$s = (s_grp < ", rem_s,
                                ") ? ucl::Convert<", vec_type,
                                ">(ucl::Convert<float4>(", q_read,
                                ") * q_scale) : ", zero_vec, ";\n")));
      absl::StrAppend(
          &code,
          repeat_s(absl::StrCat("  ", vec_type, " acc_$s = ", zero_vec, ";\n"),
                   absl::StrCat("  ", vec_type, " acc_$s = ", zero_vec, ";\n")),
          "  float m_i = -1.0e30f;\n  float l_i = 0.0f;\n");

      if (s_splits > 1) {
        const int red_buffers = (b_c > 4) ? 2 : 1;
        absl::StrAppend(&code, "  __local float4 red_local[",
                        red_buffers * threads, "];\n\n");
      }
      if (has_mask) {
        absl::StrAppend(&code,
                        "  int mask_y = min(q_head, args.mask.Height() - 1);\n",
                        "  int mx = min(qr, args.mask.Width() - 1);\n");
      }

      const std::string kv_grp_skew = (s_splits > 1) ? " + s_grp" : "";
      auto emit_substep = [&](bool is_interior, int kv_stride,
                              absl::string_view cur_key_expr,
                              absl::string_view kv_sub_offset) {
        absl::StrAppend(&code, "      float4 d = ucl::Init<float4>(0.0f);\n");
        const std::string k_block = absl::StrCat(
            "      {\n"
            "        int kv_idx = (s_base + $s) * ",
            kv_stride, kv_sub_offset, kv_grp_skew,
            ";\n"
            "        d.x += ucl::Convert<float>(dot(q_$s, k_local[kv_idx + 0]));\n"
            "        d.y += ucl::Convert<float>(dot(q_$s, k_local[kv_idx + 1]));\n"
            "        d.z += ucl::Convert<float>(dot(q_$s, k_local[kv_idx + 2]));\n"
            "        d.w += ucl::Convert<float>(dot(q_$s, k_local[kv_idx + 3]));\n"
            "      }\n");
        const std::string k_tail = absl::StrCat(
            "      if (s_grp < ", rem_s, ") {\n", k_block, "      }\n");
        absl::StrAppend(&code, repeat_s(k_block, k_tail));

        if (s_splits > 1) {
          if (is_interior && b_c > 4) {
            absl::StrAppend(&code, "      int red_base = ((sub >> 2) & 1) * ",
                            threads, ";\n",
                            "      red_local[red_base + tid] = d;\n",
                            "      ucl::SyncThreads<WorkGroup, Local>();\n",
                            "      int red_row = red_base + q_grp * ", s_splits,
                            ";\n", "      d = red_local[red_row]");
            for (int sp = 1; sp < s_splits; ++sp) {
              absl::StrAppend(&code, " + red_local[red_row + ", sp, "]");
            }
            absl::StrAppend(&code, ";\n");
          } else {
            absl::StrAppend(&code, "      red_local[tid] = d;\n",
                            "      ucl::SyncThreads<WorkGroup, Local>();\n",
                            "      d = red_local[q_grp * ", s_splits, "]");
            for (int sp = 1; sp < s_splits; ++sp) {
              absl::StrAppend(&code, " + red_local[q_grp * ", s_splits, " + ",
                              sp, "]");
            }
            absl::StrAppend(&code, ";\n");
          }
        }

        if (has_mask) {
          absl::StrAppend(&code, "      int mask_slice = (", cur_key_expr,
                          ") / 4;\n");
          if (is_bool_mask) {
            absl::StrAppend(&code, R"(      {
        bool4 mv = args.mask.Read<bool>(mx, mask_y, mask_slice);
        d.x = mv.x ? d.x : -1.0e30f;
        d.y = mv.y ? d.y : -1.0e30f;
        d.z = mv.z ? d.z : -1.0e30f;
        d.w = mv.w ? d.w : -1.0e30f;
      }
)");
          } else {
            absl::StrAppend(&code, R"(      {
        float4 mv = ucl::Convert<float4>(args.mask.Read(mx, mask_y, mask_slice));
        if (mv.x <= -1.0e29f) { d.x = -1.0e30f; } else { d.x = max(d.x + mv.x * 1.4426950408889634f, -1.0e30f); }
        if (mv.y <= -1.0e29f) { d.y = -1.0e30f; } else { d.y = max(d.y + mv.y * 1.4426950408889634f, -1.0e30f); }
        if (mv.z <= -1.0e29f) { d.z = -1.0e30f; } else { d.z = max(d.z + mv.z * 1.4426950408889634f, -1.0e30f); }
        if (mv.w <= -1.0e29f) { d.w = -1.0e30f; } else { d.w = max(d.w + mv.w * 1.4426950408889634f, -1.0e30f); }
      }
)");
          }
        }

        if (!is_interior) {
          absl::StrAppend(
              &code,
              "      if ((", cur_key_expr, ") + 0 >= ", k_seq, ") d.x = -1.0e30f;\n",
              "      if ((", cur_key_expr, ") + 1 >= ", k_seq, ") d.y = -1.0e30f;\n",
              "      if ((", cur_key_expr, ") + 2 >= ", k_seq, ") d.z = -1.0e30f;\n",
              "      if ((", cur_key_expr, ") + 3 >= ", k_seq, ") d.w = -1.0e30f;\n");
        }

        if (is_interior && !has_mask) {
          absl::StrAppend(&code, R"(      float row_max = max(max(d.x, d.y), max(d.z, d.w));
      float m_new = max(m_i, row_max);
      float alpha = exp2(m_i - m_new);
      float4 p = exp2(d - m_new);
      float p_sum = (p.x + p.y) + (p.z + p.w);
      float l_new = l_i * alpha + p_sum;
      float inv_l = l_new > 0.0f ? (1.0f / l_new) : 0.0f;
      float acc_scale = (l_i * alpha) * inv_l;
      p *= inv_l;
      l_i = l_new;
      m_i = m_new;
)");
        } else {
          absl::StrAppend(&code, R"(      float row_max = max(max(d.x, d.y), max(d.z, d.w));
      float m_new = max(m_i, row_max);
      float alpha = exp2(m_i - m_new);
      float4 p;
      p.x = d.x > -1.0e29f ? exp2(d.x - m_new) : 0.0f;
      p.y = d.y > -1.0e29f ? exp2(d.y - m_new) : 0.0f;
      p.z = d.z > -1.0e29f ? exp2(d.z - m_new) : 0.0f;
      p.w = d.w > -1.0e29f ? exp2(d.w - m_new) : 0.0f;
      float p_sum = (p.x + p.y) + (p.z + p.w);
      float l_new = l_i * alpha + p_sum;
      float inv_l = l_new > 0.0f ? (1.0f / l_new) : 0.0f;
      float acc_scale = (l_i * alpha) * inv_l;
      p *= inv_l;
      l_i = l_new;
      m_i = m_new;
)");
        }

        absl::StrAppend(&code, "      ", vec_type, " p_v = ucl::Convert<",
                        vec_type, ">(p);\n", "      ", vec_type,
                        " acc_scale_v = ", splat_vec("acc_scale"), ";\n");
        const std::string v_block = absl::StrCat(
            "      {\n"
            "        int kv_idx = (s_base + $s) * ",
            kv_stride, kv_sub_offset, kv_grp_skew,
            ";\n"
            "        acc_$s = acc_$s * acc_scale_v + p_v.x * v_local[kv_idx + 0];\n"
            "        acc_$s += p_v.y * v_local[kv_idx + 1];\n"
            "        acc_$s += p_v.z * v_local[kv_idx + 2];\n"
            "        acc_$s += p_v.w * v_local[kv_idx + 3];\n"
            "      }\n");
        const std::string v_tail = absl::StrCat(
            "      if (s_grp < ", rem_s, ") {\n", v_block, "      }\n");
        absl::StrAppend(&code, repeat_s(v_block, v_tail));
      };

      const std::string kv_dst_expr = [&]() -> std::string {
        if (s_splits <= 1) return "idx";
        if (rem_s > 0 && rem_s < s_splits - 1) {
          const int split_sl = rem_s * block_s;
          return absl::StrCat("idx + min(sl / ", block_s, ", ", rem_s,
                              ") + max(0, sl - ", split_sl, ") / ", floor_s);
        }
        return absl::StrCat("idx + sl / ", block_s);
      }();

      absl::StrAppend(
          &code, "  int key_base = 0;\n", "  for (; key_base + ", b_c,
          " <= ", k_seq, "; key_base += ", b_c, ") {\n",
          "    for (int idx = tid; idx < ", slices * b_c, "; idx += ", threads,
          ") {\n", "      int k_off = idx % ", b_c, ";\n",
          "      int sl = idx / ", b_c, ";\n", "      k_local[", kv_dst_expr,
          "] = ucl::Convert<", vec_type, ">(",
          read_t("k", "key_base + k_off", "kv_head", "sl"), ");\n",
          "      v_local[", kv_dst_expr, "] = ucl::Convert<", vec_type, ">(",
          read_t("v", "key_base + k_off", "kv_head", "sl"), ");\n", "    }\n",
          "    ucl::SyncThreads<WorkGroup, Local>();\n",
          "    for (int sub = 0; sub < ", b_c, "; sub += 4) {\n");
      emit_substep(/*is_interior=*/true, b_c, "key_base + sub", " + sub");
      absl::StrAppend(&code, "    }\n",
                      "    ucl::SyncThreads<WorkGroup, Local>();\n", "  }\n");

      absl::StrAppend(
          &code, "  for (; key_base < ", k_seq, "; key_base += 4) {\n",
          "    for (int idx = tid; idx < ", slices * 4, "; idx += ", threads,
          ") {\n", "      int k_off = idx % 4;\n", "      int sl = idx / 4;\n",
          "      int k_idx = key_base + k_off;\n", "      k_local[",
          kv_dst_expr, "] = (k_idx < ", k_seq, ") ? ucl::Convert<", vec_type,
          ">(", read_t("k", "k_idx", "kv_head", "sl"), ") : ", zero_vec, ";\n",
          "      v_local[", kv_dst_expr, "] = (k_idx < ", v_seq,
          ") ? ucl::Convert<", vec_type, ">(",
          read_t("v", "k_idx", "kv_head", "sl"), ") : ", zero_vec, ";\n",
          "    }\n", "    ucl::SyncThreads<WorkGroup, Local>();\n");
      emit_substep(/*is_interior=*/false, 4, "key_base", "");
      const std::string dst_write = write_dst("res", "q_idx", "q_head", "s_base + $s");
      absl::StrAppend(
          &code, "    ucl::SyncThreads<WorkGroup, Local>();\n", "  }\n\n",
          "  if (q_idx < ", dst_seq, ") {\n",
          repeat_s(
              absl::StrCat("    {\n"
                           "      args.dst::type res = ucl::Convert<args.dst::type>(acc_$s);\n"
                           "      ", dst_write, ";\n"
                           "    }\n"),
              absl::StrCat(
                  "    if (s_grp < ", rem_s,
                  ") {\n"
                  "      args.dst::type res = ucl::Convert<args.dst::type>(acc_$s);\n"
                  "      ", dst_write, ";\n"
                  "    }\n")),
          "  }\n}\n");

      sdpa_op.code_ = std::move(code);
      std::vector<::ml_drift::GpuModelBuilder::TensorHandle> src_tensors = {
          q, k, v};
      if (has_mask) src_tensors.push_back(mask_h);
      mb->AddGpuOperation(src_tensors, {out_ref},
                          std::make_unique<FastFlashSdpaOp>(std::move(sdpa_op)),
                          already_bnhd ? "flash_sdpa_bnhd" : "flash_sdpa");
      return absl::OkStatus();
    };

    if (build_fast_flash_sdpa().ok()) {
      return CheckGpuOpOk(ctx, op);
    }
    // Unsupported shape (e.g., T == 1): fall back to the composite's exact
    // Tensor API decomposition subgraph.
    ctx.graph_tensor_to_handle.erase(outputs[0]);
    return lower_decomposition();
  }

  return lower_decomposition();
}

}  // namespace litert::tensor::graph
