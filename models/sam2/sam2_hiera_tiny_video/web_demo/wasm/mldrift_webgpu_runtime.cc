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

// Direct Tensor API -> ML Drift WebGPU runtime for Emscripten (emdawnwebgpu +
// JSPI), implementing LiteRtRuntimeCApiStruct so the entire Sam2Pipeline
// (preprocess, encode, prompt, track, depth, composite, pack) executes
// directly on ML Drift WebGPU with zero .tflite serialization and zero
// LiteRT.js overhead.

#include "mldrift_webgpu_runtime.h"

#include <emscripten.h>
#include <emscripten/em_js.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "litert/c/internal/litert_runtime_builtin.h"
#include "litert/c/internal/litert_runtime_c_api.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_options.h"
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/webgpu/environment.h"  // from @ml_drift
#include "ml_drift/webgpu/inference_context.h"  // from @ml_drift
#include "ml_drift/webgpu/metrics_collector_internal.h"  // from @ml_drift
#include "ml_drift/webgpu/spatial_tensor.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
#include "ml_drift_extra_ops.h"
#include "tensor/backends/ml_drift/ml_drift_conversion.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"

namespace {

// clang-format off
EM_ASYNC_JS(void, mld_wait_queue_done_js, (WGPUDevice device_handle), {
  const dev = WebGPU.getJsObject(device_handle);
  if (dev && dev.queue) {
    await dev.queue.onSubmittedWorkDone();
  }
});

EM_ASYNC_JS(void, mld_read_staging_js,
            (WGPUBuffer buffer_handle, uint32_t byte_len, void* data_ptr), {
              const gpuBuf = WebGPU.getJsObject(buffer_handle);
              await gpuBuf.mapAsync(GPUMapMode.READ, 0, byte_len);
              const view = new Uint8Array(gpuBuf.getMappedRange(0, byte_len));
              HEAPU8.set(view, data_ptr >>> 0);
              gpuBuf.unmap();
            });

EM_JS(double, mld_now_ms, (), { return performance.now(); });
// clang-format on

struct GlobalMlDriftState {
  std::unique_ptr<ml_drift::webgpu::Environment> env;
  bool fp16 = true;
  int tiled_gemm_mode = 1;
  std::string profile_mode;  // "" | "cpu" | "gpu" | "ops"
  std::vector<sam2_chain::MlDriftProfileRecord> profiles;
  std::vector<sam2_chain::MlDriftSigOpProfile> op_profiles;
  absl::flat_hash_map<std::string, int> op_profile_runs;
  int next_model_id = 1;
  absl::flat_hash_map<std::string, LiteRtModel> pending_models;
  // Deferred per-frame WebGPU command buffers batched into one queue.Submit().
  std::vector<wgpu::CommandBuffer> pending_cbs;
  absl::flat_hash_set<WGPUBuffer> pending_referenced_buffers;
  absl::flat_hash_set<const void*> pending_signatures;
  // Reusable MAP_READ staging buffer + host scratch for batched mask readbacks.
  wgpu::Buffer read_staging;
  size_t read_staging_size = 0;
  std::vector<uint8_t> read_scratch;
  // Shared packed weight tensors across signatures in the same session so
  // prompt/track/encode share GPU weight buffers without duplicating VRAM.
  absl::flat_hash_map<std::string, ml_drift::TensorDescriptor>
      shared_weight_descs;
  absl::flat_hash_map<std::string,
                      std::unique_ptr<ml_drift::webgpu::SpatialTensor>>
      shared_weight_tensors;
  int live_gpu_buffers = 0;
  uint64_t live_gpu_bytes = 0;
};

GlobalMlDriftState& G() {
  static auto* s = new GlobalMlDriftState();
  return *s;
}

LiteRtElementType ToLiteRtElemType(litert::tensor::Type t) {
  switch (t) {
    case litert::tensor::Type::kFP32: return kLiteRtElementTypeFloat32;
    case litert::tensor::Type::kFP16: return kLiteRtElementTypeFloat16;
    case litert::tensor::Type::kI32: return kLiteRtElementTypeInt32;
    case litert::tensor::Type::kI64: return kLiteRtElementTypeInt64;
    case litert::tensor::Type::kI8: return kLiteRtElementTypeInt8;
    case litert::tensor::Type::kU8: return kLiteRtElementTypeUInt8;
    case litert::tensor::Type::kBOOL: return kLiteRtElementTypeBool;
    case litert::tensor::Type::kI16: return kLiteRtElementTypeInt16;
    default: return kLiteRtElementTypeFloat32;
  }
}

size_t ElementBytes(LiteRtElementType t) {
  switch (t) {
    case kLiteRtElementTypeFloat16:
    case kLiteRtElementTypeInt16:
      return 2;
    case kLiteRtElementTypeBool:
    case kLiteRtElementTypeInt8:
    case kLiteRtElementTypeUInt8:
      return 1;
    case kLiteRtElementTypeInt64:
      return 8;
    default:
      return 4;
  }
}

size_t TensorBytes(const LiteRtRankedTensorType& t) {
  size_t n = ElementBytes(t.element_type);
  for (unsigned i = 0; i < t.layout.rank; ++i) n *= t.layout.dimensions[i];
  return n;
}

absl::StatusOr<ml_drift::TensorDescriptor> CanonicalDescriptor(
    const LiteRtRankedTensorType& t, bool fp16) {
  std::vector<int> dims(t.layout.rank);
  for (unsigned i = 0; i < t.layout.rank; ++i) {
    dims[i] = t.layout.dimensions[i];
  }
  auto bhwc = litert::tensor::ShapeToBHWC(dims);
  if (!bhwc.ok()) return bhwc.status();
  ml_drift::DataType dt =
      (t.element_type == kLiteRtElementTypeInt32)
          ? ml_drift::DataType::kInt32
          : (fp16 ? ml_drift::DataType::kFloat16 : ml_drift::DataType::kFloat32);
  ml_drift::Layout layout =
      bhwc->b == 1 ? ml_drift::Layout::kHWC : ml_drift::Layout::kBHWC;
  ml_drift::TensorDescriptor desc(
      dt, ml_drift::TensorStorageType::kBuffer, layout,
      ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
  desc.SetBHWCShape(*bhwc);
  return desc;
}

LiteRtStatus Fail(const std::string& what) {
  std::fprintf(stderr, "[mldrift-webgpu] %s\n", what.c_str());
  return kLiteRtStatusErrorRuntimeFailure;
}

// Browser-safe per-op WebGPU timestamp collector using JSPI mapAsync (never
// calls dawn Instance::Wait which cannot spin on browser main thread).
class JsTimestampMetricsCollector
    : public ml_drift::webgpu::InternalMetricsCollector {
 public:
  explicit JsTimestampMetricsCollector(const ml_drift::webgpu::Environment* env)
      : env_(env) {}

  std::string GetExtension() override { return "timestamp-query"; }
  void SetEnvironment(const ml_drift::webgpu::Environment* env) override {
    env_ = env;
  }
  bool IsSingleCommandBuffer() override { return false; }

  absl::Status Init(const std::vector<std::string>& op_names) override {
    op_names_ = op_names;
    const uint32_t n = static_cast<uint32_t>(op_names_.size());
    if (n == 0) return absl::OkStatus();
    const uint32_t qcount = 2u * n;
    wgpu::QuerySetDescriptor qd{};
    qd.type = wgpu::QueryType::Timestamp;
    qd.count = qcount;
    query_set_ = env_->device().CreateQuerySet(&qd);

    const uint64_t bytes = static_cast<uint64_t>(qcount) * sizeof(uint64_t);
    wgpu::BufferDescriptor rbd{};
    rbd.size = bytes;
    rbd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
    resolve_buf_ = env_->device().CreateBuffer(&rbd);

    wgpu::BufferDescriptor mbd{};
    mbd.size = bytes;
    mbd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    read_buf_ = env_->device().CreateBuffer(&mbd);

    ts_writes_.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
      ts_writes_[i] = {
          .querySet = query_set_,
          .beginningOfPassWriteIndex = 2u * i,
          .endOfPassWriteIndex = 2u * i + 1u,
      };
    }
    return absl::OkStatus();
  }

  wgpu::ComputePassDescriptor GetComputePassDescriptor(
      std::optional<uint32_t> pos) override {
    wgpu::ComputePassDescriptor desc{};
    if (pos.has_value() && *pos < ts_writes_.size()) {
      desc.timestampWrites = &ts_writes_[*pos];
    }
    return desc;
  }

  void ResolveQueries(const wgpu::CommandEncoder* encoder) override {
    if (op_names_.empty()) return;
    const uint32_t qcount = static_cast<uint32_t>(2 * op_names_.size());
    encoder->ResolveQuerySet(query_set_, 0, qcount, resolve_buf_, 0);
    encoder->CopyBufferToBuffer(resolve_buf_, 0, read_buf_, 0,
                                static_cast<uint64_t>(qcount) * sizeof(uint64_t));
  }

  absl::Status WaitQueriesReadBack() override {
    const size_t n = op_names_.size();
    durations_.assign(n, absl::ZeroDuration());
    if (n == 0) return absl::OkStatus();
    std::vector<uint64_t> ts(2 * n, 0);
    mld_read_staging_js(read_buf_.Get(),
                        static_cast<uint32_t>(ts.size() * sizeof(uint64_t)),
                        ts.data());
    uint64_t total_ns = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint64_t dt = ts[2 * i + 1] >= ts[2 * i]
                              ? (ts[2 * i + 1] - ts[2 * i])
                              : 0ULL;
      durations_[i] = absl::Nanoseconds(dt);
      total_ns += dt;
    }
    total_ = absl::Nanoseconds(total_ns);
    if (query_set_) query_set_.Destroy();
    if (resolve_buf_) resolve_buf_.Destroy();
    if (read_buf_) read_buf_.Destroy();
    return absl::OkStatus();
  }

  absl::Duration GetTotalInferenceTime() override { return total_; }
  std::vector<absl::Duration> GetPerOperationProfiling() override {
    return durations_;
  }
  const std::vector<std::string>& op_names() const { return op_names_; }

 private:
  const ml_drift::webgpu::Environment* env_ = nullptr;
  std::vector<std::string> op_names_;
  wgpu::QuerySet query_set_;
  wgpu::Buffer resolve_buf_;
  wgpu::Buffer read_buf_;
  std::vector<wgpu::PassTimestampWrites> ts_writes_;
  std::vector<absl::Duration> durations_;
  absl::Duration total_ = absl::ZeroDuration();
};

}  // namespace

// ---------------------------------------------------------------- LiteRT C++ objects
class LiteRtEnvironmentT {};
class LiteRtEnvironmentOptionsT {};
// LiteRtOptionsT is already defined in litert/core/options.h.

class LiteRtTensorT {
 public:
  std::string name;
  uint32_t index = 0;
  LiteRtRankedTensorType type{};
  ml_drift::TensorDescriptor mld_desc;
};

class LiteRtSubgraphT {};

class LiteRtSignatureT {
 public:
  std::string key;
  std::vector<std::string> input_names, output_names;
  std::vector<LiteRtTensorT*> inputs, outputs;
  std::vector<std::optional<ml_drift::ValueId>> in_ids;
  std::vector<ml_drift::ValueId> out_ids;
  ml_drift::CreateGpuModelInfo create_info;
  ml_drift::GpuModel gpu_model;
  // Maps external_immutable_tensors ValueId -> canonical weight name so
  // HoistConstantNodes can deduplicate converted weights across signatures.
  absl::flat_hash_map<ml_drift::ValueId, std::string> immutable_names;
  bool compiled = false;
  std::unique_ptr<ml_drift::webgpu::InferenceContext> ctx;
  // Outputs of constant-only nodes (e.g. `weights_convert_float16_to_float16`)
  // hoisted and executed ONCE on GPU at compile time instead of every frame.
  std::vector<std::unique_ptr<ml_drift::webgpu::SpatialTensor>>
      precomputed_const_tensors;

  ~LiteRtSignatureT() {
    for (const auto& t : precomputed_const_tensors) {
      if (t) {
        --G().live_gpu_buffers;
        G().live_gpu_bytes -= t->GetMemorySizeInBytes();
      }
    }
  }

  absl::Status HoistConstantNodes() {
    absl::flat_hash_set<ml_drift::ValueId> graph_outs;
    for (const auto& p : gpu_model.output_ids_and_refs) {
      graph_outs.insert(p.first);
    }
    for (ml_drift::ValueId id : out_ids) graph_outs.insert(id);

    absl::flat_hash_set<ml_drift::ValueId> const_ids;
    for (const auto& [id, _] : gpu_model.const_tensors) const_ids.insert(id);
    for (const auto& [id, _] : create_info.external_immutable_tensors) {
      const_ids.insert(id);
    }

    std::vector<bool> hoisted(gpu_model.nodes.size(), false);
    size_t hoisted_count = 0;
    for (size_t i = 0; i < gpu_model.nodes.size(); ++i) {
      const auto& node = gpu_model.nodes[i];
      if (!node.gpu_operation || node.inputs.empty() || node.outputs.empty()) {
        continue;
      }
      bool all_const_in = true;
      for (ml_drift::ValueId id : node.inputs) {
        if (!const_ids.contains(id) ||
            create_info.external_mutable_tensors.contains(id)) {
          all_const_in = false;
          break;
        }
      }
      if (!all_const_in) continue;
      bool safe_out = true;
      for (ml_drift::ValueId id : node.outputs) {
        if (graph_outs.contains(id) ||
            create_info.external_mutable_tensors.contains(id)) {
          safe_out = false;
          break;
        }
      }
      if (!safe_out) continue;
      hoisted[i] = true;
      ++hoisted_count;
      for (ml_drift::ValueId id : node.outputs) const_ids.insert(id);
    }
    if (hoisted_count == 0) return absl::OkStatus();

    // Find which hoisted outputs are consumed by remaining runtime nodes.
    absl::flat_hash_set<ml_drift::ValueId> runtime_inputs;
    for (size_t i = 0; i < gpu_model.nodes.size(); ++i) {
      if (hoisted[i]) continue;
      for (ml_drift::ValueId id : gpu_model.nodes[i].inputs) {
        runtime_inputs.insert(id);
      }
    }

    ml_drift::GpuModel pre_model;
    ml_drift::CreateGpuModelInfo pre_info;
    pre_info.precision = create_info.precision;
    pre_info.storage_type = create_info.storage_type;
    pre_info.hints = create_info.hints;

    std::vector<std::pair<ml_drift::ValueId, ml_drift::webgpu::SpatialTensor*>>
        hoisted_out_ptrs;
    absl::flat_hash_set<ml_drift::ValueId> pre_tensor_ids;
    std::vector<ml_drift::GpuNode> remaining_nodes;
    remaining_nodes.reserve(gpu_model.nodes.size() - hoisted_count);

    for (size_t i = 0; i < gpu_model.nodes.size(); ++i) {
      if (!hoisted[i]) {
        remaining_nodes.push_back(std::move(gpu_model.nodes[i]));
        continue;
      }
      auto& node = gpu_model.nodes[i];
      for (ml_drift::ValueId id : node.inputs) pre_tensor_ids.insert(id);
      for (ml_drift::ValueId id : node.outputs) {
        pre_tensor_ids.insert(id);
        if (runtime_inputs.contains(id) &&
            !pre_info.external_mutable_tensors.contains(id)) {
          auto td_it = gpu_model.tensors.find(id);
          if (td_it == gpu_model.tensors.end()) {
            return absl::InternalError("HoistConstantNodes: missing out desc");
          }
          auto dst_t = std::make_unique<ml_drift::webgpu::SpatialTensor>();
          if (auto st = dst_t->CreateFromDescriptor(G().env->device(),
                                                    td_it->second);
              !st.ok()) {
            return st;
          }
          ++G().live_gpu_buffers;
          G().live_gpu_bytes += dst_t->GetMemorySizeInBytes();
          auto* raw = dst_t.get();
          precomputed_const_tensors.push_back(std::move(dst_t));
          hoisted_out_ptrs.emplace_back(id, raw);
          pre_info.external_mutable_tensors[id] = td_it->second;
          pre_model.output_ids_and_refs.push_back({id, -1});
        }
      }
      pre_model.nodes.push_back(std::move(node));
    }

    for (ml_drift::ValueId id : pre_tensor_ids) {
      if (auto it = gpu_model.tensors.find(id); it != gpu_model.tensors.end()) {
        pre_model.tensors[id] = it->second;
      }
      if (auto it = create_info.external_immutable_tensors.find(id);
          it != create_info.external_immutable_tensors.end()) {
        pre_info.external_immutable_tensors[id] = it->second;
      } else if (auto it = gpu_model.const_tensors.find(id);
                 it != gpu_model.const_tensors.end()) {
        pre_model.const_tensors[id] = it->second;
      }
    }

    if (!hoisted_out_ptrs.empty()) {
      ml_drift::webgpu::InferenceContext pre_ctx;
      if (auto st = pre_ctx.InitFromGpuModel(*G().env, pre_info, &pre_model);
          !st.ok()) {
        return st;
      }
      for (const auto& [out_id, ptr] : hoisted_out_ptrs) {
        if (auto st = pre_ctx.SetTensor(out_id, ptr); !st.ok()) return st;
      }
      auto cbs = pre_ctx.CreateCommandBuffers(*G().env, 1024);
      if (!cbs.ok()) return cbs.status();
      if (!cbs->empty()) {
        G().env->queue().Submit(cbs->size(), cbs->data());
        // Wait before `pre_ctx` destructs any temporary const/intermediate bufs.
        sam2_chain::MlDriftWaitQueueDone();
      }
      for (const auto& [out_id, ptr] : hoisted_out_ptrs) {
        create_info.external_immutable_tensors[out_id] = ptr;
      }
    }

    const size_t before = gpu_model.nodes.size();
    gpu_model.nodes = std::move(remaining_nodes);

    // Prune constant tensors that were only consumed by hoisted nodes.
    absl::flat_hash_set<ml_drift::ValueId> used_ids;
    for (const auto& node : gpu_model.nodes) {
      for (ml_drift::ValueId id : node.inputs) used_ids.insert(id);
      for (ml_drift::ValueId id : node.outputs) used_ids.insert(id);
    }
    for (auto it = gpu_model.const_tensors.begin();
         it != gpu_model.const_tensors.end();) {
      if (!used_ids.contains(it->first)) {
        gpu_model.const_tensors.erase(it++);
      } else {
        ++it;
      }
    }
    for (auto it = create_info.external_immutable_tensors.begin();
         it != create_info.external_immutable_tensors.end();) {
      if (!used_ids.contains(it->first)) {
        create_info.external_immutable_tensors.erase(it++);
      } else {
        ++it;
      }
    }
    std::fprintf(stderr,
                 "[mldrift-webgpu] hoisted %zu const nodes in %s (%zu -> %zu nodes)\n",
                 hoisted_count, key.c_str(), before, gpu_model.nodes.size());
    return absl::OkStatus();
  }

  absl::Status EnsureCompiled() {
    if (compiled) return absl::OkStatus();
    if (!G().env) return absl::FailedPreconditionError("WebGPU env not initialized");
    if (auto st = HoistConstantNodes(); !st.ok()) return st;
    ctx = std::make_unique<ml_drift::webgpu::InferenceContext>();
    auto st = ctx->InitFromGpuModel(*G().env, create_info, &gpu_model);
    if (!st.ok()) {
      ctx.reset();
      return st;
    }
    // Free CPU-side GpuModel after WGSL pipelines & GPU weights are built.
    gpu_model = ml_drift::GpuModel{};
    compiled = true;
    return absl::OkStatus();
  }
};

class LiteRtModelT {
 public:
  std::vector<std::unique_ptr<LiteRtTensorT>> tensors;
  std::vector<std::unique_ptr<LiteRtSignatureT>> signatures;
};

class LiteRtCompiledModelT {
 public:
  LiteRtModelT* model = nullptr;
};

class LiteRtTensorBufferRequirementsT {
 public:
  std::vector<LiteRtTensorBufferType> types;
  size_t size = 0;
  std::vector<uint32_t> strides;
  size_t alignment = 64;
};

class LiteRtTensorBufferT {
 public:
  int refs = 1;
  LiteRtTensorBufferType type = kLiteRtTensorBufferTypeHostMemory;
  LiteRtRankedTensorType tensor_type{};
  size_t size = 0;
  std::unique_ptr<ml_drift::webgpu::SpatialTensor> gpu;
  void* host = nullptr;
  bool owns_host = false;
  LiteRtHostMemoryDeallocator deallocator = nullptr;
  LiteRtTensorBufferLockMode lock_mode = kLiteRtTensorBufferLockModeRead;
};

namespace {

bool IsWebGpu(LiteRtTensorBufferType t) {
  return t == kLiteRtTensorBufferTypeWebGpuBuffer ||
         t == kLiteRtTensorBufferTypeWebGpuBufferPacked;
}

LiteRtTensorBufferRequirementsT* GpuRequirements(const LiteRtTensorT* t) {
  auto* r = new LiteRtTensorBufferRequirementsT();
  r->types = {kLiteRtTensorBufferTypeWebGpuBuffer};
  r->size = TensorBytes(t->type);
  return r;
}

void FreeBuffer(LiteRtTensorBufferT* b) {
  if (b->gpu) {
    if (G().pending_referenced_buffers.contains(
            b->gpu->GetBufferHandle().Get())) {
      sam2_chain::MlDriftFlush();
    }
    --G().live_gpu_buffers;
    G().live_gpu_bytes -= b->gpu->GetMemorySizeInBytes();
    b->gpu.reset();
  }
  if (b->host) {
    if (b->deallocator) {
      b->deallocator(b->host);
    } else if (b->owns_host) {
      std::free(b->host);
    }
  }
  delete b;
}

template <typename R>
R StubResult(const char* name) {
  std::fprintf(stderr, "[mldrift-webgpu] unsupported runtime call: %s\n", name);
  if constexpr (std::is_same_v<R, LiteRtStatus>) {
    return kLiteRtStatusErrorUnsupported;
  } else if constexpr (!std::is_void_v<R>) {
    return R{};
  }
}
template <typename F>
struct ReturnOf;
template <typename R, typename... A>
struct ReturnOf<R (*)(A...)> {
  using type = R;
};

LiteRtRuntimeCApiStruct MakeTable() {
  LiteRtRuntimeCApiStruct t{};
#define LITERT_STUB(field)                                             \
  t.field = [](auto...) ->                                             \
      typename ReturnOf<decltype(LiteRtRuntimeCApiStruct::field)>::type { \
        return StubResult<typename ReturnOf<                           \
            decltype(LiteRtRuntimeCApiStruct::field)>::type>(#field);  \
      };
#define LITERT_STUB_VARIADIC(field) t.field = nullptr;
#include "runtime_stubs.inc"
#undef LITERT_STUB
#undef LITERT_STUB_VARIADIC

  // ---- environment
  t.litert_create_environment = [](int, const LiteRtEnvOption*,
                                   LiteRtEnvironment* env) {
    *env = new LiteRtEnvironmentT();
    return kLiteRtStatusOk;
  };
  t.litert_destroy_environment = [](LiteRtEnvironment env) { delete env; };
  t.litert_get_environment_options = [](LiteRtEnvironment,
                                        LiteRtEnvironmentOptions* o) {
    static LiteRtEnvironmentOptionsT options;
    *o = &options;
    return kLiteRtStatusOk;
  };
  t.litert_get_environment_options_value =
      [](LiteRtEnvironmentOptions, LiteRtEnvOptionTag, LiteRtAny*) {
        return kLiteRtStatusErrorNotFound;
      };
  t.litert_environment_supports_fp16 = [](LiteRtEnvironment, bool* s) {
    *s = G().env ? G().env->GetInfo().webgpu_info.supports_fp16 : false;
    return kLiteRtStatusOk;
  };
  t.litert_environment_has_gpu_environment = [](LiteRtEnvironment, bool* h) {
    *h = G().env != nullptr;
  };
  for (auto* f : {&t.litert_environment_supports_cl_gl_interop,
                  &t.litert_environment_supports_ahwb_cl_interop,
                  &t.litert_environment_supports_ahwb_gl_interop}) {
    *f = [](LiteRtEnvironment, bool* s) {
      *s = false;
      return kLiteRtStatusOk;
    };
  }
  t.litert_get_num_accelerators = [](LiteRtEnvironment, LiteRtParamIndex* n) {
    *n = 1;
    return kLiteRtStatusOk;
  };

  // ---- options
  t.litert_create_options = [](LiteRtOptions* o) {
    *o = new LiteRtOptionsT();
    (*o)->hardware_accelerators = kLiteRtHwAcceleratorGpu;
    return kLiteRtStatusOk;
  };
  t.litert_destroy_options = [](LiteRtOptions o) { delete o; };
  t.litert_set_options_hardware_accelerators =
      [](LiteRtOptions o, LiteRtHwAcceleratorSet a) {
        o->hardware_accelerators = a;
        return kLiteRtStatusOk;
      };
  t.litert_get_options_hardware_accelerators =
      [](LiteRtOptions o, LiteRtHwAcceleratorSet* a) {
        *a = o->hardware_accelerators;
        return kLiteRtStatusOk;
      };
  t.litert_get_opaque_options = [](LiteRtOptions, LiteRtOpaqueOptions* o) {
    *o = nullptr;
    return kLiteRtStatusOk;
  };

  // ---- model (in-memory registry keyed by "mldrift://...")
  t.litert_create_model_from_file = [](LiteRtEnvironment, const char* path,
                                       LiteRtModel* model) {
    auto it = G().pending_models.find(path);
    if (it == G().pending_models.end()) {
      return Fail(absl::StrCat("unknown direct ML Drift model token: ", path));
    }
    *model = it->second;
    G().pending_models.erase(it);
    return kLiteRtStatusOk;
  };
  t.litert_destroy_model = [](LiteRtModel m) { delete m; };
  t.litert_get_num_model_signatures = [](LiteRtModel m, LiteRtParamIndex* n) {
    *n = m->signatures.size();
    return kLiteRtStatusOk;
  };
  t.litert_get_model_signature = [](LiteRtModel m, LiteRtParamIndex i,
                                    LiteRtSignature* s) {
    if (i >= m->signatures.size()) return kLiteRtStatusErrorIndexOOB;
    *s = m->signatures[i].get();
    return kLiteRtStatusOk;
  };
  t.litert_get_num_model_subgraphs = [](LiteRtModel m, LiteRtParamIndex* n) {
    *n = m->signatures.size();
    return kLiteRtStatusOk;
  };
  t.litert_get_main_model_subgraph_index = [](LiteRtModel,
                                              LiteRtParamIndex* i) {
    *i = 0;
    return kLiteRtStatusOk;
  };
  t.litert_get_signature_key = [](LiteRtSignature s, const char** key) {
    *key = s->key.c_str();
    return kLiteRtStatusOk;
  };
  t.litert_get_num_signature_inputs = [](LiteRtSignature s,
                                         LiteRtParamIndex* n) {
    *n = s->inputs.size();
    return kLiteRtStatusOk;
  };
  t.litert_get_num_signature_outputs = [](LiteRtSignature s,
                                          LiteRtParamIndex* n) {
    *n = s->outputs.size();
    return kLiteRtStatusOk;
  };
  t.litert_get_signature_input_name = [](LiteRtSignature s, LiteRtParamIndex i,
                                         const char** name) {
    if (i >= s->input_names.size()) return kLiteRtStatusErrorIndexOOB;
    *name = s->input_names[i].c_str();
    return kLiteRtStatusOk;
  };
  t.litert_get_signature_output_name = [](LiteRtSignature s, LiteRtParamIndex i,
                                          const char** name) {
    if (i >= s->output_names.size()) return kLiteRtStatusErrorIndexOOB;
    *name = s->output_names[i].c_str();
    return kLiteRtStatusOk;
  };
  t.litert_get_signature_input_tensor_by_index =
      [](LiteRtSignature s, LiteRtParamIndex i, LiteRtTensor* tensor) {
        if (i >= s->inputs.size()) return kLiteRtStatusErrorIndexOOB;
        *tensor = s->inputs[i];
        return kLiteRtStatusOk;
      };
  t.litert_get_signature_output_tensor_by_index =
      [](LiteRtSignature s, LiteRtParamIndex i, LiteRtTensor* tensor) {
        if (i >= s->outputs.size()) return kLiteRtStatusErrorIndexOOB;
        *tensor = s->outputs[i];
        return kLiteRtStatusOk;
      };
  t.litert_get_tensor_name = [](LiteRtTensor tensor, const char** name) {
    *name = tensor->name.c_str();
    return kLiteRtStatusOk;
  };
  t.litert_get_tensor_index = [](LiteRtTensor tensor, uint32_t* index) {
    *index = tensor->index;
    return kLiteRtStatusOk;
  };
  t.litert_get_quantization_type_id = [](LiteRtTensor,
                                         LiteRtQuantizationTypeId* id) {
    *id = kLiteRtQuantizationNone;
    return kLiteRtStatusOk;
  };
  t.litert_get_tensor_type_id = [](LiteRtTensor, LiteRtTensorTypeId* id) {
    *id = kLiteRtRankedTensorType;
    return kLiteRtStatusOk;
  };
  t.litert_get_ranked_tensor_type = [](LiteRtTensor tensor,
                                       LiteRtRankedTensorType* type) {
    *type = tensor->type;
    return kLiteRtStatusOk;
  };

  // ---- compiled model
  t.litert_create_compiled_model = [](LiteRtEnvironment, LiteRtModel model,
                                      LiteRtOptions,
                                      LiteRtCompiledModel* compiled) {
    auto* c = new LiteRtCompiledModelT();
    c->model = model;
    *compiled = c;
    return kLiteRtStatusOk;
  };
  t.litert_destroy_compiled_model = [](LiteRtCompiledModel c) { delete c; };
  t.litert_compiled_model_is_fully_accelerated = [](LiteRtCompiledModel,
                                                    bool* full) {
    *full = true;
    return kLiteRtStatusOk;
  };
  t.litert_get_compiled_model_input_buffer_requirements =
      [](LiteRtCompiledModel c, LiteRtParamIndex sig, LiteRtParamIndex i,
         LiteRtTensorBufferRequirements* r) {
        const auto& s = *c->model->signatures.at(sig);
        if (i >= s.inputs.size()) return kLiteRtStatusErrorIndexOOB;
        *r = GpuRequirements(s.inputs[i]);
        return kLiteRtStatusOk;
      };
  t.litert_get_compiled_model_output_buffer_requirements =
      [](LiteRtCompiledModel c, LiteRtParamIndex sig, LiteRtParamIndex i,
         LiteRtTensorBufferRequirements* r) {
        const auto& s = *c->model->signatures.at(sig);
        if (i >= s.outputs.size()) return kLiteRtStatusErrorIndexOOB;
        *r = GpuRequirements(s.outputs[i]);
        return kLiteRtStatusOk;
      };
  t.litert_run_compiled_model = [](LiteRtCompiledModel c, LiteRtParamIndex sig,
                                   size_t n_in, LiteRtTensorBuffer* ins,
                                   size_t n_out, LiteRtTensorBuffer* outs) {
    auto& s = *c->model->signatures.at(sig);
    if (n_in != s.inputs.size() || n_out != s.outputs.size()) {
      return Fail("run: buffer count mismatch");
    }
    if (auto st = s.EnsureCompiled(); !st.ok()) {
      return Fail(absl::StrCat("compile ", s.key, ": ", st.message()));
    }
    const bool prof = !G().profile_mode.empty();
    const bool prof_gpu = (G().profile_mode == "gpu");
    const bool prof_ops = (G().profile_mode == "ops");
    bool capture_ops = false;
    if (prof_ops &&
        G().env->device().HasFeature(wgpu::FeatureName::TimestampQuery)) {
      const int run_idx = ++G().op_profile_runs[s.key];
      // Capture on the 3rd steady-state run so pipelines/caches are warm.
      capture_ops = (run_idx == 3);
    }
    if (prof_gpu || capture_ops) {
      sam2_chain::MlDriftWaitQueueDone();
    } else if (G().pending_signatures.contains(&s)) {
      // Same signature executing twice in one batch: flush first so any updated
      // uniform scalars on `s.ctx` don't race with the earlier command buffer.
      sam2_chain::MlDriftFlush();
    }
    const double t0 = prof ? mld_now_ms() : 0.0;

    for (size_t i = 0; i < n_in; ++i) {
      if (!s.in_ids[i].has_value()) continue;
      if (!ins[i] || !ins[i]->gpu) {
        return Fail(absl::StrCat("run ", s.key, ": missing GPU input ",
                                 s.input_names[i]));
      }
      if (auto st = s.ctx->SetTensor(*s.in_ids[i], ins[i]->gpu.get());
          !st.ok()) {
        return Fail(absl::StrCat("SetTensor in ", s.key, ".", s.input_names[i],
                                 ": ", st.message()));
      }
    }
    for (size_t i = 0; i < n_out; ++i) {
      if (!outs[i] || !outs[i]->gpu) {
        return Fail(absl::StrCat("run ", s.key, ": missing GPU output ",
                                 s.output_names[i]));
      }
      if (auto st = s.ctx->SetTensor(s.out_ids[i], outs[i]->gpu.get());
          !st.ok()) {
        return Fail(absl::StrCat("SetTensor out ", s.key, ".",
                                 s.output_names[i], ": ", st.message()));
      }
    }

    if (capture_ops) {
      JsTimestampMetricsCollector collector(G().env.get());
      if (auto st = s.ctx->ProfilingAddToQueue(*G().env, &collector);
          !st.ok()) {
        return Fail(absl::StrCat("ProfilingAddToQueue ", s.key, ": ",
                                 st.message()));
      }
      if (auto st = collector.WaitQueriesReadBack(); !st.ok()) {
        return Fail(absl::StrCat("WaitQueriesReadBack ", s.key, ": ",
                                 st.message()));
      }
      const auto& names = collector.op_names();
      const auto durs = collector.GetPerOperationProfiling();
      sam2_chain::MlDriftSigOpProfile sig_prof;
      sig_prof.sig = s.key;
      sig_prof.total_ms =
          absl::ToDoubleMilliseconds(collector.GetTotalInferenceTime());
      absl::flat_hash_map<std::string, std::pair<int, double>> by_name;
      std::vector<sam2_chain::MlDriftNodeTiming> nodes;
      nodes.reserve(names.size());
      for (size_t i = 0; i < names.size() && i < durs.size(); ++i) {
        const double ms = absl::ToDoubleMilliseconds(durs[i]);
        auto& agg = by_name[names[i]];
        agg.first += 1;
        agg.second += ms;
        nodes.push_back({static_cast<int>(i), names[i], ms});
      }
      for (const auto& [name, cnt_ms] : by_name) {
        sig_prof.by_op.push_back({name, cnt_ms.first, cnt_ms.second});
      }
      std::sort(sig_prof.by_op.begin(), sig_prof.by_op.end(),
                [](const auto& a, const auto& b) { return a.ms > b.ms; });
      std::sort(nodes.begin(), nodes.end(),
                [](const auto& a, const auto& b) { return a.ms > b.ms; });
      if (nodes.size() > 25) nodes.resize(25);
      sig_prof.top_nodes = std::move(nodes);
      G().op_profiles.push_back(std::move(sig_prof));
      return kLiteRtStatusOk;
    }

    // Batch all compute nodes into 1 CommandBuffer on Apple GPUs (avoids
    // 13x queue.submit() splits on 769-node trackb7_1).
    const int nodes_per_enc = G().env->GetInfo().IsApple() ? 1024 : 64;
    auto cbs = s.ctx->CreateCommandBuffers(*G().env, nodes_per_enc);
    if (!cbs.ok()) {
      return Fail(absl::StrCat("CreateCommandBuffers ", s.key, ": ",
                               cbs.status().message()));
    }
    if (!cbs->empty()) {
      if (prof_gpu) {
        G().env->queue().Submit(cbs->size(), cbs->data());
      } else {
        G().pending_signatures.insert(&s);
        for (size_t i = 0; i < n_in; ++i) {
          if (s.in_ids[i].has_value() && ins[i] && ins[i]->gpu) {
            G().pending_referenced_buffers.insert(
                ins[i]->gpu->GetBufferHandle().Get());
          }
        }
        for (size_t i = 0; i < n_out; ++i) {
          if (outs[i] && outs[i]->gpu) {
            G().pending_referenced_buffers.insert(
                outs[i]->gpu->GetBufferHandle().Get());
          }
        }
        for (auto& cb : *cbs) {
          G().pending_cbs.push_back(std::move(cb));
        }
      }
    }

    if (prof && !prof_ops) {
      const double t1 = mld_now_ms();
      double gpu_ms = -1.0;
      if (prof_gpu) {
        sam2_chain::MlDriftWaitQueueDone();
        gpu_ms = mld_now_ms() - t0;
      }
      G().profiles.push_back({s.key, t1 - t0, gpu_ms});
    }
    return kLiteRtStatusOk;
  };

  // ---- buffer requirements
  t.litert_create_tensor_buffer_requirements_with_alignment =
      [](int n, const LiteRtTensorBufferType* types, size_t size, int n_strides,
         const uint32_t* strides, size_t alignment,
         LiteRtTensorBufferRequirements* r) {
        auto* req = new LiteRtTensorBufferRequirementsT();
        req->types.assign(types, types + n);
        req->size = size;
        if (strides) req->strides.assign(strides, strides + n_strides);
        req->alignment = alignment;
        *r = req;
        return kLiteRtStatusOk;
      };
  t.litert_create_tensor_buffer_requirements =
      [](int n, const LiteRtTensorBufferType* types, size_t size, int n_strides,
         const uint32_t* strides, LiteRtTensorBufferRequirements* r) {
        auto* req = new LiteRtTensorBufferRequirementsT();
        req->types.assign(types, types + n);
        req->size = size;
        if (strides) req->strides.assign(strides, strides + n_strides);
        req->alignment = 64;
        *r = req;
        return kLiteRtStatusOk;
      };
  t.litert_get_num_tensor_buffer_requirements_supported_buffer_types =
      [](LiteRtTensorBufferRequirements r, int* n) {
        *n = static_cast<int>(r->types.size());
        return kLiteRtStatusOk;
      };
  t.litert_get_tensor_buffer_requirements_supported_tensor_buffer_type =
      [](LiteRtTensorBufferRequirements r, int i,
         LiteRtTensorBufferType* type) {
        if (i < 0 || i >= static_cast<int>(r->types.size())) {
          return kLiteRtStatusErrorIndexOOB;
        }
        *type = r->types[i];
        return kLiteRtStatusOk;
      };
  t.litert_get_tensor_buffer_requirements_buffer_size =
      [](LiteRtTensorBufferRequirements r, size_t* size) {
        *size = r->size;
        return kLiteRtStatusOk;
      };
  t.litert_get_tensor_buffer_requirements_strides =
      [](LiteRtTensorBufferRequirements r, int* n, const uint32_t** strides) {
        *n = static_cast<int>(r->strides.size());
        *strides = r->strides.data();
        return kLiteRtStatusOk;
      };
  t.litert_get_tensor_buffer_requirements_alignment =
      [](LiteRtTensorBufferRequirements r, size_t* alignment) {
        *alignment = r->alignment;
        return kLiteRtStatusOk;
      };
  t.litert_destroy_tensor_buffer_requirements =
      [](LiteRtTensorBufferRequirements r) { delete r; };

  // ---- tensor buffers
  t.litert_create_managed_tensor_buffer =
      [](LiteRtEnvironment, LiteRtTensorBufferType type,
         const LiteRtRankedTensorType* tensor_type, size_t size,
         LiteRtTensorBuffer* out) {
        auto* b = new LiteRtTensorBufferT();
        b->tensor_type = *tensor_type;
        b->size = size ? size : TensorBytes(*tensor_type);
        if (IsWebGpu(type)) {
          if (!G().env) {
            delete b;
            return Fail("WebGPU env not initialized");
          }
          auto desc = CanonicalDescriptor(*tensor_type, G().fp16);
          if (!desc.ok()) {
            delete b;
            return Fail(std::string(desc.status().message()));
          }
          auto st_tensor = std::make_unique<ml_drift::webgpu::SpatialTensor>();
          if (auto st = st_tensor->CreateFromDescriptor(G().env->device(),
                                                        *desc);
              !st.ok()) {
            delete b;
            return Fail(absl::StrCat("CreateFromDescriptor: ", st.message()));
          }
          b->type = kLiteRtTensorBufferTypeWebGpuBuffer;
          ++G().live_gpu_buffers;
          G().live_gpu_bytes += st_tensor->GetMemorySizeInBytes();
          b->gpu = std::move(st_tensor);
        } else if (type == kLiteRtTensorBufferTypeHostMemory) {
          b->type = type;
          b->host = std::calloc(1, b->size);
          b->owns_host = true;
        } else {
          delete b;
          return Fail("unsupported tensor buffer type");
        }
        *out = b;
        return kLiteRtStatusOk;
      };
  t.litert_create_managed_tensor_buffer_from_requirements =
      [](LiteRtEnvironment env, const LiteRtRankedTensorType* tensor_type,
         LiteRtTensorBufferRequirements r, LiteRtTensorBuffer* out) {
        const LiteRtTensorBufferType type =
            r->types.empty() ? kLiteRtTensorBufferTypeWebGpuBuffer
                             : r->types[0];
        return GetLiteRtRuntimeBuiltin()->litert_create_managed_tensor_buffer(
            env, type, tensor_type, r->size, out);
      };
  t.litert_create_tensor_buffer_from_host_memory =
      [](const LiteRtRankedTensorType* tensor_type, void* addr, size_t size,
         LiteRtHostMemoryDeallocator deallocator, LiteRtTensorBuffer* out) {
        auto* b = new LiteRtTensorBufferT();
        b->type = kLiteRtTensorBufferTypeHostMemory;
        b->tensor_type = *tensor_type;
        b->size = size;
        b->host = addr;
        b->deallocator = deallocator;
        *out = b;
        return kLiteRtStatusOk;
      };
  t.litert_duplicate_tensor_buffer = [](LiteRtTensorBuffer b) {
    ++b->refs;
    return kLiteRtStatusOk;
  };
  t.litert_destroy_tensor_buffer = [](LiteRtTensorBuffer b) {
    if (--b->refs == 0) FreeBuffer(b);
  };
  t.litert_get_tensor_buffer_type = [](LiteRtTensorBuffer b,
                                       LiteRtTensorBufferType* type) {
    *type = b->type;
    return kLiteRtStatusOk;
  };
  t.litert_get_tensor_buffer_tensor_type = [](LiteRtTensorBuffer b,
                                              LiteRtRankedTensorType* type) {
    *type = b->tensor_type;
    return kLiteRtStatusOk;
  };
  t.litert_get_tensor_buffer_size = [](LiteRtTensorBuffer b, size_t* size) {
    *size = b->size;
    return kLiteRtStatusOk;
  };
  t.litert_get_tensor_buffer_packed_size = [](LiteRtTensorBuffer b,
                                              size_t* size) {
    *size = TensorBytes(b->tensor_type);
    return kLiteRtStatusOk;
  };
  t.litert_get_tensor_buffer_offset = [](LiteRtTensorBuffer, size_t* offset) {
    *offset = 0;
    return kLiteRtStatusOk;
  };
  t.litert_has_tensor_buffer_event = [](LiteRtTensorBuffer, bool* has) {
    *has = false;
    return kLiteRtStatusOk;
  };
  t.litert_get_tensor_buffer_host_memory = [](LiteRtTensorBuffer b,
                                              void** addr) {
    if (b->gpu) return Fail("host memory of a WebGPU buffer: lock it");
    *addr = b->host;
    return kLiteRtStatusOk;
  };
  t.litert_get_tensor_buffer_web_gpu_buffer = [](LiteRtTensorBuffer b,
                                                 HwMemoryHandle* handle) {
    if (!b || !b->gpu) return kLiteRtStatusErrorInvalidArgument;
    *handle = reinterpret_cast<HwMemoryHandle>(
        b->gpu->GetBufferHandle().Get());
    return kLiteRtStatusOk;
  };
  t.litert_lock_tensor_buffer = [](LiteRtTensorBuffer b, void** addr,
                                   LiteRtTensorBufferLockMode mode) {
    if (b->gpu) {
      const size_t packed = TensorBytes(b->tensor_type);
      if (!b->host) {
        b->host = std::malloc(packed);
        b->owns_host = true;
      }
      if (mode != kLiteRtTensorBufferLockModeWrite) {
        sam2_chain::MlDriftFlush();
        ml_drift::TensorDescriptor desc;
        if (auto st = b->gpu->ToDescriptor(G().env->device(), &desc);
            !st.ok()) {
          return Fail(absl::StrCat("ToDescriptor: ", st.message()));
        }
        if (b->tensor_type.element_type == kLiteRtElementTypeInt32) {
          desc.DownloadData(static_cast<int32_t*>(b->host));
        } else {
          desc.DownloadData(static_cast<float*>(b->host));
        }
      }
    }
    b->lock_mode = mode;
    *addr = b->host;
    return kLiteRtStatusOk;
  };
  t.litert_unlock_tensor_buffer = [](LiteRtTensorBuffer b) {
    if (b->gpu && b->lock_mode != kLiteRtTensorBufferLockModeRead) {
      if (G().pending_referenced_buffers.contains(
              b->gpu->GetBufferHandle().Get())) {
        sam2_chain::MlDriftFlush();
      }
      ml_drift::TensorDescriptor desc =
          litert::tensor::CopyDescriptorWithoutData(b->gpu->GetDescriptor());
      if (b->tensor_type.element_type == kLiteRtElementTypeInt32) {
        desc.UploadData(static_cast<const int32_t*>(b->host));
      } else {
        desc.UploadData(static_cast<const float*>(b->host));
      }
      if (auto st = b->gpu->UploadDescriptorData(G().env->queue(), desc);
          !st.ok()) {
        return Fail(absl::StrCat("UploadDescriptorData: ", st.message()));
      }
    }
    return kLiteRtStatusOk;
  };

  // ---- layouts
  t.litert_get_num_layout_elements = [](const LiteRtLayout* l, size_t* n) {
    size_t e = 1;
    for (unsigned i = 0; i < l->rank; ++i) e *= l->dimensions[i];
    *n = e;
    return kLiteRtStatusOk;
  };
  t.litert_is_same_layout = [](const LiteRtLayout* a, const LiteRtLayout* b,
                               bool* same) {
    *same = a->rank == b->rank &&
            std::memcmp(a->dimensions, b->dimensions,
                        a->rank * sizeof(int32_t)) == 0;
    return kLiteRtStatusOk;
  };
  return t;
}

}  // namespace

const LiteRtRuntimeCApiStruct* GetLiteRtRuntimeBuiltin() {
  static const LiteRtRuntimeCApiStruct table = MakeTable();
  return &table;
}

namespace sam2_chain {

absl::Status MlDriftWebGpuInit(uintptr_t raw, const std::string& vendor,
                               const std::string& architecture,
                               const std::string& device_name,
                               const std::string& description, bool fp16) {
  if (!raw) {
    return absl::FailedPreconditionError(
        "WebGPU.importJsDevice returned null WGPUDevice handle");
  }
  wgpu::Device device =
      wgpu::Device::Acquire(reinterpret_cast<WGPUDevice>(raw));
  std::string effective_device = device_name;
  if (vendor == "apple" && architecture == "metal-3" &&
      effective_device.empty()) {
    // Chrome reports architecture="metal-3" only on Apple M3/M4/M5 GPUs
    // (M1/M2 report "common-3"). Passing an M4 Pro hint avoids ML Drift's 8-CU
    // M1 fallback and selects higher-occupancy ConvGeneric block sizes.
    effective_device = "apple m4 pro";
  }
  WGPUAdapterInfo c_info = {};
  c_info.vendor = {vendor.data(), vendor.size()};
  c_info.architecture = {architecture.data(), architecture.size()};
  c_info.device = {effective_device.data(), effective_device.size()};
  c_info.description = {description.data(), description.size()};
  const auto& info = *reinterpret_cast<const wgpu::AdapterInfo*>(&c_info);

  auto env = std::make_unique<ml_drift::webgpu::Environment>();
  env->RequestExtension("shader_f16");
  env->RequestExtension("subgroups");
  if (auto st = env->Initialize(device, info); !st.ok()) return st;

  G().fp16 = fp16 && env->GetInfo().webgpu_info.supports_fp16;
  G().env = std::move(env);
  G().pending_cbs.clear();
  G().pending_referenced_buffers.clear();
  G().pending_signatures.clear();
  if (G().read_staging) {
    G().read_staging.Destroy();
    G().read_staging = nullptr;
    G().read_staging_size = 0;
  }
  G().shared_weight_descs.clear();
  G().shared_weight_tensors.clear();
  const bool has_ts =
      G().env->device().HasFeature(wgpu::FeatureName::TimestampQuery);
  std::fprintf(stderr,
               "[mldrift-webgpu] initialized: %s (fp16=%d, subgroups=%d, ts=%d, cu=%d)\n",
               G().env->GetPlatformDescription().c_str(), G().fp16 ? 1 : 0,
               G().env->GetInfo().webgpu_info.supports_subgroups ? 1 : 0,
               has_ts ? 1 : 0, G().env->GetInfo().GetComputeUnitsCount());
  return absl::OkStatus();
}

bool MlDriftWebGpuIsFp16() { return G().fp16; }

absl::StatusOr<std::shared_ptr<litert::CompiledModel>> MlDriftBuildCompiledModel(
    const std::shared_ptr<litert::Environment>& env,
    const std::function<absl::Status(const SignatureSink&)>& author,
    bool fp16, const std::vector<std::string>& eager_signatures) {
  if (!G().env) {
    return absl::FailedPreconditionError("MlDriftWebGpuInit must be called first");
  }
  const bool use_fp16 = fp16 && G().fp16;
  const ml_drift::CalculationsPrecision prec =
      use_fp16 ? ml_drift::CalculationsPrecision::kF16
               : ml_drift::CalculationsPrecision::kF32;
  const ml_drift::DataType default_float =
      use_fp16 ? ml_drift::DataType::kFloat16 : ml_drift::DataType::kFloat32;

  auto model = std::make_unique<LiteRtModelT>();

  auto make_tensor = [&](const TfTensor& t, const std::string& name,
                         uint32_t idx) -> absl::StatusOr<LiteRtTensorT*> {
    auto lt = std::make_unique<LiteRtTensorT>();
    lt->name = name;
    lt->index = idx;
    lt->type.element_type = ToLiteRtElemType(t.GetType());
    const auto& shape = t.GetShape();
    lt->type.layout.rank = static_cast<unsigned>(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
      lt->type.layout.dimensions[i] = shape[i];
    }
    auto desc = CanonicalDescriptor(lt->type, use_fp16);
    if (!desc.ok()) return desc.status();
    lt->mld_desc = *desc;
    model->tensors.push_back(std::move(lt));
    return model->tensors.back().get();
  };

  SignatureSink sink = [&](const std::string& sig_name,
                           const std::vector<TfTensor>& ins,
                           const std::vector<TfTensor>& outs) -> absl::Status {
    ml_drift::ModelHints hints;
    hints.Add(ml_drift::ModelHints::kFastTuning);
    ml_drift::GpuModelBuilder builder(
        G().env->GetInfo(), hints, prec, ml_drift::TensorStorageType::kBuffer);

    litert::tensor::MlDriftBuildContext bctx;
    bctx.gpu_model_builder = &builder;
    bctx.default_float_type = default_float;
    bctx.shared_weight_descriptors = &G().shared_weight_descs;

    std::vector<litert::tensor::TensorHandle> out_handles(outs.begin(),
                                                          outs.end());
    int sig_tmode = G().tiled_gemm_mode;
    if (sig_tmode == 4) {
      sig_tmode = (sig_name == "encode") ? 1 : 0;
    } else if (sig_tmode == 5) {
      sig_tmode = (sig_name.rfind("track", 0) == 0) ? 1 : 0;
    }
    auto mapped = litert::tensor::AppendGpuModelBuilderWebGpuTiled(
        bctx, out_handles, sig_tmode);
    if (!mapped.ok()) {
      return absl::InternalError(absl::StrCat(
          "ML Drift lower ", sig_name, ": ", mapped.status().message()));
    }

    auto sig = std::make_unique<LiteRtSignatureT>();
    sig->key = sig_name;
    sig->create_info.precision = prec;
    sig->create_info.storage_type = ml_drift::TensorStorageType::kBuffer;
    sig->create_info.hints = hints;

    std::vector<ml_drift::ValueId> graph_in_ids, graph_out_ids;
    uint32_t t_idx = 0;
    for (const auto& t : ins) {
      const std::string name(t.GetName());
      auto lt = make_tensor(t, name, t_idx++);
      if (!lt.ok()) return lt.status();
      sig->input_names.push_back(name);
      sig->inputs.push_back(*lt);
      auto it = mapped->find(t.GetRaw());
      if (it != mapped->end()) {
        const ml_drift::ValueId id = it->second.id;
        sig->in_ids.push_back(id);
        graph_in_ids.push_back(id);
        sig->create_info.external_mutable_tensors[id] = (*lt)->mld_desc;
      } else {
        sig->in_ids.push_back(std::nullopt);
      }
    }
    for (const auto& t : outs) {
      const std::string name(t.GetName());
      auto lt = make_tensor(t, name, t_idx++);
      if (!lt.ok()) return lt.status();
      sig->output_names.push_back(name);
      sig->outputs.push_back(*lt);
      auto it = mapped->find(t.GetRaw());
      if (it == mapped->end()) {
        return absl::InternalError(
            absl::StrCat("ML Drift ", sig_name, ": missing output ", name));
      }
      const ml_drift::ValueId id = it->second.id;
      sig->out_ids.push_back(id);
      graph_out_ids.push_back(id);
      sig->create_info.external_mutable_tensors[id] = (*lt)->mld_desc;
    }

    if (auto st = builder.GetGpuModel(graph_in_ids, graph_out_ids,
                                      &sig->gpu_model);
        !st.ok()) {
      return absl::InternalError(absl::StrCat("GetGpuModel ", sig_name, ": ",
                                              st.message()));
    }

    // Deduplicate named constant weight buffers across signatures via
    // external_immutable_tensors so VRAM is never duplicated per signature.
    for (const auto& [weight_name, handle] : bctx.weight_name_to_handle) {
      auto const_it = sig->gpu_model.const_tensors.find(handle.id);
      if (const_it == sig->gpu_model.const_tensors.end()) continue;
      auto wt_it = G().shared_weight_tensors.find(weight_name);
      if (wt_it == G().shared_weight_tensors.end()) {
        const ml_drift::TensorDescriptor* upload_desc = &const_it->second;
        auto sd_it = G().shared_weight_descs.find(weight_name);
        if (sd_it != G().shared_weight_descs.end() &&
            !sd_it->second.GetData().empty()) {
          upload_desc = &sd_it->second;
        }
        auto gpu_w = std::make_unique<ml_drift::webgpu::SpatialTensor>();
        if (auto st = gpu_w->CreateFromDescriptor(G().env->device(),
                                                  *upload_desc);
            !st.ok()) {
          return st;
        }
        if (sd_it != G().shared_weight_descs.end()) {
          sd_it->second =
              litert::tensor::CopyDescriptorWithoutData(sd_it->second);
        } else {
          G().shared_weight_descs.emplace(
              weight_name,
              litert::tensor::CopyDescriptorWithoutData(*upload_desc));
        }
        wt_it = G().shared_weight_tensors
                    .emplace(weight_name, std::move(gpu_w))
                    .first;
      }
      // A different shape under the same name is a different constant; it stays
      // private to this signature.
      if (auto sd_it = G().shared_weight_descs.find(weight_name);
          sd_it != G().shared_weight_descs.end() &&
          sd_it->second.GetBHWDCShape() != const_it->second.GetBHWDCShape()) {
        if (const_it->second.GetData().empty()) {
          return absl::InternalError(
              absl::StrCat("No data for constant ", weight_name));
        }
        continue;
      }
      sig->gpu_model.tensors[handle.id] =
          litert::tensor::CopyDescriptorWithoutData(const_it->second);
      sig->gpu_model.const_tensors.erase(const_it);
      sig->create_info.external_immutable_tensors[handle.id] =
          wt_it->second.get();
      sig->immutable_names[handle.id] = weight_name;
    }

    if (std::find(eager_signatures.begin(), eager_signatures.end(), sig_name) !=
        eager_signatures.end()) {
      if (auto st = sig->EnsureCompiled(); !st.ok()) return st;
    }

    model->signatures.push_back(std::move(sig));
    return absl::OkStatus();
  };

  if (auto st = author(sink); !st.ok()) return st;

  const std::string token =
      absl::StrCat("mldrift://model/", G().next_model_id++);
  G().pending_models[token] = model.release();

  auto opts = litert::Options::Create();
  if (!opts) return absl::InternalError("Options::Create failed");
  opts->SetHardwareAccelerators(litert::HwAccelerators::kGpu);
  auto compiled = litert::CompiledModel::Create(*env, token, *opts);
  if (!compiled) {
    return absl::InternalError(
        absl::StrCat("CompiledModel::Create: ", compiled.Error().Message()));
  }
  return std::make_shared<litert::CompiledModel>(std::move(*compiled));
}

int MlDriftBufferJsId(LiteRtTensorBuffer b) {
  if (!b || !b->gpu) return 0;
  return static_cast<int>(
      reinterpret_cast<uintptr_t>(b->gpu->GetBufferHandle().Get()));
}

void MlDriftFlush() {
  if (G().env && !G().pending_cbs.empty()) {
    G().env->queue().Submit(G().pending_cbs.size(), G().pending_cbs.data());
    G().pending_cbs.clear();
    G().pending_referenced_buffers.clear();
    G().pending_signatures.clear();
  }
}

absl::StatusOr<std::vector<std::vector<float>>> MlDriftReadFloatBuffersBatch(
    const std::vector<LiteRtTensorBuffer>& bufs) {
  std::vector<std::vector<float>> out(bufs.size());
  if (bufs.empty()) return out;
  if (!G().env) return absl::FailedPreconditionError("WebGPU env not initialized");

  MlDriftFlush();

  struct Slice {
    size_t idx = 0;
    size_t offset = 0;
    size_t bytes = 0;
    size_t floats = 0;
  };
  std::vector<Slice> slices;
  slices.reserve(bufs.size());
  size_t total_bytes = 0;
  for (size_t i = 0; i < bufs.size(); ++i) {
    LiteRtTensorBuffer b = bufs[i];
    if (!b || !b->gpu) continue;
    const size_t raw_bytes = b->gpu->GetMemorySizeInBytes();
    const size_t aligned_bytes = (raw_bytes + 15u) & ~size_t{15u};
    const size_t n_floats = TensorBytes(b->tensor_type) / sizeof(float);
    slices.push_back({i, total_bytes, raw_bytes, n_floats});
    total_bytes += aligned_bytes;
  }
  if (slices.empty()) return out;

  const wgpu::Device& device = G().env->device();
  if (!G().read_staging || G().read_staging_size < total_bytes) {
    if (G().read_staging) G().read_staging.Destroy();
    wgpu::BufferDescriptor desc = {
        .usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst,
        .size = total_bytes,
    };
    G().read_staging = device.CreateBuffer(&desc);
    G().read_staging_size = total_bytes;
  }

  wgpu::CommandEncoder enc = device.CreateCommandEncoder();
  for (const auto& sl : slices) {
    const size_t copy_bytes = (sl.bytes + 3u) & ~size_t{3u};
    enc.CopyBufferToBuffer(bufs[sl.idx]->gpu->GetBufferHandle(), 0,
                           G().read_staging, sl.offset, copy_bytes);
  }
  wgpu::CommandBuffer cb = enc.Finish();
  G().env->queue().Submit(1, &cb);

  if (G().read_scratch.size() < total_bytes) {
    G().read_scratch.resize(total_bytes);
  }
  mld_read_staging_js(G().read_staging.Get(),
                      static_cast<uint32_t>(total_bytes),
                      G().read_scratch.data());

  for (const auto& sl : slices) {
    ml_drift::TensorDescriptor desc =
        litert::tensor::CopyDescriptorWithoutData(
            bufs[sl.idx]->gpu->GetDescriptor());
    std::vector<uint8_t> raw(G().read_scratch.begin() + sl.offset,
                             G().read_scratch.begin() + sl.offset + sl.bytes);
    desc.SetData(std::move(raw));
    out[sl.idx].resize(sl.floats);
    desc.DownloadData(out[sl.idx].data());
  }
  return out;
}

void MlDriftWaitQueueDone() {
  MlDriftFlush();
  if (G().env) {
    mld_wait_queue_done_js(G().env->device().Get());
  }
}

void MlDriftSetTiledGemmMode(int mode) { G().tiled_gemm_mode = mode; }

void MlDriftSetProfileMode(const std::string& mode) {
  G().profile_mode = mode;
  G().profiles.clear();
  G().op_profiles.clear();
  G().op_profile_runs.clear();
}

std::vector<MlDriftProfileRecord> MlDriftTakeProfiles() {
  auto out = std::move(G().profiles);
  G().profiles.clear();
  return out;
}

std::vector<MlDriftSigOpProfile> MlDriftTakeOpProfiles() {
  auto out = std::move(G().op_profiles);
  G().op_profiles.clear();
  G().op_profile_runs.clear();
  return out;
}

MlDriftBufferStats MlDriftGpuBufferStats() {
  int count = G().live_gpu_buffers;
  uint64_t bytes = G().live_gpu_bytes;
  for (const auto& [_, wt] : G().shared_weight_tensors) {
    if (wt) {
      ++count;
      bytes += wt->GetMemorySizeInBytes();
    }
  }
  return {count, static_cast<double>(bytes) / (1024.0 * 1024.0)};
}

}  // namespace sam2_chain
