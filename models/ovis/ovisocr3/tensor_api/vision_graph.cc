/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "vision_graph.h"

#include <string>
#include <vector>

#include "absl/status/status.h"
#include "tensor/arithmetic.h"
#include "tensor/backends/xnnpack/arithmetic.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/examples/ops/transformer/transformer_ops_xnnpack.h"
#include "tensor/runners/xnnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#ifdef OVIS_GPU
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/examples/ops/transformer/transformer_ops_ml_drift.h"
#ifdef __APPLE__
#include "tensor/runners/ml_drift/compiled_ml_drift_metal_model_runner.h"
#else
#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner.h"
#include "tensor/runners/ml_drift/ml_drift_cl_model_runner.h"
#endif
#endif

namespace ovis {
namespace {
using namespace litert::tensor;

template <class Tag>
struct Tower {
  Tower(Weights& w, int count) : weights(w), n(count) {}
  using T = Tensor<Tag>;
  Weights& weights;
  int n;
  T pixels, pos, cos, sin;
  T start, first, merged;

  static T Scalar(float x) {
    return T({.type = Type::kFP32, .shape = {1}, .buffer = x});
  }

  T Linear(T x, const std::string& name) {
    LRT_TENSOR_ASSIGN_OR_RETURN(T w, weights.Get(name + ".weight"));
    LRT_TENSOR_ASSIGN_OR_RETURN(T b, weights.Get(name + ".bias"));
    // The host flattens C,T,H,W in exactly the Conv3d filter order.
    if (name == "model.visual.patch_embed.proj") w.SetShape({768, 1536});
    return FullyConnected(x, w, b);
  }

  T Norm(T x, const std::string& name) {
    LRT_TENSOR_ASSIGN_OR_RETURN(T gamma, weights.Get(name + ".weight"));
    LRT_TENSOR_ASSIGN_OR_RETURN(T beta, weights.Get(name + ".bias"));
    T centered = Sub(x, Mean(x, {1}, true));
    T variance = Mean(Mul(centered, centered), {1}, true);
    return Add(Mul(Mul(centered, Rsqrt(Add(variance, Scalar(1.e-6f)))), gamma),
               beta);
  }

  static T TanhGelu(T x) {
    T cube = Mul(Mul(x, x), x);
    T inner = Mul(Scalar(0.7978845608f), Add(x, Mul(Scalar(0.044715f), cube)));
    return Mul(Mul(Scalar(.5f), x), Add(Scalar(1.f), Tanh(inner)));
  }

  T Block(T x, const std::string& prefix) {
    T qkv = Linear(Norm(x, prefix + "norm1"), prefix + "attn.qkv");
    auto heads = [&](int i) {
      T slice = Slice(qkv, {0, i * 768}, {n, 768});
      return Transpose(Reshape(slice, {1, n, 12, 64}), {0, 2, 1, 3});
    };
    T q = RoPE(heads(0), cos, sin), k = RoPE(heads(1), cos, sin);
    T mask = TensorHandle::Invalid();
    T context = ScaledDotProductAttention(q, k, heads(2), mask, 0.125f);
    T joined = Reshape(Transpose(context, {0, 2, 1, 3}), {n, 768});
    x = Add(x, Linear(joined, prefix + "attn.proj"));
    T hidden = Linear(Norm(x, prefix + "norm2"), prefix + "mlp.linear_fc1");
    return Add(x, Linear(TanhGelu(hidden), prefix + "mlp.linear_fc2"));
  }

  absl::Status Build() {
    pixels.Set({.name = "pixels", .type = Type::kFP32, .shape = {n, 1536}});
    pos.Set({.name = "pos", .type = Type::kFP32, .shape = {n, 768}});
    cos.Set({.name = "cos", .type = Type::kFP32, .shape = {1, 1, n, 64}});
    sin.Set({.name = "sin", .type = Type::kFP32, .shape = {1, 1, n, 64}});
    start = Add(Linear(pixels, "model.visual.patch_embed.proj"), pos);
    start.SetName("position_add");
    T x = start;
    for (int i = 0; i < 12; ++i) {
      x = Block(x, "model.visual.blocks." + std::to_string(i) + ".");
      LRT_TENSOR_RETURN_IF_ERROR(x.GetStatus());
      if (i == 0) {
        first = x;
        first.SetName("block0");
      }
    }
    x = Reshape(Norm(x, "model.visual.merger.norm"), {n / 4, 3072});
    x = Gelu(Linear(x, "model.visual.merger.linear_fc1"), false);
    merged = Linear(x, "model.visual.merger.linear_fc2");
    merged.SetName("vision");
    return merged.GetStatus();
  }

  std::vector<TensorHandle> Outputs(bool debug) {
    if (debug) return {merged, start, first};
    return {merged};
  }
};

absl::StatusOr<Features> Cpu(const Image& image, const Tables& tables,
                             Weights& weights, bool debug) {
  Tower<XnnpackMixinTag> graph{weights, image.tokens() * 4};
  LRT_TENSOR_RETURN_IF_ERROR(graph.Build());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto runner,
                              XnnpackRunner::Create(graph.Outputs(debug)));
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetNumThreads(4));
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(graph.pixels, image.patches));
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(graph.pos, tables.pos));
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(graph.cos, tables.cos));
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(graph.sin, tables.sin));
  LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
  auto read = [&](TensorHandle handle) -> absl::StatusOr<std::vector<float>> {
    LRT_TENSOR_ASSIGN_OR_RETURN(auto data, runner.ReadOutputAs<float>(handle));
    return std::vector<float>(data.begin(), data.end());
  };
  Features out;
  LRT_TENSOR_ASSIGN_OR_RETURN(out.merged, read(graph.merged));
  if (debug) {
    LRT_TENSOR_ASSIGN_OR_RETURN(out.position_add, read(graph.start));
    LRT_TENSOR_ASSIGN_OR_RETURN(out.block0, read(graph.first));
  }
  return out;
}

#ifdef OVIS_GPU
absl::StatusOr<Features> Gpu(const Image& image, const Tables& tables,
                             Weights& weights, bool debug) {
  Tower<MlDriftMixinTag> graph{weights, image.tokens() * 4};
  LRT_TENSOR_RETURN_IF_ERROR(graph.Build());
#ifdef __APPLE__
  using Runner = CompiledMlDriftMetalModelRunner;
#else
  using Runner = CompiledMlDriftModelRunner<MlDriftClBackend>;
#endif
  Runner runner({graph.pixels, graph.pos, graph.cos, graph.sin},
                graph.Outputs(debug));
  LRT_TENSOR_RETURN_IF_ERROR(runner.BuildModel());
  auto bind = [&](TensorHandle input, const std::vector<float>& data) {
    TensorHandle value({.type = Type::kFP32,
                        .shape = input.GetShape(),
                        .buffer = OwningCpuBuffer::Copy<Type::kFP32>(data)});
    return runner.SetInput(std::string(input.GetName()), value);
  };
  LRT_TENSOR_RETURN_IF_ERROR(bind(graph.pixels, image.patches));
  LRT_TENSOR_RETURN_IF_ERROR(bind(graph.pos, tables.pos));
  LRT_TENSOR_RETURN_IF_ERROR(bind(graph.cos, tables.cos));
  LRT_TENSOR_RETURN_IF_ERROR(bind(graph.sin, tables.sin));
  LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
  Features out;
  LRT_TENSOR_ASSIGN_OR_RETURN(out.merged, runner.GetFloatOutput("vision"));
  if (debug) {
    LRT_TENSOR_ASSIGN_OR_RETURN(out.position_add,
                                runner.GetFloatOutput("position_add"));
    LRT_TENSOR_ASSIGN_OR_RETURN(out.block0, runner.GetFloatOutput("block0"));
  }
  return out;
}
#endif
}  // namespace

absl::StatusOr<Features> Encode(const Image& image, Weights& weights, bool gpu,
                                bool debug) {
  LRT_TENSOR_ASSIGN_OR_RETURN(auto learned,
                              weights.Get("model.visual.pos_embed.weight"));
  if (learned.GetShape() != litert::tensor::Shape{2304, 768})
    return absl::InvalidArgumentError("Expected 48 x 48 vision positions");
  LRT_TENSOR_ASSIGN_OR_RETURN(auto& buffer, learned.GetBuffer());
  auto data = buffer.Lock().As<const float>();
  Tables tables = VisionTables(image, {data.data(), data.size()});
#ifdef OVIS_GPU
  if (gpu) return Gpu(image, tables, weights, debug);
#endif
  return Cpu(image, tables, weights, debug);
}
}  // namespace ovis
