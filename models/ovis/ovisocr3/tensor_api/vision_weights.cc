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

#include "vision_weights.h"

#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "tensor/examples/utils/safetensor_loader.h"
#include "tensor/models/qwen3_5/qwen3_5_weights.h"
#include "tensor/utils/macros.h"
namespace ovis {
absl::StatusOr<Checkpoint> LoadWeights(const std::string& file, bool int8) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto loader, litert::tensor::examples::SafetensorLoader::Load(file));
  absl::flat_hash_map<std::string, std::string> names;
  for (const auto& name : loader.GetTensorNames()) names[name] = name;
  auto weights = std::make_unique<Weights>(names, std::move(loader));
  namespace qw = litert::tensor::models::qwen3_5::weights;
  // Keep the host lookup table separate from the graph's tied output head.
  // Read its original rows before installing the text-only Linear hook.
  LRT_TENSOR_ASSIGN_OR_RETURN(auto table, weights->Get(qw::kEmbedTokens));
  if (table.GetShape() != litert::tensor::Shape{248320, 1024} ||
      (table.GetType() != litert::tensor::Type::kBF16 &&
       table.GetType() != litert::tensor::Type::kFP32))
    return absl::InvalidArgumentError("Unexpected token embedding table");
  qw::RegisterCheckpointHooks(*weights,
                              int8 ? qw::WeightQuantization::kInt8Channel
                                   : qw::WeightQuantization::kNone);
  if (int8) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        auto head, qw::QuantizeTensorToInt8Channel(qw::kEmbedTokens, table));
    LRT_TENSOR_RETURN_IF_ERROR(weights->Set(qw::kEmbedTokens, std::move(head)));
  } else {
    LRT_TENSOR_RETURN_IF_ERROR(
        qw::BF16ToFp32Hooks().OnLoaded(qw::kEmbedTokens, table));
    LRT_TENSOR_RETURN_IF_ERROR(weights->Set(qw::kEmbedTokens, table));
  }
  return Checkpoint{std::move(weights), std::move(table)};
}
}  // namespace ovis
