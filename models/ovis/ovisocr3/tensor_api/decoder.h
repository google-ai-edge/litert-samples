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

#ifndef OVIS_OCR3_DECODER_H_
#define OVIS_OCR3_DECODER_H_
#include <memory>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "preprocess.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tokenizers_c.h"
#include "vision_weights.h"

namespace ovis {
struct Input {
  litert::tensor::models::qwen3_5::Config config;
  std::unique_ptr<void, decltype(&tokenizers_free)> tokenizer{nullptr,
                                                              tokenizers_free};
  std::vector<int> ids, eos;
  int first;
};
struct Result {
  std::vector<int> generated;
  std::vector<float> logits;
  std::string text;
};

absl::StatusOr<Input> Prepare(const std::string& config_json,
                              const std::string& generation_json,
                              const std::string& tokenizer_json,
                              const std::string& prompt, const Image& image,
                              int limit);
absl::StatusOr<Result> Decode(const Input& input, const Image& image,
                              const std::vector<float>& features,
                              Checkpoint& checkpoint, int limit, bool gpu);
}  // namespace ovis
#endif
