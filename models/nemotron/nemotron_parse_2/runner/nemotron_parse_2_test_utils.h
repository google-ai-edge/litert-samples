// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_NEMOTRON_PARSE_2_TEST_UTILS_H_
#define MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_NEMOTRON_PARSE_2_TEST_UTILS_H_

#include <memory>
#include <string>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::nemotron_parse_2 {

// Builds a minimal Hugging Face `tokenizer.json` matching
// `nvidia/NVIDIA-Nemotron-Parse-2.0` (`<s>=0`, `<pad>=1`, `</s>=2`, `<unk>=3`,
// task tokens `4..9` with `special=true`, spatial/class tokens `10..15` with
// `special=false`, and words `16..31`). When `fixed_padding_len > 0`, embeds
// `"padding": {"strategy": {"Fixed": N}, "pad_id": 1}`.
std::string BuildMinimalNemotronTokenizerJson(int fixed_padding_len = 0);

// Instantiates an in-memory `HuggingFaceTokenizer` from
// `BuildMinimalNemotronTokenizerJson(fixed_padding_len)`.
absl::StatusOr<std::shared_ptr<support::Tokenizer>> CreateTestNemotronTokenizer(
    int fixed_padding_len = 0);

// Specification for constructing a minimal executable stateful cross-attention
// decoder TFLite FlatBuffer (`logits`, `step` / `next_step` in `INT32`, and
// `self_k`/`self_v` KV cache state tensors).
struct StatefulDecoderTestSpec {
  int decoder_num_layers = 2;
  int decoder_num_heads = 2;
  int num_encoder_tokens = 3;
  int decoder_head_dim = 4;
  int max_cache_length = 16;
  int vocab_size = 32;
  std::vector<float> logits_values;
  bool scramble_non_state_inputs = false;
  bool reorder_state_alphabetical = false;
  std::string step_output_name = std::string(kTensorNextStep);
};

std::string BuildMinimalStatefulDecoderTfliteBuffer(
    const StatefulDecoderTestSpec& spec = {});

// Options for writing a synthetic `.litertlm` Nemotron-Parse-2.0 test bundle.
struct NemotronParse2TestBundleOptions {
  int image_height = 32;
  int image_width = 64;
  int patch_size = 16;
  int hidden_size = 8;
  int vit_tokens = 5;
  int vit_hidden_size = 12;
  int decoder_num_layers = 2;
  int decoder_num_heads = 2;
  int decoder_head_dim = 4;
  int vocab_size = 32;
  int max_cache_length = 16;
  int max_new_tokens = 16;
  float repetition_penalty = 1.1f;
  int tokenizer_fixed_padding_len = 0;

  bool include_vision_stage1 = true;
  std::string omit_section;
  const lm::proto::Any2AnyMetadata* absl_nullable custom_meta = nullptr;
};

NemotronParse2ModelConfig BuildTestModelConfig(
    const NemotronParse2TestBundleOptions& options = {});

absl::StatusOr<lm::proto::Any2AnyMetadata> BuildDefaultTestMetadata(
    const NemotronParse2TestBundleOptions& options = {});

// Writes a synthetic `.litertlm` container to `::testing::TempDir() / filename`
// and returns its absolute path.
absl::StatusOr<std::string> WriteNemotronParse2Bundle(
    absl::string_view filename,
    const NemotronParse2TestBundleOptions& options = {});

}  // namespace litert::omni::any2any::nemotron_parse_2

#endif  // MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_NEMOTRON_PARSE_2_TEST_UTILS_H_
