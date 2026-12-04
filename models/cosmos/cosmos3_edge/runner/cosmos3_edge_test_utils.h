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

#ifndef MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_TEST_UTILS_H_
#define MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_TEST_UTILS_H_

#include <memory>
#include <string>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "omni/base/stage.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {

// Minimal WordLevel HuggingFace tokenizer JSON registering all Cosmos3-Edge
// special tokens at their canonical IDs (`<unk>=0`, `<s>=1`, `<|im_start|>=10`,
// `<|im_end|>=11`, `<think>=12`, `</think>=13`, `<|video_pad|>=18`,
// `<|image_pad|>=19`, `<|vision_start|>=20`, `<|vision_end|>=21`).
absl::string_view MinimalCosmos3EdgeTokenizerJson();

// Builds a real `HuggingFaceTokenizer` from `MinimalCosmos3EdgeTokenizerJson`.
absl::StatusOr<std::shared_ptr<support::Tokenizer>>
CreateMinimalTestTokenizer();

// Generic in-memory upstream stage for single-stage unit tests.
template <typename T>
class FakeUpstreamStage : public SingleThreadedStageWithDeque<T> {
 public:
  void Push(T item) { this->PushOutput(std::move(item)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

// Returns a tiny valid `Cosmos3EdgeModelConfig` shared across hermetic unit
// tests.
Cosmos3EdgeModelConfig MakeTinyTestModelConfig(bool generate_image = false);

// Owns heap-pinned FlatBuffer bytes and a `litert::Environment` alongside a
// CPU-compiled `CompiledModel` so `tflite_bytes` outlives `model` across moves.
struct CompiledCpuTestModel {
  std::unique_ptr<std::string> flatbuffer_bytes;
  Environment env;
  CompiledModel model;
};

// Compiles `tflite_bytes` on the LiteRT CPU backend with `:nocache`.
absl::StatusOr<CompiledCpuTestModel> CompileCpuModelBuffer(
    std::string tflite_bytes, absl::string_view tag);

// Options controlling the synthetic `.litertlm` bundle produced by
// `WriteCosmos3EdgeBundle`.
struct Cosmos3EdgeTestBundleOptions {
  const lm::proto::Any2AnyMetadata* absl_nullable custom_meta = nullptr;
  bool include_gen_models = true;

  int hidden_size = 8;
  int vocab_size = 32;
  int num_hidden_layers = 2;
  int num_key_value_heads = 1;
  int head_dim = 6;
  int vision_image_size = 16;
  int vision_patch_size = 4;
  int spatial_merge_size = 2;
  int gen_image_size = 32;
  int gen_seq_len = 32;
  int latent_channels = 4;
  int vae_scale_factor_spatial = 16;
  int latent_patch_size = 1;
  int default_steps = 3;
  float cfg_weight = 2.0f;
  bool use_karras_sigmas = true;
  int cache_length = 64;
  int prefill_chunk_size = 16;
  int max_new_tokens = 2;
  bool generate_image = false;
  bool enable_thinking = false;

  // Token ID peaked in synthetic `decode` logits (token 3 -> `"Hello"`).
  int preferred_decode_token_id = 3;

  // Constant RGB values in `[-1.0, 1.0]` emitted by synthetic
  // `cosmos3_vae_decoder`.
  float vae_r = 1.0f;
  float vae_g = 0.0f;
  float vae_b = -1.0f;
};

// Builds the synthetic multi-signature `tf_lite_llm_backbone` FlatBuffer
// (`prefill`, `decode`, and optional `encode_for_gen`) with lexicographically
// sorted signature tensor names matching `litert_torch` `pytree.tree_flatten`.
std::string BuildSyntheticCosmos3EdgeLlmBackbone(
    const Cosmos3EdgeTestBundleOptions& options = {});

// Builds the synthetic `cosmos3_gen_dit` FlatBuffer with lexicographically
// sorted signature inputs (`attention_mask`, `k_und_for_gen`, `packed_latents`,
// `position_ids`, `timestep`, `v_und`) and output `velocity`.
std::string BuildSyntheticCosmos3EdgeGenDit(
    const Cosmos3EdgeTestBundleOptions& options = {});

// Builds default `Any2AnyMetadata` packing `lm::proto::Cosmos3Edge` matching
// `options`.
absl::StatusOr<lm::proto::Any2AnyMetadata> BuildDefaultTestMetadata(
    const Cosmos3EdgeTestBundleOptions& options = {});

// Writes a synthetic Cosmos3-Edge `.litertlm` bundle inside
// `::testing::TempDir()` and returns its full path.
absl::StatusOr<std::string> WriteCosmos3EdgeBundle(
    absl::string_view filename,
    const Cosmos3EdgeTestBundleOptions& options = {});

}  // namespace litert::omni::any2any

#endif  // MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_TEST_UTILS_H_
