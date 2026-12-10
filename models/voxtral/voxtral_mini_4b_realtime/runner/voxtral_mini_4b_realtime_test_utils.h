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

#ifndef MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_VOXTRAL_MINI_4B_REALTIME_TEST_UTILS_H_
#define MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_VOXTRAL_MINI_4B_REALTIME_TEST_UTILS_H_

#include <string>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/speech2text_metadata.pb.h"

namespace litert::omni::speech2text {

// Options controlling the synthetic executable `tf_lite_audio_encoder`
// FlatBuffer constructed for unit and integration tests.
struct SyntheticEncoderFlatBufferOptions {
  // When true, builds an executable stateful graph where each step increments
  // `conv1_state` (+1.0), `conv2_state` (+2.0), `cache_k` (+0.5), and
  // `cache_v` (+0.25), and sets `audio_embeds` to
  // `base_embed_value + mean(mel) + mean(conv1_state) + mean(conv2_state) +
  //  mean(cache_k) + mean(cache_v) + float(pos)`.
  // When false, emits constant `base_embed_value` embeddings and zero state
  // updates (so `checksum_fake_lm` bundle tests receive exact `[0, 0, 0, 0]`
  // audio embeddings).
  bool stateful_arithmetic = false;
  float base_embed_value = 0.0f;
  // Reverses the order of tensors in `SignatureDef` maps to verify strict
  // name-based tensor lookup with zero positional assumptions.
  bool reverse_signature_map_order = false;
};

// Builds an executable TFLite FlatBuffer for `tf_lite_audio_encoder` matching
// `config` and `options`.
std::string BuildSyntheticVoxtralEncoderFlatBuffer(
    const VoxtralRealtimeModelConfig& config,
    const SyntheticEncoderFlatBufferOptions& options = {});

// Builds an executable TFLite FlatBuffer for `tf_lite_text_embedder` with
// signature `signature_name` (`"embed"` by default), input `input_name`
// (`Int32 [1, 1]`), and output `output_name` (`Float32 [1, 1, hidden_size]`),
// storing `float(token_id)` in channel 0 and `0.0f` in remaining channels.
std::string BuildSyntheticTextEmbedderFlatBuffer(
    int hidden_size, absl::string_view signature_name = "embed",
    absl::string_view input_name = "token_ids",
    absl::string_view output_name = "embeddings");

// Returns a compact `VoxtralRealtimeModelConfig` matching the 4-dim
// `checksum_fake_lm` test models (`llm_hidden_size=4`, `llm_vocab_size=32`,
// `bos_token_id=1`, `eos_token_id=2`, `streaming_pad_token_id=31`).
VoxtralRealtimeModelConfig BuildCompactTestConfig();

// Builds default `Speech2TextMetadata` packing `BuildCompactTestConfig()` into
// `asr_model_type.custom_model`.
absl::StatusOr<lm::proto::Speech2TextMetadata> BuildDefaultTestMetadata();

struct VoxtralTestBundleOptions {
  const lm::proto::Speech2TextMetadata* absl_nullable custom_metadata = nullptr;
  SyntheticEncoderFlatBufferOptions encoder_options;
};

// Writes a synthetic `.litertlm` bundle containing `Speech2TextMetadataProto`,
// `HF_Tokenizer_Zlib`, `tf_lite_audio_encoder`, `tf_lite_text_embedder`, and
// `tf_lite_llm_backbone` to `::testing::TempDir() / filename`.
absl::StatusOr<std::string> WriteVoxtralRealtimeTestBundle(
    absl::string_view filename, const VoxtralTestBundleOptions& options = {});

}  // namespace litert::omni::speech2text

#endif  // MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_VOXTRAL_MINI_4B_REALTIME_TEST_UTILS_H_
