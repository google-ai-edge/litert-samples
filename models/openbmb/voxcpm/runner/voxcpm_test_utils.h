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

#ifndef MODELS_OPENBMB_VOXCPM_RUNNER_VOXCPM_TEST_UTILS_H_
#define MODELS_OPENBMB_VOXCPM_RUNNER_VOXCPM_TEST_UTILS_H_

#include <cstdint>
#include <string>

#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "runtime/proto/text2speech_metadata.pb.h"

namespace litert::omni::tts::voxcpm {

// Options for constructing a tiny deterministic synthetic VoxCPM `.litertlm`
// test bundle.
struct VoxCpmTestBundleOptions {
  int hidden_size = 4;
  int feat_dim = 4;
  int patch_size = 2;
  int audio_start_token_id = 15;
  int max_cache_length = 32;
  int prefill_chunk_size = 4;
  int min_patches = 2;
  int max_patches = 6;
  int cfm_num_timesteps = 4;
  float cfm_cfg_value = 2.0f;
  float cfm_sway_coef = 1.0f;
  bool use_cfg_zero_star = true;
  int vae_hop_length = 8;
  int vae_overlap_frames = 4;
  int vae_chunk_frames = 8;
  int vae_short_chunk_frames = 4;
  int sample_rate_hz = kDefaultSampleRateHz;
  uint64_t default_seed = 0;

  // Synthetic KV cache layer/head count (`[1, kv_heads, max_cache_length, 2]`).
  int tslm_kv_heads = 2;
  int ralm_kv_heads = 2;
  int kv_head_dim = 2;

  // Synthetic model outputs and section toggles.
  float vae_output_value = 0.25f;
  bool stop_head_fires = true;
  bool include_prefill_signatures = true;
  bool include_vae_short_signature = true;
  std::string omit_section;
  const lm::proto::Text2SpeechMetadata* absl_nullable custom_meta = nullptr;
};

// Returns a small Hugging Face WordLevel tokenizer JSON containing English
// tokens, single-character and multi-character Chinese tokens (with and without
// `▁`), mixed CJK/ASCII tokens, and `<|audio_start|>` at ID 15.
absl::string_view MinimalVoxCpmTokenizerJson();

// Builds synthetic TSLM and RALM multi-signature TFLite model buffers.
std::string BuildTslmTestModelBuffer(
    const VoxCpmTestBundleOptions& options = {});
std::string BuildRalmTestModelBuffer(
    const VoxCpmTestBundleOptions& options = {});

// Returns a `VoxCpmModelConfig` matching the tiny synthetic dimensions in
// `options`.
VoxCpmModelConfig MakeSmallVoxCpmModelConfig(
    const VoxCpmTestBundleOptions& options = {});

// Builds a `Text2SpeechMetadata` proto packing `VoxCpmModelConfig` into
// `tts_model_type.custom_model`.
absl::StatusOr<lm::proto::Text2SpeechMetadata> BuildDefaultTestMetadata(
    const VoxCpmTestBundleOptions& options = {});

// Writes a synthetic `.litertlm` test bundle for VoxCPM under
// `::testing::TempDir() / filename` and returns its full path.
absl::StatusOr<std::string> WriteVoxCpmBundle(
    absl::string_view filename, const VoxCpmTestBundleOptions& options = {});

}  // namespace litert::omni::tts::voxcpm

#endif  // MODELS_OPENBMB_VOXCPM_RUNNER_VOXCPM_TEST_UTILS_H_
