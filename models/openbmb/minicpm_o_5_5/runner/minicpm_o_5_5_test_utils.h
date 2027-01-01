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

#ifndef MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_MINICPM_O_5_5_TEST_UTILS_H_
#define MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_MINICPM_O_5_5_TEST_UTILS_H_

#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"

namespace litert::omni::any2any::minicpm_o_5_5 {

struct SyntheticBundleOptions {
  // Matches `WriteAny2AnyTestBundle`'s checksum fake LLM backbone dimensions
  // (hidden_size=4, vocab_size=32).
  int llm_hidden_size = 4;
  int llm_vocab_size = 32;
  int tts_hidden_size = 4;
  int tts_vocab_size = 16;
  int tts_num_layers = 1;
  int tts_max_cache_len = 16;
  int vision_side_px = 8;
  int vision_patch_size = 2;
  int vision_output_tokens = 1;
  int audio_mel_bins = 80;
  int audio_mel_frames = 10;
  int audio_output_tokens = 1;
  int vocoder_history_tokens = 4;
  int vocoder_chunk_tokens = 25;
  int vocoder_lookahead_tokens = 3;
  int vocoder_samples_per_token = 960;
  bool generate_audio = false;
  bool include_vision = true;
  bool include_audio = true;
  bool include_tts = false;
  bool use_mainline_minicpm_o_metadata = false;
  bool use_uhd_two_input_vision = false;
  bool use_uhd_three_input_vision = false;
  int vision_size_divisor = 0;
  bool vision_use_superblock_4x4 = false;
  int max_num_tokens = 0;
};

// Returns a tiny HuggingFace WordLevel tokenizer JSON containing all
// MiniCPM-o 5.5 control tokens.
std::string BuildTinyMiniCpmO5_5TokenizerJson();

// Writes a minimal executable `.litertlm` test bundle to
// `::testing::TempDir() / filename` with MiniCPM-o 5.5 `Any2AnyMetadata`
// (`custom_model = 100`) and synthetic submodels.
absl::StatusOr<std::string> BuildSyntheticMiniCpmO5_5Bundle(
    absl::string_view filename, const SyntheticBundleOptions& opts = {});

}  // namespace litert::omni::any2any::minicpm_o_5_5

#endif  // MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_MINICPM_O_5_5_TEST_UTILS_H_
