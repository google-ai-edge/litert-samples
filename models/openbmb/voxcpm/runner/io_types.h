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

#ifndef MODELS_OPENBMB_VOXCPM_RUNNER_IO_TYPES_H_
#define MODELS_OPENBMB_VOXCPM_RUNNER_IO_TYPES_H_

#include <cstdint>
#include <vector>

namespace litert::omni::tts::voxcpm {

// Tokenized and embedded prompt for one utterance chunk emitted by
// `TextFrontendStage` and consumed by `LatentGeneratorStage`.
struct TextPrompt {
  // Masked token IDs ending with `audio_start_token_id`.
  std::vector<int32_t> token_ids;
  // Flattened row-major token embeddings of shape
  // `[token_ids.size(), hidden_size]`.
  std::vector<float> embeddings;
  // Embedding dimension per token (`hidden_size`).
  int hidden_size = 0;
};

// One continuous audio latent patch emitted by `LatentGeneratorStage` and
// consumed by `AudioVaeDecoderStage`.
struct LatentPatch {
  // Channel-first continuous audio latents of shape `[feat_dim, patch_size]`
  // stored row-major as `latents[channel * patch_size + frame]`.
  std::vector<float> latents;
  // Number of latent feature channels (`feat_dim`).
  int feat_dim = 0;
  // Number of latent audio frames in this patch (`patch_size`).
  int patch_size = 0;
  // True on the final patch of an utterance chunk so `AudioVaeDecoderStage`
  // flushes remaining samples and clears causal overlap history before the
  // next utterance.
  bool is_last_patch = false;
};

}  // namespace litert::omni::tts::voxcpm

#endif  // MODELS_OPENBMB_VOXCPM_RUNNER_IO_TYPES_H_
