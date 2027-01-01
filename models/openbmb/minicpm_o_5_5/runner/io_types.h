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

#ifndef MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_IO_TYPES_H_
#define MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_IO_TYPES_H_

#include <string>
#include <vector>

namespace litert::omni::any2any::minicpm_o_5_5 {

// Intermediate modality embedding representation produced by TextStage,
// AudioStage, and VisionStage for a single sequenced input item.
struct MiniCpmO5_5EmbeddingSegment {
  enum class Kind {
    kText,
    kAudio,
    kImage,
  };

  // Explicit modality tag produced by the originating stage.
  Kind kind = Kind::kText;
  // Flattened token embeddings in LLM hidden space `[num_tokens, hidden_dim]`.
  std::vector<float> embeddings;
  // Corresponding token IDs for text/control tokens, or sentinel placeholders
  // (`kImageEmbedPlaceholderTokenId`, `kAudioEmbedPlaceholderTokenId`,
  // `kImageSliceRowBreakTokenId`) for continuous modality embeddings.
  std::vector<int> token_ids;
  // Number of tokens represented in `embeddings`.
  int num_tokens = 0;
  // Whether this segment marks the end of the current user turn.
  bool is_turn_end = false;
};

// Output emitted by `LlmStage` for consumption by `TtsStage`.
struct MiniCpmO5_5LlmOutput {
  std::string text;
  std::vector<int> generated_token_ids;
  // Optional pre-token hidden states (`[num_tokens * llm_hidden_size]`),
  // populated only when `tts_use_llm_hidden_state` is enabled.
  std::vector<float> llm_hidden_states;
  int num_tokens = 0;
  bool generate_audio = false;
  bool is_final = false;
};

}  // namespace litert::omni::any2any::minicpm_o_5_5

#endif  // MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_IO_TYPES_H_
