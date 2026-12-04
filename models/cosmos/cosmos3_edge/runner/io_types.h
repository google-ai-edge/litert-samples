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

#ifndef MODELS_COSMOS_COSMOS3_EDGE_RUNNER_IO_TYPES_H_
#define MODELS_COSMOS_COSMOS3_EDGE_RUNNER_IO_TYPES_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace litert::omni::any2any {

// Inter-stage embedding segment emitted by `Cosmos3EdgeTextStage` and
// `Cosmos3EdgeImageStage` in `Sequenced<Cosmos3EdgeEmbeddingSegment>` order.
struct Cosmos3EdgeEmbeddingSegment {
  // Flattened embeddings `[token_ids.size(), hidden_size]` (Mode A).
  std::vector<float> embeddings;
  // Token IDs (`kImageEmbedSentinelTokenId` for vision embedding slots).
  std::vector<int> token_ids;
  std::string raw_text;
  bool is_image = false;

  // Optional Mode B per-turn overrides supplied via `ImageGenInputMetadata`.
  bool is_gen_metadata = false;
  std::optional<int> num_inference_steps_override;
  std::optional<uint64_t> seed_override;

  // Turn boundary markers.
  bool is_turn_end = false;
  bool is_explicit_eot = false;
};

// Assembled user turn emitted by `Cosmos3EdgeFrontendStage` to
// `Cosmos3EdgeUndLlmStage`.
struct Cosmos3EdgeFrontendChunk {
  bool generate_image = false;

  // Mode A (VLM understanding):
  // - `vlm_embeddings`: `[prompt_len, hidden_size]`
  // - `vlm_position_ids`: `[3, 1, prompt_len]`
  // - `vlm_next_mrope_pos`: next 1D M-RoPE position after the prompt
  std::vector<float> vlm_embeddings;
  std::vector<int32_t> vlm_position_ids;
  int prompt_len = 0;
  int32_t vlm_next_mrope_pos = 0;

  // Mode B (Text-to-Image generation):
  // - `cond_embeddings` / `uncond_embeddings`: `[gen_seq_len, hidden_size]`
  // - `cond_text_position_ids` / `uncond_text_position_ids`: `[3, 1,
  //   gen_seq_len]`
  // - `cond_vision_position_ids` / `uncond_vision_position_ids`: `[3, 1,
  //   num_gen_tokens]`
  std::vector<float> cond_embeddings;
  std::vector<float> uncond_embeddings;
  std::vector<int32_t> cond_text_position_ids;
  std::vector<int32_t> uncond_text_position_ids;
  std::vector<int32_t> cond_vision_position_ids;
  std::vector<int32_t> uncond_vision_position_ids;
  int cond_und_len = 0;
  int uncond_und_len = 0;
  int num_inference_steps = 0;
  uint64_t seed = 42;
};

// Frozen understanding KV conditioning emitted by `Cosmos3EdgeUndLlmStage` to
// `Cosmos3EdgeGenDenoiserStage` in Mode B (`encode_for_gen` output per branch).
struct Cosmos3EdgeGenConditioning {
  // `[num_hidden_layers, num_key_value_heads, gen_seq_len, head_dim]`.
  std::vector<float> cond_k_und_for_gen;
  std::vector<float> cond_v_und;
  std::vector<float> uncond_k_und_for_gen;
  std::vector<float> uncond_v_und;

  std::vector<int32_t> cond_vision_position_ids;
  std::vector<int32_t> uncond_vision_position_ids;
  int cond_und_len = 0;
  int uncond_und_len = 0;
  int num_inference_steps = 0;
  uint64_t seed = 42;
};

}  // namespace litert::omni::any2any

#endif  // MODELS_COSMOS_COSMOS3_EDGE_RUNNER_IO_TYPES_H_
