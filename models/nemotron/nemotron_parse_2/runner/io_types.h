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

#ifndef MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_IO_TYPES_H_
#define MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_IO_TYPES_H_

#include <vector>

#include "litert/cc/litert_tensor_buffer.h"

namespace litert::omni::any2any::nemotron_parse_2 {

// Preprocessed document page and tokenized task prompt emitted by
// `NemotronParse2InputStage` and consumed by
// `NemotronParse2VisionEncoderStage`.
struct ParsedDocumentRequest {
  // CLIP-normalized NCHW `[1, 3, image_height, image_width]` float32 image
  // tensor after downscale-only `LongestMaxSizeHW` bilinear resize and center
  // white (`255`) canvas padding.
  std::vector<float> pixel_values;
  // Tokenized decoder prompt IDs beginning with `[eos_token_id, bos_token_id]`
  // (`</s><s>`) and stripped of any trailing `pad_token_id` padding.
  std::vector<int> prompt_token_ids;
};

// Pre-projected per-layer static cross-attention KV tensors and prompt token
// IDs emitted once per page by `NemotronParse2VisionEncoderStage` and consumed
// by `NemotronParse2DecoderStage`.
struct EncodedDocumentFeatures {
  // `2 * decoder_num_layers` static `TensorBuffer`s ordered canonically as
  // `[cross_k_0, cross_v_0, cross_k_1, cross_v_1, ..., cross_k_{L-1},
  // cross_v_{L-1}]`, each of shape
  // `[1, decoder_num_heads, num_encoder_tokens, decoder_head_dim]`.
  std::vector<TensorBuffer> cross_kv_buffers;
  // Forwarded decoder prompt IDs for prefill and repetition-penalty seeding.
  std::vector<int> prompt_token_ids;
};

}  // namespace litert::omni::any2any::nemotron_parse_2

#endif  // MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_IO_TYPES_H_
