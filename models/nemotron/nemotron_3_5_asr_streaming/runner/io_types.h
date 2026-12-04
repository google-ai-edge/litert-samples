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

#ifndef MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_IO_TYPES_H_
#define MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_IO_TYPES_H_

#include <cstdint>
#include <vector>

namespace litert::omni::asr {

// One fixed-shape streaming log-mel spectrogram chunk produced by
// `StreamingMelFrontendStage` and consumed by `StreamingConformerStage`.
struct MelChunk {
  // Row-major `[mel_frames_per_chunk, num_mel_bins]` float32 log-mel features.
  // On Chunk 0 (`is_first_chunk == true`), the leading `subsampling_factor - 1`
  // rows are zero-prepended before the real mel frames.
  std::vector<float> mel_features;
  bool is_first_chunk = false;
  // Number of valid subsampled encoder frames in `[1, encoder_chunk_frames]`
  // corresponding to real audio in this chunk (smaller than
  // `encoder_chunk_frames` only on a zero-padded tail flush chunk).
  int valid_enc_frames = 0;
};

// Subsampled encoder hidden frames produced by `StreamingConformerStage` and
// consumed by `RnntDecoderStage`.
struct EncoderChunk {
  // Row-major `[encoder_chunk_frames, decoder_hidden_size]` float32 projected
  // encoder frames (`enc_out`).
  std::vector<float> encoder_frames;
  int valid_enc_frames = 0;
};

// Non-blank BPE token IDs decoded from one `EncoderChunk` by
// `RnntDecoderStage` and consumed by `StreamingDetokenizerStage`.
struct DecodedTokensChunk {
  std::vector<int32_t> token_ids;
};

}  // namespace litert::omni::asr

#endif  // MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_IO_TYPES_H_
