// Copyright 2027 The ODML Authors.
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

#ifndef MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_IO_TYPES_H_
#define MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_IO_TYPES_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace litert::omni::asr::bark {

// Log-mel features of one audio window.
struct MelWindow {
  // Index into `UnderdogBark3ModelConfig::window_mel_frames`.
  size_t window_index = 0;
  // `[num_mel_bins, mel_frames]` normalized log-mel features.
  std::vector<float> features;
  // `[mel_frames]` mask, `1.0f` on real audio and `0.0f` on padding.
  std::vector<float> mel_mask;
  // Number of subsampled encoder frames that cover real audio.
  int valid_enc_frames = 0;
};

// Projected encoder output of one audio window.
struct EncodedWindow {
  // Row-major `[encoder_frames, decoder_hidden_size]`.
  std::vector<float> encoder_frames;
  int valid_enc_frames = 0;
};

// Token ids of one audio window, without blank and end-of-sequence.
struct DecodedWindow {
  std::vector<int32_t> token_ids;
};

}  // namespace litert::omni::asr::bark

#endif  // MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_IO_TYPES_H_
