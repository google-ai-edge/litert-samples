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

#ifndef MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_IO_TYPES_H_
#define MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_IO_TYPES_H_

#include <cstdint>
#include <vector>

namespace litert::omni::speech2text {

// Single 80 ms log-mel spectrogram chunk produced by `StreamingMelStage` and
// consumed by `CausalAudioEncoderStage`.
struct VoxtralMelChunk {
  // Flattened mel-major `[1, n_mels, mel_frames_per_token]` (`[1, 128, 8]`)
  // tensor normalized with Voxtral's fixed `global_log_mel_max`.
  std::vector<float> mel_features;
  // Zero-based audio token index within the current utterance.
  int64_t token_index = 0;
  // True on the final flushed audio token of the current utterance.
  bool is_last = false;
};

// Single 80 ms causal audio token embedding produced by
// `CausalAudioEncoderStage` and consumed by `DelayedStreamsDecoderStage`.
struct VoxtralAudioToken {
  // Flattened `[1, 1, llm_hidden_size]` (`[1, 1, 3072]`) projected audio token
  // embedding.
  std::vector<float> embedding;
  // Zero-based audio token index within the current utterance.
  int64_t token_index = 0;
  // True on the final flushed audio token of the current utterance.
  bool is_last = false;
};

}  // namespace litert::omni::speech2text

#endif  // MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_IO_TYPES_H_
