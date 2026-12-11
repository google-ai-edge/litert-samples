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

#ifndef MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_VOXTRAL_MINI_4B_REALTIME_MODEL_CONFIG_H_
#define MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_VOXTRAL_MINI_4B_REALTIME_MODEL_CONFIG_H_

#include <optional>
#include <string>

#include "absl/status/status.h"
#include "litert/cc/options/litert_gpu_options.h"

namespace litert::omni::speech2text {

// Default architectural constants for
// `mistralai/Voxtral-Mini-4B-Realtime-2602`.
inline constexpr int kSampleRateHz = 16000;
inline constexpr int kNFft = 400;
inline constexpr int kHopLength = 160;
inline constexpr int kNMels = 128;
inline constexpr float kGlobalLogMelMax = 1.5f;
inline constexpr int kMelFramesPerToken = 8;

inline constexpr int kEncoderDim = 1280;
inline constexpr int kEncoderLayers = 32;
inline constexpr int kEncoderHeads = 32;
inline constexpr int kEncoderHeadDim = 64;
inline constexpr int kEncoderSlidingWindow = 750;
inline constexpr int kEncoderDownsampleFactor = 4;

inline constexpr int kLlmHiddenSize = 3072;
inline constexpr int kLlmVocabSize = 131072;

inline constexpr int kDelayTokens = 6;
inline constexpr int kLeftPadTokens = 32;
inline constexpr int kRightPadExtraTokens = 10;

inline constexpr int kBosTokenId = 1;
inline constexpr int kEosTokenId = 2;
inline constexpr int kStreamingPadTokenId = 32;
inline constexpr int kNumSpecialTokens = 1000;
inline constexpr int kMaxCacheLength = 2048;

// Runtime configuration for the Voxtral-Mini-4B-Realtime streaming ASR
// pipeline.
struct VoxtralRealtimeModelConfig {
  int sample_rate_hz = kSampleRateHz;
  int n_fft = kNFft;
  int hop_length = kHopLength;
  int n_mels = kNMels;
  float global_log_mel_max = kGlobalLogMelMax;
  int mel_frames_per_token = kMelFramesPerToken;

  int encoder_dim = kEncoderDim;
  int encoder_layers = kEncoderLayers;
  int encoder_heads = kEncoderHeads;
  int encoder_head_dim = kEncoderHeadDim;
  int encoder_sliding_window = kEncoderSlidingWindow;
  int encoder_downsample_factor = kEncoderDownsampleFactor;

  int llm_hidden_size = kLlmHiddenSize;
  int llm_vocab_size = kLlmVocabSize;

  int delay_tokens = kDelayTokens;
  int left_pad_tokens = kLeftPadTokens;
  int right_pad_extra_tokens = kRightPadExtraTokens;

  int bos_token_id = kBosTokenId;
  int eos_token_id = kEosTokenId;
  int streaming_pad_token_id = kStreamingPadTokenId;
  int num_special_tokens = kNumSpecialTokens;
  int max_cache_length = kMaxCacheLength;

  // Optional language hint from `Speech2TextSessionConfig` (e.g., "en-US" or
  // "auto"). Voxtral Realtime detects spoken language automatically from audio.
  std::string language = "auto";
  // If true, forces FP32 precision on GPU unless overridden per subgraph.
  bool force_fp32_on_gpu = false;
  // Optional GPU precision overrides (model-wide and per subgraph).
  std::optional<GpuOptions::Precision> gpu_precision;
  std::optional<GpuOptions::Precision> audio_encoder_gpu_precision;
  std::optional<GpuOptions::Precision> llm_gpu_precision;

  // Number of mono PCM samples per 80 ms audio token (`8 * 160 = 1280`).
  constexpr int token_pcm_samples() const {
    return mel_frames_per_token * hop_length;
  }

  // Number of initial audio tokens buffered before LLM prefill
  // (`32 + 6 + 1 = 39`).
  constexpr int prefill_tokens() const {
    return left_pad_tokens + delay_tokens + 1;
  }

  // Number of silence audio tokens appended after PCM alignment on flush
  // (`6 + 1 + 10 = 17`).
  constexpr int right_pad_tokens() const {
    return delay_tokens + 1 + right_pad_extra_tokens;
  }

  // Flattened layer * head count for the rank-4 encoder KV cache
  // (`32 * 32 = 1024`).
  constexpr int encoder_kv_heads_total() const {
    return encoder_layers * encoder_heads;
  }
};

// Validates all `VoxtralRealtimeModelConfig` invariants before stage creation.
absl::Status ValidateVoxtralRealtimeModelConfig(
    const VoxtralRealtimeModelConfig& config);

}  // namespace litert::omni::speech2text

#endif  // MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_VOXTRAL_MINI_4B_REALTIME_MODEL_CONFIG_H_
