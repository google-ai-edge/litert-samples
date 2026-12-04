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

#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::speech2text {
namespace {

constexpr int64_t kMaxInt32 = std::numeric_limits<int>::max();

absl::Status ValidateDerivedBufferBounds(
    const VoxtralRealtimeModelConfig& config) {
  ABSL_ASSIGN_OR_RETURN(
      const int64_t token_pcm_samples,
      CheckedProductAtMost({config.mel_frames_per_token, config.hop_length},
                           kMaxInt32, "mel_frames_per_token * hop_length"));
  ABSL_ASSIGN_OR_RETURN(
      const int64_t encoder_kv_heads_total,
      CheckedProductAtMost({config.encoder_layers, config.encoder_heads},
                           kMaxInt32, "encoder_layers * encoder_heads"));
  ABSL_ASSIGN_OR_RETURN(
      const int64_t pad_plus_delay,
      CheckedNonNegSum(config.left_pad_tokens, config.delay_tokens, kMaxInt32,
                       "left_pad_tokens + delay_tokens"));
  ABSL_ASSIGN_OR_RETURN(
      const int64_t prefill_tokens,
      CheckedNonNegSum(pad_plus_delay, 1, kMaxInt32, "prefill_tokens"));
  ABSL_ASSIGN_OR_RETURN(
      const int64_t delay_plus_one,
      CheckedNonNegSum(config.delay_tokens, 1, kMaxInt32, "delay_tokens + 1"));
  ABSL_ASSIGN_OR_RETURN(
      const int64_t right_pad_tokens,
      CheckedNonNegSum(delay_plus_one, config.right_pad_extra_tokens, kMaxInt32,
                       "right_pad_tokens"));

  ABSL_ASSIGN_OR_RETURN(
      const int64_t left_pad_pcm,
      CheckedProductAtMost({config.left_pad_tokens, token_pcm_samples},
                           kMaxFloatBufferElements, "left_pad_pcm"));
  ABSL_ASSIGN_OR_RETURN(
      const int64_t right_pad_pcm,
      CheckedProductAtMost({right_pad_tokens, token_pcm_samples},
                           kMaxFloatBufferElements, "right_pad_pcm"));
  const int64_t left_stft_pad = static_cast<int64_t>(config.n_fft) / 2;
  const int64_t right_stft_pad = std::max<int64_t>(
      0, (static_cast<int64_t>(config.n_fft) - left_stft_pad) -
             static_cast<int64_t>(config.hop_length));
  if (left_pad_pcm < left_stft_pad || right_pad_pcm < right_stft_pad) {
    return absl::InvalidArgumentError(
        "left_pad_tokens and right_pad_tokens must each span at least the "
        "centered STFT boundary pad.");
  }

  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({config.n_mels, config.mel_frames_per_token},
                           kMaxFloatBufferElements, "mel_chunk")
          .status());
  ABSL_RETURN_IF_ERROR(CheckedProductAtMost({config.n_mels, 2},
                                            kMaxFloatBufferElements,
                                            "conv1_state")
                           .status());
  if (config.encoder_dim > kMaxFloatBufferElements ||
      config.llm_hidden_size > kMaxFloatBufferElements) {
    return absl::InvalidArgumentError(
        "encoder_dim or llm_hidden_size exceeds float buffer limits.");
  }
  ABSL_RETURN_IF_ERROR(CheckedProductAtMost({encoder_kv_heads_total,
                                             config.encoder_sliding_window,
                                             config.encoder_head_dim},
                                            kMaxFloatBufferElements,
                                            "encoder_kv_state")
                           .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({prefill_tokens, config.llm_hidden_size},
                           kMaxFloatBufferElements,
                           "prefill_tokens * llm_hidden_size")
          .status());
  if (static_cast<int64_t>(config.max_cache_length) < prefill_tokens) {
    return absl::InvalidArgumentError(absl::StrCat(
        "max_cache_length (", config.max_cache_length,
        ") must be at least prefill_tokens (", prefill_tokens, ")."));
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status ValidateVoxtralRealtimeModelConfig(
    const VoxtralRealtimeModelConfig& config) {
  if (config.sample_rate_hz <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "sample_rate_hz must be positive, got ", config.sample_rate_hz));
  }
  if (config.n_fft <= 0 || config.n_fft % 2 != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "n_fft must be a positive even integer, got ", config.n_fft));
  }
  if (config.hop_length <= 0 || config.hop_length > config.n_fft) {
    return absl::InvalidArgumentError(absl::StrCat(
        "hop_length must be in (0, n_fft], got hop_length=", config.hop_length,
        ", n_fft=", config.n_fft));
  }
  if (config.n_mels <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("n_mels must be positive, got ", config.n_mels));
  }
  if (!std::isfinite(config.global_log_mel_max)) {
    return absl::InvalidArgumentError("global_log_mel_max must be finite.");
  }
  if (config.mel_frames_per_token <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("mel_frames_per_token must be positive, got ",
                     config.mel_frames_per_token));
  }
  if (config.encoder_dim <= 0 || config.encoder_layers <= 0 ||
      config.encoder_heads <= 0 || config.encoder_head_dim <= 0 ||
      config.encoder_sliding_window <= 0 ||
      config.encoder_downsample_factor <= 0) {
    return absl::InvalidArgumentError(
        "All causal audio encoder dimensions and factors must be positive.");
  }
  if (config.llm_hidden_size <= 0 || config.llm_vocab_size <= 0) {
    return absl::InvalidArgumentError(
        "llm_hidden_size and llm_vocab_size must be positive.");
  }
  if (config.delay_tokens < 0 || config.right_pad_extra_tokens < 0) {
    return absl::InvalidArgumentError(
        "delay_tokens and right_pad_extra_tokens must be non-negative.");
  }
  if (config.left_pad_tokens < 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "left_pad_tokens must be at least 1, got ", config.left_pad_tokens));
  }

  // Validate all derived sums, products, and downstream tensor element counts
  // in 64-bit arithmetic before any `int` helper or buffer allocation runs.
  ABSL_RETURN_IF_ERROR(ValidateDerivedBufferBounds(config));
  if (config.num_special_tokens < 0 ||
      config.num_special_tokens > config.llm_vocab_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("num_special_tokens must be in [0, llm_vocab_size], got ",
                     config.num_special_tokens,
                     " (llm_vocab_size=", config.llm_vocab_size, ")."));
  }
  if (config.bos_token_id < 0 || config.bos_token_id >= config.llm_vocab_size ||
      config.eos_token_id < 0 || config.eos_token_id >= config.llm_vocab_size ||
      config.streaming_pad_token_id < 0 ||
      config.streaming_pad_token_id >= config.llm_vocab_size) {
    return absl::InvalidArgumentError(
        "bos_token_id, eos_token_id, and streaming_pad_token_id must be in "
        "[0, llm_vocab_size).");
  }
  if (config.bos_token_id == config.eos_token_id ||
      config.bos_token_id == config.streaming_pad_token_id ||
      config.eos_token_id == config.streaming_pad_token_id) {
    return absl::InvalidArgumentError(
        "bos_token_id, eos_token_id, and streaming_pad_token_id must be "
        "distinct.");
  }
  return absl::OkStatus();
}

}  // namespace litert::omni::speech2text
