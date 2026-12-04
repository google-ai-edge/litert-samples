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

#ifndef MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_NEMOTRON_3_5_ASR_STREAMING_MODEL_CONFIG_H_
#define MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_NEMOTRON_3_5_ASR_STREAMING_MODEL_CONFIG_H_

#include <cstdint>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"

namespace litert::omni::asr {

// Shared ModelResources keys for the split encoder and RNN-T decoder models.
inline constexpr absl::string_view kResourceEncoder = "encoder";
inline constexpr absl::string_view kResourceDecoder = "decoder";

// Subgraph signature names in the TF_LITE_ENCODER_DECODER model.
inline constexpr absl::string_view kSigEncode = "encode";
inline constexpr absl::string_view kSigPredict = "predict";
inline constexpr absl::string_view kSigJoint = "joint";

// Signature tensor names for `encode`.
inline constexpr absl::string_view kEncodeInMelChunk = "mel_chunk";
inline constexpr absl::string_view kEncodeInIsFirstChunk = "is_first_chunk";
inline constexpr absl::string_view kEncodeInCacheK = "cache_k";
inline constexpr absl::string_view kEncodeInCacheV = "cache_v";
inline constexpr absl::string_view kEncodeInCacheConv = "cache_conv";
inline constexpr absl::string_view kEncodeInSubCache0 = "sub_cache_0";
inline constexpr absl::string_view kEncodeInSubCache1 = "sub_cache_1";
inline constexpr absl::string_view kEncodeInSubCache2 = "sub_cache_2";
inline constexpr absl::string_view kEncodeInCacheLen = "cache_len";
inline constexpr absl::string_view kEncodeInPromptOneHot = "prompt_one_hot";

inline constexpr absl::string_view kEncodeOutEncOut = "enc_out";
inline constexpr absl::string_view kEncodeOutCacheK = "cache_k_out";
inline constexpr absl::string_view kEncodeOutCacheV = "cache_v_out";
inline constexpr absl::string_view kEncodeOutCacheConv = "cache_conv_out";
inline constexpr absl::string_view kEncodeOutSubCache0 = "sub_cache_0_out";
inline constexpr absl::string_view kEncodeOutSubCache1 = "sub_cache_1_out";
inline constexpr absl::string_view kEncodeOutSubCache2 = "sub_cache_2_out";

// Signature tensor names for `predict`.
inline constexpr absl::string_view kPredictInTokenId = "token_id";
inline constexpr absl::string_view kPredictInH = "h_in";
inline constexpr absl::string_view kPredictInC = "c_in";

inline constexpr absl::string_view kPredictOutDecOut = "dec_out";
inline constexpr absl::string_view kPredictOutH = "h_out";
inline constexpr absl::string_view kPredictOutC = "c_out";

// Signature tensor names for `joint`.
inline constexpr absl::string_view kJointInEncFrame = "enc_frame";
inline constexpr absl::string_view kJointInDecOut = "dec_out";
inline constexpr absl::string_view kJointOutLogits = "logits";

// Default runtime hyperparameters for `nvidia/nemotron-3.5-asr-streaming-0.6b`.
inline constexpr int kDefaultSampleRateHz = 16000;
inline constexpr int kDefaultNumMelBins = 128;
inline constexpr int kDefaultWinLength = 400;
inline constexpr int kDefaultHopLength = 160;
inline constexpr int kDefaultNFft = 512;
inline constexpr float kDefaultPreemphasis = 0.97f;
inline constexpr float kDefaultLogZeroGuard = 5.960464477539063e-08f;  // 2^-24

inline constexpr int kDefaultSubsamplingFactor = 8;
inline constexpr int kDefaultLeftContextFrames = 56;
inline constexpr int kDefaultNumLookaheadTokens = 3;

inline constexpr int kDefaultNumPrompts = 128;
inline constexpr int32_t kDefaultPromptId = 101;  // "auto"

inline constexpr int kDefaultDecoderHiddenSize = 640;
inline constexpr int kDefaultVocabSize = 13088;  // 13087 BPE + 1 RNN-T blank
inline constexpr int32_t kDefaultBlankTokenId = 13087;
inline constexpr int kDefaultMaxSymbolsPerStep = 10;
inline constexpr bool kDefaultSkipSpecialTokens = true;

// Runtime configuration for Nemotron-3.5-ASR-Streaming sessions.
struct Nemotron35AsrStreamingModelConfig {
  int sample_rate_hz = kDefaultSampleRateHz;
  int num_mel_bins = kDefaultNumMelBins;
  int win_length = kDefaultWinLength;
  int hop_length = kDefaultHopLength;
  int n_fft = kDefaultNFft;
  float preemphasis = kDefaultPreemphasis;
  float log_zero_guard = kDefaultLogZeroGuard;

  int subsampling_factor = kDefaultSubsamplingFactor;
  int left_context_frames = kDefaultLeftContextFrames;
  int num_lookahead_tokens = kDefaultNumLookaheadTokens;

  int num_prompts = kDefaultNumPrompts;
  int32_t default_prompt_id = kDefaultPromptId;
  absl::flat_hash_map<std::string, int32_t> prompt_dictionary;

  int decoder_hidden_size = kDefaultDecoderHiddenSize;
  int vocab_size = kDefaultVocabSize;
  int32_t blank_token_id = kDefaultBlankTokenId;
  int max_symbols_per_step = kDefaultMaxSymbolsPerStep;
  bool skip_special_tokens = kDefaultSkipSpecialTokens;

  Nemotron35AsrStreamingModelConfig();

  // Number of subsampled encoder frames emitted per static chunk (`C = r + 1`).
  int encoder_chunk_frames() const { return num_lookahead_tokens + 1; }

  // Number of real mel frames in Chunk 0 (`1 + S * r`, before 7-zero prepend).
  int mel_frames_first_chunk() const {
    return 1 + subsampling_factor * num_lookahead_tokens;
  }

  // Static mel frame count passed to `encode` on every chunk (`S * (r + 1)`).
  int mel_frames_per_chunk() const {
    return subsampling_factor * encoder_chunk_frames();
  }

  // Leading zero mel frames prepended to Chunk 0 (`S - 1`).
  int mel_prepend_zero_frames() const { return subsampling_factor - 1; }

  absl::Status Validate() const;

  // Resolves an optional language tag (or `"auto"`) into a validated prompt
  // index in `[0, num_prompts)`. Empty `language` selects `default_prompt_id`.
  absl::StatusOr<int32_t> ResolvePromptId(absl::string_view language) const;
};

}  // namespace litert::omni::asr

#endif  // MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_NEMOTRON_3_5_ASR_STREAMING_MODEL_CONFIG_H_
