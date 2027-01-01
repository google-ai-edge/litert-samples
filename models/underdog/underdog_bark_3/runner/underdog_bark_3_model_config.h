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

#ifndef MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_UNDERDOG_BARK_3_MODEL_CONFIG_H_
#define MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_UNDERDOG_BARK_3_MODEL_CONFIG_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/string_view.h"

namespace litert::omni::asr::bark {

// Pipeline stages run concurrently, so each one owns a compiled model.
inline constexpr absl::string_view kResourceFrontend = "frontend";
inline constexpr absl::string_view kResourceEncoder = "encoder";
inline constexpr absl::string_view kResourceDecoder = "decoder";

// Signature names. Window signatures carry their mel frame count as a suffix,
// for example `features_1000` and `encode_1000`.
inline constexpr absl::string_view kSigFeaturesPrefix = "features_";
inline constexpr absl::string_view kSigEncodePrefix = "encode_";
inline constexpr absl::string_view kSigPredict = "predict";
inline constexpr absl::string_view kSigJoint = "joint";

inline constexpr absl::string_view kFeaturesInAudio = "audio";
inline constexpr absl::string_view kFeaturesInNumValid = "n_valid";
inline constexpr absl::string_view kFeaturesOutFeatures = "features";
inline constexpr absl::string_view kFeaturesOutMelMask = "mel_mask";

inline constexpr absl::string_view kEncodeInFeatures = "features";
inline constexpr absl::string_view kEncodeInMelMask = "mel_mask";
inline constexpr absl::string_view kEncodeOutEnc = "enc";

inline constexpr absl::string_view kPredictInToken = "token";
inline constexpr absl::string_view kPredictInH = "h";
inline constexpr absl::string_view kPredictInC = "c";
inline constexpr absl::string_view kPredictOutDecOut = "dec_out";
inline constexpr absl::string_view kPredictOutH = "h_out";
inline constexpr absl::string_view kPredictOutC = "c_out";

inline constexpr absl::string_view kJointInEncFrame = "enc_frame";
inline constexpr absl::string_view kJointInDecOut = "dec_out";
inline constexpr absl::string_view kJointOutLogits = "logits";

inline constexpr int kDefaultSampleRateHz = 16000;
inline constexpr int kDefaultNumMelBins = 128;
inline constexpr int kDefaultHopLength = 160;
inline constexpr int kDefaultShortWindowMelFrames = 1000;  // 10 s
inline constexpr int kDefaultLongWindowMelFrames = 3000;   // 30 s
inline constexpr int kDefaultSubsamplingFactor = 8;
inline constexpr int kDefaultDecoderHiddenSize = 640;
inline constexpr int kDefaultVocabSize = 8193;  // 8192 tokens + blank
inline constexpr int32_t kDefaultBlankTokenId = 8192;
inline constexpr int32_t kDefaultEosTokenId = 3;
inline constexpr int kDefaultNumDurations = 5;
inline constexpr int kDefaultMaxSymbolsPerStep = 10;

// Feature normalization divides by `valid_mel_frames - 1`, so a window needs at
// least two valid mel frames.
inline constexpr int kMinMelFrames = 2;

struct UnderdogBark3ModelConfig {
  int sample_rate_hz = kDefaultSampleRateHz;
  int num_mel_bins = kDefaultNumMelBins;
  int hop_length = kDefaultHopLength;
  std::vector<int> window_mel_frames = {kDefaultShortWindowMelFrames,
                                        kDefaultLongWindowMelFrames};
  int subsampling_factor = kDefaultSubsamplingFactor;

  int decoder_hidden_size = kDefaultDecoderHiddenSize;
  int vocab_size = kDefaultVocabSize;
  int32_t blank_token_id = kDefaultBlankTokenId;
  int32_t eos_token_id = kDefaultEosTokenId;
  int num_durations = kDefaultNumDurations;
  int max_symbols_per_step = kDefaultMaxSymbolsPerStep;
  bool skip_special_tokens = true;

  absl::Status Validate() const;

  size_t num_windows() const { return window_mel_frames.size(); }

  // Static audio input length of window `index`.
  size_t window_samples(size_t index) const {
    return static_cast<size_t>(window_mel_frames[index]) *
           static_cast<size_t>(hop_length);
  }

  // Encoder frames produced by window `index`.
  int encoder_frames(size_t index) const {
    return window_mel_frames[index] / subsampling_factor;
  }

  // Length of the consecutive windows a long recording is cut into: one hop
  // less than the largest static audio input, as in the reference pipeline.
  size_t max_chunk_samples() const {
    return window_samples(num_windows() - 1) - static_cast<size_t>(hop_length);
  }

  // Shorter remainders hold too few mel frames to normalize and are dropped.
  size_t min_chunk_samples() const {
    return static_cast<size_t>(kMinMelFrames) * static_cast<size_t>(hop_length);
  }

  // Index of the smallest window whose audio input holds `num_samples`.
  size_t WindowIndexForSamples(size_t num_samples) const;

  // Encoder frames covering `num_samples` of real audio.
  int ValidEncoderFrames(size_t num_samples) const;

  std::string FeaturesSignature(size_t index) const;
  std::string EncodeSignature(size_t index) const;
};

}  // namespace litert::omni::asr::bark

#endif  // MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_UNDERDOG_BARK_3_MODEL_CONFIG_H_
