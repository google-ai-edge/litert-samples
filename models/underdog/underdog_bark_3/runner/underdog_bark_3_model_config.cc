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

#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::asr::bark {

absl::Status UnderdogBark3ModelConfig::Validate() const {
  if (sample_rate_hz <= 0 || num_mel_bins <= 0 || hop_length <= 0 ||
      subsampling_factor <= 0) {
    return absl::InvalidArgumentError(
        "sample_rate_hz, num_mel_bins, hop_length, and subsampling_factor must "
        "be positive.");
  }
  if (window_mel_frames.empty()) {
    return absl::InvalidArgumentError("window_mel_frames must not be empty.");
  }
  int previous = 0;
  for (const int frames : window_mel_frames) {
    if (frames <= previous || frames <= kMinMelFrames ||
        frames % subsampling_factor != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "window_mel_frames must be strictly increasing multiples of "
          "subsampling_factor above ",
          kMinMelFrames, "; got ", frames, "."));
    }
    previous = frames;
  }
  if (decoder_hidden_size <= 0 || vocab_size <= 1 || num_durations <= 1 ||
      max_symbols_per_step <= 0) {
    return absl::InvalidArgumentError(
        "decoder_hidden_size > 0, vocab_size > 1, num_durations > 1, and "
        "max_symbols_per_step > 0 are required.");
  }
  if (blank_token_id < 0 || blank_token_id >= vocab_size || eos_token_id < 0 ||
      eos_token_id >= vocab_size || eos_token_id == blank_token_id) {
    return absl::InvalidArgumentError(
        "blank_token_id and eos_token_id must be distinct and in "
        "[0, vocab_size).");
  }

  // The largest window bounds every derived buffer size.
  const int64_t largest = window_mel_frames.back();
  ABSL_RETURN_IF_ERROR(CheckedProductAtMost({largest, hop_length},
                                            kMaxFloatBufferElements,
                                            "window audio samples")
                           .status());
  ABSL_RETURN_IF_ERROR(CheckedProductAtMost({largest, num_mel_bins},
                                            kMaxFloatBufferElements,
                                            "window mel features")
                           .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({largest / subsampling_factor, decoder_hidden_size},
                           kMaxFloatBufferElements, "window encoder frames")
          .status());
  return CheckedNonNegSum(vocab_size, num_durations,
                          std::numeric_limits<int>::max(), "joint logits")
      .status();
}

size_t UnderdogBark3ModelConfig::WindowIndexForSamples(
    size_t num_samples) const {
  for (size_t i = 0; i + 1 < num_windows(); ++i) {
    if (num_samples <= window_samples(i)) {
      return i;
    }
  }
  return num_windows() - 1;
}

int UnderdogBark3ModelConfig::ValidEncoderFrames(size_t num_samples) const {
  const size_t mel_frames = num_samples / static_cast<size_t>(hop_length);
  const size_t factor = static_cast<size_t>(subsampling_factor);
  return static_cast<int>((mel_frames + factor - 1) / factor);
}

std::string UnderdogBark3ModelConfig::FeaturesSignature(size_t index) const {
  return absl::StrCat(kSigFeaturesPrefix, window_mel_frames[index]);
}

std::string UnderdogBark3ModelConfig::EncodeSignature(size_t index) const {
  return absl::StrCat(kSigEncodePrefix, window_mel_frames[index]);
}

}  // namespace litert::omni::asr::bark
