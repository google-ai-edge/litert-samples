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

#include "models/voxtral/voxtral_mini_4b_realtime/runner/streaming_mel_stage.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <utility>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/io_types.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/omni_session.h"
#include "omni/speech2text/audio_input_source_drainer.h"
#include "omni/utils/audio_utils.h"
#include "support/preprocessor/audio_preprocessor.h"
#include "support/preprocessor/audio_preprocessor_miniaudio.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/io_types.h"

namespace litert::omni::speech2text {
namespace {

constexpr float kMelFloorLinear = 1e-10f;

support::AudioPreprocessorConfig BuildVoxtralPreprocessorConfig(
    const VoxtralRealtimeModelConfig& config) {
  support::AudioPreprocessorConfig pre_cfg =
      CreateWhisperAudioPreprocessorConfig(
          config.sample_rate_hz, config.n_fft, config.hop_length, config.n_mels,
          /*mel_floor=*/std::log(kMelFloorLinear));
  pre_cfg.SetAddFloorToMelBeforeLog(false);
  pre_cfg.SetBufferLastFrame(true);
  return pre_cfg;
}

}  // namespace

absl::StatusOr<std::unique_ptr<StreamingMelStage>> StreamingMelStage::Create(
    const VoxtralRealtimeModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source) {
  if (input_source == nullptr) {
    return absl::InvalidArgumentError("input_source must not be null.");
  }
  ABSL_RETURN_IF_ERROR(ValidateVoxtralRealtimeModelConfig(config));

  ABSL_ASSIGN_OR_RETURN(auto drainer,
                        asr::AudioInputSourceDrainer::Create(
                            input_source.get(), config.sample_rate_hz));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<support::AudioPreprocessorMiniAudio> preprocessor,
      support::AudioPreprocessorMiniAudio::Create(
          BuildVoxtralPreprocessorConfig(config)));

  return absl::WrapUnique(new StreamingMelStage(config, std::move(preprocessor),
                                                std::move(input_source),
                                                std::move(drainer)));
}

StreamingMelStage::StreamingMelStage(
    const VoxtralRealtimeModelConfig& config,
    std::unique_ptr<support::AudioPreprocessorMiniAudio> absl_nonnull
    preprocessor,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::unique_ptr<asr::AudioInputSourceDrainer> absl_nonnull drainer)
    : config_(config),
      left_stft_pad_(config.n_fft / 2),
      right_stft_pad_(
          std::max(0, (config.n_fft - (config.n_fft / 2)) - config.hop_length)),
      preprocessor_(std::move(preprocessor)),
      input_source_(std::move(input_source)),
      drainer_(std::move(drainer)) {}

void StreamingMelStage::ResetInternal() {
  drainer_->Reset();
  preprocessor_->Reset();
  started_stream_ = false;
  first_window_emitted_ = false;
  stream_finalized_ = false;
  real_pcm_samples_ = 0;
  next_token_index_ = 0;
  stft_ready_pcm_.clear();
  stft_ready_offset_ = 0;
}

size_t StreamingMelStage::SamplesNeededForNextToken() const {
  if (!first_window_emitted_) {
    return static_cast<size_t>(config_.n_fft +
                               (config_.mel_frames_per_token - 1) *
                                   config_.hop_length);
  }
  return static_cast<size_t>(config_.token_pcm_samples());
}

bool StreamingMelStage::HasReadyTokenInBuffer() const {
  const size_t available = stft_ready_pcm_.size() - stft_ready_offset_;
  return available >= SamplesNeededForNextToken();
}

bool StreamingMelStage::NeedScheduleInternal() const {
  if (HasReadyTokenInBuffer()) {
    return true;
  }
  if (!stream_finalized_ && drainer_->NeedSchedule()) {
    return true;
  }
  if (drainer_->end_of_input() && !stream_finalized_ && started_stream_) {
    return true;
  }
  return false;
}

void StreamingMelStage::FinalizeStreamPaddingIfNeeded() {
  if (stream_finalized_) {
    return;
  }
  stream_finalized_ = true;

  if (!started_stream_) {
    return;
  }

  // Because `right_pad_tokens() * token_pcm_samples() >= right_stft_pad_`,
  // reflect-padding the trailing `right_stft_pad_` samples is identically zero.
  const int64_t token_samples = config_.token_pcm_samples();
  const int64_t remainder = real_pcm_samples_ % token_samples;
  const int64_t align_zeros =
      (remainder == 0) ? 0 : (token_samples - remainder);
  const int64_t right_pad_zeros =
      static_cast<int64_t>(config_.right_pad_tokens()) * token_samples;
  const size_t total_zeros =
      static_cast<size_t>(align_zeros + right_pad_zeros + right_stft_pad_);
  stft_ready_pcm_.insert(stft_ready_pcm_.end(), total_zeros, 0.0f);
}

void StreamingMelStage::AppendMono16kPcm(absl::Span<const float> mono_16k) {
  if (mono_16k.empty()) {
    return;
  }
  if (!started_stream_) {
    started_stream_ = true;
    // Because `left_pad_tokens * token_pcm_samples() >= left_stft_pad_`,
    // reflect-padding the leading `left_stft_pad_` samples is identically zero.
    const size_t leading_zeros =
        static_cast<size_t>(left_stft_pad_) +
        static_cast<size_t>(config_.left_pad_tokens) *
            static_cast<size_t>(config_.token_pcm_samples());
    stft_ready_pcm_.insert(stft_ready_pcm_.end(), leading_zeros, 0.0f);
  }
  real_pcm_samples_ += static_cast<int64_t>(mono_16k.size());
  stft_ready_pcm_.insert(stft_ready_pcm_.end(), mono_16k.begin(),
                         mono_16k.end());
}

absl::Status StreamingMelStage::DrainAvailableInputs() {
  return drainer_->Drain(
      /*stop_when_ready=*/false, [] { return false; },
      [this](absl::Span<const float> mono_16k) {
        AppendMono16kPcm(mono_16k);
        return absl::OkStatus();
      });
}

absl::StatusOr<std::vector<float>> StreamingMelStage::ConsumeNextMelBatch(
    size_t num_tokens, size_t consume_samples) {
  absl::Span<const float> pcm_slice =
      absl::MakeConstSpan(stft_ready_pcm_)
          .subspan(stft_ready_offset_, consume_samples);

  support::InputAudio input_audio(
      std::vector<float>(pcm_slice.begin(), pcm_slice.end()));
  ABSL_ASSIGN_OR_RETURN(support::InputAudio processed,
                        preprocessor_->Preprocess(input_audio));
  LITERT_ASSIGN_OR_RETURN(const TensorBuffer* mel_buf,
                          processed.GetPreprocessedAudioTensor());
  LITERT_ASSIGN_OR_RETURN(std::vector<float> raw_ln_mel,
                          support::CopyFromTensorBuffer<float>(*mel_buf));

  stft_ready_offset_ += consume_samples;
  first_window_emitted_ = true;
  if (stft_ready_offset_ == stft_ready_pcm_.size()) {
    stft_ready_pcm_.clear();
    stft_ready_offset_ = 0;
  } else if (stft_ready_offset_ >= 65536 &&
             stft_ready_offset_ * 2 >= stft_ready_pcm_.size()) {
    stft_ready_pcm_.erase(
        stft_ready_pcm_.begin(),
        stft_ready_pcm_.begin() + static_cast<ptrdiff_t>(stft_ready_offset_));
    stft_ready_offset_ = 0;
  }

  const size_t expected_elems =
      num_tokens * static_cast<size_t>(config_.mel_frames_per_token) *
      static_cast<size_t>(config_.n_mels);
  if (raw_ln_mel.size() != expected_elems) {
    return absl::InternalError(absl::StrCat(
        "Unexpected mel element count from AudioPreprocessorMiniAudio: got ",
        raw_ln_mel.size(), ", expected ", expected_elems));
  }
  return raw_ln_mel;
}

VoxtralMelChunk StreamingMelStage::BuildNormalizedMelChunk(
    absl::Span<const float> raw_ln_mel, size_t token_offset, bool is_last) {
  const size_t frames_per_token =
      static_cast<size_t>(config_.mel_frames_per_token);
  const size_t n_mels = static_cast<size_t>(config_.n_mels);
  const float inv_ln10 = 1.0f / std::numbers::ln10_v<float>;
  const float log10_floor = config_.global_log_mel_max - 8.0f;

  VoxtralMelChunk chunk;
  chunk.mel_features.resize(n_mels * frames_per_token);
  chunk.token_index = next_token_index_++;
  chunk.is_last = is_last;

  const size_t frame_base = token_offset * frames_per_token;
  for (size_t f = 0; f < frames_per_token; ++f) {
    const size_t src_row = (frame_base + f) * n_mels;
    for (size_t m = 0; m < n_mels; ++m) {
      float ln_val = raw_ln_mel[src_row + m];
      if (!std::isfinite(ln_val)) {
        ln_val = std::log(kMelFloorLinear);
      }
      const float log10_val = std::max(ln_val * inv_ln10, log10_floor);
      // Transpose `[frames, n_mels]` -> `[1, n_mels, frames]` (mel-major).
      chunk.mel_features[m * frames_per_token + f] = (log10_val + 4.0f) * 0.25f;
    }
  }
  return chunk;
}

absl::Status StreamingMelStage::EmitAvailableTokens() {
  if (!HasReadyTokenInBuffer()) {
    return absl::OkStatus();
  }

  const size_t available = stft_ready_pcm_.size() - stft_ready_offset_;
  const size_t token_samples = static_cast<size_t>(config_.token_pcm_samples());
  const size_t first_token_samples = SamplesNeededForNextToken();
  const size_t num_tokens =
      1 + (available - first_token_samples) / token_samples;
  const size_t consume_samples =
      first_token_samples + (num_tokens - 1) * token_samples;

  ABSL_ASSIGN_OR_RETURN(std::vector<float> raw_ln_mel,
                        ConsumeNextMelBatch(num_tokens, consume_samples));
  const bool no_more_tokens_after_batch =
      stream_finalized_ && !HasReadyTokenInBuffer();
  for (size_t t = 0; t < num_tokens; ++t) {
    PushOutput(BuildNormalizedMelChunk(
        raw_ln_mel, t, no_more_tokens_after_batch && (t + 1 == num_tokens)));
  }
  return absl::OkStatus();
}

absl::Status StreamingMelStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  ABSL_RETURN_IF_ERROR(DrainAvailableInputs());
  if (drainer_->end_of_input() && !stream_finalized_) {
    FinalizeStreamPaddingIfNeeded();
  }
  if (HasReadyTokenInBuffer()) {
    return EmitAvailableTokens();
  }
  if (drainer_->end_of_input() || stream_finalized_) {
    return absl::OutOfRangeError("End of audio stream reached.");
  }
  return absl::NotFoundError(
      "Insufficient buffered PCM samples for an 80 ms mel token.");
}

absl::Status StreamingMelStage::FlushInternal() {
  ABSL_RETURN_IF_ERROR(input_source_->Flush());
  ABSL_RETURN_IF_ERROR(DrainAvailableInputs());
  FinalizeStreamPaddingIfNeeded();
  return EmitAvailableTokens();
}

}  // namespace litert::omni::speech2text
