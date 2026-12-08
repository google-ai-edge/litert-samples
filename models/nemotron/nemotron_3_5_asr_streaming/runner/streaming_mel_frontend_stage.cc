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

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/streaming_mel_frontend_stage.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/io_types.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/omni_session.h"
#include "omni/speech2text/audio_input_source_drainer.h"
#include "omni/utils/audio_utils.h"
#include "support/preprocessor/audio_preprocessor_miniaudio.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/io_types.h"

namespace litert::omni::asr {
namespace {

int ComputeValidEncoderFrames(int subsampling_factor, int encoder_chunk_frames,
                              bool is_first_chunk, int real_frames_in_chunk,
                              int target_real_frames) {
  if (real_frames_in_chunk == target_real_frames) {
    return encoder_chunk_frames;
  }
  const int valid = is_first_chunk
                        ? (1 + (real_frames_in_chunk + subsampling_factor - 2) /
                                   subsampling_factor)
                        : ((real_frames_in_chunk + subsampling_factor - 1) /
                           subsampling_factor);
  return std::clamp(valid, 1, encoder_chunk_frames);
}

}  // namespace

absl::StatusOr<std::unique_ptr<StreamingMelFrontendStage>>
StreamingMelFrontendStage::Create(
    const Nemotron35AsrStreamingModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source) {
  if (input_source == nullptr) {
    return absl::InvalidArgumentError("input_source must not be null.");
  }
  ABSL_RETURN_IF_ERROR(config.Validate());
  ABSL_ASSIGN_OR_RETURN(auto drainer,
                        AudioInputSourceDrainer::Create(input_source.get(),
                                                        config.sample_rate_hz));
  ABSL_ASSIGN_OR_RETURN(
      auto mel_preprocessor,
      ::litert::support::AudioPreprocessorMiniAudio::Create(
          BuildNemoLogMelPreprocessorConfig(
              config.sample_rate_hz, config.win_length, config.hop_length,
              config.n_fft, config.num_mel_bins, config.log_zero_guard)));
  return absl::WrapUnique(new StreamingMelFrontendStage(
      config, std::move(input_source), std::move(drainer),
      std::move(mel_preprocessor)));
}

StreamingMelFrontendStage::StreamingMelFrontendStage(
    const Nemotron35AsrStreamingModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::unique_ptr<AudioInputSourceDrainer> absl_nonnull drainer,
    std::unique_ptr<::litert::support::AudioPreprocessorMiniAudio> absl_nonnull
    mel_preprocessor)
    : num_mel_bins_(config.num_mel_bins),
      win_length_(config.win_length),
      hop_length_(config.hop_length),
      preemphasis_(config.preemphasis),
      subsampling_factor_(config.subsampling_factor),
      encoder_chunk_frames_(config.encoder_chunk_frames()),
      mel_frames_first_chunk_(config.mel_frames_first_chunk()),
      mel_frames_per_chunk_(config.mel_frames_per_chunk()),
      mel_prepend_zero_frames_(config.mel_prepend_zero_frames()),
      center_pad_left_((config.n_fft / 2) -
                       ((config.n_fft - config.win_length) / 2)),
      input_source_(std::move(input_source)),
      drainer_(std::move(drainer)),
      mel_preprocessor_(std::move(mel_preprocessor)) {
  pending_preemph_samples_.assign(static_cast<size_t>(center_pad_left_), 0.0f);
}

int StreamingMelFrontendStage::TargetRealMelFrames(bool is_first_chunk) const {
  return is_first_chunk ? mel_frames_first_chunk_ : mel_frames_per_chunk_;
}

size_t StreamingMelFrontendStage::MinSamplesForFrame(
    size_t mel_frame_idx) const {
  const size_t hop = static_cast<size_t>(hop_length_);
  const size_t min_for_length = (mel_frame_idx + 1) * hop;
  const int64_t highest_nonzero_idx =
      static_cast<int64_t>(mel_frame_idx) * static_cast<int64_t>(hop) -
      static_cast<int64_t>(center_pad_left_) +
      static_cast<int64_t>(win_length_);
  const size_t min_for_window =
      highest_nonzero_idx > 0 ? static_cast<size_t>(highest_nonzero_idx) : 0;
  return std::max(min_for_length, min_for_window);
}

bool StreamingMelFrontendStage::HasReadyChunk() const {
  const size_t total_valid_mel_frames =
      total_real_samples_ / static_cast<size_t>(hop_length_);
  if (next_mel_frame_ >= total_valid_mel_frames) {
    return false;
  }
  if (flushed_ || drainer_->end_of_input()) {
    return true;
  }
  const size_t target_frames =
      static_cast<size_t>(TargetRealMelFrames(is_first_chunk_));
  return total_real_samples_ >=
         MinSamplesForFrame(next_mel_frame_ + target_frames - 1);
}

bool StreamingMelFrontendStage::NeedScheduleInternal() const {
  if (!flushed_ && drainer_->NeedSchedule()) {
    return true;
  }
  return HasReadyChunk();
}

absl::Status StreamingMelFrontendStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

  ABSL_RETURN_IF_ERROR(drainer_->Drain(
      /*stop_when_ready=*/true, [this] { return HasReadyChunk(); },
      [this](absl::Span<const float> pcm) { return AppendPcmSamples(pcm); }));
  if (!HasReadyChunk()) {
    if (flushed_ || drainer_->end_of_input()) {
      return absl::OutOfRangeError("End of audio input stream.");
    }
    return absl::NotFoundError(
        "Insufficient audio samples buffered for next streaming mel chunk.");
  }
  ABSL_ASSIGN_OR_RETURN(MelChunk chunk, PopNextMelChunk());
  PushOutput(std::move(chunk));
  return absl::OkStatus();
}

absl::Status StreamingMelFrontendStage::FlushInternal() {
  ABSL_RETURN_IF_ERROR(drainer_->Drain(
      /*stop_when_ready=*/false, [this] { return HasReadyChunk(); },
      [this](absl::Span<const float> pcm) { return AppendPcmSamples(pcm); }));
  flushed_ = true;
  while (HasReadyChunk()) {
    ABSL_ASSIGN_OR_RETURN(MelChunk chunk, PopNextMelChunk());
    PushOutput(std::move(chunk));
  }
  return absl::OkStatus();
}

void StreamingMelFrontendStage::ResetInternal() {
  drainer_->Reset();
  mel_preprocessor_->Reset();
  preemph_state_.Reset();
  pending_preemph_samples_.assign(static_cast<size_t>(center_pad_left_), 0.0f);
  fed_samples_ = 0;
  total_real_samples_ = 0;
  mel_queue_.clear();
  mel_queue_start_frame_ = 0;
  emitted_mel_frames_ = 0;
  next_mel_frame_ = 0;
  is_first_chunk_ = true;
  flushed_ = false;
}

absl::Status StreamingMelFrontendStage::AppendPcmSamples(
    absl::Span<const float> pcm_samples) {
  ABSL_RETURN_IF_ERROR(ApplyContinuousPreemphasis(
      pcm_samples, preemphasis_, preemph_state_, pending_preemph_samples_));
  total_real_samples_ += pcm_samples.size();
  return absl::OkStatus();
}

absl::Status StreamingMelFrontendStage::MaterializeMelFramesUpTo(
    size_t target_mel_frames) {
  if (emitted_mel_frames_ >= target_mel_frames) {
    return absl::OkStatus();
  }
  const size_t required_fed_samples =
      static_cast<size_t>(win_length_) +
      (target_mel_frames - 1) * static_cast<size_t>(hop_length_);
  const size_t available_fed_samples =
      fed_samples_ + pending_preemph_samples_.size();
  if (available_fed_samples < required_fed_samples) {
    // Post-preemphasis tail zero-padding on stream flush (`y[t] = 0.0f` for
    // `t >= total_real_samples_`), avoiding any `-0.97 * x[-1]` DC spike.
    pending_preemph_samples_.resize(
        pending_preemph_samples_.size() +
            (required_fed_samples - available_fed_samples),
        0.0f);
  }

  const size_t batch_samples = pending_preemph_samples_.size();
  ::litert::support::InputAudio input_audio(
      std::move(pending_preemph_samples_));
  pending_preemph_samples_.clear();

  ABSL_ASSIGN_OR_RETURN(::litert::support::InputAudio processed,
                        mel_preprocessor_->Preprocess(input_audio));
  fed_samples_ += batch_samples;

  ABSL_ASSIGN_OR_RETURN(const TensorBuffer* mel_tensor,
                        processed.GetPreprocessedAudioTensor());
  if (auto copied = ::litert::support::CopyFromTensorBufferInPlace<float>(
          *mel_tensor, scratch_mel_output_);
      !copied.HasValue()) {
    return absl::InternalError(
        "Failed to copy log-mel features from TensorBuffer.");
  }

  const size_t num_mel_bins = static_cast<size_t>(num_mel_bins_);
  mel_queue_.insert(mel_queue_.end(), scratch_mel_output_.begin(),
                    scratch_mel_output_.end());
  emitted_mel_frames_ += scratch_mel_output_.size() / num_mel_bins;
  return absl::OkStatus();
}

absl::StatusOr<MelChunk> StreamingMelFrontendStage::PopNextMelChunk() {
  const bool first_chunk = is_first_chunk_;
  const int target_real_frames = TargetRealMelFrames(first_chunk);
  const size_t total_valid_mel_frames =
      total_real_samples_ / static_cast<size_t>(hop_length_);
  const size_t remaining_valid = total_valid_mel_frames - next_mel_frame_;
  const int real_frames_in_chunk = static_cast<int>(std::min<size_t>(
      remaining_valid, static_cast<size_t>(target_real_frames)));

  const size_t target_end_frame =
      next_mel_frame_ + static_cast<size_t>(real_frames_in_chunk);
  ABSL_RETURN_IF_ERROR(MaterializeMelFramesUpTo(target_end_frame));
  if (emitted_mel_frames_ < target_end_frame) {
    return absl::InternalError(
        absl::StrCat("AudioPreprocessorMiniAudio emitted ", emitted_mel_frames_,
                     " frames, fewer than required ", target_end_frame, "."));
  }

  const int prepend_zeros = first_chunk ? mel_prepend_zero_frames_ : 0;
  const size_t num_mel_bins = static_cast<size_t>(num_mel_bins_);

  MelChunk chunk;
  chunk.is_first_chunk = first_chunk;
  chunk.mel_features.assign(
      static_cast<size_t>(mel_frames_per_chunk_) * num_mel_bins, 0.0f);

  const size_t src_frame_offset = next_mel_frame_ - mel_queue_start_frame_;
  const float* src_ptr = mel_queue_.data() + src_frame_offset * num_mel_bins;
  float* dst_ptr = chunk.mel_features.data() +
                   static_cast<size_t>(prepend_zeros) * num_mel_bins;
  std::copy_n(src_ptr, static_cast<size_t>(real_frames_in_chunk) * num_mel_bins,
              dst_ptr);

  chunk.valid_enc_frames = ComputeValidEncoderFrames(
      subsampling_factor_, encoder_chunk_frames_, first_chunk,
      real_frames_in_chunk, target_real_frames);

  next_mel_frame_ = target_end_frame;
  is_first_chunk_ = false;
  if (next_mel_frame_ == emitted_mel_frames_) {
    mel_queue_.clear();
    mel_queue_start_frame_ = next_mel_frame_;
  } else if (next_mel_frame_ - mel_queue_start_frame_ >= 64) {
    const size_t drop_floats =
        (next_mel_frame_ - mel_queue_start_frame_) * num_mel_bins;
    mel_queue_.erase(mel_queue_.begin(),
                     mel_queue_.begin() + static_cast<ptrdiff_t>(drop_floats));
    mel_queue_start_frame_ = next_mel_frame_;
  }
  return chunk;
}

}  // namespace litert::omni::asr
