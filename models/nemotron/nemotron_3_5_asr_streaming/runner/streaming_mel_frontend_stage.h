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

#ifndef MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_STREAMING_MEL_FRONTEND_STAGE_H_
#define MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_STREAMING_MEL_FRONTEND_STAGE_H_

#include <cstddef>
#include <memory>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/io_types.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/speech2text/audio_input_source_drainer.h"
#include "omni/utils/audio_utils.h"
#include "support/preprocessor/audio_preprocessor_miniaudio.h"

namespace litert::omni::asr {

// Source stage (`stages[0]`) that consumes streaming `AudioInput` chunks from
// `OmniSession::InputSource`, applies continuous 1-sample preemphasis, extracts
// centered Slaney log-mel frames via `AudioPreprocessorMiniAudio` (with zero
// mel normalization), and emits fixed-shape `MelChunk` windows matching
// `NemotronAsrStreamingFeatureExtractor` and `Nemotron3_5AsrProcessor`.
class StreamingMelFrontendStage
    : public SingleThreadedStageWithDeque<MelChunk> {
 public:
  static absl::StatusOr<std::unique_ptr<StreamingMelFrontendStage>> Create(
      const Nemotron35AsrStreamingModelConfig& config,
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source);

  ~StreamingMelFrontendStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;
  void ResetInternal() override;

 private:
  StreamingMelFrontendStage(
      const Nemotron35AsrStreamingModelConfig& config,
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
      std::unique_ptr<AudioInputSourceDrainer> absl_nonnull drainer,
      std::unique_ptr<
          ::litert::support::AudioPreprocessorMiniAudio> absl_nonnull
      mel_preprocessor);

  int TargetRealMelFrames(bool is_first_chunk) const;
  size_t MinSamplesForFrame(size_t mel_frame_idx) const;
  bool HasReadyChunk() const;

  absl::Status AppendPcmSamples(absl::Span<const float> pcm_samples);
  absl::Status MaterializeMelFramesUpTo(size_t target_mel_frames);
  absl::StatusOr<MelChunk> PopNextMelChunk();

  const int num_mel_bins_;
  const int win_length_;
  const int hop_length_;
  const float preemphasis_;
  const int subsampling_factor_;
  const int encoder_chunk_frames_;
  const int mel_frames_first_chunk_;
  const int mel_frames_per_chunk_;
  const int mel_prepend_zero_frames_;
  const int center_pad_left_;

  std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source_;
  std::unique_ptr<AudioInputSourceDrainer> absl_nonnull drainer_;
  std::unique_ptr<::litert::support::AudioPreprocessorMiniAudio> absl_nonnull
  mel_preprocessor_;

  ContinuousPreemphasisState preemph_state_;

  // Pre-emphasized PCM samples queued for the next batched
  // `AudioPreprocessorMiniAudio::Preprocess` call.
  std::vector<float> pending_preemph_samples_;
  size_t fed_samples_ = 0;
  size_t total_real_samples_ = 0;

  // Unconsumed row-major `[frame, num_mel_bins]` log-mel frames starting at
  // global mel frame index `mel_queue_start_frame_`.
  std::vector<float> mel_queue_;
  std::vector<float> scratch_mel_output_;
  size_t mel_queue_start_frame_ = 0;
  size_t emitted_mel_frames_ = 0;
  size_t next_mel_frame_ = 0;

  bool is_first_chunk_ = true;
  bool flushed_ = false;
};

}  // namespace litert::omni::asr

#endif  // MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_STREAMING_MEL_FRONTEND_STAGE_H_
