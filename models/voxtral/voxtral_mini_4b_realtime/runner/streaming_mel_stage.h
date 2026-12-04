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

#ifndef MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_STREAMING_MEL_STAGE_H_
#define MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_STREAMING_MEL_STAGE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/io_types.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/speech2text/audio_input_source_drainer.h"
#include "support/preprocessor/audio_preprocessor_miniaudio.h"

namespace litert::omni::speech2text {

// Streaming frontend stage for Voxtral-Mini-4B-Realtime.
//
// Consumes `AudioInputMetadata`, `AudioInput`, and `EndOfInput` /
// `EndOfInputTurn` items from an `OmniSession::InputSource`, resamples mono PCM
// to `config.sample_rate_hz` (16 kHz), prepends `left_pad_tokens * 1280`
// silence samples before chunk 0, computes a centered 400-point periodic Hann
// power STFT (`hop_length = 160`, dropping the trailing frame) with 128 Slaney
// mel bins normalized using Voxtral's fixed `global_log_mel_max = 1.5`, and
// emits `[1, n_mels, mel_frames_per_token]` (`[1, 128, 8]`) `VoxtralMelChunk`
// items. On stream end or `Flush()`, aligns the real PCM sample count to `1280`
// and appends `(delay_tokens + 1 + right_pad_extra_tokens) * 1280` silence
// samples. Handles one utterance per `Reset()`.
class StreamingMelStage : public SingleThreadedStageWithDeque<VoxtralMelChunk> {
 public:
  static absl::StatusOr<std::unique_ptr<StreamingMelStage>> Create(
      const VoxtralRealtimeModelConfig& config,
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source);

  ~StreamingMelStage() override = default;

 protected:
  void ResetInternal() override;
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;

 private:
  StreamingMelStage(
      const VoxtralRealtimeModelConfig& config,
      std::unique_ptr<support::AudioPreprocessorMiniAudio> absl_nonnull
      preprocessor,
      std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
      std::unique_ptr<asr::AudioInputSourceDrainer> absl_nonnull drainer);

  absl::Status DrainAvailableInputs();
  void AppendMono16kPcm(absl::Span<const float> mono_16k);
  void FinalizeStreamPaddingIfNeeded();
  size_t SamplesNeededForNextToken() const;
  bool HasReadyTokenInBuffer() const;
  absl::StatusOr<std::vector<float>> ConsumeNextMelBatch(
      size_t num_tokens, size_t consume_samples);
  VoxtralMelChunk BuildNormalizedMelChunk(absl::Span<const float> raw_ln_mel,
                                          size_t token_offset, bool is_last);
  absl::Status EmitAvailableTokens();

  const VoxtralRealtimeModelConfig config_;
  const int left_stft_pad_;
  const int right_stft_pad_;

  std::unique_ptr<support::AudioPreprocessorMiniAudio> absl_nonnull
  preprocessor_;
  std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source_;
  std::unique_ptr<asr::AudioInputSourceDrainer> absl_nonnull drainer_;

  bool started_stream_ = false;
  bool first_window_emitted_ = false;
  bool stream_finalized_ = false;

  int64_t real_pcm_samples_ = 0;
  int64_t next_token_index_ = 0;

  // Holds STFT-ready samples waiting to be consumed in whole-token increments.
  std::vector<float> stft_ready_pcm_;
  size_t stft_ready_offset_ = 0;
};

}  // namespace litert::omni::speech2text

#endif  // MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_STREAMING_MEL_STAGE_H_
