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

#include "models/lfm/lfm2_5_audio/runner/audio_stage.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "models/lfm/lfm2_5_audio/runner/io_types.h"
#include "models/lfm/lfm2_5_audio/runner/lfm2_audio_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/utils/audio_utils.h"
#include "omni/utils/tensor_utils.h"
#include "support/preprocessor/audio_preprocessor_miniaudio.h"
#include "support/util/io_types.h"

namespace litert::omni::any2any {
namespace {

constexpr float kPerFeatureNormEps = 1e-5f;

struct AudioEncoderBufferInfo {
  int chunk_frames = 0;
  bool feature_major_input = true;
};

// Applies NeMo `normalize = "per_feature"` over valid frames
// `0 .. valid_frames - 1` with Bessel sample std (`denom = valid_frames - 1`)
// and `+ 1e-5f` added to `std`.
void ApplyPerFeatureBesselNormalization(absl::Span<float> log_mel,
                                        int valid_frames, int num_mel_bins) {
  if (valid_frames <= 1) {
    absl::c_fill(log_mel, 0.0f);
    return;
  }
  for (int m = 0; m < num_mel_bins; ++m) {
    double sum = 0.0;
    for (int t = 0; t < valid_frames; ++t) {
      sum += log_mel[static_cast<size_t>(t) * num_mel_bins + m];
    }
    const double mean = sum / static_cast<double>(valid_frames);
    double sq_sum = 0.0;
    for (int t = 0; t < valid_frames; ++t) {
      const double diff =
          log_mel[static_cast<size_t>(t) * num_mel_bins + m] - mean;
      sq_sum += diff * diff;
    }
    const double std_val =
        std::sqrt(sq_sum / static_cast<double>(valid_frames - 1));
    const float inv_denom =
        static_cast<float>(1.0 / (std_val + kPerFeatureNormEps));
    for (int t = 0; t < valid_frames; ++t) {
      float& val = log_mel[static_cast<size_t>(t) * num_mel_bins + m];
      val = static_cast<float>((val - mean) * inv_denom);
    }
  }
}

absl::StatusOr<AudioEncoderBufferInfo> ValidateAudioEncoderBuffers(
    absl::Span<const TensorBuffer> input_buffers,
    absl::Span<const TensorBuffer> output_buffers,
    const Lfm2AudioModelConfig& config) {
  if (input_buffers.empty() || output_buffers.empty()) {
    return absl::InvalidArgumentError(
        "Lfm2AudioStage audio_encoder_runner must have at least 1 input and 1 "
        "output buffer.");
  }
  LITERT_ASSIGN_OR_RETURN(RankedTensorType in_type,
                          input_buffers[0].TensorType());
  if (in_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(
        "Lfm2AudioStage audio_encoder_runner input[0] must be Float32.");
  }
  const auto& in_dims = in_type.Layout().Dimensions();
  LITERT_ASSIGN_OR_RETURN(size_t in_elements, in_type.Layout().NumElements());
  if (in_elements == 0 || in_elements % config.audio_mel_bins != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Lfm2AudioStage audio_encoder_runner input size (", in_elements,
        ") is not divisible by audio_mel_bins (", config.audio_mel_bins, ")."));
  }
  if (input_buffers.size() >= 2) {
    ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
        input_buffers[1], ElementType::Int32,
        /*expected_elements=*/1, "Lfm2AudioStage audio_encoder mel_length"));
  }

  // `Lfm2ConformerEncoderModule` takes `[1, n_mels (128), T_mel]`
  // (`feature_major_input = true`). Also support `[1, T_mel, n_mels]` if a test
  // runner uses time-major layout.
  bool feature_major_input = true;
  if (in_dims.size() == 3) {
    if (in_dims[1] == config.audio_mel_bins &&
        in_dims[2] != config.audio_mel_bins) {
      feature_major_input = true;
    } else if (in_dims[2] == config.audio_mel_bins &&
               in_dims[1] != config.audio_mel_bins) {
      feature_major_input = false;
    }
  }

  LITERT_ASSIGN_OR_RETURN(RankedTensorType out_type,
                          output_buffers[0].TensorType());
  if (out_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(
        "Lfm2AudioStage audio_encoder_runner output[0] must be Float32.");
  }
  LITERT_ASSIGN_OR_RETURN(size_t out_elements, out_type.Layout().NumElements());
  if (out_elements == 0 || out_elements % config.llm_hidden_size != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Lfm2AudioStage audio_encoder_runner output size (",
                     out_elements, ") is not divisible by llm_hidden_size (",
                     config.llm_hidden_size, ")."));
  }
  if (output_buffers.size() >= 2) {
    ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
        output_buffers[1], ElementType::Int32,
        /*expected_elements=*/1, "Lfm2AudioStage audio_encoder output_length"));
  }

  return AudioEncoderBufferInfo{
      .chunk_frames = static_cast<int>(in_elements / config.audio_mel_bins),
      .feature_major_input = feature_major_input,
  };
}

void PackMelChunk(absl::Span<const float> log_mel_time_major, int start_frame,
                  int actual_frames, int chunk_frames, int mel_bins,
                  bool feature_major_input, std::vector<float>& chunk_mel) {
  absl::c_fill(chunk_mel, 0.0f);
  if (feature_major_input) {
    for (int t = 0; t < actual_frames; ++t) {
      const float* src = log_mel_time_major.data() +
                         static_cast<size_t>(start_frame + t) * mel_bins;
      for (int m = 0; m < mel_bins; ++m) {
        chunk_mel[static_cast<size_t>(m) * chunk_frames + t] = src[m];
      }
    }
    return;
  }
  const size_t copy_floats = static_cast<size_t>(actual_frames) * mel_bins;
  std::copy_n(
      log_mel_time_major.data() + static_cast<size_t>(start_frame) * mel_bins,
      copy_floats, chunk_mel.data());
}

absl::Status ValidateAudioMetadata(const AudioInputMetadata& meta) {
  if (meta.sample_rate_hz <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("AudioInputMetadata.sample_rate_hz must be positive, got ",
                     meta.sample_rate_hz));
  }
  if (meta.num_channels != 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("Lfm2AudioStage only supports mono audio "
                     "(num_channels == 1), got ",
                     meta.num_channels));
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::vector<float>> ExtractNemoLogMelSpectrogram(
    absl::Span<const float> pcm_16k, const Lfm2AudioModelConfig& config,
    int* absl_nonnull out_valid_frames) {
  if (config.audio_mel_bins <= 0 || config.audio_hop_length <= 0 ||
      config.audio_win_length <= 0 || config.audio_n_fft <= 0 ||
      config.audio_n_fft % 2 != 0 ||
      config.audio_win_length > config.audio_n_fft ||
      config.audio_input_sample_rate_hz <= 0) {
    return absl::InvalidArgumentError(
        "Invalid Lfm2AudioModelConfig parameters for NeMo log-mel extraction.");
  }

  // NeMo `FilterbankFeatures.get_seq_len(N) = floor(N / hop_length)`.
  const int valid_frames =
      static_cast<int>(pcm_16k.size()) / config.audio_hop_length;
  *out_valid_frames = valid_frames;
  if (valid_frames <= 0) {
    return std::vector<float>();
  }

  // Prepend `n_fft / 2` minus `kCenter` FFT left pad so STFT frame 0 aligns
  // with `torch.stft(..., center=True)` and apply whole-utterance pre-emphasis.
  const size_t center_pad_left =
      static_cast<size_t>((config.audio_n_fft / 2) -
                          ((config.audio_n_fft - config.audio_win_length) / 2));
  const size_t required_samples =
      static_cast<size_t>(valid_frames - 1) * config.audio_hop_length +
      static_cast<size_t>(config.audio_win_length);
  std::vector<float> padded_preemph(center_pad_left, 0.0f);
  padded_preemph.reserve(
      std::max(required_samples, center_pad_left + pcm_16k.size()));
  ContinuousPreemphasisState preemph_state;
  ABSL_RETURN_IF_ERROR(ApplyContinuousPreemphasis(
      pcm_16k, config.audio_preemph, preemph_state, padded_preemph));
  padded_preemph.resize(required_samples, 0.0f);

  const float log_guard = std::max(config.audio_log_zero_guard, 1e-30f);
  ABSL_ASSIGN_OR_RETURN(
      auto mel_preprocessor,
      support::AudioPreprocessorMiniAudio::Create(
          BuildNemoLogMelPreprocessorConfig(
              config.audio_input_sample_rate_hz, config.audio_win_length,
              config.audio_hop_length, config.audio_n_fft,
              config.audio_mel_bins, log_guard)));
  support::InputAudio input_audio(std::move(padded_preemph));
  ABSL_ASSIGN_OR_RETURN(support::InputAudio processed,
                        mel_preprocessor->Preprocess(input_audio));
  ABSL_ASSIGN_OR_RETURN(const TensorBuffer* mel_tensor,
                        processed.GetPreprocessedAudioTensor());
  ABSL_ASSIGN_OR_RETURN(
      std::vector<float> log_mel,
      ReadFloatVector(*mel_tensor,
                      static_cast<size_t>(valid_frames) * config.audio_mel_bins,
                      "ExtractNemoLogMelSpectrogram output"));
  ApplyPerFeatureBesselNormalization(absl::MakeSpan(log_mel), valid_frames,
                                     config.audio_mel_bins);
  return log_mel;
}

Lfm2AudioStage::Lfm2AudioStage(
    FanOutOutputQueue<OmniSession::Input, AudioInput>* absl_nonnull audio_queue,
    FanOutOutputQueue<OmniSession::Input, AudioInputMetadata>* absl_nonnull
        audio_input_metadata_queue,
    int chunk_frames, bool feature_major_input,
    std::unique_ptr<LiteRtRunner> absl_nonnull audio_encoder_runner,
    std::vector<TensorBuffer> audio_enc_input_buffers,
    std::vector<TensorBuffer> audio_enc_output_buffers,
    const Lfm2AudioModelConfig& config)
    : audio_queue_(*audio_queue),
      audio_input_metadata_queue_(*audio_input_metadata_queue),
      config_(config),
      hidden_dim_(config_.llm_hidden_size),
      mel_bins_(config_.audio_mel_bins),
      chunk_frames_(chunk_frames),
      feature_major_input_(feature_major_input),
      input_sample_rate_hz_(config_.audio_input_sample_rate_hz),
      audio_encoder_runner_(std::move(audio_encoder_runner)),
      audio_enc_input_buffers_(std::move(audio_enc_input_buffers)),
      audio_enc_output_buffers_(std::move(audio_enc_output_buffers)) {}

Lfm2AudioStage::~Lfm2AudioStage() = default;

absl::StatusOr<std::unique_ptr<Lfm2AudioStage>> Lfm2AudioStage::Create(
    FanOutOutputQueue<OmniSession::Input, AudioInput>* absl_nonnull audio_queue,
    FanOutOutputQueue<OmniSession::Input, AudioInputMetadata>* absl_nonnull
        audio_input_metadata_queue,
    std::unique_ptr<LiteRtRunner> absl_nonnull audio_encoder_runner,
    const Lfm2AudioModelConfig& config) {
  if (config.llm_hidden_size <= 0 || config.audio_mel_bins <= 0 ||
      config.audio_input_sample_rate_hz <= 0 ||
      config.audio_subsampling_factor <= 0) {
    return absl::InvalidArgumentError(
        "Lfm2AudioStage config dimensions and sample rate must be positive.");
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<TensorBuffer> audio_enc_input_buffers,
      audio_encoder_runner->CreateInputBuffers(/*signature_name=*/""));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<TensorBuffer> audio_enc_output_buffers,
      audio_encoder_runner->CreateOutputBuffers(/*signature_name=*/""));
  ABSL_ASSIGN_OR_RETURN(
      const AudioEncoderBufferInfo buffer_info,
      ValidateAudioEncoderBuffers(audio_enc_input_buffers,
                                  audio_enc_output_buffers, config));

  return absl::WrapUnique(new Lfm2AudioStage(
      audio_queue, audio_input_metadata_queue, buffer_info.chunk_frames,
      buffer_info.feature_major_input, std::move(audio_encoder_runner),
      std::move(audio_enc_input_buffers), std::move(audio_enc_output_buffers),
      config));
}

bool Lfm2AudioStage::NeedScheduleInternal() const {
  return !audio_queue_.Empty() || !audio_input_metadata_queue_.Empty();
}

absl::Status Lfm2AudioStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  if (!NeedScheduleInternal()) {
    return absl::NotFoundError("No audio items ready to schedule.");
  }

  while (NeedScheduleInternal()) {
    bool take_metadata = false;
    if (!audio_input_metadata_queue_.Empty()) {
      if (audio_queue_.Empty()) {
        take_metadata = true;
      } else {
        ABSL_ASSIGN_OR_RETURN(const Sequenced<AudioInputMetadata>* meta_peek,
                              audio_input_metadata_queue_.PeekFront());
        ABSL_ASSIGN_OR_RETURN(const Sequenced<AudioInput>* audio_peek,
                              audio_queue_.PeekFront());
        take_metadata = meta_peek->seqnum < audio_peek->seqnum;
      }
    }

    if (take_metadata) {
      ABSL_ASSIGN_OR_RETURN(const Sequenced<AudioInputMetadata>* meta,
                            audio_input_metadata_queue_.PeekFront());
      ABSL_RETURN_IF_ERROR(ValidateAudioMetadata(meta->item));
      input_sample_rate_hz_ = meta->item.sample_rate_hz;
      resampler_.Reset();
      const uint64_t seqnum = meta->seqnum;
      ABSL_RETURN_IF_ERROR(audio_input_metadata_queue_.PopFront().status());
      PushOutput(
          Sequenced<Lfm2AudioEmbeddingSegment>{.seqnum = seqnum, .item = {}});
    } else {
      ABSL_ASSIGN_OR_RETURN(const Sequenced<AudioInput>* seq_audio,
                            audio_queue_.PeekFront());
      const uint64_t seqnum = seq_audio->seqnum;
      Lfm2AudioEmbeddingSegment seg;
      if (!seq_audio->item.pcm_samples.empty()) {
        ABSL_ASSIGN_OR_RETURN(seg, ProcessAudio(seq_audio->item));
      }
      ABSL_RETURN_IF_ERROR(audio_queue_.PopFront().status());
      PushOutput(Sequenced<Lfm2AudioEmbeddingSegment>{
          .seqnum = seqnum,
          .item = std::move(seg),
      });
    }
  }

  return absl::OkStatus();
}

void Lfm2AudioStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  resampler_.Reset();
  input_sample_rate_hz_ = config_.audio_input_sample_rate_hz;
}

absl::StatusOr<Lfm2AudioEmbeddingSegment> Lfm2AudioStage::ProcessAudio(
    const AudioInput& audio) {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<float> resampled,
      resampler_.Resample(audio.pcm_samples, input_sample_rate_hz_,
                          config_.audio_input_sample_rate_hz));

  int valid_frames = 0;
  ABSL_ASSIGN_OR_RETURN(
      std::vector<float> log_mel_time_major,
      ExtractNemoLogMelSpectrogram(resampled, config_, &valid_frames));
  if (valid_frames <= 0) {
    return Lfm2AudioEmbeddingSegment{};
  }

  LITERT_ASSIGN_OR_RETURN(RankedTensorType out_type,
                          audio_enc_output_buffers_[0].TensorType());
  LITERT_ASSIGN_OR_RETURN(size_t out_elements, out_type.Layout().NumElements());
  const int max_chunk_tokens = static_cast<int>(out_elements / hidden_dim_);

  Lfm2AudioEmbeddingSegment seg;
  std::vector<float> chunk_mel(static_cast<size_t>(chunk_frames_) * mel_bins_,
                               0.0f);
  std::vector<float> chunk_out(out_elements, 0.0f);

  for (int start_frame = 0; start_frame < valid_frames;
       start_frame += chunk_frames_) {
    const int actual_frames =
        std::min(chunk_frames_, valid_frames - start_frame);
    PackMelChunk(log_mel_time_major, start_frame, actual_frames, chunk_frames_,
                 mel_bins_, feature_major_input_, chunk_mel);

    ABSL_RETURN_IF_ERROR(WriteFloatVector(audio_enc_input_buffers_[0],
                                          chunk_mel,
                                          "Lfm2AudioStage audio_encoder mel"));
    if (audio_enc_input_buffers_.size() >= 2) {
      const int32_t len_val = static_cast<int32_t>(actual_frames);
      ABSL_RETURN_IF_ERROR(WriteIntTensorBuffer(
          audio_enc_input_buffers_[1], absl::MakeConstSpan(&len_val, 1)));
    }

    ABSL_RETURN_IF_ERROR(audio_encoder_runner_->Run(/*signature_name=*/"",
                                                    audio_enc_input_buffers_,
                                                    audio_enc_output_buffers_));
    LITERT_RETURN_IF_ERROR(
        audio_enc_output_buffers_[0].Read<float>(absl::MakeSpan(chunk_out)));

    int valid_tokens = (actual_frames + config_.audio_subsampling_factor - 1) /
                       config_.audio_subsampling_factor;
    if (audio_enc_output_buffers_.size() >= 2) {
      int32_t reported_tokens = 0;
      if (audio_enc_output_buffers_[1].Read<int32_t>(
              absl::MakeSpan(&reported_tokens, 1)) &&
          reported_tokens > 0) {
        valid_tokens = reported_tokens;
      }
    }
    valid_tokens = std::clamp(valid_tokens, 1, max_chunk_tokens);

    seg.embeddings.insert(
        seg.embeddings.end(), chunk_out.begin(),
        chunk_out.begin() + static_cast<size_t>(valid_tokens) * hidden_dim_);
    seg.token_ids.insert(seg.token_ids.end(), valid_tokens,
                         config_.audio_embed_placeholder_token_id);
    seg.num_tokens += valid_tokens;
  }

  return seg;
}

}  // namespace litert::omni::any2any
