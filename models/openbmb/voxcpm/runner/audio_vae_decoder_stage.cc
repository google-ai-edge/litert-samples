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

#include "models/openbmb/voxcpm/runner/audio_vae_decoder_stage.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/openbmb/voxcpm/runner/io_types.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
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
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::tts::voxcpm {

AudioVaeDecoderStage::AudioVaeDecoderStage(
    Stage<LatentPatch>* absl_nonnull latent_source, Config config,
    std::unique_ptr<LiteRtRunner> absl_nonnull vae_runner)
    : latent_source_(*latent_source),
      config_(std::move(config)),
      vae_runner_(std::move(vae_runner)) {}

absl::StatusOr<std::unique_ptr<AudioVaeDecoderStage>>
AudioVaeDecoderStage::Create(
    Stage<LatentPatch>* absl_nonnull latent_source, Config config,
    std::unique_ptr<LiteRtRunner> absl_nonnull vae_runner) {
  if (latent_source == nullptr) {
    return absl::InvalidArgumentError(
        "AudioVaeDecoderStage latent_source must not be null.");
  }
  if (vae_runner == nullptr) {
    return absl::InvalidArgumentError(
        "AudioVaeDecoderStage vae_runner must not be null.");
  }
  ABSL_RETURN_IF_ERROR(ValidateVoxCpmModelConfig(config.model_config));

  auto stage = absl::WrapUnique(new AudioVaeDecoderStage(
      latent_source, std::move(config), std::move(vae_runner)));
  ABSL_RETURN_IF_ERROR(stage->InitBuffers());
  return stage;
}

absl::Status AudioVaeDecoderStage::InitBuffers() {
  const VoxCpmModelConfig& model_cfg = config_.model_config;
  const size_t feat_dim = static_cast<size_t>(model_cfg.feat_dim);
  const size_t chunk_frames = static_cast<size_t>(model_cfg.vae_chunk_frames);
  const size_t hop = static_cast<size_t>(model_cfg.vae_hop_length);

  ABSL_ASSIGN_OR_RETURN(
      chunk_in_, vae_runner_->CreateInputBuffers(config_.chunk_signature));
  ABSL_ASSIGN_OR_RETURN(
      chunk_out_, vae_runner_->CreateOutputBuffers(config_.chunk_signature));
  if (chunk_in_.size() != 1 || chunk_out_.size() != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "AudioVAE chunk signature must have 1 input and 1 output, got ",
        chunk_in_.size(), " and ", chunk_out_.size(), "."));
  }
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      chunk_in_[0], feat_dim * chunk_frames, "AudioVAE decode_chunk input"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(chunk_out_[0], chunk_frames * hop,
                                           "AudioVAE decode_chunk output"));

  if (config_.short_signature.has_value()) {
    const size_t short_frames =
        static_cast<size_t>(model_cfg.vae_short_chunk_frames);
    ABSL_ASSIGN_OR_RETURN(
        short_in_, vae_runner_->CreateInputBuffers(*config_.short_signature));
    ABSL_ASSIGN_OR_RETURN(
        short_out_, vae_runner_->CreateOutputBuffers(*config_.short_signature));
    if (short_in_.size() != 1 || short_out_.size() != 1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "AudioVAE short signature must have 1 input and 1 output, got ",
          short_in_.size(), " and ", short_out_.size(), "."));
    }
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        short_in_[0], feat_dim * short_frames, "AudioVAE decode_short input"));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(short_out_[0], short_frames * hop,
                                             "AudioVAE decode_short output"));
  }
  return absl::OkStatus();
}

bool AudioVaeDecoderStage::NeedScheduleInternal() const {
  return latent_source_.HasOutput();
}

absl::Status AudioVaeDecoderStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  absl::StatusOr<LatentPatch> patch = latent_source_.GetOutput();
  if (absl::IsNotFound(patch.status())) {
    return absl::OkStatus();
  }
  if (!patch.ok()) {
    return patch.status();
  }
  return IngestPatch(*patch);
}

absl::Status AudioVaeDecoderStage::FlushInternal() {
  while (latent_source_.HasOutput()) {
    absl::StatusOr<LatentPatch> patch = latent_source_.GetOutput();
    if (absl::IsNotFound(patch.status())) {
      break;
    }
    if (!patch.ok()) {
      return patch.status();
    }
    ABSL_RETURN_IF_ERROR(IngestPatch(*patch));
  }
  ABSL_RETURN_IF_ERROR(DecodeReadyChunks(/*flush=*/true));
  history_frames_.clear();
  return absl::OkStatus();
}

void AudioVaeDecoderStage::ResetInternal() {
  history_frames_.clear();
  pending_frames_.clear();
}

absl::Status AudioVaeDecoderStage::IngestPatch(const LatentPatch& patch) {
  const int feat_dim = config_.model_config.feat_dim;
  if (patch.feat_dim != feat_dim) {
    return absl::InvalidArgumentError(
        absl::StrCat("LatentPatch feat_dim (", patch.feat_dim,
                     ") does not match config feat_dim (", feat_dim, ")."));
  }
  if (patch.patch_size <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "LatentPatch patch_size must be positive, got ", patch.patch_size));
  }
  const size_t expected_size =
      static_cast<size_t>(feat_dim) * static_cast<size_t>(patch.patch_size);
  if (patch.latents.size() != expected_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        "LatentPatch latents size (", patch.latents.size(),
        ") must equal feat_dim * patch_size (", expected_size, ")."));
  }

  for (int p = 0; p < patch.patch_size; ++p) {
    std::vector<float> frame(static_cast<size_t>(feat_dim));
    for (int d = 0; d < feat_dim; ++d) {
      frame[static_cast<size_t>(d)] =
          patch.latents[static_cast<size_t>(d) * patch.patch_size + p];
    }
    pending_frames_.push_back(std::move(frame));
  }

  ABSL_RETURN_IF_ERROR(DecodeReadyChunks(/*flush=*/patch.is_last_patch));
  if (patch.is_last_patch) {
    history_frames_.clear();
  }
  return absl::OkStatus();
}

absl::Status AudioVaeDecoderStage::DecodeReadyChunks(bool flush) {
  const int step_frames = config_.model_config.vae_chunk_frames -
                          config_.model_config.vae_overlap_frames;
  while (static_cast<int>(pending_frames_.size()) >= step_frames) {
    ABSL_RETURN_IF_ERROR(DecodeWindow(step_frames));
  }
  if (flush && !pending_frames_.empty()) {
    ABSL_RETURN_IF_ERROR(
        DecodeWindow(static_cast<int>(pending_frames_.size())));
  }
  return absl::OkStatus();
}

absl::Status AudioVaeDecoderStage::DecodeWindow(int new_frames) {
  const VoxCpmModelConfig& model_cfg = config_.model_config;
  const int context_frames = static_cast<int>(history_frames_.size());
  const int total_frames = context_frames + new_frames;
  const bool use_short = config_.short_signature.has_value() &&
                         total_frames <= model_cfg.vae_short_chunk_frames;
  const int sig_frames =
      use_short ? model_cfg.vae_short_chunk_frames : model_cfg.vae_chunk_frames;
  const int feat_dim = model_cfg.feat_dim;
  const int hop = model_cfg.vae_hop_length;

  std::vector<float> input_data(
      static_cast<size_t>(feat_dim) * static_cast<size_t>(sig_frames), 0.0f);
  for (int t = 0; t < context_frames; ++t) {
    const std::vector<float>& frame = history_frames_[static_cast<size_t>(t)];
    for (int d = 0; d < feat_dim; ++d) {
      input_data[static_cast<size_t>(d) * sig_frames + t] =
          frame[static_cast<size_t>(d)];
    }
  }
  for (int t = 0; t < new_frames; ++t) {
    const std::vector<float>& frame = pending_frames_[static_cast<size_t>(t)];
    for (int d = 0; d < feat_dim; ++d) {
      input_data[static_cast<size_t>(d) * sig_frames + context_frames + t] =
          frame[static_cast<size_t>(d)];
    }
  }

  std::vector<TensorBuffer>& inputs = use_short ? short_in_ : chunk_in_;
  std::vector<TensorBuffer>& outputs = use_short ? short_out_ : chunk_out_;
  const std::string& sig_name =
      use_short ? *config_.short_signature : config_.chunk_signature;

  LITERT_RETURN_IF_ERROR(inputs[0].Write<float>(input_data));
  ABSL_RETURN_IF_ERROR(vae_runner_->Run(sig_name, inputs, outputs));

  std::vector<float> decoded(static_cast<size_t>(sig_frames) * hop);
  LITERT_RETURN_IF_ERROR(outputs[0].Read<float>(absl::MakeSpan(decoded)));

  const size_t slice_start = static_cast<size_t>(context_frames) * hop;
  const size_t slice_end = static_cast<size_t>(total_frames) * hop;
  AudioOutput audio;
  audio.pcm_samples.assign(decoded.begin() + slice_start,
                           decoded.begin() + slice_end);
  audio.sample_rate_hz = model_cfg.sample_rate_hz;
  PushOutput(std::move(audio));

  for (int t = 0; t < new_frames; ++t) {
    history_frames_.push_back(std::move(pending_frames_.front()));
    pending_frames_.pop_front();
  }
  while (static_cast<int>(history_frames_.size()) >
         model_cfg.vae_overlap_frames) {
    history_frames_.pop_front();
  }
  return absl::OkStatus();
}

}  // namespace litert::omni::tts::voxcpm
