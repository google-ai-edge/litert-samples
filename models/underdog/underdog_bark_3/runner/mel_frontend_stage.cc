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

#include "models/underdog/underdog_bark_3/runner/mel_frontend_stage.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/io_types.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/speech2text/audio_input_source_drainer.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::asr::bark {
namespace {

constexpr size_t kNumInputs = 2;
// `features_<T>` also returns the subsampled `frame_mask`, which this runner
// derives from the sample count instead.
constexpr size_t kMinNumOutputs = 2;

absl::Status ValidateBuffers(const UnderdogBark3ModelConfig& config,
                             size_t window_index, absl::string_view signature,
                             const FeaturesTensorIndices& indices,
                             absl::Span<const TensorBuffer> inputs,
                             absl::Span<const TensorBuffer> outputs) {
  if (inputs.size() != kNumInputs || outputs.size() < kMinNumOutputs) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unexpected buffer count for signature '", signature, "': got ",
        inputs.size(), " inputs and ", outputs.size(), " outputs."));
  }
  const std::array<size_t, 2> in = {indices.audio, indices.n_valid};
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(in, inputs.size(), signature));
  const std::array<size_t, 2> out = {indices.features, indices.mel_mask};
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(out, outputs.size(), signature));

  const size_t mel_frames =
      static_cast<size_t>(config.window_mel_frames[window_index]);
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(inputs[indices.audio],
                                           config.window_samples(window_index),
                                           kFeaturesInAudio));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      inputs[indices.n_valid], ElementType::Int32, 1, kFeaturesInNumValid));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(outputs[indices.features],
                          mel_frames * static_cast<size_t>(config.num_mel_bins),
                          kFeaturesOutFeatures));
  return ValidateFloatBuffer(outputs[indices.mel_mask], mel_frames,
                             kFeaturesOutMelMask);
}

}  // namespace

absl::StatusOr<MelFrontendStage::TensorIndices>
MelFrontendStage::ResolveIndices(const CompiledModel& model,
                                 absl::string_view signature) {
  TensorIndices idx;
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, signature,
      {
          {kFeaturesInAudio, {kFeaturesInAudio}, &idx.audio},
          {kFeaturesInNumValid, {kFeaturesInNumValid}, &idx.n_valid},
      },
      {
          {kFeaturesOutFeatures, {kFeaturesOutFeatures}, &idx.features},
          {kFeaturesOutMelMask, {kFeaturesOutMelMask}, &idx.mel_mask},
      }));
  return idx;
}

absl::StatusOr<std::unique_ptr<MelFrontendStage>> MelFrontendStage::Create(
    const UnderdogBark3ModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::unique_ptr<LiteRtRunner> absl_nonnull features_runner,
    const std::vector<TensorIndices>& indices) {
  if (input_source == nullptr || features_runner == nullptr) {
    return absl::InvalidArgumentError(
        "input_source and features_runner must not be null.");
  }
  ABSL_RETURN_IF_ERROR(config.Validate());
  if (indices.size() != config.num_windows()) {
    return absl::InvalidArgumentError(
        "One features index set per window size is required.");
  }

  std::vector<Window> windows;
  windows.reserve(config.num_windows());
  for (size_t i = 0; i < config.num_windows(); ++i) {
    Window window{.signature = config.FeaturesSignature(i),
                  .indices = indices[i]};
    ABSL_ASSIGN_OR_RETURN(
        window.inputs, features_runner->CreateInputBuffers(window.signature));
    ABSL_ASSIGN_OR_RETURN(
        window.outputs, features_runner->CreateOutputBuffers(window.signature));
    ABSL_RETURN_IF_ERROR(ValidateBuffers(config, i, window.signature,
                                         window.indices, window.inputs,
                                         window.outputs));
    windows.push_back(std::move(window));
  }

  ABSL_ASSIGN_OR_RETURN(auto drainer,
                        AudioInputSourceDrainer::Create(input_source.get(),
                                                        config.sample_rate_hz));
  return absl::WrapUnique(
      new MelFrontendStage(config, std::move(input_source), std::move(drainer),
                           std::move(features_runner), std::move(windows)));
}

MelFrontendStage::MelFrontendStage(
    const UnderdogBark3ModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::unique_ptr<AudioInputSourceDrainer> absl_nonnull drainer,
    std::unique_ptr<LiteRtRunner> absl_nonnull features_runner,
    std::vector<Window> windows)
    : config_(config),
      input_source_(std::move(input_source)),
      drainer_(std::move(drainer)),
      features_runner_(std::move(features_runner)),
      windows_(std::move(windows)) {}

bool MelFrontendStage::AtEndOfInput() const {
  return flushed_ || drainer_->end_of_input();
}

bool MelFrontendStage::HasReadyWindow() const {
  const size_t needed = AtEndOfInput() ? config_.min_chunk_samples()
                                       : config_.max_chunk_samples();
  return pending_samples_.size() >= needed;
}

bool MelFrontendStage::NeedScheduleInternal() const {
  return (!flushed_ && drainer_->NeedSchedule()) || HasReadyWindow();
}

absl::Status MelFrontendStage::DrainInput(bool stop_when_ready) {
  return drainer_->Drain(
      stop_when_ready, [this] { return HasReadyWindow(); },
      [this](absl::Span<const float> pcm) {
        pending_samples_.insert(pending_samples_.end(), pcm.begin(), pcm.end());
        return absl::OkStatus();
      });
}

absl::Status MelFrontendStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

  ABSL_RETURN_IF_ERROR(DrainInput(/*stop_when_ready=*/true));
  if (!HasReadyWindow()) {
    if (AtEndOfInput()) {
      return absl::OutOfRangeError("End of audio input stream.");
    }
    return absl::NotFoundError(
        "Insufficient audio samples buffered for the next window.");
  }
  ABSL_ASSIGN_OR_RETURN(MelWindow window, PopNextWindow());
  PushOutput(std::move(window));
  return absl::OkStatus();
}

absl::Status MelFrontendStage::FlushInternal() {
  ABSL_RETURN_IF_ERROR(DrainInput(/*stop_when_ready=*/false));
  flushed_ = true;
  while (HasReadyWindow()) {
    ABSL_ASSIGN_OR_RETURN(MelWindow window, PopNextWindow());
    PushOutput(std::move(window));
  }
  return absl::OkStatus();
}

void MelFrontendStage::ResetInternal() {
  drainer_->Reset();
  pending_samples_.clear();
  flushed_ = false;
}

absl::StatusOr<MelWindow> MelFrontendStage::PopNextWindow() {
  const size_t num_samples =
      std::min(pending_samples_.size(), config_.max_chunk_samples());
  const size_t index = config_.WindowIndexForSamples(num_samples);
  Window& window = windows_[index];

  const auto chunk_end =
      pending_samples_.begin() + static_cast<ptrdiff_t>(num_samples);
  std::vector<float> audio(config_.window_samples(index), 0.0f);
  std::copy(pending_samples_.begin(), chunk_end, audio.begin());
  const int32_t n_valid = static_cast<int32_t>(num_samples);
  LITERT_RETURN_IF_ERROR(window.inputs[window.indices.audio].Write<float>(
      absl::MakeConstSpan(audio)));
  LITERT_RETURN_IF_ERROR(window.inputs[window.indices.n_valid].Write<int32_t>(
      absl::MakeConstSpan(&n_valid, 1)));
  ABSL_RETURN_IF_ERROR(
      features_runner_->Run(window.signature, window.inputs, window.outputs));

  MelWindow result{.window_index = index,
                   .valid_enc_frames = config_.ValidEncoderFrames(num_samples)};
  const size_t mel_frames =
      static_cast<size_t>(config_.window_mel_frames[index]);
  result.features.resize(mel_frames *
                         static_cast<size_t>(config_.num_mel_bins));
  result.mel_mask.resize(mel_frames);
  LITERT_RETURN_IF_ERROR(window.outputs[window.indices.features].Read<float>(
      absl::MakeSpan(result.features)));
  LITERT_RETURN_IF_ERROR(window.outputs[window.indices.mel_mask].Read<float>(
      absl::MakeSpan(result.mel_mask)));

  pending_samples_.erase(pending_samples_.begin(), chunk_end);
  return result;
}

}  // namespace litert::omni::asr::bark
