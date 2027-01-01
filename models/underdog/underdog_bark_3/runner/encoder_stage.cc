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

#include "models/underdog/underdog_bark_3/runner/encoder_stage.h"

#include <array>
#include <cstddef>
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
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::asr::bark {
namespace {

constexpr size_t kNumInputs = 2;
constexpr size_t kNumOutputs = 1;

absl::Status ValidateBuffers(const UnderdogBark3ModelConfig& config,
                             size_t window_index, absl::string_view signature,
                             const EncodeTensorIndices& indices,
                             absl::Span<const TensorBuffer> inputs,
                             absl::Span<const TensorBuffer> outputs) {
  if (inputs.size() != kNumInputs || outputs.size() != kNumOutputs) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unexpected buffer count for signature '", signature, "': got ",
        inputs.size(), " inputs and ", outputs.size(), " outputs."));
  }
  const std::array<size_t, kNumInputs> in = {indices.features,
                                             indices.mel_mask};
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(in, kNumInputs, signature));
  const std::array<size_t, kNumOutputs> out = {indices.enc};
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(out, kNumOutputs, signature));

  const size_t mel_frames =
      static_cast<size_t>(config.window_mel_frames[window_index]);
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(inputs[indices.features],
                          mel_frames * static_cast<size_t>(config.num_mel_bins),
                          kEncodeInFeatures));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(inputs[indices.mel_mask], mel_frames,
                                           kEncodeInMelMask));
  return ValidateFloatBuffer(
      outputs[indices.enc],
      static_cast<size_t>(config.encoder_frames(window_index)) *
          static_cast<size_t>(config.decoder_hidden_size),
      kEncodeOutEnc);
}

}  // namespace

absl::StatusOr<EncoderStage::TensorIndices> EncoderStage::ResolveIndices(
    const CompiledModel& model, absl::string_view signature) {
  TensorIndices idx;
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, signature,
      {
          {kEncodeInFeatures, {kEncodeInFeatures}, &idx.features},
          {kEncodeInMelMask, {kEncodeInMelMask}, &idx.mel_mask},
      },
      {{kEncodeOutEnc, {kEncodeOutEnc}, &idx.enc}}));
  return idx;
}

absl::StatusOr<std::unique_ptr<EncoderStage>> EncoderStage::Create(
    const UnderdogBark3ModelConfig& config,
    Stage<MelWindow>* absl_nonnull mel_stage,
    std::unique_ptr<LiteRtRunner> absl_nonnull encoder_runner,
    const std::vector<TensorIndices>& indices) {
  if (mel_stage == nullptr || encoder_runner == nullptr) {
    return absl::InvalidArgumentError(
        "mel_stage and encoder_runner must not be null.");
  }
  ABSL_RETURN_IF_ERROR(config.Validate());
  if (indices.size() != config.num_windows()) {
    return absl::InvalidArgumentError(
        "One encode index set per window size is required.");
  }

  std::vector<Window> windows;
  windows.reserve(config.num_windows());
  for (size_t i = 0; i < config.num_windows(); ++i) {
    Window window{.signature = config.EncodeSignature(i),
                  .indices = indices[i]};
    ABSL_ASSIGN_OR_RETURN(window.inputs,
                          encoder_runner->CreateInputBuffers(window.signature));
    ABSL_ASSIGN_OR_RETURN(
        window.outputs, encoder_runner->CreateOutputBuffers(window.signature));
    ABSL_RETURN_IF_ERROR(ValidateBuffers(config, i, window.signature,
                                         window.indices, window.inputs,
                                         window.outputs));
    windows.push_back(std::move(window));
  }
  return absl::WrapUnique(new EncoderStage(
      config, mel_stage, std::move(encoder_runner), std::move(windows)));
}

EncoderStage::EncoderStage(
    const UnderdogBark3ModelConfig& config,
    Stage<MelWindow>* absl_nonnull mel_stage,
    std::unique_ptr<LiteRtRunner> absl_nonnull encoder_runner,
    std::vector<Window> windows)
    : config_(config),
      mel_stage_(mel_stage),
      encoder_runner_(std::move(encoder_runner)),
      windows_(std::move(windows)) {}

bool EncoderStage::NeedScheduleInternal() const {
  return mel_stage_->HasOutput();
}

absl::Status EncoderStage::ValidateMelWindow(const MelWindow& mel) const {
  if (mel.window_index >= config_.num_windows()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unknown mel window index ", mel.window_index, "."));
  }
  const size_t mel_frames =
      static_cast<size_t>(config_.window_mel_frames[mel.window_index]);
  if (mel.mel_mask.size() != mel_frames ||
      mel.features.size() !=
          mel_frames * static_cast<size_t>(config_.num_mel_bins)) {
    return absl::InvalidArgumentError(
        absl::StrCat("MelWindow size mismatch for ", mel_frames,
                     " mel frames: got ", mel.features.size(), " features and ",
                     mel.mel_mask.size(), " mask values."));
  }
  if (mel.valid_enc_frames <= 0 ||
      mel.valid_enc_frames > config_.encoder_frames(mel.window_index)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "MelWindow.valid_enc_frames (", mel.valid_enc_frames,
        ") must be in [1, ", config_.encoder_frames(mel.window_index), "]."));
  }
  return absl::OkStatus();
}

absl::Status EncoderStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

  ABSL_ASSIGN_OR_RETURN(MelWindow mel, mel_stage_->GetOutput());
  ABSL_RETURN_IF_ERROR(ValidateMelWindow(mel));
  Window& window = windows_[mel.window_index];
  LITERT_RETURN_IF_ERROR(window.inputs[window.indices.features].Write<float>(
      absl::MakeConstSpan(mel.features)));
  LITERT_RETURN_IF_ERROR(window.inputs[window.indices.mel_mask].Write<float>(
      absl::MakeConstSpan(mel.mel_mask)));
  ABSL_RETURN_IF_ERROR(
      encoder_runner_->Run(window.signature, window.inputs, window.outputs));

  EncodedWindow encoded{.valid_enc_frames = mel.valid_enc_frames};
  encoded.encoder_frames.resize(
      static_cast<size_t>(config_.encoder_frames(mel.window_index)) *
      static_cast<size_t>(config_.decoder_hidden_size));
  LITERT_RETURN_IF_ERROR(window.outputs[window.indices.enc].Read<float>(
      absl::MakeSpan(encoded.encoder_frames)));
  PushOutput(std::move(encoded));
  return absl::OkStatus();
}

}  // namespace litert::omni::asr::bark
