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

#include "models/cosmos/cosmos3_edge/runner/fan_out_stage.h"

#include <memory>
#include <utility>
#include <variant>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "absl/base/nullability.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"

namespace litert::omni::any2any {

Cosmos3EdgeInputFanOutStage::Cosmos3EdgeInputFanOutStage(
    Stage<OmniSession::Input>* absl_nonnull upstream, bool has_vision_encoder,
    const Cosmos3EdgeModelConfig& config)
    : FanOutStage<OmniSession::Input>(upstream),
      text_queue_(AddOutputQueue(
          std::make_unique<
              SequencedVariantQueue<OmniSession::Input, TextInput>>())),
      image_queue_(AddOutputQueue(
          std::make_unique<
              SequencedVariantQueue<OmniSession::Input, ImageInput>>())),
      image_gen_metadata_queue_(AddOutputQueue(
          std::make_unique<SequencedVariantQueue<OmniSession::Input,
                                                 ImageGenInputMetadata>>())),
      end_of_turn_queue_(AddOutputQueue(
          std::make_unique<
              SequencedVariantQueue<OmniSession::Input, EndOfInputTurn>>())),
      end_of_input_queue_(AddOutputQueue(
          std::make_unique<
              SequencedVariantQueue<OmniSession::Input, EndOfInput>>())),
      has_vision_encoder_(has_vision_encoder),
      generate_image_(config.generate_image),
      gen_image_size_(config.gen_image_size) {}

Cosmos3EdgeInputFanOutStage::~Cosmos3EdgeInputFanOutStage() = default;

absl::StatusOr<std::unique_ptr<Cosmos3EdgeInputFanOutStage>>
Cosmos3EdgeInputFanOutStage::Create(
    Stage<OmniSession::Input>* absl_nonnull upstream, bool has_vision_encoder,
    const Cosmos3EdgeModelConfig& config) {
  if (upstream == nullptr) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeInputFanOutStage upstream must not be null.");
  }
  return absl::WrapUnique(
      new Cosmos3EdgeInputFanOutStage(upstream, has_vision_encoder, config));
}

absl::Status Cosmos3EdgeInputFanOutStage::RouteInput(OmniSession::Input input) {
  if (std::holds_alternative<AudioInput>(input) ||
      std::holds_alternative<AudioInputMetadata>(input)) {
    return absl::UnimplementedError(
        "Audio input is not supported in Cosmos3EdgeInputFanOutStage.");
  }
  if (std::holds_alternative<ImageInput>(input)) {
    if (generate_image_) {
      return absl::InvalidArgumentError(
          "Image-to-image conditioning (ImageInput with generate_image=true) "
          "is not supported for Cosmos3-Edge single-frame (num_frames=1) "
          "generation.");
    }
    if (!has_vision_encoder_) {
      return absl::FailedPreconditionError(
          "ImageInput is not supported because vision_encoder is not loaded.");
    }
  }
  if (const auto* gen_meta = std::get_if<ImageGenInputMetadata>(&input)) {
    if (!generate_image_) {
      return absl::InvalidArgumentError(
          "ImageGenInputMetadata requires generate_image=true in "
          "Cosmos3EdgeInputFanOutStage.");
    }
    if (gen_meta->num_inference_steps <= 0) {
      return absl::InvalidArgumentError(
          "ImageGenInputMetadata.num_inference_steps must be positive.");
    }
    if ((gen_meta->width > 0 && gen_meta->width != gen_image_size_) ||
        (gen_meta->height > 0 && gen_meta->height != gen_image_size_)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "ImageGenInputMetadata resolution (", gen_meta->width, "x",
          gen_meta->height, ") does not match static gen_image_size (",
          gen_image_size_, "x", gen_image_size_, ")."));
    }
  }
  return FanOutStage<OmniSession::Input>::RouteInput(std::move(input));
}

}  // namespace litert::omni::any2any
