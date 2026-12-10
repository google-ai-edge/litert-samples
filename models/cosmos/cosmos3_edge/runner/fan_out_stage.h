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

#ifndef MODELS_COSMOS_COSMOS3_EDGE_RUNNER_FAN_OUT_STAGE_H_
#define MODELS_COSMOS_COSMOS3_EDGE_RUNNER_FAN_OUT_STAGE_H_

#include <memory>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"

namespace litert::omni::any2any {

// Fan-out stage routing `OmniSession::Input` items for Cosmos3-Edge:
// - Mode A (`config.generate_image == false`): routes `TextInput`, `ImageInput`
//   (requiring `has_vision_encoder`), `EndOfInputTurn`, and `EndOfInput`.
// - Mode B (`config.generate_image == true`): routes `TextInput`,
//   `ImageGenInputMetadata`, `EndOfInputTurn`, and `EndOfInput`, and explicitly
//   rejects `ImageInput` with `absl::InvalidArgumentError` because single-frame
//   (`num_frames = 1`) Cosmos3-Edge has no upstream image-to-image mode.
class Cosmos3EdgeInputFanOutStage : public FanOutStage<OmniSession::Input> {
 public:
  static absl::StatusOr<std::unique_ptr<Cosmos3EdgeInputFanOutStage>> Create(
      Stage<OmniSession::Input>* absl_nonnull upstream,
      bool has_vision_encoder = true,
      const Cosmos3EdgeModelConfig& config = {});

  ~Cosmos3EdgeInputFanOutStage() override;

  FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue() {
    return text_queue_;
  }

  FanOutOutputQueue<OmniSession::Input, ImageInput>* absl_nonnull
  image_queue() {
    return image_queue_;
  }

  FanOutOutputQueue<OmniSession::Input, ImageGenInputMetadata>* absl_nonnull
  image_gen_metadata_queue() {
    return image_gen_metadata_queue_;
  }

  FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
  end_of_turn_queue() {
    return end_of_turn_queue_;
  }

  FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
  end_of_input_queue() {
    return end_of_input_queue_;
  }

 protected:
  absl::Status RouteInput(OmniSession::Input input) override;

 private:
  Cosmos3EdgeInputFanOutStage(Stage<OmniSession::Input>* absl_nonnull upstream,
                              bool has_vision_encoder,
                              const Cosmos3EdgeModelConfig& config);

  FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue_;
  FanOutOutputQueue<OmniSession::Input, ImageInput>* absl_nonnull image_queue_;
  FanOutOutputQueue<OmniSession::Input, ImageGenInputMetadata>* absl_nonnull
      image_gen_metadata_queue_;
  FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
      end_of_turn_queue_;
  FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
      end_of_input_queue_;
  bool has_vision_encoder_ = true;
  bool generate_image_ = false;
  int gen_image_size_ = cosmos3_edge::kDefaultGenImageSize;
};

}  // namespace litert::omni::any2any

#endif  // MODELS_COSMOS_COSMOS3_EDGE_RUNNER_FAN_OUT_STAGE_H_
