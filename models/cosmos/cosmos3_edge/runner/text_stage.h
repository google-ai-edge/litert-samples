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

#ifndef MODELS_COSMOS_COSMOS3_EDGE_RUNNER_TEXT_STAGE_H_
#define MODELS_COSMOS_COSMOS3_EDGE_RUNNER_TEXT_STAGE_H_

#include <cstdint>
#include <memory>
#include <utility>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_text_embedder.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {

// Text and turn-control stage for Cosmos3-Edge.
class Cosmos3EdgeTextStage : public SingleThreadedStageWithDeque<
                                 Sequenced<Cosmos3EdgeEmbeddingSegment>> {
 public:
  static absl::StatusOr<std::unique_ptr<Cosmos3EdgeTextStage>> Create(
      FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
      FanOutOutputQueue<OmniSession::Input,
                        ImageGenInputMetadata>* absl_nullable
          image_gen_metadata_queue,
      FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
          end_of_turn_queue,
      FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
          end_of_input_queue,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nullable text_embedder,
      const Cosmos3EdgeModelConfig& config = {});

  ~Cosmos3EdgeTextStage() override;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;

 private:
  enum class InputQueueSource {
    kNone,
    kText,
    kGenMeta,
    kEndOfTurn,
    kEndOfInput,
  };

  Cosmos3EdgeTextStage(
      FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
      FanOutOutputQueue<OmniSession::Input,
                        ImageGenInputMetadata>* absl_nullable
          image_gen_metadata_queue,
      FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
          end_of_turn_queue,
      FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
          end_of_input_queue,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nullable text_embedder,
      const Cosmos3EdgeModelConfig& config);

  absl::StatusOr<Cosmos3EdgeEmbeddingSegment> ProcessText(
      absl::string_view text);
  absl::StatusOr<std::pair<InputQueueSource, uint64_t>> SelectNextReadySource()
      const;
  absl::StatusOr<Cosmos3EdgeEmbeddingSegment> PopSegmentFromSource(
      InputQueueSource source);

  FanOutOutputQueue<OmniSession::Input, TextInput>& text_queue_;
  FanOutOutputQueue<OmniSession::Input, ImageGenInputMetadata>* absl_nullable
      image_gen_metadata_queue_;
  FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>& end_of_turn_queue_;
  FanOutOutputQueue<OmniSession::Input, EndOfInput>& end_of_input_queue_;
  Cosmos3EdgeModelConfig config_;
  std::shared_ptr<support::Tokenizer> tokenizer_;
  std::shared_ptr<Cosmos3EdgeTextEmbedder> text_embedder_;
};

}  // namespace litert::omni::any2any

#endif  // MODELS_COSMOS_COSMOS3_EDGE_RUNNER_TEXT_STAGE_H_
