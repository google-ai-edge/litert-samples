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

#include "models/cosmos/cosmos3_edge/runner/text_stage.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_text_embedder.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {

Cosmos3EdgeTextStage::Cosmos3EdgeTextStage(
    FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
    FanOutOutputQueue<OmniSession::Input, ImageGenInputMetadata>* absl_nullable
        image_gen_metadata_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
        end_of_turn_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
        end_of_input_queue,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nullable text_embedder,
    const Cosmos3EdgeModelConfig& config)
    : text_queue_(*text_queue),
      image_gen_metadata_queue_(image_gen_metadata_queue),
      end_of_turn_queue_(*end_of_turn_queue),
      end_of_input_queue_(*end_of_input_queue),
      config_(config),
      tokenizer_(std::move(tokenizer)),
      text_embedder_(std::move(text_embedder)) {}

Cosmos3EdgeTextStage::~Cosmos3EdgeTextStage() = default;

absl::StatusOr<std::unique_ptr<Cosmos3EdgeTextStage>>
Cosmos3EdgeTextStage::Create(
    FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
    FanOutOutputQueue<OmniSession::Input, ImageGenInputMetadata>* absl_nullable
        image_gen_metadata_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
        end_of_turn_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
        end_of_input_queue,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nullable text_embedder,
    const Cosmos3EdgeModelConfig& config) {
  if (text_queue == nullptr || end_of_turn_queue == nullptr ||
      end_of_input_queue == nullptr || tokenizer == nullptr) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeTextStage: required queues and tokenizer must not be "
        "null.");
  }
  if (!config.generate_image && text_embedder == nullptr) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeTextStage requires text_embedder in Mode A.");
  }
  return absl::WrapUnique(new Cosmos3EdgeTextStage(
      text_queue, image_gen_metadata_queue, end_of_turn_queue,
      end_of_input_queue, std::move(tokenizer), std::move(text_embedder),
      config));
}

absl::StatusOr<Cosmos3EdgeEmbeddingSegment> Cosmos3EdgeTextStage::ProcessText(
    absl::string_view text) {
  if (config_.generate_image) {
    return Cosmos3EdgeEmbeddingSegment{.raw_text = std::string(text)};
  }
  std::vector<int> token_ids;
  if (!text.empty()) {
    ABSL_ASSIGN_OR_RETURN(
        token_ids, cosmos3_edge::TokenizeUntrustedText(*tokenizer_, text));
  }
  std::vector<float> embeddings;
  if (!token_ids.empty()) {
    ABSL_ASSIGN_OR_RETURN(embeddings, text_embedder_->EmbedTokens(token_ids));
  }
  return Cosmos3EdgeEmbeddingSegment{
      .embeddings = std::move(embeddings),
      .token_ids = std::move(token_ids),
      .raw_text = std::string(text),
  };
}

bool Cosmos3EdgeTextStage::NeedScheduleInternal() const {
  const bool has_gen_meta = image_gen_metadata_queue_ != nullptr &&
                            !image_gen_metadata_queue_->Empty();
  return !text_queue_.Empty() || has_gen_meta || !end_of_turn_queue_.Empty() ||
         !end_of_input_queue_.Empty();
}

absl::StatusOr<std::pair<Cosmos3EdgeTextStage::InputQueueSource, uint64_t>>
Cosmos3EdgeTextStage::SelectNextReadySource() const {
  InputQueueSource min_source = InputQueueSource::kNone;
  uint64_t min_seqnum = 0;

  auto consider = [&](InputQueueSource candidate, uint64_t seqnum) {
    if (min_source == InputQueueSource::kNone || seqnum < min_seqnum) {
      min_source = candidate;
      min_seqnum = seqnum;
    }
  };

  if (!text_queue_.Empty()) {
    ABSL_ASSIGN_OR_RETURN(const Sequenced<TextInput>* peeked,
                          text_queue_.PeekFront());
    consider(InputQueueSource::kText, peeked->seqnum);
  }
  if (image_gen_metadata_queue_ != nullptr &&
      !image_gen_metadata_queue_->Empty()) {
    ABSL_ASSIGN_OR_RETURN(const Sequenced<ImageGenInputMetadata>* peeked,
                          image_gen_metadata_queue_->PeekFront());
    consider(InputQueueSource::kGenMeta, peeked->seqnum);
  }
  if (!end_of_turn_queue_.Empty()) {
    ABSL_ASSIGN_OR_RETURN(const Sequenced<EndOfInputTurn>* peeked,
                          end_of_turn_queue_.PeekFront());
    consider(InputQueueSource::kEndOfTurn, peeked->seqnum);
  }
  if (!end_of_input_queue_.Empty()) {
    ABSL_ASSIGN_OR_RETURN(const Sequenced<EndOfInput>* peeked,
                          end_of_input_queue_.PeekFront());
    consider(InputQueueSource::kEndOfInput, peeked->seqnum);
  }
  return std::make_pair(min_source, min_seqnum);
}

absl::StatusOr<Cosmos3EdgeEmbeddingSegment>
Cosmos3EdgeTextStage::PopSegmentFromSource(InputQueueSource source) {
  switch (source) {
    case InputQueueSource::kText: {
      ABSL_ASSIGN_OR_RETURN(const Sequenced<TextInput>* peeked,
                            text_queue_.PeekFront());
      ABSL_ASSIGN_OR_RETURN(Cosmos3EdgeEmbeddingSegment segment,
                            ProcessText(peeked->item.text));
      ABSL_RETURN_IF_ERROR(text_queue_.PopFront().status());
      return segment;
    }
    case InputQueueSource::kGenMeta: {
      if (image_gen_metadata_queue_ == nullptr) {
        return absl::InternalError(
            "Cosmos3EdgeTextStage: image_gen_metadata_queue_ is null.");
      }
      ABSL_ASSIGN_OR_RETURN(const Sequenced<ImageGenInputMetadata>* peeked,
                            image_gen_metadata_queue_->PeekFront());
      Cosmos3EdgeEmbeddingSegment segment{
          .is_gen_metadata = true,
          .num_inference_steps_override = peeked->item.num_inference_steps,
          .seed_override = peeked->item.seed,
      };
      ABSL_RETURN_IF_ERROR(image_gen_metadata_queue_->PopFront().status());
      return segment;
    }
    case InputQueueSource::kEndOfTurn: {
      ABSL_RETURN_IF_ERROR(end_of_turn_queue_.PopFront().status());
      return Cosmos3EdgeEmbeddingSegment{
          .is_turn_end = true,
          .is_explicit_eot = true,
      };
    }
    case InputQueueSource::kEndOfInput: {
      ABSL_RETURN_IF_ERROR(end_of_input_queue_.PopFront().status());
      return Cosmos3EdgeEmbeddingSegment{
          .is_turn_end = true,
          .is_explicit_eot = false,
      };
    }
    case InputQueueSource::kNone:
      return Cosmos3EdgeEmbeddingSegment{};
  }
}

absl::Status Cosmos3EdgeTextStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };
  if (!NeedScheduleInternal()) {
    return absl::NotFoundError("Cosmos3EdgeTextStage has no ready input.");
  }

  while (NeedScheduleInternal()) {
    ABSL_ASSIGN_OR_RETURN(const auto next, SelectNextReadySource());
    if (next.first == InputQueueSource::kNone) {
      return absl::OkStatus();
    }
    ABSL_ASSIGN_OR_RETURN(Cosmos3EdgeEmbeddingSegment segment,
                          PopSegmentFromSource(next.first));
    this->PushOutput(Sequenced<Cosmos3EdgeEmbeddingSegment>{
        .seqnum = next.second,
        .item = std::move(segment),
    });
  }
  return absl::OkStatus();
}

}  // namespace litert::omni::any2any
