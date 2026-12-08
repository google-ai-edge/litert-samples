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

#include "models/lfm/lfm2_5_audio/runner/text_stage.h"

#include <array>
#include <memory>
#include <utility>
#include <vector>

#include "models/lfm/lfm2_5_audio/runner/io_types.h"
#include "models/lfm/lfm2_5_audio/runner/lfm2_audio_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/utils/token_embedder_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {
namespace {

constexpr std::array<absl::string_view, 1> kControlPrefixes = {"<|"};

}  // namespace

Lfm2AudioTextStage::Lfm2AudioTextStage(
    FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
        end_of_turn_queue,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<LiteRtTokenEmbedder> absl_nullable token_embedder,
    const Lfm2AudioModelConfig& config)
    : text_queue_(*text_queue),
      end_of_turn_queue_(*end_of_turn_queue),
      config_(config),
      tokenizer_(std::move(tokenizer)),
      token_embedder_(std::move(token_embedder)) {}

Lfm2AudioTextStage::~Lfm2AudioTextStage() = default;

absl::StatusOr<std::unique_ptr<Lfm2AudioTextStage>> Lfm2AudioTextStage::Create(
    FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
        end_of_turn_queue,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<LiteRtRunner> absl_nullable text_embedder_runner,
    const Lfm2AudioModelConfig& config) {
  if (config.llm_hidden_size <= 0 || config.llm_vocab_size <= 0) {
    return absl::InvalidArgumentError(
        "Lfm2AudioTextStage config.llm_hidden_size and config.llm_vocab_size "
        "must be positive.");
  }

  std::shared_ptr<LiteRtTokenEmbedder> token_embedder;
  if (text_embedder_runner != nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        token_embedder,
        LiteRtTokenEmbedder::Create(std::move(text_embedder_runner),
                                    LiteRtTokenEmbedder::Options{
                                        .hidden_size = config.llm_hidden_size,
                                        .vocab_size = config.llm_vocab_size,
                                        .thread_safe = false,
                                    }));
  }

  return absl::WrapUnique(new Lfm2AudioTextStage(
      text_queue, end_of_turn_queue, std::move(tokenizer),
      std::move(token_embedder), config));
}

bool Lfm2AudioTextStage::NeedScheduleInternal() const {
  return !text_queue_.Empty() || !end_of_turn_queue_.Empty();
}

absl::Status Lfm2AudioTextStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  if (!NeedScheduleInternal()) {
    return absl::NotFoundError(
        "No text or end-of-turn items ready to schedule.");
  }

  while (!text_queue_.Empty() || !end_of_turn_queue_.Empty()) {
    bool take_text = false;
    if (!text_queue_.Empty() && !end_of_turn_queue_.Empty()) {
      ABSL_ASSIGN_OR_RETURN(const Sequenced<TextInput>* t_peek,
                            text_queue_.PeekFront());
      ABSL_ASSIGN_OR_RETURN(const Sequenced<EndOfInputTurn>* e_peek,
                            end_of_turn_queue_.PeekFront());
      take_text = (t_peek->seqnum < e_peek->seqnum);
    } else {
      take_text = !text_queue_.Empty();
    }

    if (take_text) {
      ABSL_ASSIGN_OR_RETURN(Sequenced<TextInput> seq_text,
                            text_queue_.PopFront());
      Lfm2AudioEmbeddingSegment seg;
      if (!seq_text.item.text.empty()) {
        ABSL_ASSIGN_OR_RETURN(
            seg.token_ids,
            TokenizeUntrustedText(*tokenizer_, seq_text.item.text,
                                  kControlPrefixes));
        seg.num_tokens = static_cast<int>(seg.token_ids.size());
        ABSL_ASSIGN_OR_RETURN(seg.embeddings, EmbedTokens(seg.token_ids));
      }
      PushOutput(Sequenced<Lfm2AudioEmbeddingSegment>{
          .seqnum = seq_text.seqnum,
          .item = std::move(seg),
      });
    } else {
      ABSL_ASSIGN_OR_RETURN(Sequenced<EndOfInputTurn> seq_eot,
                            end_of_turn_queue_.PopFront());
      Lfm2AudioEmbeddingSegment seg;
      seg.is_end_of_turn = true;
      PushOutput(Sequenced<Lfm2AudioEmbeddingSegment>{
          .seqnum = seq_eot.seqnum,
          .item = std::move(seg),
      });
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> Lfm2AudioTextStage::EmbedTokens(
    absl::Span<const int> token_ids) {
  if (token_embedder_ == nullptr) {
    ABSL_RETURN_IF_ERROR(ValidateTokenIdsInVocab(
        token_ids, config_.llm_vocab_size, "Lfm2AudioTextStage"));
    if (token_ids.empty()) {
      return std::vector<float>();
    }
    return absl::FailedPreconditionError(
        "Lfm2AudioTextStage: text_embedder_runner must not be null.");
  }
  return token_embedder_->EmbedTokens(token_ids);
}

}  // namespace litert::omni::any2any
