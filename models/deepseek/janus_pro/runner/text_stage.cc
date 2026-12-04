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

#include "models/deepseek/janus_pro/runner/text_stage.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/deepseek/janus_pro/runner/io_types.h"
#include "models/deepseek/janus_pro/runner/janus_pro_model_config.h"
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
#include "omni/omni_session.h"
#include "omni/utils/token_embedder_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {
namespace {

constexpr std::array<SpecialTokenEntry, 8> kSpecialTokens = {{
    {janus_pro::kBosToken, janus_pro::kBosTokenId},
    {janus_pro::kEosToken, janus_pro::kEosTokenId},
    {janus_pro::kPadToken, janus_pro::kPadTokenId},
    {janus_pro::kBeginOfImageToken, janus_pro::kBeginOfImageTokenId},
    {janus_pro::kEndOfImageToken, janus_pro::kEndOfImageTokenId},
    {janus_pro::kImagePlaceholderToken, janus_pro::kImagePlaceholderTokenId},
    {janus_pro::kUserToken, janus_pro::kUserTokenId},
    {janus_pro::kAssistantToken, janus_pro::kAssistantTokenId},
}};

// Delimiter prefixes that could match Janus-Pro `added_tokens` control IDs if
// passed verbatim inside untrusted user prompts.
constexpr std::array<absl::string_view, 5> kControlTokenPrefixes = {{
    "<|",
    "<｜",
    janus_pro::kBeginOfImageToken,
    janus_pro::kEndOfImageToken,
    janus_pro::kImagePlaceholderToken,
}};

enum class ReadySource { kNone, kText, kEndOfTurn, kEndOfInput };

struct NextQueueSelection {
  ReadySource source = ReadySource::kNone;
  uint64_t seqnum = 0;
};

absl::StatusOr<NextQueueSelection> SelectEarliestReadySource(
    FanOutOutputQueue<OmniSession::Input, TextInput>& text_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>& end_of_turn_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInput>& end_of_input_queue) {
  NextQueueSelection best;
  if (!text_queue.Empty()) {
    ABSL_ASSIGN_OR_RETURN(const Sequenced<TextInput>* peeked_text,
                          text_queue.PeekFront());
    best = {.source = ReadySource::kText, .seqnum = peeked_text->seqnum};
  }
  if (!end_of_turn_queue.Empty()) {
    ABSL_ASSIGN_OR_RETURN(const Sequenced<EndOfInputTurn>* peeked_eot,
                          end_of_turn_queue.PeekFront());
    if (best.source == ReadySource::kNone || peeked_eot->seqnum < best.seqnum) {
      best = {.source = ReadySource::kEndOfTurn, .seqnum = peeked_eot->seqnum};
    }
  }
  if (!end_of_input_queue.Empty()) {
    ABSL_ASSIGN_OR_RETURN(const Sequenced<EndOfInput>* peeked_eoi,
                          end_of_input_queue.PeekFront());
    if (best.source == ReadySource::kNone || peeked_eoi->seqnum < best.seqnum) {
      best = {.source = ReadySource::kEndOfInput, .seqnum = peeked_eoi->seqnum};
    }
  }
  return best;
}

}  // namespace

namespace janus_pro {

absl::StatusOr<std::vector<int>> TokenizeControlText(
    support::Tokenizer& tokenizer, absl::string_view text) {
  return litert::omni::TokenizeControlText(tokenizer, text, kSpecialTokens);
}

}  // namespace janus_pro

JanusProTextStage::JanusProTextStage(
    FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
        end_of_turn_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
        end_of_input_queue,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<LiteRtTokenEmbedder> absl_nonnull embedder)
    : text_queue_(*text_queue),
      end_of_turn_queue_(*end_of_turn_queue),
      end_of_input_queue_(*end_of_input_queue),
      tokenizer_(std::move(tokenizer)),
      embedder_(std::move(embedder)) {}

JanusProTextStage::~JanusProTextStage() = default;

absl::StatusOr<std::unique_ptr<JanusProTextStage>> JanusProTextStage::Create(
    FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
        end_of_turn_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
        end_of_input_queue,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<LiteRtRunner> absl_nonnull text_embedder_runner,
    const JanusProModelConfig& config) {
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<LiteRtTokenEmbedder> embedder,
      LiteRtTokenEmbedder::Create(std::move(text_embedder_runner),
                                  LiteRtTokenEmbedder::Options{
                                      .hidden_size = config.llm_hidden_size,
                                      .vocab_size = config.llm_vocab_size,
                                  }));
  return absl::WrapUnique(
      new JanusProTextStage(text_queue, end_of_turn_queue, end_of_input_queue,
                            std::move(tokenizer), std::move(embedder)));
}

absl::StatusOr<std::vector<float>> JanusProTextStage::EmbedTokens(
    absl::Span<const int> token_ids) {
  return embedder_->EmbedTokens(token_ids);
}

absl::StatusOr<JanusProEmbeddingSegment> JanusProTextStage::EmbedControlText(
    absl::string_view text) {
  ABSL_ASSIGN_OR_RETURN(std::vector<int> token_ids,
                        janus_pro::TokenizeControlText(*tokenizer_, text));
  ABSL_ASSIGN_OR_RETURN(std::vector<float> embeddings, EmbedTokens(token_ids));
  const int num_tokens = static_cast<int>(token_ids.size());
  return JanusProEmbeddingSegment{
      .embeddings = std::move(embeddings),
      .token_ids = std::move(token_ids),
      .num_tokens = num_tokens,
      .raw_text = std::string(text),
  };
}

absl::StatusOr<JanusProEmbeddingSegment> JanusProTextStage::ProcessText(
    absl::string_view text) {
  std::vector<int> token_ids;
  if (!text.empty()) {
    ABSL_ASSIGN_OR_RETURN(
        token_ids, litert::omni::TokenizeUntrustedText(*tokenizer_, text,
                                                       kControlTokenPrefixes));
  }

  std::vector<float> embeddings;
  if (!token_ids.empty()) {
    ABSL_ASSIGN_OR_RETURN(embeddings, EmbedTokens(token_ids));
  }

  const int num_tokens = static_cast<int>(token_ids.size());
  return JanusProEmbeddingSegment{
      .embeddings = std::move(embeddings),
      .token_ids = std::move(token_ids),
      .num_tokens = num_tokens,
      .raw_text = std::string(text),
  };
}

bool JanusProTextStage::NeedScheduleInternal() const {
  return !text_queue_.Empty() || !end_of_turn_queue_.Empty() ||
         !end_of_input_queue_.Empty();
}

absl::Status JanusProTextStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  if (!NeedScheduleInternal()) {
    return absl::NotFoundError("JanusProTextStage has no ready input.");
  }

  while (NeedScheduleInternal()) {
    ABSL_ASSIGN_OR_RETURN(
        const NextQueueSelection next,
        SelectEarliestReadySource(text_queue_, end_of_turn_queue_,
                                  end_of_input_queue_));
    JanusProEmbeddingSegment segment;
    switch (next.source) {
      case ReadySource::kText: {
        ABSL_ASSIGN_OR_RETURN(const Sequenced<TextInput>* peeked_text,
                              text_queue_.PeekFront());
        ABSL_ASSIGN_OR_RETURN(segment, ProcessText(peeked_text->item.text));
        ABSL_RETURN_IF_ERROR(text_queue_.PopFront().status());
        break;
      }
      case ReadySource::kEndOfTurn: {
        segment = JanusProEmbeddingSegment{
            .is_turn_end = true,
            .is_explicit_eot = true,
        };
        ABSL_RETURN_IF_ERROR(end_of_turn_queue_.PopFront().status());
        break;
      }
      case ReadySource::kEndOfInput: {
        segment = JanusProEmbeddingSegment{
            .is_turn_end = true,
            .is_explicit_eot = false,
        };
        ABSL_RETURN_IF_ERROR(end_of_input_queue_.PopFront().status());
        break;
      }
      case ReadySource::kNone:
        return absl::OkStatus();
    }
    this->PushOutput(Sequenced<JanusProEmbeddingSegment>{
        .seqnum = next.seqnum,
        .item = std::move(segment),
    });
  }
  return absl::OkStatus();
}

}  // namespace litert::omni::any2any
