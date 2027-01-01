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

#include "models/openbmb/minicpm_o_5_5/runner/text_stage.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/openbmb/minicpm_o_5_5/runner/io_types.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/utils/token_embedder_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::minicpm_o_5_5 {
namespace {

constexpr SpecialTokenEntry kSpecialTokens[] = {
    {"<|im_start|>", kImStartTokenId},
    {"<|im_end|>", kImEndTokenId},
    {"<|endoftext|>", kEosTokenId},
    {"<image>", kImageStartTokenId},
    {"</image>", kImageEndTokenId},
    {"<slice>", kSliceStartTokenId},
    {"</slice>", kSliceEndTokenId},
    {"<image_id>", kImageIdStartTokenId},
    {"</image_id>", kImageIdEndTokenId},
    {"<|audio_start|>", kAudioStartTokenId},
    {"<|audio_end|>", kAudioEndTokenId},
    {"<think>", kThinkStartTokenId},
    {"</think>", kThinkEndTokenId},
    {"<|tts_bos|>", kTtsBosTokenId},
    {"<|tts_eos|>", kTtsTextEosTokenId},
};

constexpr absl::string_view kUntrustedControlPrefixes[] = {
    "<|",         "<image>",     "</image>", "<slice>",  "</slice>",
    "<image_id>", "</image_id>", "<think>",  "</think>",
};

}  // namespace

TextStage::TextStage(
    FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
        end_of_turn_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
        end_of_input_queue,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<LiteRtTokenEmbedder> absl_nonnull token_embedder,
    const MiniCpmO5_5ModelConfig& config)
    : text_queue_(*text_queue),
      end_of_turn_queue_(*end_of_turn_queue),
      end_of_input_queue_(*end_of_input_queue),
      config_(config),
      tokenizer_(std::move(tokenizer)),
      token_embedder_(std::move(token_embedder)) {}

TextStage::~TextStage() = default;

absl::StatusOr<std::unique_ptr<TextStage>> TextStage::Create(
    FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
        end_of_turn_queue,
    FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
        end_of_input_queue,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::unique_ptr<LiteRtRunner> absl_nonnull text_embedder_runner,
    const MiniCpmO5_5ModelConfig& config) {
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<LiteRtTokenEmbedder> token_embedder,
      LiteRtTokenEmbedder::Create(
          std::shared_ptr<LiteRtRunner>(std::move(text_embedder_runner)),
          LiteRtTokenEmbedder::Options{
              .hidden_size = config.llm_hidden_size,
              .vocab_size = config.llm_vocab_size,
              .thread_safe = true,
          }));
  return absl::WrapUnique(
      new TextStage(text_queue, end_of_turn_queue, end_of_input_queue,
                    std::move(tokenizer), std::move(token_embedder), config));
}

absl::StatusOr<MiniCpmO5_5EmbeddingSegment> TextStage::EmbedControlText(
    absl::string_view text) {
  ABSL_ASSIGN_OR_RETURN(std::vector<int> token_ids,
                        TokenizeControlText(*tokenizer_, text, kSpecialTokens));
  ABSL_ASSIGN_OR_RETURN(std::vector<float> embeddings,
                        token_embedder_->EmbedTokens(token_ids));
  const int num_tokens = static_cast<int>(token_ids.size());
  return MiniCpmO5_5EmbeddingSegment{
      .kind = MiniCpmO5_5EmbeddingSegment::Kind::kText,
      .embeddings = std::move(embeddings),
      .token_ids = std::move(token_ids),
      .num_tokens = num_tokens,
  };
}

absl::StatusOr<MiniCpmO5_5EmbeddingSegment> TextStage::ProcessText(
    absl::string_view text) {
  std::vector<int> token_ids;
  if (!text.empty()) {
    ABSL_ASSIGN_OR_RETURN(
        token_ids,
        TokenizeUntrustedText(*tokenizer_, text, kUntrustedControlPrefixes));
  }
  std::vector<float> embeddings;
  if (!token_ids.empty()) {
    ABSL_ASSIGN_OR_RETURN(embeddings, token_embedder_->EmbedTokens(token_ids));
  }
  const int num_tokens = static_cast<int>(token_ids.size());
  return MiniCpmO5_5EmbeddingSegment{
      .kind = MiniCpmO5_5EmbeddingSegment::Kind::kText,
      .embeddings = std::move(embeddings),
      .token_ids = std::move(token_ids),
      .num_tokens = num_tokens,
  };
}

absl::StatusOr<MiniCpmO5_5EmbeddingSegment> TextStage::ProcessEndOfTurn() {
  std::string suffix = "<|im_end|>\n<|im_start|>assistant\n";
  if (config_.enable_thinking) {
    absl::StrAppend(&suffix, "<think>\n");
  } else {
    absl::StrAppend(&suffix, "<think>\n\n</think>\n\n");
    if (config_.generate_audio) {
      absl::StrAppend(&suffix, "<|tts_bos|>");
    }
  }
  ABSL_ASSIGN_OR_RETURN(MiniCpmO5_5EmbeddingSegment segment,
                        EmbedControlText(suffix));
  segment.is_turn_end = true;
  return segment;
}

bool TextStage::NeedScheduleInternal() const {
  return !text_queue_.Empty() || !end_of_turn_queue_.Empty() ||
         !end_of_input_queue_.Empty();
}

absl::Status TextStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  if (!NeedScheduleInternal()) {
    return absl::NotFoundError("TextStage has no ready input.");
  }

  enum class Source { kNone, kText, kEndOfTurn, kEndOfInput };
  while (NeedScheduleInternal()) {
    Source min_source = Source::kNone;
    uint64_t min_seqnum = 0;

    if (!text_queue_.Empty()) {
      ABSL_ASSIGN_OR_RETURN(const Sequenced<TextInput>* peeked_text,
                            text_queue_.PeekFront());
      min_source = Source::kText;
      min_seqnum = peeked_text->seqnum;
    }
    if (!end_of_turn_queue_.Empty()) {
      ABSL_ASSIGN_OR_RETURN(const Sequenced<EndOfInputTurn>* peeked_eot,
                            end_of_turn_queue_.PeekFront());
      if (min_source == Source::kNone || peeked_eot->seqnum < min_seqnum) {
        min_source = Source::kEndOfTurn;
        min_seqnum = peeked_eot->seqnum;
      }
    }
    if (!end_of_input_queue_.Empty()) {
      ABSL_ASSIGN_OR_RETURN(const Sequenced<EndOfInput>* peeked_eoi,
                            end_of_input_queue_.PeekFront());
      if (min_source == Source::kNone || peeked_eoi->seqnum < min_seqnum) {
        min_source = Source::kEndOfInput;
        min_seqnum = peeked_eoi->seqnum;
      }
    }

    MiniCpmO5_5EmbeddingSegment segment;
    switch (min_source) {
      case Source::kText: {
        ABSL_ASSIGN_OR_RETURN(const Sequenced<TextInput>* peeked_text,
                              text_queue_.PeekFront());
        ABSL_ASSIGN_OR_RETURN(segment, ProcessText(peeked_text->item.text));
        ABSL_RETURN_IF_ERROR(text_queue_.PopFront().status());
        break;
      }
      case Source::kEndOfTurn: {
        ABSL_ASSIGN_OR_RETURN(segment, ProcessEndOfTurn());
        ABSL_RETURN_IF_ERROR(end_of_turn_queue_.PopFront().status());
        break;
      }
      case Source::kEndOfInput: {
        segment = MiniCpmO5_5EmbeddingSegment{.is_turn_end = true};
        ABSL_RETURN_IF_ERROR(end_of_input_queue_.PopFront().status());
        break;
      }
      case Source::kNone:
        return absl::OkStatus();
    }
    this->PushOutput(Sequenced<MiniCpmO5_5EmbeddingSegment>{
        .seqnum = min_seqnum,
        .item = std::move(segment),
    });
  }
  return absl::OkStatus();
}

}  // namespace litert::omni::any2any::minicpm_o_5_5
