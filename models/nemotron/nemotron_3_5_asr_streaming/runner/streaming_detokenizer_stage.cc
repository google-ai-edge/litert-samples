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

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/streaming_detokenizer_stage.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/io_types.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "omni/utils/text_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::asr {
namespace {

constexpr char32_t kReplacementCharacter = 0xFFFD;

bool IsAsciiSpace(char32_t cp) {
  return cp == U' ' || cp == U'\t' || cp == U'\n' || cp == U'\r';
}

// Sentence-ending CJK punctuation where emitting a confirmed segment is safe
// even without ASCII spaces, while keeping intra-sentence CJK characters and
// commas (`，`, `、`) contiguous until sentence end or `Flush()`.
bool IsCjkSentenceBoundary(char32_t cp) {
  return cp == 0x3002 ||  // 。 IDEOGRAPHIC FULL STOP
         cp == 0xFF01 ||  // ！ FULLWIDTH EXCLAMATION MARK
         cp == 0xFF1F;    // ？ FULLWIDTH QUESTION MARK
}

absl::string_view StripTrailingReplacementChars(absl::string_view text) {
  while (text.size() >= 3 && text.substr(text.size() - 3) == "\xEF\xBF\xBD") {
    text = text.substr(0, text.size() - 3);
  }
  return text;
}

size_t SkipAsciiWhitespace(absl::string_view text, size_t pos) {
  while (pos < text.size()) {
    size_t next_pos = pos;
    if (!IsAsciiSpace(DecodeUtf8CodePoint(text, next_pos))) {
      break;
    }
    pos = next_pos;
  }
  return pos;
}

struct SafeEmitSplit {
  std::string confirmed_chunk;
  size_t consumed_bytes = 0;
};

// Finds the latest safe streaming emission boundary in `pending`:
// - At an ASCII whitespace run: emits trimmed text before the whitespace and
//   consumes the whitespace so `separate_text_chunks_with_space` supplies a
//   single `' '` before the next chunk without breaking subwords (`"unfor"` +
//   `"tunately"`).
// - At sentence-ending CJK punctuation (`。`, `！`, `？`): emits through the
//   punctuation while keeping non-spaced CJK words/clauses contiguous.
SafeEmitSplit FindLatestSafeBoundary(absl::string_view pending) {
  const absl::string_view scan_view = StripTrailingReplacementChars(pending);

  size_t best_emit_end = 0;
  size_t best_consume_end = 0;
  size_t pos = 0;
  while (pos < scan_view.size()) {
    const size_t cp_start = pos;
    const char32_t cp = DecodeUtf8CodePoint(scan_view, pos);
    if (cp == kReplacementCharacter) {
      break;
    }
    if (IsAsciiSpace(cp) || IsCjkSentenceBoundary(cp)) {
      const size_t ws_end = SkipAsciiWhitespace(scan_view, pos);
      best_emit_end = IsAsciiSpace(cp) ? cp_start : pos;
      best_consume_end = ws_end;
      pos = ws_end;
    }
  }

  SafeEmitSplit split;
  if (best_consume_end == 0) {
    return split;
  }
  const absl::string_view candidate =
      absl::StripAsciiWhitespace(scan_view.substr(0, best_emit_end));
  split.consumed_bytes = best_consume_end;
  if (!candidate.empty()) {
    split.confirmed_chunk = std::string(candidate);
  }
  return split;
}

}  // namespace

absl::StatusOr<std::unique_ptr<StreamingDetokenizerStage>>
StreamingDetokenizerStage::Create(
    const Nemotron35AsrStreamingModelConfig& config,
    Stage<DecodedTokensChunk>* absl_nonnull decoder_stage,
    ::litert::support::Tokenizer* absl_nonnull tokenizer) {
  if (decoder_stage == nullptr || tokenizer == nullptr) {
    return absl::InvalidArgumentError(
        "decoder_stage and tokenizer must not be null.");
  }
  ABSL_RETURN_IF_ERROR(config.Validate());
  return absl::WrapUnique(
      new StreamingDetokenizerStage(config, decoder_stage, tokenizer));
}

StreamingDetokenizerStage::StreamingDetokenizerStage(
    const Nemotron35AsrStreamingModelConfig& config,
    Stage<DecodedTokensChunk>* absl_nonnull decoder_stage,
    ::litert::support::Tokenizer* absl_nonnull tokenizer)
    : blank_token_id_(config.blank_token_id),
      skip_special_tokens_(config.skip_special_tokens),
      decoder_stage_(decoder_stage),
      tokenizer_(tokenizer) {}

bool StreamingDetokenizerStage::NeedScheduleInternal() const {
  return decoder_stage_->HasOutput();
}

absl::StatusOr<bool> StreamingDetokenizerStage::AppendNonBlankTokens(
    absl::Span<const int32_t> token_ids) {
  const int tok_vocab_size = tokenizer_->GetVocabSize();
  bool added_any = false;
  for (int32_t tok : token_ids) {
    if (tok == blank_token_id_) {
      continue;
    }
    if (tok < 0 || (tok_vocab_size > 0 && tok >= tok_vocab_size)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Decoded token ID ", tok, " out of tokenizer vocabulary range [0, ",
          tok_vocab_size, ")."));
    }
    accumulated_token_ids_.push_back(static_cast<int>(tok));
    added_any = true;
  }
  return added_any;
}

void StreamingDetokenizerStage::TrimCommittedPrefixTokens(
    absl::string_view decoded, size_t new_emitted) {
  if (new_emitted >= decoded.size()) {
    accumulated_token_ids_.clear();
    emitted_bytes_ = 0;
    return;
  }
  const absl::string_view remaining =
      absl::StripLeadingAsciiWhitespace(decoded.substr(new_emitted));
  for (size_t suffix_len = 1; suffix_len < accumulated_token_ids_.size();
       ++suffix_len) {
    const size_t drop_count = accumulated_token_ids_.size() - suffix_len;
    const std::vector<int> suffix(
        accumulated_token_ids_.begin() + static_cast<ptrdiff_t>(drop_count),
        accumulated_token_ids_.end());
    auto suffix_text = tokenizer_->TokenIdsToText(suffix, skip_special_tokens_);
    if (suffix_text.ok() &&
        absl::StripLeadingAsciiWhitespace(*suffix_text) == remaining) {
      accumulated_token_ids_.erase(
          accumulated_token_ids_.begin(),
          accumulated_token_ids_.begin() + static_cast<ptrdiff_t>(drop_count));
      emitted_bytes_ = 0;
      return;
    }
  }
  emitted_bytes_ = new_emitted;
}

absl::StatusOr<std::string>
StreamingDetokenizerStage::DecodeAndExtractConfirmed() {
  ABSL_ASSIGN_OR_RETURN(
      std::string decoded,
      tokenizer_->TokenIdsToText(accumulated_token_ids_, skip_special_tokens_));
  size_t start_offset = std::min(emitted_bytes_, decoded.size());
  if (start_offset == 0) {
    start_offset = SkipAsciiWhitespace(decoded, 0);
    emitted_bytes_ = start_offset;
  }
  const SafeEmitSplit split =
      FindLatestSafeBoundary(absl::string_view(decoded).substr(start_offset));
  if (split.consumed_bytes > 0) {
    TrimCommittedPrefixTokens(decoded, start_offset + split.consumed_bytes);
  }
  return split.confirmed_chunk;
}

absl::Status StreamingDetokenizerStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

  ABSL_ASSIGN_OR_RETURN(DecodedTokensChunk chunk, decoder_stage_->GetOutput());
  ABSL_ASSIGN_OR_RETURN(bool added_any, AppendNonBlankTokens(chunk.token_ids));
  if (!added_any || accumulated_token_ids_.empty()) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(std::string confirmed, DecodeAndExtractConfirmed());
  if (!confirmed.empty()) {
    PushOutput(TextOutput{.confirmed_text = std::move(confirmed)});
  }
  return absl::OkStatus();
}

absl::Status StreamingDetokenizerStage::FlushInternal() {
  if (accumulated_token_ids_.empty()) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(
      std::string decoded,
      tokenizer_->TokenIdsToText(accumulated_token_ids_, skip_special_tokens_));
  const size_t start_offset = std::min(emitted_bytes_, decoded.size());
  const absl::string_view remaining = absl::StripAsciiWhitespace(
      absl::string_view(decoded).substr(start_offset));
  accumulated_token_ids_.clear();
  emitted_bytes_ = 0;
  if (!remaining.empty()) {
    PushOutput(TextOutput{.confirmed_text = std::string(remaining)});
  }
  return absl::OkStatus();
}

void StreamingDetokenizerStage::ResetInternal() {
  accumulated_token_ids_.clear();
  emitted_bytes_ = 0;
}

}  // namespace litert::omni::asr
