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

#include "models/openbmb/voxcpm/runner/text_frontend_stage.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/openbmb/voxcpm/runner/io_types.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"
#include "omni/utils/text_utils.h"
#include "omni/utils/token_embedder_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::tts::voxcpm {
namespace {

// UTF-8 encoding of U+2581 LOWER ONE EIGHTH BLOCK (`▁`), the SentencePiece
// word-boundary marker used by VoxCPM's Hugging Face BPE tokenizer.
constexpr absl::string_view kSentencePieceSpace = "\xe2\x96\x81";

// CJK Unified Ideographs block (`U+4E00..U+9FFF`), matching upstream
// `all('\u4e00' <= c <= '\u9fff' for c in clean_token)` in `openbmb/VoxCPM`.
constexpr char32_t kCjkUnifiedMin = 0x4E00;
constexpr char32_t kCjkUnifiedMax = 0x9FFF;

std::vector<absl::string_view> SplitMulticharPureCjk(absl::string_view text) {
  std::vector<absl::string_view> chars;
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t start = pos;
    const char32_t cp = DecodeUtf8CodePoint(text, pos);
    if (cp < kCjkUnifiedMin || cp > kCjkUnifiedMax) {
      return {};
    }
    chars.push_back(text.substr(start, pos - start));
  }
  if (chars.size() < 2) {
    return {};
  }
  return chars;
}

std::string NormalizeWhitespace(absl::string_view text) {
  const absl::string_view trimmed = absl::StripAsciiWhitespace(text);
  std::string normalized;
  normalized.reserve(trimmed.size());
  bool in_whitespace = false;
  for (char c : trimmed) {
    if (absl::ascii_isspace(static_cast<unsigned char>(c))) {
      if (!in_whitespace) {
        normalized.push_back(' ');
        in_whitespace = true;
      }
    } else {
      normalized.push_back(c);
      in_whitespace = false;
    }
  }
  return normalized;
}

absl::StatusOr<std::vector<int32_t>> MaskMulticharChineseTokensWithVocab(
    support::Tokenizer& tokenizer, absl::Span<const std::string> vocab_tokens,
    absl::Span<const int> token_ids) {
  std::vector<int32_t> masked;
  masked.reserve(token_ids.size());

  std::vector<int32_t> split_ids;
  for (int token_id : token_ids) {
    if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_tokens.size()) {
      masked.push_back(static_cast<int32_t>(token_id));
      continue;
    }
    const std::string clean_token =
        absl::StrReplaceAll(vocab_tokens[static_cast<size_t>(token_id)],
                            {{kSentencePieceSpace, ""}});
    const std::vector<absl::string_view> cjk_chars =
        SplitMulticharPureCjk(clean_token);
    if (cjk_chars.empty() || !tokenizer.TokenToId(clean_token).ok()) {
      masked.push_back(static_cast<int32_t>(token_id));
      continue;
    }

    split_ids.clear();
    bool all_found = true;
    for (absl::string_view ch : cjk_chars) {
      absl::StatusOr<int> char_id = tokenizer.TokenToId(ch);
      if (!char_id.ok()) {
        all_found = false;
        break;
      }
      split_ids.push_back(static_cast<int32_t>(*char_id));
    }
    if (all_found) {
      masked.insert(masked.end(), split_ids.begin(), split_ids.end());
    } else {
      masked.push_back(static_cast<int32_t>(token_id));
    }
  }
  return masked;
}

}  // namespace

absl::StatusOr<std::vector<int32_t>>
TextFrontendStage::MaskMulticharChineseTokens(support::Tokenizer& tokenizer,
                                              absl::Span<const int> token_ids) {
  const std::vector<std::string> vocab_tokens = tokenizer.GetTokens();
  return MaskMulticharChineseTokensWithVocab(tokenizer, vocab_tokens,
                                             token_ids);
}

TextFrontendStage::TextFrontendStage(
    Stage<std::string>* absl_nonnull text_source,
    std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<LiteRtTokenEmbedder> absl_nonnull text_embedder,
    const VoxCpmModelConfig& config)
    : text_source_(*text_source),
      tokenizer_(std::move(tokenizer)),
      text_embedder_(std::move(text_embedder)),
      config_(config),
      vocab_tokens_(tokenizer_->GetTokens()) {}

absl::StatusOr<std::unique_ptr<TextFrontendStage>> TextFrontendStage::Create(
    Stage<std::string>* absl_nonnull text_source,
    std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::unique_ptr<LiteRtRunner> absl_nonnull text_embedder_runner,
    const VoxCpmModelConfig& config, absl::string_view signature_name) {
  if (text_source == nullptr) {
    return absl::InvalidArgumentError(
        "TextFrontendStage text_source must not be null.");
  }
  if (tokenizer == nullptr) {
    return absl::InvalidArgumentError(
        "TextFrontendStage tokenizer must not be null.");
  }
  if (text_embedder_runner == nullptr) {
    return absl::InvalidArgumentError(
        "TextFrontendStage text_embedder_runner must not be null.");
  }
  ABSL_RETURN_IF_ERROR(ValidateVoxCpmModelConfig(config));

  const int vocab_size = tokenizer->GetVocabSize();
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<LiteRtTokenEmbedder> embedder,
      LiteRtTokenEmbedder::Create(
          std::shared_ptr<LiteRtRunner>(std::move(text_embedder_runner)),
          LiteRtTokenEmbedder::Options{
              .hidden_size = config.hidden_size,
              .vocab_size = vocab_size,
              .signature_name = signature_name,
              .thread_safe = false,
          }));

  return absl::WrapUnique(new TextFrontendStage(
      text_source, std::move(tokenizer), std::move(embedder), config));
}

bool TextFrontendStage::NeedScheduleInternal() const {
  return text_source_.HasOutput();
}

absl::Status TextFrontendStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  absl::StatusOr<std::string> text = text_source_.GetOutput();
  if (absl::IsNotFound(text.status())) {
    return absl::OkStatus();
  }
  if (!text.ok()) {
    return text.status();
  }

  const std::string normalized = NormalizeWhitespace(*text);
  if (normalized.empty()) {
    return absl::OkStatus();
  }

  ABSL_ASSIGN_OR_RETURN(TextPrompt prompt, BuildPrompt(normalized));
  PushOutput(std::move(prompt));
  return absl::OkStatus();
}

absl::StatusOr<TextPrompt> TextFrontendStage::BuildPrompt(
    absl::string_view text) {
  ABSL_ASSIGN_OR_RETURN(const std::vector<int> raw_ids,
                        tokenizer_->TextToTokenIds(text));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<int32_t> masked_ids,
      MaskMulticharChineseTokensWithVocab(*tokenizer_, vocab_tokens_, raw_ids));
  masked_ids.push_back(static_cast<int32_t>(config_.audio_start_token_id));

  const std::vector<int> token_ids_int(masked_ids.begin(), masked_ids.end());
  ABSL_ASSIGN_OR_RETURN(std::vector<float> embeddings,
                        text_embedder_->EmbedTokens(token_ids_int));

  return TextPrompt{
      .token_ids = std::move(masked_ids),
      .embeddings = std::move(embeddings),
      .hidden_size = config_.hidden_size,
  };
}

}  // namespace litert::omni::tts::voxcpm
