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

#include "models/openbmb/minicpm_o_5_5/runner/tts_stage.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "models/openbmb/minicpm_o_5_5/runner/io_types.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "omni/any2any/any2any_tts_decoder.h"
#include "omni/any2any/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::minicpm_o_5_5 {
namespace {

// Smallest segment worth splitting further or leaving behind after a split.
// Very short fragments are spoken with unstable prosody.
constexpr int kMinSplitTokens = 4;

// Stands in for tokens that do not decode to valid UTF-8 on their own.
constexpr absl::string_view kUndecodableText = "\xEF\xBF\xBD";

enum class Boundary { kNone, kWord, kClause, kSentence };

bool EndsWithAny(absl::string_view text,
                 absl::Span<const absl::string_view> suffixes) {
  return absl::c_any_of(suffixes, [text](absl::string_view suffix) {
    return absl::EndsWith(text, suffix);
  });
}

// Classifies the text boundary between `text` and the token text after it.
Boundary ClassifyBoundary(absl::string_view text, absl::string_view next) {
  static constexpr absl::string_view kWideSentenceEnds[] = {"。", "！", "？",
                                                            "…"};
  static constexpr absl::string_view kWideClauseEnds[] = {"，", "；", "：",
                                                          "、"};
  static constexpr absl::string_view kSentenceEnds[] = {".", "!", "?"};
  static constexpr absl::string_view kClauseEnds[] = {",", ";", ":"};
  if (absl::StrContains(text, '\n') || absl::StartsWith(next, "\n") ||
      EndsWithAny(text, kWideSentenceEnds)) {
    return Boundary::kSentence;
  }
  if (EndsWithAny(text, kWideClauseEnds)) {
    return Boundary::kClause;
  }
  // A token that starts with an undecodable byte may continue the character in
  // `text`.
  if (next.empty() || absl::StartsWith(next, kUndecodableText)) {
    return Boundary::kNone;
  }
  // ASCII punctuation only ends a clause before a space, so that "2.0" and
  // "10:30" stay whole.
  if (absl::ascii_isspace(static_cast<unsigned char>(next.front()))) {
    if (EndsWithAny(text, kSentenceEnds)) {
      return Boundary::kSentence;
    }
    return EndsWithAny(text, kClauseEnds) ? Boundary::kClause : Boundary::kWord;
  }
  const bool next_is_wide = static_cast<unsigned char>(next.front()) >= 0x80;
  return next_is_wide ? Boundary::kWord : Boundary::kNone;
}

// Returns whether any text would be spoken, as opposed to whitespace, Markdown
// markers, or ASCII punctuation alone.
bool HasSpokenText(absl::Span<const std::string> token_texts) {
  return absl::c_any_of(token_texts, [](absl::string_view text) {
    return absl::c_any_of(text, [](unsigned char c) {
      return absl::ascii_isalnum(c) || c >= 0x80;
    });
  });
}

// Returns whether `text` holds a tool call or GUI action for the caller to
// parse rather than a reply to speak.
bool IsMachineReadable(absl::string_view text) {
  return absl::StrContains(text, "<tool_call>") ||
         absl::StrContains(text, "<action>");
}

// Returns how many leading tokens of a `length`-token sentence to speak first
// when the sentence exceeds `max_tokens`. `boundaries[i]` follows token `i`.
int SplitLongSentence(absl::Span<const Boundary> boundaries, int length,
                      int max_tokens) {
  const int num_parts = (length + max_tokens - 1) / max_tokens;
  const int target = (length + num_parts - 1) / num_parts;
  const int min_tokens = std::min(kMinSplitTokens, length / num_parts);
  const int last = std::min(max_tokens, length - min_tokens);
  for (Boundary wanted : {Boundary::kClause, Boundary::kWord}) {
    int best = 0;
    for (int size = min_tokens; size <= last; ++size) {
      if (boundaries[size - 1] == wanted &&
          (best == 0 || std::abs(size - target) < std::abs(best - target))) {
        best = size;
      }
    }
    if (best > 0) {
      return best;
    }
  }
  return target;
}

}  // namespace

std::vector<int> PlanSpeechSegments(absl::Span<const std::string> token_texts,
                                    int max_segment_tokens) {
  const int num_tokens = static_cast<int>(token_texts.size());
  const int max_tokens = std::max(1, max_segment_tokens);
  std::vector<Boundary> boundaries(num_tokens, Boundary::kSentence);
  for (int i = 0; i + 1 < num_tokens; ++i) {
    boundaries[i] = ClassifyBoundary(token_texts[i], token_texts[i + 1]);
  }

  std::vector<int> segments;
  int start = 0;
  while (start < num_tokens) {
    // Pack as many whole sentences as fit.
    int size = 0;
    int first_sentence_size = 0;
    for (int end = start; end < num_tokens; ++end) {
      if (boundaries[end] != Boundary::kSentence) {
        continue;
      }
      const int candidate = end - start + 1;
      if (first_sentence_size == 0) {
        first_sentence_size = candidate;
      }
      if (candidate > max_tokens) {
        break;
      }
      size = candidate;
    }
    if (size == 0) {
      size = SplitLongSentence(absl::MakeConstSpan(boundaries).subspan(start),
                               first_sentence_size, max_tokens);
    }
    segments.push_back(size);
    start += size;
  }
  return segments;
}

TtsStage::TtsStage(Stage<MiniCpmO5_5LlmOutput>* absl_nonnull llm_stage,
                   MiniCpmO5_5ModelConfig config,
                   std::unique_ptr<Any2AnyTtsDecoder> absl_nonnull tts_decoder,
                   std::shared_ptr<support::Tokenizer> absl_nullable tokenizer)
    : llm_stage_(*llm_stage),
      config_(std::move(config)),
      tts_decoder_(std::move(tts_decoder)),
      tokenizer_(std::move(tokenizer)) {}

absl::StatusOr<std::unique_ptr<TtsStage>> TtsStage::Create(
    Stage<MiniCpmO5_5LlmOutput>* absl_nonnull llm_stage,
    const MiniCpmO5_5ModelConfig& config,
    std::unique_ptr<LiteRtRunner> absl_nullable tts_projector_runner,
    std::unique_ptr<LiteRtRunner> absl_nullable tts_decoder_runner,
    std::shared_ptr<support::Tokenizer> absl_nullable tokenizer) {
  Any2AnyTtsDecoder::Options decoder_options;
  decoder_options.llm_hidden_size = config.llm_hidden_size;
  decoder_options.llm_vocab_size = config.llm_vocab_size;
  decoder_options.tts_hidden_size = config.tts_hidden_size;
  decoder_options.tts_vocab_size = config.tts_vocab_size;
  decoder_options.tts_num_layers = config.tts_num_layers;
  decoder_options.tts_max_cache_len = config.tts_max_cache_len;
  decoder_options.generate_audio = config.generate_audio;
  decoder_options.allow_inferred_kv_shape = false;
  decoder_options.do_sample = config.tts_do_sample;
  decoder_options.temperature = config.tts_temperature;
  decoder_options.top_p = config.tts_top_p;
  decoder_options.top_k = config.tts_top_k;
  decoder_options.repetition_penalty = config.tts_repetition_penalty;
  decoder_options.repetition_window = config.tts_repetition_window;
  decoder_options.repetition_penalty_mode =
      Any2AnyTtsDecoder::RepetitionPenaltyMode::kFrequencyWindow;
  decoder_options.seed = config.seed;

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Any2AnyTtsDecoder> tts_decoder,
                        Any2AnyTtsDecoder::Create(
                            decoder_options, std::move(tts_projector_runner),
                            std::move(tts_decoder_runner)));
  return absl::WrapUnique(new TtsStage(
      llm_stage, config, std::move(tts_decoder), std::move(tokenizer)));
}

std::vector<std::string> TtsStage::DecodeTokenTexts(
    absl::Span<const int> token_ids) {
  std::vector<std::string> texts;
  texts.reserve(token_ids.size());
  for (int token_id : token_ids) {
    std::string text(kUndecodableText);
    if (tokenizer_ != nullptr) {
      if (absl::StatusOr<std::string> decoded =
              tokenizer_->TokenIdsToText(absl::MakeConstSpan(&token_id, 1));
          decoded.ok()) {
        text = *std::move(decoded);
      }
    }
    texts.push_back(std::move(text));
  }
  return texts;
}

absl::StatusOr<std::vector<float>> TtsStage::BuildSegmentConditioning(
    const MiniCpmO5_5LlmOutput& llm_out, int start, int num_tokens) {
  const size_t llm_dim = static_cast<size_t>(config_.llm_hidden_size);
  const size_t tts_dim = static_cast<size_t>(config_.tts_hidden_size);
  std::vector<float> cond(static_cast<size_t>(num_tokens + 2) * tts_dim, 0.0f);
  const std::vector<float> zero_llm_hidden(llm_dim, 0.0f);
  const bool use_hidden =
      config_.tts_use_llm_hidden_state && !llm_out.llm_hidden_states.empty();
  auto slot = [&](int i) {
    return absl::MakeSpan(cond).subspan(static_cast<size_t>(i) * tts_dim,
                                        tts_dim);
  };

  for (int i = 0; i < num_tokens; ++i) {
    const size_t token_index = static_cast<size_t>(start + i);
    const int32_t token_id =
        llm_out.generated_token_ids.empty()
            ? 0
            : static_cast<int32_t>(llm_out.generated_token_ids[token_index]);
    absl::Span<const float> token_hidden =
        use_hidden ? absl::MakeConstSpan(llm_out.llm_hidden_states)
                         .subspan(token_index * llm_dim, llm_dim)
                   : absl::MakeConstSpan(zero_llm_hidden);
    ABSL_RETURN_IF_ERROR(tts_decoder_->ProjectTokenConditioning(
        token_hidden, token_id, slot(i)));
  }
  ABSL_RETURN_IF_ERROR(tts_decoder_->ProjectTokenConditioning(
      zero_llm_hidden, config_.tts_text_eos_token_id, slot(num_tokens)));
  ABSL_RETURN_IF_ERROR(tts_decoder_->ProjectTokenConditioning(
      zero_llm_hidden, config_.tts_audio_bos_token_id, slot(num_tokens + 1)));
  return cond;
}

absl::StatusOr<TtsStage::SegmentCodes> TtsStage::DecodeSegment(
    absl::Span<const float> cond, int max_codes) {
  const size_t tts_dim = static_cast<size_t>(config_.tts_hidden_size);
  const int max_cache_len = std::max(1, tts_decoder_->tts_max_cache_len());
  const int cond_len = static_cast<int>(cond.size() / tts_dim);
  if (cond_len > max_cache_len) {
    return absl::FailedPreconditionError(
        absl::StrCat("TtsStage segment conditioning (", cond_len,
                     ") exceeds tts_max_cache_len (", max_cache_len, ")."));
  }
  const std::vector<float> zero_tts_hidden(tts_dim, 0.0f);
  std::vector<float> logits(config_.tts_vocab_size, 0.0f);

  ABSL_RETURN_IF_ERROR(tts_decoder_->ClearKvCache());
  int32_t step_idx = 0;
  for (int i = 0; i < cond_len; ++i) {
    const std::optional<absl::Span<float>> out_logits =
        (i + 1 == cond_len) ? std::make_optional(absl::MakeSpan(logits))
                            : std::nullopt;
    ABSL_RETURN_IF_ERROR(tts_decoder_->RunDecoderStep(
        cond.subspan(static_cast<size_t>(i) * tts_dim, tts_dim),
        /*prev_audio_code=*/-1, step_idx++, out_logits));
  }

  SegmentCodes segment;
  while (static_cast<int>(segment.codes.size()) < max_codes) {
    if (!segment.codes.empty()) {
      if (step_idx >= max_cache_len) {
        segment.fits_in_cache = false;
        break;
      }
      ABSL_RETURN_IF_ERROR(tts_decoder_->RunDecoderStep(
          zero_tts_hidden, static_cast<int32_t>(segment.codes.back()),
          step_idx++, absl::MakeSpan(logits)));
    }
    tts_decoder_->ApplyRepetitionPenalty(absl::MakeSpan(logits), segment.codes);
    const int code_id = tts_decoder_->SampleAudioCode(logits);
    if (code_id == kTtsEosTokenId) {
      break;
    }
    segment.codes.push_back(code_id);
  }
  return segment;
}

absl::StatusOr<TtsStage::Reply> TtsStage::PlanReply(
    MiniCpmO5_5LlmOutput llm_out) {
  Reply reply{.llm_out = std::move(llm_out)};
  const MiniCpmO5_5LlmOutput& out = reply.llm_out;
  const int num_tokens = out.num_tokens;
  if (!out.generate_audio || !config_.generate_audio || num_tokens <= 0 ||
      IsMachineReadable(out.text)) {
    return reply;
  }

  if (config_.tts_use_llm_hidden_state) {
    ABSL_RETURN_IF_ERROR(Any2AnyTtsDecoder::ValidateLlmAudioInputs(
        num_tokens, config_.llm_hidden_size, out.generated_token_ids,
        out.llm_hidden_states));
  } else if (static_cast<int>(out.generated_token_ids.size()) != num_tokens) {
    return absl::InvalidArgumentError(absl::StrCat(
        "TtsStage generated_token_ids size (", out.generated_token_ids.size(),
        ") does not match num_tokens (", num_tokens, ")."));
  }

  // The decoder is trained on complete `[text | text_eos | audio_bos]`
  // utterances, so each segment is decoded as an independent utterance. Leave
  // at least half of the KV cache for speech codes.
  const int max_segment_tokens =
      std::clamp(tts_decoder_->tts_max_cache_len() / 2, 1,
                 std::max(1, config_.tts_text_chunk_size));
  reply.remaining_codes = Any2AnyTtsDecoder::ComputeMaxTotalCodes(
      num_tokens, config_.max_tts_tokens);
  reply.token_texts =
      out.generated_token_ids.empty()
          ? std::vector<std::string>(num_tokens, std::string(kUndecodableText))
          : DecodeTokenTexts(out.generated_token_ids);
  reply.segments = PlanSpeechSegments(reply.token_texts, max_segment_tokens);
  absl::c_reverse(reply.segments);
  return reply;
}

absl::StatusOr<std::vector<int>> TtsStage::DecodeNextSegment(Reply& reply) {
  while (!reply.segments.empty() && reply.remaining_codes > 0) {
    const int size = reply.segments.back();
    reply.segments.pop_back();
    const absl::Span<const std::string> segment_texts =
        absl::MakeConstSpan(reply.token_texts).subspan(reply.start, size);
    if (!HasSpokenText(segment_texts)) {
      reply.start += size;
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(
        std::vector<float> cond,
        BuildSegmentConditioning(reply.llm_out, reply.start, size));
    ABSL_ASSIGN_OR_RETURN(SegmentCodes segment,
                          DecodeSegment(cond, reply.remaining_codes));
    if (!segment.fits_in_cache && size > kMinSplitTokens) {
      // Speak the text again in smaller segments instead of cutting it off.
      std::vector<int> smaller =
          PlanSpeechSegments(segment_texts, (size + 1) / 2);
      absl::c_reverse(smaller);
      absl::c_copy(smaller, std::back_inserter(reply.segments));
      continue;
    }
    reply.start += size;
    reply.remaining_codes -= static_cast<int>(segment.codes.size());
    if (!segment.codes.empty()) {
      return std::move(segment.codes);
    }
  }
  return std::vector<int>();
}

absl::Status TtsStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };
  return EmitNextOutput();
}

absl::Status TtsStage::EmitNextOutput() {
  Any2AnyTtsOutput out;
  out.is_text_final = false;
  if (!reply_.has_value()) {
    absl::StatusOr<MiniCpmO5_5LlmOutput> llm_out = llm_stage_.GetOutput();
    if (absl::IsNotFound(llm_out.status())) {
      return absl::OkStatus();
    }
    if (!llm_out.ok()) {
      return llm_out.status();
    }
    ABSL_ASSIGN_OR_RETURN(reply_, PlanReply(*std::move(llm_out)));
    out.text = reply_->llm_out.text;
    out.has_text = !out.text.empty();
  } else {
    absl::StatusOr<std::vector<int>> codes = DecodeNextSegment(*reply_);
    if (!codes.ok()) {
      reply_.reset();
      return codes.status();
    }
    out.audio_codes = *std::move(codes);
  }
  if (reply_->segments.empty() || reply_->remaining_codes <= 0) {
    out.is_text_final = reply_->llm_out.is_final;
    reply_.reset();
  }
  PushOutput(std::move(out));
  return absl::OkStatus();
}

absl::Status TtsStage::FlushInternal() {
  while (reply_.has_value()) {
    ABSL_RETURN_IF_ERROR(EmitNextOutput());
  }
  return absl::OkStatus();
}

void TtsStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  tts_decoder_->Reset();
  reply_.reset();
}

}  // namespace litert::omni::any2any::minicpm_o_5_5
