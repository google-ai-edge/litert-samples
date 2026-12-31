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

#include "models/openbmb/minicpm_o_5_5/runner/llm_stage.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <memory>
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
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "omni/any2any/any2any_llm_stage.h"
#include "omni/any2any/io_types.h"
#include "omni/base/litert_lm_runner.h"
#include "omni/base/stage.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::minicpm_o_5_5 {
namespace {

absl::Status FinalizeLlmOutput(support::Tokenizer& tokenizer, int hidden_dim,
                               bool enable_thinking,
                               MiniCpmO5_5LlmOutput& out) {
  if (out.generated_token_ids.empty()) {
    return absl::OkStatus();
  }
  constexpr absl::string_view kThinkStart = "<think>";
  constexpr absl::string_view kThinkEnd = "</think>";

  int think_start_id = kThinkStartTokenId;
  if (auto id = tokenizer.TokenToId(kThinkStart); id.ok()) {
    think_start_id = *id;
  }
  int think_end_id = kThinkEndTokenId;
  if (auto id = tokenizer.TokenToId(kThinkEnd); id.ok()) {
    think_end_id = *id;
  }

  auto erase_token_range = [&](size_t start_idx, size_t end_idx) {
    const size_t prev_tokens = out.generated_token_ids.size();
    out.generated_token_ids.erase(out.generated_token_ids.begin() + start_idx,
                                  out.generated_token_ids.begin() + end_idx);
    if (hidden_dim > 0 && out.llm_hidden_states.size() ==
                              prev_tokens * static_cast<size_t>(hidden_dim)) {
      out.llm_hidden_states.erase(
          out.llm_hidden_states.begin() +
              start_idx * static_cast<size_t>(hidden_dim),
          out.llm_hidden_states.begin() +
              end_idx * static_cast<size_t>(hidden_dim));
    }
    out.num_tokens = static_cast<int>(out.generated_token_ids.size());
  };

  const std::vector<int> orig_token_ids = out.generated_token_ids;
  const std::vector<float> orig_hidden_states = out.llm_hidden_states;

  auto start_it = absl::c_find(out.generated_token_ids, think_start_id);
  if (start_it != out.generated_token_ids.end()) {
    auto end_it =
        std::find(start_it + 1, out.generated_token_ids.end(), think_end_id);
    if (end_it != out.generated_token_ids.end()) {
      const size_t start_idx = static_cast<size_t>(
          std::distance(out.generated_token_ids.begin(), start_it));
      const size_t end_idx = static_cast<size_t>(std::distance(
                                 out.generated_token_ids.begin(), end_it)) +
                             1;
      erase_token_range(start_idx, end_idx);
    }
  } else if (enable_thinking) {
    // When `enable_thinking` is true, the prompt already opens `<think>\n`, so
    // the model emits `<reasoning>...</think>` without a leading `<think>`.
    auto end_it = absl::c_find(out.generated_token_ids, think_end_id);
    if (end_it != out.generated_token_ids.end()) {
      const size_t end_idx = static_cast<size_t>(std::distance(
                                 out.generated_token_ids.begin(), end_it)) +
                             1;
      erase_token_range(0, end_idx);
    }
  }

  // Also strip any stray leading `</think>` tokens (which can appear when the
  // chat template already closes an empty `<think>\n\n</think>\n\n` prefix).
  while (!out.generated_token_ids.empty() &&
         (out.generated_token_ids.front() == think_end_id ||
          out.generated_token_ids.front() == think_start_id)) {
    erase_token_range(0, 1);
  }

  auto restore_without_think_delimiters = [&]() {
    out.generated_token_ids.clear();
    out.llm_hidden_states.clear();
    const bool has_hidden =
        hidden_dim > 0 &&
        orig_hidden_states.size() ==
            orig_token_ids.size() * static_cast<size_t>(hidden_dim);
    for (size_t i = 0; i < orig_token_ids.size(); ++i) {
      if (orig_token_ids[i] == think_start_id ||
          orig_token_ids[i] == think_end_id) {
        continue;
      }
      out.generated_token_ids.push_back(orig_token_ids[i]);
      if (has_hidden) {
        out.llm_hidden_states.insert(
            out.llm_hidden_states.end(),
            orig_hidden_states.begin() + i * static_cast<size_t>(hidden_dim),
            orig_hidden_states.begin() +
                (i + 1) * static_cast<size_t>(hidden_dim));
      }
    }
    out.num_tokens = static_cast<int>(out.generated_token_ids.size());
  };

  if (out.generated_token_ids.empty()) {
    // If `<think>...</think>` consumed the entire response (e.g., an audio turn
    // where the model emitted its answer inside the think block or hit
    // `max_new_tokens` right at `</think>`), preserve the inner tokens without
    // think markers rather than silently dropping the entire reply.
    restore_without_think_delimiters();
    if (out.generated_token_ids.empty()) {
      out.text.clear();
      return absl::OkStatus();
    }
  }

  ABSL_ASSIGN_OR_RETURN(std::string raw_text,
                        tokenizer.TokenIdsToText(out.generated_token_ids));
  const size_t start_pos = raw_text.find(kThinkStart);
  if (start_pos != std::string::npos) {
    const size_t end_pos =
        raw_text.find(kThinkEnd, start_pos + kThinkStart.size());
    if (end_pos != std::string::npos) {
      absl::string_view view(raw_text);
      absl::string_view prefix = view.substr(0, start_pos);
      absl::string_view suffix = absl::StripLeadingAsciiWhitespace(
          view.substr(end_pos + kThinkEnd.size()));
      std::string stripped = absl::StrCat(prefix, suffix);
      if (!absl::StripAsciiWhitespace(stripped).empty()) {
        raw_text = std::move(stripped);
      }
    }
  } else if (enable_thinking) {
    const size_t end_pos = raw_text.find(kThinkEnd);
    if (end_pos != std::string::npos) {
      absl::string_view view(raw_text);
      absl::string_view suffix = absl::StripLeadingAsciiWhitespace(
          view.substr(end_pos + kThinkEnd.size()));
      if (!suffix.empty()) {
        raw_text = std::string(suffix);
      }
    }
  }
  absl::string_view view = absl::StripLeadingAsciiWhitespace(raw_text);
  while (absl::ConsumePrefix(&view, kThinkEnd) ||
         absl::ConsumePrefix(&view, kThinkStart)) {
    view = absl::StripLeadingAsciiWhitespace(view);
  }
  if (view.empty() && !orig_token_ids.empty()) {
    restore_without_think_delimiters();
    if (!out.generated_token_ids.empty()) {
      ABSL_ASSIGN_OR_RETURN(std::string fallback_text,
                            tokenizer.TokenIdsToText(out.generated_token_ids));
      out.text = std::string(absl::StripAsciiWhitespace(fallback_text));
      return absl::OkStatus();
    }
  }
  out.text = std::string(view);
  return absl::OkStatus();
}

}  // namespace

LlmStage::LlmStage(std::unique_ptr<Any2AnyLlmStage> absl_nonnull llm_stage,
                   std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
                   int hidden_dim, bool generate_audio, bool enable_thinking)
    : llm_stage_(std::move(llm_stage)),
      tokenizer_(std::move(tokenizer)),
      hidden_dim_(hidden_dim),
      generate_audio_(generate_audio),
      enable_thinking_(enable_thinking) {}

LlmStage::~LlmStage() = default;

absl::StatusOr<std::unique_ptr<LlmStage>> LlmStage::Create(
    Stage<Any2AnyFrontendOutput>* absl_nonnull frontend,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<LiteRtLmRunner> absl_nonnull llm_runner,
    const MiniCpmO5_5ModelConfig& config) {
  Any2AnyLlmStage::Options options{
      .llm_hidden_size = config.llm_hidden_size,
      .llm_vocab_size = config.llm_vocab_size,
      .max_new_tokens = config.max_new_tokens,
      .do_sample = config.do_sample,
      .temperature = config.temperature,
      .top_k = config.top_k,
      .top_p = config.top_p,
      .seed = config.seed,
      // MiniCPM-o 5.5 sets `tts_config.use_llm_hidden_state = false` by
      // default, so LLM decode avoids concatenating hidden states onto logits
      // unless explicitly enabled.
      .enable_audio_conditioning = config.tts_use_llm_hidden_state,
      .hidden_state_mode = Any2AnyLlmStage::HiddenStateMode::kPreToken,
      .default_im_end_token_id = kImEndTokenId,
      .default_eos_token_id = kEosTokenId,
      .stop_token_strings = {"<|im_end|>", "<|endoftext|>", "<|tts_eos|>",
                             "<|turn_eos|>", "</s>"},
      .detokenize_output = false,
  };
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Any2AnyLlmStage> llm_stage,
      Any2AnyLlmStage::Create(frontend, tokenizer, std::move(llm_runner),
                              std::move(options)));
  return absl::WrapUnique(new LlmStage(
      std::move(llm_stage), std::move(tokenizer), config.llm_hidden_size,
      config.generate_audio, config.enable_thinking));
}

bool LlmStage::NeedScheduleInternal() const {
  return llm_stage_->NeedSchedule();
}

absl::Status LlmStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };
  ABSL_RETURN_IF_ERROR(llm_stage_->Schedule());
  ABSL_ASSIGN_OR_RETURN(Any2AnyLlmOutput llm_out, llm_stage_->GetOutput());

  MiniCpmO5_5LlmOutput out{
      .text = std::move(llm_out.text),
      .generated_token_ids = std::move(llm_out.generated_token_ids),
      .llm_hidden_states = std::move(llm_out.llm_hidden_states),
      .num_tokens = llm_out.num_tokens,
      .generate_audio = generate_audio_ || llm_out.generate_audio,
      .is_final = llm_out.is_final,
  };
  ABSL_RETURN_IF_ERROR(
      FinalizeLlmOutput(*tokenizer_, hidden_dim_, enable_thinking_, out));
  PushOutput(std::move(out));
  return absl::OkStatus();
}

void LlmStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  llm_stage_->Reset();
}

}  // namespace litert::omni::any2any::minicpm_o_5_5
