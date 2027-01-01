// Copyright 2027 The ODML Authors.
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

#include "models/underdog/underdog_bark_3/runner/detokenizer_stage.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/io_types.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::asr::bark {

absl::StatusOr<std::unique_ptr<DetokenizerStage>> DetokenizerStage::Create(
    const UnderdogBark3ModelConfig& config,
    Stage<DecodedWindow>* absl_nonnull decoder_stage,
    ::litert::support::Tokenizer* absl_nonnull tokenizer) {
  if (decoder_stage == nullptr || tokenizer == nullptr) {
    return absl::InvalidArgumentError(
        "decoder_stage and tokenizer must not be null.");
  }
  ABSL_RETURN_IF_ERROR(config.Validate());
  return absl::WrapUnique(
      new DetokenizerStage(config, decoder_stage, tokenizer));
}

DetokenizerStage::DetokenizerStage(
    const UnderdogBark3ModelConfig& config,
    Stage<DecodedWindow>* absl_nonnull decoder_stage,
    ::litert::support::Tokenizer* absl_nonnull tokenizer)
    : skip_special_tokens_(config.skip_special_tokens),
      decoder_stage_(decoder_stage),
      tokenizer_(tokenizer) {}

bool DetokenizerStage::NeedScheduleInternal() const {
  return decoder_stage_->HasOutput();
}

absl::Status DetokenizerStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

  ABSL_ASSIGN_OR_RETURN(DecodedWindow window, decoder_stage_->GetOutput());
  const int vocab_size = tokenizer_->GetVocabSize();
  std::vector<int> token_ids;
  token_ids.reserve(window.token_ids.size());
  for (const int32_t token_id : window.token_ids) {
    if (token_id < 0 || (vocab_size > 0 && token_id >= vocab_size)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Decoded token ID ", token_id,
          " is outside the tokenizer vocabulary [0, ", vocab_size, ")."));
    }
    token_ids.push_back(static_cast<int>(token_id));
  }
  if (token_ids.empty()) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(std::string text, tokenizer_->TokenIdsToText(
                                              token_ids, skip_special_tokens_));
  absl::StripAsciiWhitespace(&text);
  if (!text.empty()) {
    PushOutput(TextOutput{.confirmed_text = std::move(text)});
  }
  return absl::OkStatus();
}

}  // namespace litert::omni::asr::bark
