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

#ifndef MODELS_OPENBMB_VOXCPM_RUNNER_TEXT_FRONTEND_STAGE_H_
#define MODELS_OPENBMB_VOXCPM_RUNNER_TEXT_FRONTEND_STAGE_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "models/openbmb/voxcpm/runner/io_types.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"
#include "omni/utils/token_embedder_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::tts::voxcpm {

// Pipeline stage that consumes utterance text chunks from a
// `Stage<std::string>`, normalizes whitespace (`\s+` -> `" "`), tokenizes and
// splits multi-character pure CJK Unified Ideograph tokens, appends
// `audio_start_token_id`, embeds tokens via `text_embedder`, and emits
// `TextPrompt` items.
class TextFrontendStage : public SingleThreadedStageWithDeque<TextPrompt> {
 public:
  // Creates a `TextFrontendStage` bound to `text_source`, `tokenizer`, and
  // `text_embedder_runner`.
  //
  // `text_source` must outlive this stage.
  static absl::StatusOr<std::unique_ptr<TextFrontendStage>> Create(
      Stage<std::string>* absl_nonnull text_source,
      std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::unique_ptr<LiteRtRunner> absl_nonnull text_embedder_runner,
      const VoxCpmModelConfig& config, absl::string_view signature_name = "");

  ~TextFrontendStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;

 private:
  friend class TextFrontendStageTestPeer;

  // Splits any multi-character pure CJK Unified Ideographs (`U+4E00..U+9FFF`)
  // token (after stripping SentencePiece `▁` markers) into its constituent
  // single-character token IDs when BOTH the `▁`-stripped token string and
  // every constituent single CJK character exist in `tokenizer`'s vocabulary
  // (matching upstream `mask_multichar_chinese_tokens` in `openbmb/VoxCPM`
  // `model/utils.py`, while preserving the original merged token ID if any
  // single character is absent).
  static absl::StatusOr<std::vector<int32_t>> MaskMulticharChineseTokens(
      support::Tokenizer& tokenizer, absl::Span<const int> token_ids);

  TextFrontendStage(Stage<std::string>* absl_nonnull text_source,
                    std::unique_ptr<support::Tokenizer> absl_nonnull tokenizer,
                    std::shared_ptr<LiteRtTokenEmbedder> absl_nonnull embedder,
                    const VoxCpmModelConfig& config);

  absl::StatusOr<TextPrompt> BuildPrompt(absl::string_view text);

  Stage<std::string>& text_source_;
  std::unique_ptr<support::Tokenizer> tokenizer_;
  std::shared_ptr<LiteRtTokenEmbedder> text_embedder_;
  const VoxCpmModelConfig config_;

  std::vector<std::string> vocab_tokens_;
};

}  // namespace litert::omni::tts::voxcpm

#endif  // MODELS_OPENBMB_VOXCPM_RUNNER_TEXT_FRONTEND_STAGE_H_
