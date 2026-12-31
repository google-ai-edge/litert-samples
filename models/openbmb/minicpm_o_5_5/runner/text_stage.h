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

#ifndef MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_TEXT_STAGE_H_
#define MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_TEXT_STAGE_H_

#include <memory>

#include "models/openbmb/minicpm_o_5_5/runner/io_types.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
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

// Tokenizes and embeds user text and MiniCPM-o 5.5 control sequences using the
// externalized `text_embedder.tflite` subgraph.
class TextStage : public SingleThreadedStageWithDeque<
                      Sequenced<MiniCpmO5_5EmbeddingSegment>> {
 public:
  static absl::StatusOr<std::unique_ptr<TextStage>> Create(
      FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
      FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
          end_of_turn_queue,
      FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
          end_of_input_queue,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::unique_ptr<LiteRtRunner> absl_nonnull text_embedder_runner,
      const MiniCpmO5_5ModelConfig& config);

  ~TextStage() override;

  // Tokenizes control text containing MiniCPM-o 5.5 special tokens and embeds
  // the resulting token IDs.
  absl::StatusOr<MiniCpmO5_5EmbeddingSegment> EmbedControlText(
      absl::string_view text);

  // Tokenizes raw user text without special-token injection and embeds it.
  absl::StatusOr<MiniCpmO5_5EmbeddingSegment> ProcessText(
      absl::string_view text);

  // Builds the MiniCPM-o 5.5 assistant generation prompt suffix matching
  // `chat_template.jinja`.
  absl::StatusOr<MiniCpmO5_5EmbeddingSegment> ProcessEndOfTurn();

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;

 private:
  TextStage(
      FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
      FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
          end_of_turn_queue,
      FanOutOutputQueue<OmniSession::Input, EndOfInput>* absl_nonnull
          end_of_input_queue,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::shared_ptr<LiteRtTokenEmbedder> absl_nonnull token_embedder,
      const MiniCpmO5_5ModelConfig& config);

  FanOutOutputQueue<OmniSession::Input, TextInput>& text_queue_;
  FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>& end_of_turn_queue_;
  FanOutOutputQueue<OmniSession::Input, EndOfInput>& end_of_input_queue_;
  MiniCpmO5_5ModelConfig config_;
  std::shared_ptr<support::Tokenizer> tokenizer_;
  std::shared_ptr<LiteRtTokenEmbedder> token_embedder_;
};

}  // namespace litert::omni::any2any::minicpm_o_5_5

#endif  // MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_TEXT_STAGE_H_
