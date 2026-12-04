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

#ifndef MODELS_LFM_LFM2_5_AUDIO_RUNNER_TEXT_STAGE_H_
#define MODELS_LFM_LFM2_5_AUDIO_RUNNER_TEXT_STAGE_H_

#include <memory>
#include <vector>

#include "models/lfm/lfm2_5_audio/runner/io_types.h"
#include "models/lfm/lfm2_5_audio/runner/lfm2_audio_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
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

// Text tokenization and embedding stage for `LiquidAI/LFM2.5-Audio-1.5B`.
// Tokenizes untrusted user text with `<|` splitting to prevent special token
// injection, and rejects any out-of-range token ID (`< 0` or
// `>= config.llm_vocab_size`) with `absl::InvalidArgumentError` without
// clamping.
class Lfm2AudioTextStage : public SingleThreadedStageWithDeque<
                               Sequenced<Lfm2AudioEmbeddingSegment>> {
 public:
  // Creates an `Lfm2AudioTextStage`.
  //
  // Args:
  //   text_queue: Non-null queue providing `Sequenced<TextInput>` items.
  //   end_of_turn_queue: Non-null queue providing
  //     `Sequenced<EndOfInputTurn>` items.
  //   tokenizer: Non-null tokenizer.
  //   text_embedder_runner: Optional runner executing `tf_lite_text_embedder`.
  //   config: LFM2.5-Audio model configuration.
  //
  // Returns:
  //   Initialized `Lfm2AudioTextStage`, or an error status on invalid config.
  static absl::StatusOr<std::unique_ptr<Lfm2AudioTextStage>> Create(
      FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
      FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
          end_of_turn_queue,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::shared_ptr<LiteRtRunner> absl_nullable text_embedder_runner =
          nullptr,
      const Lfm2AudioModelConfig& config = {});

  ~Lfm2AudioTextStage() override;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;

 private:
  Lfm2AudioTextStage(
      FanOutOutputQueue<OmniSession::Input, TextInput>* absl_nonnull text_queue,
      FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>* absl_nonnull
          end_of_turn_queue,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::shared_ptr<LiteRtTokenEmbedder> absl_nullable token_embedder,
      const Lfm2AudioModelConfig& config);

  absl::StatusOr<std::vector<float>> EmbedTokens(
      absl::Span<const int> token_ids);

  FanOutOutputQueue<OmniSession::Input, TextInput>& text_queue_;
  FanOutOutputQueue<OmniSession::Input, EndOfInputTurn>& end_of_turn_queue_;
  Lfm2AudioModelConfig config_;
  std::shared_ptr<support::Tokenizer> tokenizer_;
  std::shared_ptr<LiteRtTokenEmbedder> token_embedder_;
};

}  // namespace litert::omni::any2any

#endif  // MODELS_LFM_LFM2_5_AUDIO_RUNNER_TEXT_STAGE_H_
