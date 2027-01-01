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

#ifndef MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_DETOKENIZER_STAGE_H_
#define MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_DETOKENIZER_STAGE_H_

#include <memory>

#include "models/underdog/underdog_bark_3/runner/io_types.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::asr::bark {

// Turns the tokens of each window into one confirmed text output.
class DetokenizerStage : public SingleThreadedStageWithDeque<Output> {
 public:
  static absl::StatusOr<std::unique_ptr<DetokenizerStage>> Create(
      const UnderdogBark3ModelConfig& config,
      Stage<DecodedWindow>* absl_nonnull decoder_stage,
      ::litert::support::Tokenizer* absl_nonnull tokenizer);

  ~DetokenizerStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;

 private:
  DetokenizerStage(const UnderdogBark3ModelConfig& config,
                   Stage<DecodedWindow>* absl_nonnull decoder_stage,
                   ::litert::support::Tokenizer* absl_nonnull tokenizer);

  const bool skip_special_tokens_;
  Stage<DecodedWindow>* absl_nonnull const decoder_stage_;
  ::litert::support::Tokenizer* absl_nonnull const tokenizer_;
};

}  // namespace litert::omni::asr::bark

#endif  // MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_DETOKENIZER_STAGE_H_
