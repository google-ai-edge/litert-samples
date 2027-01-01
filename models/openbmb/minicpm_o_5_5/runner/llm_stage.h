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

#ifndef MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_LLM_STAGE_H_
#define MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_LLM_STAGE_H_

#include <memory>

#include "models/openbmb/minicpm_o_5_5/runner/io_types.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "omni/any2any/any2any_llm_stage.h"
#include "omni/any2any/io_types.h"
#include "omni/base/litert_lm_runner.h"
#include "omni/base/stage.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::minicpm_o_5_5 {

// Runs the Qwen3.5-MoE hybrid LLM backbone for MiniCPM-o 5.5, strips
// `<think>...</think>` blocks for downstream TTS alignment, and emits
// `MiniCpmO5_5LlmOutput`.
class LlmStage : public SingleThreadedStageWithDeque<MiniCpmO5_5LlmOutput> {
 public:
  static absl::StatusOr<std::unique_ptr<LlmStage>> Create(
      Stage<Any2AnyFrontendOutput>* absl_nonnull frontend,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::shared_ptr<LiteRtLmRunner> absl_nonnull llm_runner,
      const MiniCpmO5_5ModelConfig& config);

  ~LlmStage() override;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  void ResetInternal() override;

 private:
  LlmStage(std::unique_ptr<Any2AnyLlmStage> absl_nonnull llm_stage,
           std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
           int hidden_dim, bool generate_audio, bool enable_thinking);

  std::unique_ptr<Any2AnyLlmStage> llm_stage_;
  std::shared_ptr<support::Tokenizer> tokenizer_;
  int hidden_dim_;
  bool generate_audio_;
  bool enable_thinking_;
};

}  // namespace litert::omni::any2any::minicpm_o_5_5

#endif  // MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_LLM_STAGE_H_
