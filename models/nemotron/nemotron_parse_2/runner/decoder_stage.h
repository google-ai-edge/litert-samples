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

#ifndef MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_DECODER_STAGE_H_
#define MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_DECODER_STAGE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/io_types.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/any2any/any2any_sampler.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "omni/base/stateful_litert_runner.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::nemotron_parse_2 {

// Terminal pipeline stage for Nemotron-Parse-2.0: wraps `tf_lite_llm_backbone`
// in `StatefulLiteRtRunnerImpl`, feeds prompt tokens, runs greedy or sampled
// autoregressive decoding with sign-aware `repetition_penalty` and EOS stop,
// and decodes generated IDs via
// `Tokenizer::TokenIdsToText(..., /*skip_special_tokens=*/true)` so spatial
// `<x_*><y_*>` and `<class_*>` tokens (`special=false`) remain intact while
// `<s>`, `</s>`, `<pad>`, and prompt control tokens (`special=true`) are
// stripped.
class NemotronParse2DecoderStage : public SingleThreadedStageWithDeque<Output> {
 public:
  static absl::StatusOr<std::unique_ptr<NemotronParse2DecoderStage>> Create(
      Stage<EncodedDocumentFeatures>* absl_nonnull vision_stage,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      CompiledModel* absl_nonnull decoder_model,
      const NemotronParse2ModelConfig& config);

  ~NemotronParse2DecoderStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  void ResetInternal() override;

 private:
  friend class NemotronParse2DecoderStageTest;

  struct Indices {
    size_t token_input = 0;
    std::vector<size_t> cross_k_inputs;
    std::vector<size_t> cross_v_inputs;
    size_t logits_output = 0;
    size_t step_state = 0;
  };

  static absl::StatusOr<Indices> ResolveIndices(
      const CompiledModel& decoder_model, int decoder_num_layers);

  static absl::Status CopyOrDuplicateCrossKvBuffer(
      const TensorBuffer& src, TensorBuffer& template_dst, size_t num_floats,
      TensorBuffer& out_slot, bool force_host_copy = false);

  static void ApplyRepetitionPenalty(absl::Span<float> logits,
                                     absl::Span<const uint8_t> seen_tokens_mask,
                                     float penalty);

  static absl::StatusOr<std::unique_ptr<NemotronParse2DecoderStage>>
  CreateFromStatefulRunner(
      Stage<EncodedDocumentFeatures>* absl_nonnull vision_stage,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::unique_ptr<StatefulLiteRtRunner> absl_nonnull stateful_runner,
      Indices indices, const NemotronParse2ModelConfig& config);

  NemotronParse2DecoderStage(
      Stage<EncodedDocumentFeatures>* absl_nonnull vision_stage,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::unique_ptr<StatefulLiteRtRunner> absl_nonnull stateful_runner,
      Indices indices, NemotronParse2ModelConfig config);

  absl::Status InitPageInputs(absl::Span<const TensorBuffer> cross_kv_buffers);
  absl::Status StepAndReadLogits(int32_t token_id);
  int SelectNextTokenWithPenalty();
  absl::StatusOr<int> PrefillPromptTokens(absl::Span<const int> prompt_tokens);
  absl::StatusOr<std::vector<int>> GenerateOutputTokens(int current_step);
  absl::StatusOr<std::string> DecodePage(EncodedDocumentFeatures features);

  Stage<EncodedDocumentFeatures>& vision_stage_;
  std::shared_ptr<support::Tokenizer> tokenizer_;
  std::unique_ptr<StatefulLiteRtRunner> stateful_runner_;
  Indices indices_;
  NemotronParse2ModelConfig config_;
  Any2AnySampler sampler_;
  std::vector<TensorBuffer> step_inputs_;
  std::vector<float> logits_scratch_;
  std::vector<uint8_t> seen_tokens_mask_;
  absl::Status reset_status_ = absl::OkStatus();
};

}  // namespace litert::omni::any2any::nemotron_parse_2

#endif  // MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_DECODER_STAGE_H_
