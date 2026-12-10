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

#include "models/nemotron/nemotron_parse_2/runner/decoder_stage.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/io_types.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/any2any/any2any_sampler.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/base/stateful_litert_runner.h"
#include "omni/utils/tensor_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::nemotron_parse_2 {
namespace {

absl::StatusOr<size_t> ResolveDecoderStateIndices(
    const CompiledModel& decoder_model, absl::Span<const std::string> in_names,
    absl::Span<const std::string> out_names, size_t num_non_state_inputs,
    int decoder_num_layers) {
  const size_t num_state_tensors =
      1 + static_cast<size_t>(2) * decoder_num_layers;
  for (size_t s = 0; s < num_state_tensors; ++s) {
    const absl::string_view in_name = in_names[num_non_state_inputs + s];
    const std::string expected_out = absl::StrCat("next_", in_name);
    if (out_names[1 + s] != expected_out) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Decoder state slot %d mismatch: expected ('%s' -> '%s'), got "
          "('%s' -> '%s').",
          s, in_name, expected_out, in_name, out_names[1 + s]));
    }
  }

  std::vector<size_t> state_slots;
  state_slots.reserve(num_state_tensors);
  auto resolve_state_slot =
      [&](absl::string_view name) -> absl::StatusOr<size_t> {
    ABSL_ASSIGN_OR_RETURN(const size_t idx,
                          ResolveInputIndex(decoder_model, name));
    if (idx < num_non_state_inputs ||
        idx >= num_non_state_inputs + num_state_tensors) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Decoder state input '%s' (%d) must map to range [%d, %d).", name,
          idx, num_non_state_inputs, num_non_state_inputs + num_state_tensors));
    }
    const size_t slot = idx - num_non_state_inputs;
    state_slots.push_back(slot);
    return slot;
  };

  ABSL_ASSIGN_OR_RETURN(const size_t step_state,
                        resolve_state_slot(kTensorStep));
  for (int layer = 0; layer < decoder_num_layers; ++layer) {
    ABSL_RETURN_IF_ERROR(
        resolve_state_slot(absl::StrCat(kTensorSelfKPrefix, layer)).status());
    ABSL_RETURN_IF_ERROR(
        resolve_state_slot(absl::StrCat(kTensorSelfVPrefix, layer)).status());
  }
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(state_slots, num_state_tensors,
                                               "Decoder state slot"));
  return step_state;
}

absl::Status ValidateDecoderNonStateBuffers(
    StatefulLiteRtRunner& runner, size_t token_input_idx,
    absl::Span<const size_t> cross_k_inputs,
    absl::Span<const size_t> cross_v_inputs, size_t logits_output_idx,
    const NemotronParse2ModelConfig& config) {
  const size_t expected_non_state_inputs =
      1 + static_cast<size_t>(2) * config.decoder_num_layers;
  absl::Span<TensorBuffer> non_state_in = runner.GetNonStateInputBuffers();
  if (non_state_in.size() != expected_non_state_inputs) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "NemotronParse2DecoderStage expected %d non-state inputs, got %d.",
        expected_non_state_inputs, non_state_in.size()));
  }

  std::vector<size_t> used_in_indices;
  used_in_indices.reserve(expected_non_state_inputs);
  used_in_indices.push_back(token_input_idx);
  for (int layer = 0; layer < config.decoder_num_layers; ++layer) {
    used_in_indices.push_back(cross_k_inputs[layer]);
    used_in_indices.push_back(cross_v_inputs[layer]);
  }
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(
      used_in_indices, non_state_in.size(), "Decoder non-state input"));

  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      non_state_in[token_input_idx], ElementType::Int32,
      /*expected_elements=*/1, "NemotronParse2DecoderStage input_ids"));

  const size_t expected_cross_kv_elements =
      static_cast<size_t>(config.decoder_num_heads) *
      config.num_encoder_tokens * config.decoder_head_dim;
  for (int layer = 0; layer < config.decoder_num_layers; ++layer) {
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        non_state_in[cross_k_inputs[layer]], expected_cross_kv_elements,
        absl::StrCat("NemotronParse2DecoderStage cross_k_", layer)));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        non_state_in[cross_v_inputs[layer]], expected_cross_kv_elements,
        absl::StrCat("NemotronParse2DecoderStage cross_v_", layer)));
  }

  absl::Span<const TensorBuffer> non_state_out =
      runner.GetNonStateOutputBuffers();
  if (logits_output_idx >= non_state_out.size()) {
    return absl::InvalidArgumentError("Decoder logits_output out of bounds.");
  }
  return ValidateFloatBuffer(non_state_out[logits_output_idx],
                             static_cast<size_t>(config.vocab_size),
                             "NemotronParse2DecoderStage logits");
}

absl::Status ValidateDecoderStateBuffers(
    const StatefulLiteRtRunner& runner, size_t step_state_idx,
    const NemotronParse2ModelConfig& config) {
  const size_t expected_states =
      1 + static_cast<size_t>(2) * config.decoder_num_layers;
  absl::Span<const TensorBuffer> active_states = runner.GetActiveInputStates();
  if (active_states.size() != expected_states ||
      step_state_idx >= active_states.size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "NemotronParse2DecoderStage expected %d state buffers with valid "
        "step_state index (%d), got %d.",
        expected_states, step_state_idx, active_states.size()));
  }
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      active_states[step_state_idx], ElementType::Int32,
      /*expected_elements=*/1, "NemotronParse2DecoderStage step state"));

  const size_t expected_self_kv_elements =
      static_cast<size_t>(config.decoder_num_heads) * config.max_cache_length *
      config.decoder_head_dim;
  for (size_t s = 0; s < active_states.size(); ++s) {
    if (s == step_state_idx) {
      continue;
    }
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        active_states[s], expected_self_kv_elements,
        absl::StrCat("NemotronParse2DecoderStage self_kv state slot ", s)));
  }
  return absl::OkStatus();
}

absl::Status ResolveCrossKvInputIndices(const CompiledModel& decoder_model,
                                        int decoder_num_layers,
                                        size_t num_non_state_inputs,
                                        std::vector<size_t>& cross_k_inputs,
                                        std::vector<size_t>& cross_v_inputs) {
  cross_k_inputs.reserve(decoder_num_layers);
  cross_v_inputs.reserve(decoder_num_layers);
  for (int layer = 0; layer < decoder_num_layers; ++layer) {
    ABSL_ASSIGN_OR_RETURN(
        const size_t k_idx,
        ResolveInputIndex(decoder_model,
                          absl::StrCat(kTensorCrossKPrefix, layer)));
    ABSL_ASSIGN_OR_RETURN(
        const size_t v_idx,
        ResolveInputIndex(decoder_model,
                          absl::StrCat(kTensorCrossVPrefix, layer)));
    if (k_idx >= num_non_state_inputs || v_idx >= num_non_state_inputs) {
      return absl::InvalidArgumentError(
          "Decoder cross-KV inputs must lie in non-state input range.");
    }
    cross_k_inputs.push_back(k_idx);
    cross_v_inputs.push_back(v_idx);
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status NemotronParse2DecoderStage::CopyOrDuplicateCrossKvBuffer(
    const TensorBuffer& src, TensorBuffer& template_dst, size_t num_floats,
    TensorBuffer& out_slot, bool force_host_copy) {
  const auto src_type = src.BufferType();
  const auto dst_type = template_dst.BufferType();
  if (!force_host_copy && src_type.HasValue() && dst_type.HasValue() &&
      *src_type == *dst_type) {
    LITERT_ASSIGN_OR_RETURN(out_slot, src.Duplicate());
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(std::vector<float> tmp,
                        ReadFloatVector(src, num_floats, "cross_kv_src"));
  LITERT_ASSIGN_OR_RETURN(out_slot, template_dst.Duplicate());
  return WriteFloatVector(out_slot, tmp, "cross_kv_dst");
}

absl::StatusOr<NemotronParse2DecoderStage::Indices>
NemotronParse2DecoderStage::ResolveIndices(const CompiledModel& decoder_model,
                                           int decoder_num_layers) {
  if (decoder_num_layers <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "decoder_num_layers must be positive, got %d.", decoder_num_layers));
  }

  const size_t num_non_state_inputs =
      1 + static_cast<size_t>(2) * decoder_num_layers;
  const size_t num_state_tensors =
      1 + static_cast<size_t>(2) * decoder_num_layers;
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<std::string> in_names,
      GetSignatureTensorNames(decoder_model, "", /*is_input=*/true));
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<std::string> out_names,
      GetSignatureTensorNames(decoder_model, "", /*is_input=*/false));
  if (in_names.size() != num_non_state_inputs + num_state_tensors ||
      out_names.size() != 1 + num_state_tensors) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Decoder expected (%d inputs, %d outputs), got (%d, %d).",
        num_non_state_inputs + num_state_tensors, 1 + num_state_tensors,
        in_names.size(), out_names.size()));
  }

  Indices indices;
  ABSL_ASSIGN_OR_RETURN(indices.token_input,
                        ResolveInputIndex(decoder_model, kTensorInputIds));
  if (indices.token_input >= num_non_state_inputs) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Decoder '%s' (%d) must lie in non-state range [0, %d).",
        kTensorInputIds, indices.token_input, num_non_state_inputs));
  }
  ABSL_RETURN_IF_ERROR(ResolveCrossKvInputIndices(
      decoder_model, decoder_num_layers, num_non_state_inputs,
      indices.cross_k_inputs, indices.cross_v_inputs));
  ABSL_ASSIGN_OR_RETURN(indices.logits_output,
                        ResolveOutputIndex(decoder_model, kTensorLogits));
  if (indices.logits_output != 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Decoder '%s' must be at output index 0, got %d.",
                        kTensorLogits, indices.logits_output));
  }
  ABSL_ASSIGN_OR_RETURN(
      indices.step_state,
      ResolveDecoderStateIndices(decoder_model, in_names, out_names,
                                 num_non_state_inputs, decoder_num_layers));
  return indices;
}

void NemotronParse2DecoderStage::ApplyRepetitionPenalty(
    absl::Span<float> logits, absl::Span<const uint8_t> seen_tokens_mask,
    float penalty) {
  if (!std::isfinite(penalty) || penalty <= 0.0f || penalty == 1.0f) {
    return;
  }
  const size_t limit = std::min(logits.size(), seen_tokens_mask.size());
  for (size_t i = 0; i < limit; ++i) {
    if (seen_tokens_mask[i] != 0) {
      logits[i] =
          (logits[i] < 0.0f) ? (logits[i] * penalty) : (logits[i] / penalty);
    }
  }
}

absl::StatusOr<std::unique_ptr<NemotronParse2DecoderStage>>
NemotronParse2DecoderStage::Create(
    Stage<EncodedDocumentFeatures>* absl_nonnull vision_stage,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    CompiledModel* absl_nonnull decoder_model,
    const NemotronParse2ModelConfig& config) {
  if (decoder_model == nullptr) {
    return absl::InvalidArgumentError("decoder_model must not be null.");
  }
  ABSL_ASSIGN_OR_RETURN(
      Indices indices,
      ResolveIndices(*decoder_model, config.decoder_num_layers));
  const size_t num_non_state_inputs =
      1 + static_cast<size_t>(2) * config.decoder_num_layers;
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<StatefulLiteRtRunnerImpl> stateful_runner,
      StatefulLiteRtRunnerImpl::Create(
          std::make_unique<LiteRtRunnerImpl>(decoder_model),
          /*signature_name=*/"", num_non_state_inputs,
          /*num_non_state_outputs=*/1));
  return CreateFromStatefulRunner(vision_stage, std::move(tokenizer),
                                  std::move(stateful_runner),
                                  std::move(indices), config);
}

absl::StatusOr<std::unique_ptr<NemotronParse2DecoderStage>>
NemotronParse2DecoderStage::CreateFromStatefulRunner(
    Stage<EncodedDocumentFeatures>* absl_nonnull vision_stage,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::unique_ptr<StatefulLiteRtRunner> absl_nonnull stateful_runner,
    Indices indices, const NemotronParse2ModelConfig& config) {
  ABSL_RETURN_IF_ERROR(ValidateNemotronParse2ModelConfig(config));
  if (vision_stage == nullptr || tokenizer == nullptr ||
      stateful_runner == nullptr) {
    return absl::InvalidArgumentError(
        "NemotronParse2DecoderStage requires non-null vision_stage, tokenizer, "
        "and stateful_runner.");
  }

  ABSL_RETURN_IF_ERROR(ValidateDecoderNonStateBuffers(
      *stateful_runner, indices.token_input, indices.cross_k_inputs,
      indices.cross_v_inputs, indices.logits_output, config));
  ABSL_RETURN_IF_ERROR(ValidateDecoderStateBuffers(*stateful_runner,
                                                   indices.step_state, config));

  return absl::WrapUnique(new NemotronParse2DecoderStage(
      vision_stage, std::move(tokenizer), std::move(stateful_runner),
      std::move(indices), config));
}

NemotronParse2DecoderStage::NemotronParse2DecoderStage(
    Stage<EncodedDocumentFeatures>* absl_nonnull vision_stage,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::unique_ptr<StatefulLiteRtRunner> absl_nonnull stateful_runner,
    Indices indices, NemotronParse2ModelConfig config)
    : vision_stage_(*vision_stage),
      tokenizer_(std::move(tokenizer)),
      stateful_runner_(std::move(stateful_runner)),
      indices_(std::move(indices)),
      config_(std::move(config)),
      sampler_(Any2AnySampler::Options{
          .do_sample = config_.do_sample && config_.temperature > 0.0f,
          .temperature = config_.temperature,
          .top_k = config_.top_k,
          .top_p = config_.top_p,
          .seed = config_.seed,
      }),
      logits_scratch_(static_cast<size_t>(config_.vocab_size), 0.0f),
      seen_tokens_mask_(static_cast<size_t>(config_.vocab_size), 0) {}

bool NemotronParse2DecoderStage::NeedScheduleInternal() const {
  return vision_stage_.HasOutput();
}

absl::Status NemotronParse2DecoderStage::InitPageInputs(
    absl::Span<const TensorBuffer> cross_kv_buffers) {
  const size_t expected_cross_kv_buffers =
      static_cast<size_t>(2) * config_.decoder_num_layers;
  if (cross_kv_buffers.size() != expected_cross_kv_buffers) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "EncodedDocumentFeatures cross_kv_buffers count (%d) must equal "
        "2 * decoder_num_layers (%d).",
        cross_kv_buffers.size(), expected_cross_kv_buffers));
  }

  ABSL_RETURN_IF_ERROR(stateful_runner_->Reset());
  reset_status_ = absl::OkStatus();
  absl::Span<TensorBuffer> non_state_in =
      stateful_runner_->GetNonStateInputBuffers();
  step_inputs_.clear();
  step_inputs_.resize(non_state_in.size());

  LITERT_ASSIGN_OR_RETURN(step_inputs_[indices_.token_input],
                          non_state_in[indices_.token_input].Duplicate());

  const size_t cross_kv_floats =
      static_cast<size_t>(config_.decoder_num_heads) *
      config_.num_encoder_tokens * config_.decoder_head_dim;
  for (int layer = 0; layer < config_.decoder_num_layers; ++layer) {
    const TensorBuffer& src_k =
        cross_kv_buffers[static_cast<size_t>(2) * layer];
    const TensorBuffer& src_v =
        cross_kv_buffers[static_cast<size_t>(2) * layer + 1];
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        src_k, cross_kv_floats, absl::StrCat("page cross_k_", layer)));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        src_v, cross_kv_floats, absl::StrCat("page cross_v_", layer)));

    const size_t dst_k_idx = indices_.cross_k_inputs[layer];
    const size_t dst_v_idx = indices_.cross_v_inputs[layer];
    ABSL_RETURN_IF_ERROR(
        CopyOrDuplicateCrossKvBuffer(src_k, non_state_in[dst_k_idx],
                                     cross_kv_floats, step_inputs_[dst_k_idx]));
    ABSL_RETURN_IF_ERROR(
        CopyOrDuplicateCrossKvBuffer(src_v, non_state_in[dst_v_idx],
                                     cross_kv_floats, step_inputs_[dst_v_idx]));
  }
  return absl::OkStatus();
}

absl::Status NemotronParse2DecoderStage::StepAndReadLogits(int32_t token_id) {
  LITERT_RETURN_IF_ERROR(step_inputs_[indices_.token_input].Write<int32_t>(
      absl::MakeConstSpan(&token_id, 1)));
  ABSL_ASSIGN_OR_RETURN(
      absl::Span<const TensorBuffer> outputs,
      stateful_runner_->Step(step_inputs_, /*auto_commit_state=*/true));
  if (indices_.logits_output >= outputs.size()) {
    return absl::InternalError("Decoder Step returned insufficient outputs.");
  }
  LITERT_RETURN_IF_ERROR(
      const_cast<TensorBuffer&>(outputs[indices_.logits_output])
          .Read<float>(absl::MakeSpan(logits_scratch_)));
  return absl::OkStatus();
}

int NemotronParse2DecoderStage::SelectNextTokenWithPenalty() {
  ApplyRepetitionPenalty(absl::MakeSpan(logits_scratch_), seen_tokens_mask_,
                         config_.repetition_penalty);
  return sampler_.Sample(logits_scratch_);
}

absl::StatusOr<int> NemotronParse2DecoderStage::PrefillPromptTokens(
    absl::Span<const int> prompt_tokens) {
  int current_step = 0;
  for (int prompt_tok : prompt_tokens) {
    if (prompt_tok < 0 || prompt_tok >= config_.vocab_size) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Prompt token ID (%d) is outside vocabulary range [0, %d).",
          prompt_tok, config_.vocab_size));
    }
    seen_tokens_mask_[static_cast<size_t>(prompt_tok)] = 1;
    ABSL_RETURN_IF_ERROR(StepAndReadLogits(static_cast<int32_t>(prompt_tok)));
    ++current_step;
  }
  return current_step;
}

absl::StatusOr<std::vector<int>>
NemotronParse2DecoderStage::GenerateOutputTokens(int current_step) {
  int next_token = SelectNextTokenWithPenalty();
  std::vector<int> generated_ids;
  generated_ids.reserve(std::min(config_.max_new_tokens, 256));

  for (int gen_idx = 0; gen_idx < config_.max_new_tokens; ++gen_idx) {
    if (next_token < 0 || next_token == config_.eos_token_id) {
      break;
    }
    generated_ids.push_back(next_token);
    if (next_token < config_.vocab_size) {
      seen_tokens_mask_[static_cast<size_t>(next_token)] = 1;
    }
    if (gen_idx + 1 >= config_.max_new_tokens) {
      ABSL_LOG(WARNING)
          << "Nemotron-Parse-2.0 decoding reached max_new_tokens ("
          << config_.max_new_tokens << ") before EOS.";
      break;
    }
    if (current_step >= config_.max_cache_length) {
      ABSL_LOG(WARNING)
          << "Nemotron-Parse-2.0 decoding reached max_cache_length ("
          << config_.max_cache_length << ") before EOS.";
      break;
    }
    ABSL_RETURN_IF_ERROR(StepAndReadLogits(static_cast<int32_t>(next_token)));
    ++current_step;
    next_token = SelectNextTokenWithPenalty();
  }
  return generated_ids;
}

absl::StatusOr<std::string> NemotronParse2DecoderStage::DecodePage(
    EncodedDocumentFeatures features) {
  if (features.prompt_token_ids.empty()) {
    return absl::InvalidArgumentError(
        "EncodedDocumentFeatures prompt_token_ids must not be empty.");
  }
  if (static_cast<int>(features.prompt_token_ids.size()) >
      config_.max_cache_length) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Prompt length (%d) exceeds max_cache_length (%d).",
        features.prompt_token_ids.size(), config_.max_cache_length));
  }

  ABSL_RETURN_IF_ERROR(InitPageInputs(features.cross_kv_buffers));
  absl::c_fill(seen_tokens_mask_, uint8_t{0});
  ABSL_ASSIGN_OR_RETURN(const int step_after_prefill,
                        PrefillPromptTokens(features.prompt_token_ids));
  ABSL_ASSIGN_OR_RETURN(std::vector<int> generated_ids,
                        GenerateOutputTokens(step_after_prefill));
  if (generated_ids.empty()) {
    return std::string{};
  }
  return tokenizer_->TokenIdsToText(generated_ids,
                                    /*skip_special_tokens=*/true);
}

absl::Status NemotronParse2DecoderStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  ABSL_RETURN_IF_ERROR(reset_status_);
  if (!vision_stage_.HasOutput()) {
    return absl::NotFoundError(
        "NemotronParse2DecoderStage has no ready page features.");
  }
  while (vision_stage_.HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(EncodedDocumentFeatures features,
                          vision_stage_.GetOutput());
    ABSL_ASSIGN_OR_RETURN(std::string text, DecodePage(std::move(features)));
    PushOutput(TextOutput{.confirmed_text = std::move(text)});
    PushOutput(EndOfOutputTurn{});
  }
  return absl::OkStatus();
}

void NemotronParse2DecoderStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  sampler_.Reset();
  step_inputs_.clear();
  absl::c_fill(seen_tokens_mask_, uint8_t{0});
  reset_status_ = stateful_runner_->Reset();
  if (!reset_status_.ok()) {
    ABSL_LOG(WARNING) << "Failed to reset stateful decoder runner: "
                      << reset_status_;
  }
}

}  // namespace litert::omni::any2any::nemotron_parse_2
