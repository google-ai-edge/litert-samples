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

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/rnnt_decoder_stage.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/io_types.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::asr {
namespace {

constexpr size_t kPredictInputCount = 3;
constexpr size_t kPredictOutputCount = 3;
constexpr size_t kJointInputCount = 2;
constexpr size_t kJointOutputCount = 1;

absl::Status ValidateOpaqueFloatStatePair(const TensorBuffer& in_buf,
                                          const TensorBuffer& out_buf,
                                          absl::string_view state_name) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType in_type, in_buf.TensorType());
  LITERT_ASSIGN_OR_RETURN(const size_t num_elems,
                          in_type.Layout().NumElements());
  if (num_elems == 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("State input '", state_name, "' must be non-empty."));
  }
  return ValidateMatchingFloatStatePair(in_buf, out_buf, num_elems, state_name);
}

absl::Status ValidatePredictBuffers(
    const Nemotron35AsrStreamingModelConfig& config,
    const RnntPredictInputIndices& in_idx,
    const RnntPredictOutputIndices& out_idx,
    absl::Span<const TensorBuffer> inputs,
    absl::Span<const TensorBuffer> outputs) {
  const std::array<size_t, kPredictInputCount> pred_in = {
      in_idx.token_id, in_idx.h_in, in_idx.c_in};
  ABSL_RETURN_IF_ERROR(
      ValidateDistinctIndices(pred_in, kPredictInputCount, "predict input"));
  const std::array<size_t, kPredictOutputCount> pred_out = {
      out_idx.dec_out, out_idx.h_out, out_idx.c_out};
  ABSL_RETURN_IF_ERROR(
      ValidateDistinctIndices(pred_out, kPredictOutputCount, "predict output"));

  if (inputs.size() != kPredictInputCount ||
      outputs.size() != kPredictOutputCount) {
    return absl::InvalidArgumentError(
        "Unexpected buffer count for signature 'predict'.");
  }
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      inputs[in_idx.token_id], ElementType::Int32, 1, kPredictInTokenId));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      outputs[out_idx.dec_out], static_cast<size_t>(config.decoder_hidden_size),
      kPredictOutDecOut));
  ABSL_RETURN_IF_ERROR(ValidateOpaqueFloatStatePair(
      inputs[in_idx.h_in], outputs[out_idx.h_out], kPredictInH));
  return ValidateOpaqueFloatStatePair(inputs[in_idx.c_in],
                                      outputs[out_idx.c_out], kPredictInC);
}

absl::Status ValidateJointBuffers(
    const Nemotron35AsrStreamingModelConfig& config,
    const RnntJointInputIndices& in_idx, const RnntJointOutputIndices& out_idx,
    absl::Span<const TensorBuffer> inputs,
    absl::Span<const TensorBuffer> outputs) {
  const std::array<size_t, kJointInputCount> j_in = {in_idx.enc_frame,
                                                     in_idx.dec_out};
  ABSL_RETURN_IF_ERROR(
      ValidateDistinctIndices(j_in, kJointInputCount, "joint input"));
  const std::array<size_t, kJointOutputCount> j_out = {out_idx.logits};
  ABSL_RETURN_IF_ERROR(
      ValidateDistinctIndices(j_out, kJointOutputCount, "joint output"));

  if (inputs.size() != kJointInputCount ||
      outputs.size() != kJointOutputCount) {
    return absl::InvalidArgumentError(
        "Unexpected buffer count for signature 'joint'.");
  }
  const size_t dec_hidden = static_cast<size_t>(config.decoder_hidden_size);
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(inputs[in_idx.enc_frame], dec_hidden,
                                           kJointInEncFrame));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(inputs[in_idx.dec_out], dec_hidden, kJointInDecOut));
  return ValidateFloatBuffer(outputs[out_idx.logits],
                             static_cast<size_t>(config.vocab_size),
                             kJointOutLogits);
}

int32_t GreedyArgmax(absl::Span<const float> logits) {
  return static_cast<int32_t>(
      std::distance(logits.begin(), absl::c_max_element(logits)));
}

}  // namespace

absl::StatusOr<RnntDecoderStage::PredictInputIndices>
RnntDecoderStage::ResolvePredictInputIndices(const CompiledModel& model) {
  PredictInputIndices idx;
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, kSigPredict,
      {
          {kPredictInTokenId, {kPredictInTokenId}, &idx.token_id},
          {kPredictInH, {kPredictInH}, &idx.h_in},
          {kPredictInC, {kPredictInC}, &idx.c_in},
      }));
  return idx;
}

absl::StatusOr<RnntDecoderStage::PredictOutputIndices>
RnntDecoderStage::ResolvePredictOutputIndices(const CompiledModel& model) {
  PredictOutputIndices idx;
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, kSigPredict, {},
      {
          {kPredictOutDecOut, {kPredictOutDecOut}, &idx.dec_out},
          {kPredictOutH, {kPredictOutH}, &idx.h_out},
          {kPredictOutC, {kPredictOutC}, &idx.c_out},
      }));
  return idx;
}

absl::StatusOr<RnntDecoderStage::JointInputIndices>
RnntDecoderStage::ResolveJointInputIndices(const CompiledModel& model) {
  JointInputIndices idx;
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, kSigJoint,
      {
          {kJointInEncFrame, {kJointInEncFrame}, &idx.enc_frame},
          {kJointInDecOut, {kJointInDecOut}, &idx.dec_out},
      }));
  return idx;
}

absl::StatusOr<RnntDecoderStage::JointOutputIndices>
RnntDecoderStage::ResolveJointOutputIndices(const CompiledModel& model) {
  JointOutputIndices idx;
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, kSigJoint, {},
      {{kJointOutLogits, {kJointOutLogits}, &idx.logits}}));
  return idx;
}

absl::StatusOr<std::unique_ptr<RnntDecoderStage>> RnntDecoderStage::Create(
    const Nemotron35AsrStreamingModelConfig& config,
    Stage<EncoderChunk>* absl_nonnull encoder_stage,
    std::unique_ptr<LiteRtRunner> absl_nonnull predict_runner,
    std::unique_ptr<LiteRtRunner> absl_nonnull joint_runner,
    const PredictInputIndices& predict_in_indices,
    const PredictOutputIndices& predict_out_indices,
    const JointInputIndices& joint_in_indices,
    const JointOutputIndices& joint_out_indices) {
  if (encoder_stage == nullptr || predict_runner == nullptr ||
      joint_runner == nullptr) {
    return absl::InvalidArgumentError(
        "encoder_stage, predict_runner, and joint_runner must not be null.");
  }
  ABSL_RETURN_IF_ERROR(config.Validate());

  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> predict_inputs,
                        predict_runner->CreateInputBuffers(kSigPredict));
  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> predict_outputs,
                        predict_runner->CreateOutputBuffers(kSigPredict));
  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> joint_inputs,
                        joint_runner->CreateInputBuffers(kSigJoint));
  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> joint_outputs,
                        joint_runner->CreateOutputBuffers(kSigJoint));

  ABSL_RETURN_IF_ERROR(ValidatePredictBuffers(config, predict_in_indices,
                                              predict_out_indices,
                                              predict_inputs, predict_outputs));
  ABSL_RETURN_IF_ERROR(ValidateJointBuffers(config, joint_in_indices,
                                            joint_out_indices, joint_inputs,
                                            joint_outputs));

  auto stage = absl::WrapUnique(new RnntDecoderStage(
      config, encoder_stage, std::move(predict_runner), std::move(joint_runner),
      predict_in_indices, predict_out_indices, joint_in_indices,
      joint_out_indices, std::move(predict_inputs), std::move(predict_outputs),
      std::move(joint_inputs), std::move(joint_outputs)));
  ABSL_RETURN_IF_ERROR(stage->ClearLstmState());
  return stage;
}

RnntDecoderStage::RnntDecoderStage(
    const Nemotron35AsrStreamingModelConfig& config,
    Stage<EncoderChunk>* absl_nonnull encoder_stage,
    std::unique_ptr<LiteRtRunner> absl_nonnull predict_runner,
    std::unique_ptr<LiteRtRunner> absl_nonnull joint_runner,
    const PredictInputIndices& predict_in_indices,
    const PredictOutputIndices& predict_out_indices,
    const JointInputIndices& joint_in_indices,
    const JointOutputIndices& joint_out_indices,
    std::vector<TensorBuffer> predict_inputs,
    std::vector<TensorBuffer> predict_outputs,
    std::vector<TensorBuffer> joint_inputs,
    std::vector<TensorBuffer> joint_outputs)
    : encoder_chunk_frames_(config.encoder_chunk_frames()),
      decoder_hidden_size_(config.decoder_hidden_size),
      blank_token_id_(config.blank_token_id),
      max_symbols_per_step_(config.max_symbols_per_step),
      encoder_stage_(encoder_stage),
      predict_runner_(std::move(predict_runner)),
      joint_runner_(std::move(joint_runner)),
      predict_in_indices_(predict_in_indices),
      predict_out_indices_(predict_out_indices),
      joint_in_indices_(joint_in_indices),
      joint_out_indices_(joint_out_indices),
      predict_inputs_(std::move(predict_inputs)),
      predict_outputs_(std::move(predict_outputs)),
      joint_inputs_(std::move(joint_inputs)),
      joint_outputs_(std::move(joint_outputs)),
      cached_dec_out_(static_cast<size_t>(config.decoder_hidden_size), 0.0f),
      logits_scratch_(static_cast<size_t>(config.vocab_size), 0.0f) {}

bool RnntDecoderStage::NeedScheduleInternal() const {
  return encoder_stage_->HasOutput();
}

absl::Status RnntDecoderStage::ValidateEncoderChunk(
    const EncoderChunk& chunk) const {
  if (chunk.valid_enc_frames < 0 ||
      chunk.valid_enc_frames > encoder_chunk_frames_) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid EncoderChunk.valid_enc_frames (", chunk.valid_enc_frames,
        ") for chunk size ", encoder_chunk_frames_, "."));
  }
  const size_t hidden = static_cast<size_t>(decoder_hidden_size_);
  const size_t min_elems = static_cast<size_t>(chunk.valid_enc_frames) * hidden;
  if (chunk.encoder_frames.size() < min_elems ||
      chunk.encoder_frames.size() % hidden != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "EncoderChunk.encoder_frames size (", chunk.encoder_frames.size(),
        ") is incompatible with valid_enc_frames=", chunk.valid_enc_frames,
        " and hidden_size=", decoder_hidden_size_, "."));
  }
  return absl::OkStatus();
}

absl::Status RnntDecoderStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

  ABSL_ASSIGN_OR_RETURN(EncoderChunk chunk, encoder_stage_->GetOutput());
  ABSL_RETURN_IF_ERROR(ValidateEncoderChunk(chunk));

  // Prime prediction network with `blank_token_id_` on zero LSTM state once at
  // the start of each stream, matching `Nemotron3_5AsrRNNTDecoder`.
  if (!is_primed_) {
    ABSL_RETURN_IF_ERROR(ClearLstmState());
    ABSL_RETURN_IF_ERROR(RunPredictStep(blank_token_id_));
    is_primed_ = true;
  }

  std::vector<int32_t> emitted_tokens;
  const size_t hidden = static_cast<size_t>(decoder_hidden_size_);
  for (int t = 0; t < chunk.valid_enc_frames; ++t) {
    const float* frame_ptr =
        chunk.encoder_frames.data() + static_cast<size_t>(t) * hidden;
    ABSL_RETURN_IF_ERROR(DecodeSingleEncoderFrame(
        absl::MakeConstSpan(frame_ptr, hidden), emitted_tokens));
  }

  if (!emitted_tokens.empty()) {
    PushOutput(DecodedTokensChunk{.token_ids = std::move(emitted_tokens)});
  }
  return absl::OkStatus();
}

absl::Status RnntDecoderStage::DecodeSingleEncoderFrame(
    absl::Span<const float> enc_frame, std::vector<int32_t>& emitted_tokens) {
  LITERT_RETURN_IF_ERROR(
      joint_inputs_[joint_in_indices_.enc_frame].Write<float>(enc_frame));

  bool saw_blank = false;
  for (int sym = 0; sym < max_symbols_per_step_; ++sym) {
    ABSL_RETURN_IF_ERROR(
        joint_runner_->Run(kSigJoint, joint_inputs_, joint_outputs_));
    LITERT_RETURN_IF_ERROR(
        joint_outputs_[joint_out_indices_.logits].Read<float>(
            absl::MakeSpan(logits_scratch_)));

    const int32_t next_token = GreedyArgmax(logits_scratch_);
    if (next_token == blank_token_id_) {
      // Blank transition advances encoder frame `t -> t + 1` WITHOUT updating
      // the LSTM prediction network state.
      saw_blank = true;
      break;
    }

    emitted_tokens.push_back(next_token);
    ABSL_RETURN_IF_ERROR(RunPredictStep(next_token));
  }
  if (!saw_blank) {
    ABSL_LOG_FIRST_N(WARNING, 5)
        << "RNN-T greedy decode reached max_symbols_per_step ("
        << max_symbols_per_step_
        << ") without blank; advancing to next encoder frame.";
  }
  return absl::OkStatus();
}

void RnntDecoderStage::ResetInternal() { is_primed_ = false; }

absl::Status RnntDecoderStage::RunPredictStep(int32_t token_id) {
  LITERT_RETURN_IF_ERROR(
      predict_inputs_[predict_in_indices_.token_id].Write<int32_t>(
          absl::MakeConstSpan(&token_id, 1)));
  ABSL_RETURN_IF_ERROR(
      predict_runner_->Run(kSigPredict, predict_inputs_, predict_outputs_));

  std::swap(predict_inputs_[predict_in_indices_.h_in],
            predict_outputs_[predict_out_indices_.h_out]);
  std::swap(predict_inputs_[predict_in_indices_.c_in],
            predict_outputs_[predict_out_indices_.c_out]);

  LITERT_RETURN_IF_ERROR(
      predict_outputs_[predict_out_indices_.dec_out].Read<float>(
          absl::MakeSpan(cached_dec_out_)));
  LITERT_RETURN_IF_ERROR(joint_inputs_[joint_in_indices_.dec_out].Write<float>(
      absl::MakeConstSpan(cached_dec_out_)));
  return absl::OkStatus();
}

absl::Status RnntDecoderStage::ClearLstmState() {
  LITERT_RETURN_IF_ERROR(predict_inputs_[predict_in_indices_.h_in].Clear());
  LITERT_RETURN_IF_ERROR(predict_inputs_[predict_in_indices_.c_in].Clear());
  LITERT_RETURN_IF_ERROR(predict_outputs_[predict_out_indices_.h_out].Clear());
  LITERT_RETURN_IF_ERROR(predict_outputs_[predict_out_indices_.c_out].Clear());
  return absl::OkStatus();
}

}  // namespace litert::omni::asr
