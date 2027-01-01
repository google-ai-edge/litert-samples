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

#include "models/underdog/underdog_bark_3/runner/tdt_decoder_stage.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/io_types.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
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

namespace litert::omni::asr::bark {
namespace {

constexpr size_t kPredictInputCount = 3;
constexpr size_t kPredictOutputCount = 3;
constexpr size_t kJointInputCount = 2;
constexpr size_t kJointOutputCount = 1;

absl::Status ValidateStatePair(const TensorBuffer& input,
                               const TensorBuffer& output,
                               absl::string_view name) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType type, input.TensorType());
  LITERT_ASSIGN_OR_RETURN(const size_t num_elements,
                          type.Layout().NumElements());
  if (num_elements == 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("State input '", name, "' must be non-empty."));
  }
  return ValidateMatchingFloatStatePair(input, output, num_elements, name);
}

absl::Status ValidatePredictBuffers(const UnderdogBark3ModelConfig& config,
                                    const PredictTensorIndices& idx,
                                    absl::Span<const TensorBuffer> inputs,
                                    absl::Span<const TensorBuffer> outputs) {
  if (inputs.size() != kPredictInputCount ||
      outputs.size() != kPredictOutputCount) {
    return absl::InvalidArgumentError(
        "Unexpected buffer count for signature 'predict'.");
  }
  const std::array<size_t, kPredictInputCount> in = {idx.token, idx.h, idx.c};
  ABSL_RETURN_IF_ERROR(
      ValidateDistinctIndices(in, kPredictInputCount, "predict input"));
  const std::array<size_t, kPredictOutputCount> out = {idx.dec_out, idx.h_out,
                                                       idx.c_out};
  ABSL_RETURN_IF_ERROR(
      ValidateDistinctIndices(out, kPredictOutputCount, "predict output"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      inputs[idx.token], ElementType::Int32, 1, kPredictInToken));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      outputs[idx.dec_out], static_cast<size_t>(config.decoder_hidden_size),
      kPredictOutDecOut));
  ABSL_RETURN_IF_ERROR(
      ValidateStatePair(inputs[idx.h], outputs[idx.h_out], kPredictInH));
  return ValidateStatePair(inputs[idx.c], outputs[idx.c_out], kPredictInC);
}

absl::Status ValidateJointBuffers(const UnderdogBark3ModelConfig& config,
                                  const JointTensorIndices& idx,
                                  absl::Span<const TensorBuffer> inputs,
                                  absl::Span<const TensorBuffer> outputs) {
  if (inputs.size() != kJointInputCount ||
      outputs.size() != kJointOutputCount) {
    return absl::InvalidArgumentError(
        "Unexpected buffer count for signature 'joint'.");
  }
  const std::array<size_t, kJointInputCount> in = {idx.enc_frame, idx.dec_out};
  ABSL_RETURN_IF_ERROR(
      ValidateDistinctIndices(in, kJointInputCount, "joint input"));
  const std::array<size_t, kJointOutputCount> out = {idx.logits};
  ABSL_RETURN_IF_ERROR(
      ValidateDistinctIndices(out, kJointOutputCount, "joint output"));
  const size_t hidden = static_cast<size_t>(config.decoder_hidden_size);
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(inputs[idx.enc_frame], hidden, kJointInEncFrame));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(inputs[idx.dec_out], hidden, kJointInDecOut));
  return ValidateFloatBuffer(
      outputs[idx.logits],
      static_cast<size_t>(config.vocab_size + config.num_durations),
      kJointOutLogits);
}

int Argmax(absl::Span<const float> values) {
  return static_cast<int>(
      std::distance(values.begin(), absl::c_max_element(values)));
}

}  // namespace

absl::StatusOr<TdtDecoderStage::PredictIndices>
TdtDecoderStage::ResolvePredictIndices(const CompiledModel& model) {
  PredictIndices idx;
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, kSigPredict,
      {
          {kPredictInToken, {kPredictInToken}, &idx.token},
          {kPredictInH, {kPredictInH}, &idx.h},
          {kPredictInC, {kPredictInC}, &idx.c},
      },
      {
          {kPredictOutDecOut, {kPredictOutDecOut}, &idx.dec_out},
          {kPredictOutH, {kPredictOutH}, &idx.h_out},
          {kPredictOutC, {kPredictOutC}, &idx.c_out},
      }));
  return idx;
}

absl::StatusOr<TdtDecoderStage::JointIndices>
TdtDecoderStage::ResolveJointIndices(const CompiledModel& model) {
  JointIndices idx;
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, kSigJoint,
      {
          {kJointInEncFrame, {kJointInEncFrame}, &idx.enc_frame},
          {kJointInDecOut, {kJointInDecOut}, &idx.dec_out},
      },
      {{kJointOutLogits, {kJointOutLogits}, &idx.logits}}));
  return idx;
}

absl::StatusOr<std::unique_ptr<TdtDecoderStage>> TdtDecoderStage::Create(
    const UnderdogBark3ModelConfig& config,
    Stage<EncodedWindow>* absl_nonnull encoder_stage,
    std::unique_ptr<LiteRtRunner> absl_nonnull decoder_runner,
    const PredictIndices& predict_indices, const JointIndices& joint_indices) {
  if (encoder_stage == nullptr || decoder_runner == nullptr) {
    return absl::InvalidArgumentError(
        "encoder_stage and decoder_runner must not be null.");
  }
  ABSL_RETURN_IF_ERROR(config.Validate());

  SignatureBuffers predict;
  ABSL_ASSIGN_OR_RETURN(predict.inputs,
                        decoder_runner->CreateInputBuffers(kSigPredict));
  ABSL_ASSIGN_OR_RETURN(predict.outputs,
                        decoder_runner->CreateOutputBuffers(kSigPredict));
  ABSL_RETURN_IF_ERROR(ValidatePredictBuffers(config, predict_indices,
                                              predict.inputs, predict.outputs));
  SignatureBuffers joint;
  ABSL_ASSIGN_OR_RETURN(joint.inputs,
                        decoder_runner->CreateInputBuffers(kSigJoint));
  ABSL_ASSIGN_OR_RETURN(joint.outputs,
                        decoder_runner->CreateOutputBuffers(kSigJoint));
  ABSL_RETURN_IF_ERROR(
      ValidateJointBuffers(config, joint_indices, joint.inputs, joint.outputs));

  return absl::WrapUnique(new TdtDecoderStage(
      config, encoder_stage, std::move(decoder_runner), predict_indices,
      joint_indices, std::move(predict), std::move(joint)));
}

TdtDecoderStage::TdtDecoderStage(
    const UnderdogBark3ModelConfig& config,
    Stage<EncodedWindow>* absl_nonnull encoder_stage,
    std::unique_ptr<LiteRtRunner> absl_nonnull decoder_runner,
    const PredictIndices& predict_indices, const JointIndices& joint_indices,
    SignatureBuffers predict, SignatureBuffers joint)
    : config_(config),
      encoder_stage_(encoder_stage),
      decoder_runner_(std::move(decoder_runner)),
      predict_indices_(predict_indices),
      joint_indices_(joint_indices),
      predict_(std::move(predict)),
      joint_(std::move(joint)),
      dec_out_scratch_(static_cast<size_t>(config.decoder_hidden_size), 0.0f),
      logits_scratch_(
          static_cast<size_t>(config.vocab_size + config.num_durations), 0.0f) {
}

bool TdtDecoderStage::NeedScheduleInternal() const {
  return encoder_stage_->HasOutput();
}

absl::Status TdtDecoderStage::ValidateEncodedWindow(
    const EncodedWindow& window) const {
  const size_t hidden = static_cast<size_t>(config_.decoder_hidden_size);
  if (window.valid_enc_frames < 0 ||
      window.encoder_frames.size() % hidden != 0 ||
      window.encoder_frames.size() / hidden <
          static_cast<size_t>(window.valid_enc_frames)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "EncodedWindow of ", window.encoder_frames.size(),
        " values is incompatible with valid_enc_frames=",
        window.valid_enc_frames, " and hidden size ", hidden, "."));
  }
  return absl::OkStatus();
}

absl::Status TdtDecoderStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

  ABSL_ASSIGN_OR_RETURN(EncodedWindow window, encoder_stage_->GetOutput());
  ABSL_RETURN_IF_ERROR(ValidateEncodedWindow(window));
  ABSL_ASSIGN_OR_RETURN(DecodedWindow decoded, DecodeWindow(window));
  if (!decoded.token_ids.empty()) {
    PushOutput(std::move(decoded));
  }
  return absl::OkStatus();
}

absl::StatusOr<DecodedWindow> TdtDecoderStage::DecodeWindow(
    const EncodedWindow& window) {
  ABSL_RETURN_IF_ERROR(ResetPredictionNetwork());
  ABSL_RETURN_IF_ERROR(RunPredict(config_.blank_token_id));

  DecodedWindow decoded;
  const size_t hidden = static_cast<size_t>(config_.decoder_hidden_size);
  const absl::Span<const float> frames =
      absl::MakeConstSpan(window.encoder_frames);
  int symbols_on_frame = 0;
  for (int t = 0; t < window.valid_enc_frames;) {
    ABSL_ASSIGN_OR_RETURN(
        JointStep step,
        RunJoint(frames.subspan(static_cast<size_t>(t) * hidden, hidden)));
    if (step.token_id == config_.blank_token_id) {
      // A blank leaves the prediction network untouched, so staying on the same
      // frame would repeat this step forever.
      if (step.duration == 0) {
        step.duration = 1;
      }
    } else {
      if (step.token_id == config_.eos_token_id) {
        break;
      }
      decoded.token_ids.push_back(step.token_id);
      ABSL_RETURN_IF_ERROR(RunPredict(step.token_id));
    }
    if (step.duration == 0 &&
        ++symbols_on_frame >= config_.max_symbols_per_step) {
      step.duration = 1;
    }
    if (step.duration > 0) {
      symbols_on_frame = 0;
      t += step.duration;
    }
  }
  return decoded;
}

absl::Status TdtDecoderStage::ResetPredictionNetwork() {
  LITERT_RETURN_IF_ERROR(predict_.inputs[predict_indices_.h].Clear());
  LITERT_RETURN_IF_ERROR(predict_.inputs[predict_indices_.c].Clear());
  return absl::OkStatus();
}

absl::Status TdtDecoderStage::RunPredict(int32_t token_id) {
  LITERT_RETURN_IF_ERROR(predict_.inputs[predict_indices_.token].Write<int32_t>(
      absl::MakeConstSpan(&token_id, 1)));
  ABSL_RETURN_IF_ERROR(
      decoder_runner_->Run(kSigPredict, predict_.inputs, predict_.outputs));
  std::swap(predict_.inputs[predict_indices_.h],
            predict_.outputs[predict_indices_.h_out]);
  std::swap(predict_.inputs[predict_indices_.c],
            predict_.outputs[predict_indices_.c_out]);

  LITERT_RETURN_IF_ERROR(predict_.outputs[predict_indices_.dec_out].Read<float>(
      absl::MakeSpan(dec_out_scratch_)));
  LITERT_RETURN_IF_ERROR(joint_.inputs[joint_indices_.dec_out].Write<float>(
      absl::MakeConstSpan(dec_out_scratch_)));
  return absl::OkStatus();
}

absl::StatusOr<TdtDecoderStage::JointStep> TdtDecoderStage::RunJoint(
    absl::Span<const float> enc_frame) {
  LITERT_RETURN_IF_ERROR(
      joint_.inputs[joint_indices_.enc_frame].Write<float>(enc_frame));
  ABSL_RETURN_IF_ERROR(
      decoder_runner_->Run(kSigJoint, joint_.inputs, joint_.outputs));
  LITERT_RETURN_IF_ERROR(joint_.outputs[joint_indices_.logits].Read<float>(
      absl::MakeSpan(logits_scratch_)));

  const absl::Span<const float> logits = absl::MakeConstSpan(logits_scratch_);
  const size_t vocab_size = static_cast<size_t>(config_.vocab_size);
  return JointStep{
      .token_id = static_cast<int32_t>(Argmax(logits.first(vocab_size))),
      .duration = Argmax(logits.subspan(vocab_size)),
  };
}

}  // namespace litert::omni::asr::bark
