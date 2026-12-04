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

#include "models/voxtral/voxtral_mini_4b_realtime/runner/causal_audio_encoder_stage.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/io_types.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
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
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::speech2text {
namespace {

constexpr absl::string_view kEncodeSignature = "encode";
constexpr absl::string_view kMelName = "mel";
constexpr absl::string_view kPosName = "pos";
constexpr absl::string_view kAudioEmbedsName = "audio_embeds";

// Recurrent state tensors paired as `name` (input) -> `name + "_out"` (output).
constexpr std::array<absl::string_view, 4> kStateInputNames = {
    "conv1_state",
    "conv2_state",
    "cache_k",
    "cache_v",
};

constexpr size_t kExpectedNumInputs = 2 + kStateInputNames.size();
constexpr size_t kExpectedNumOutputs = 1 + kStateInputNames.size();

}  // namespace

absl::Status CausalAudioEncoderStage::ResolveEncodeIndices(
    const CompiledModel& encoder_model, size_t signature_index,
    EncodeBinding& binding) {
  binding.signature_index = signature_index;
  LITERT_ASSIGN_OR_RETURN(
      auto in_names, encoder_model.GetSignatureInputNames(signature_index));
  LITERT_ASSIGN_OR_RETURN(
      auto out_names, encoder_model.GetSignatureOutputNames(signature_index));
  if (in_names.size() != kExpectedNumInputs ||
      out_names.size() != kExpectedNumOutputs) {
    return absl::InvalidArgumentError(
        absl::StrCat("tf_lite_audio_encoder signature '", kEncodeSignature,
                     "' expected ", kExpectedNumInputs, " inputs and ",
                     kExpectedNumOutputs, " outputs, got ", in_names.size(),
                     " inputs and ", out_names.size(), " outputs."));
  }

  std::array<std::string, kNumStateTensors> state_out_names;
  for (size_t i = 0; i < kNumStateTensors; ++i) {
    state_out_names[i] = absl::StrCat(kStateInputNames[i], "_out");
  }
  return ResolveSignatureTensorIndices(
      encoder_model, kEncodeSignature,
      {
          {kMelName, {kMelName}, &binding.mel_in_idx},
          {kPosName, {kPosName}, &binding.pos_in_idx},
          {kStateInputNames[0],
           {kStateInputNames[0]},
           &binding.state_in_idx[0]},
          {kStateInputNames[1],
           {kStateInputNames[1]},
           &binding.state_in_idx[1]},
          {kStateInputNames[2],
           {kStateInputNames[2]},
           &binding.state_in_idx[2]},
          {kStateInputNames[3],
           {kStateInputNames[3]},
           &binding.state_in_idx[3]},
      },
      {
          {kAudioEmbedsName, {kAudioEmbedsName}, &binding.embeds_out_idx},
          {state_out_names[0], {state_out_names[0]}, &binding.state_out_idx[0]},
          {state_out_names[1], {state_out_names[1]}, &binding.state_out_idx[1]},
          {state_out_names[2], {state_out_names[2]}, &binding.state_out_idx[2]},
          {state_out_names[3], {state_out_names[3]}, &binding.state_out_idx[3]},
      });
}

absl::Status CausalAudioEncoderStage::ValidateEncodeBuffers(
    const VoxtralRealtimeModelConfig& config, const EncodeBinding& binding) {
  const auto& in_bufs = binding.inputs[0];
  const auto& out_bufs = binding.outputs[0];

  const std::array<int32_t, 3> mel_dims = {1, config.n_mels,
                                           config.mel_frames_per_token};
  const std::array<int32_t, 1> pos_dims = {1};
  const std::array<int32_t, 3> embeds_dims = {1, 1, config.llm_hidden_size};
  ABSL_RETURN_IF_ERROR(ValidateBufferTypeAndShape(
      in_bufs[binding.mel_in_idx], kMelName, ElementType::Float32, mel_dims));
  ABSL_RETURN_IF_ERROR(ValidateBufferTypeAndShape(
      in_bufs[binding.pos_in_idx], kPosName, ElementType::Int32, pos_dims));
  ABSL_RETURN_IF_ERROR(ValidateBufferTypeAndShape(
      out_bufs[binding.embeds_out_idx], kAudioEmbedsName, ElementType::Float32,
      embeds_dims));

  const std::array<std::vector<int32_t>, kNumStateTensors> state_dims = {{
      {1, config.n_mels, 2},
      {1, config.encoder_dim, 1},
      {1, config.encoder_kv_heads_total(), config.encoder_sliding_window,
       config.encoder_head_dim},
      {1, config.encoder_kv_heads_total(), config.encoder_sliding_window,
       config.encoder_head_dim},
  }};
  for (size_t i = 0; i < kNumStateTensors; ++i) {
    const absl::string_view in_name = kStateInputNames[i];
    ABSL_RETURN_IF_ERROR(
        ValidateBufferTypeAndShape(in_bufs[binding.state_in_idx[i]], in_name,
                                   ElementType::Float32, state_dims[i]));
    ABSL_RETURN_IF_ERROR(ValidateBufferTypeAndShape(
        out_bufs[binding.state_out_idx[i]], absl::StrCat(in_name, "_out"),
        ElementType::Float32, state_dims[i]));
  }
  return absl::OkStatus();
}

absl::Status CausalAudioEncoderStage::WirePingPongBank(EncodeBinding& binding) {
  std::array<PingPongStatePair, kNumStateTensors> pairs;
  for (size_t i = 0; i < kNumStateTensors; ++i) {
    pairs[i] = PingPongStatePair{
        .input_index = binding.state_in_idx[i],
        .output_index = binding.state_out_idx[i],
    };
  }
  return WirePingPongBuffers(binding.inputs[0], binding.outputs[0], pairs,
                             binding.inputs[1], binding.outputs[1]);
}

absl::StatusOr<CausalAudioEncoderStage::EncodeBinding>
CausalAudioEncoderStage::BuildEncodeBinding(
    const VoxtralRealtimeModelConfig& config,
    const CompiledModel& encoder_model) {
  auto encode_idx_or = encoder_model.GetSignatureIndex(kEncodeSignature);
  if (!encode_idx_or.HasValue()) {
    return absl::InvalidArgumentError(
        "tf_lite_audio_encoder is missing required signature 'encode'.");
  }

  EncodeBinding encode;
  ABSL_RETURN_IF_ERROR(
      ResolveEncodeIndices(encoder_model, encode_idx_or.Value(), encode));
  LITERT_ASSIGN_OR_RETURN(encode.inputs[0], encoder_model.CreateInputBuffers(
                                                encode.signature_index));
  LITERT_ASSIGN_OR_RETURN(encode.outputs[0], encoder_model.CreateOutputBuffers(
                                                 encode.signature_index));
  ABSL_RETURN_IF_ERROR(ValidateEncodeBuffers(config, encode));
  ABSL_RETURN_IF_ERROR(WirePingPongBank(encode));
  return encode;
}

absl::StatusOr<std::unique_ptr<CausalAudioEncoderStage>>
CausalAudioEncoderStage::Create(const VoxtralRealtimeModelConfig& config,
                                Stage<VoxtralMelChunk>* absl_nonnull upstream,
                                CompiledModel* absl_nonnull encoder_model) {
  if (upstream == nullptr) {
    return absl::InvalidArgumentError("upstream stage must not be null.");
  }
  if (encoder_model == nullptr) {
    return absl::InvalidArgumentError("encoder_model must not be null.");
  }
  ABSL_RETURN_IF_ERROR(ValidateVoxtralRealtimeModelConfig(config));

  ABSL_ASSIGN_OR_RETURN(EncodeBinding encode,
                        BuildEncodeBinding(config, *encoder_model));
  auto stage = absl::WrapUnique(new CausalAudioEncoderStage(
      config, upstream, encoder_model, std::move(encode)));
  ABSL_RETURN_IF_ERROR(stage->ZeroAllStateBuffers());
  return stage;
}

CausalAudioEncoderStage::CausalAudioEncoderStage(
    const VoxtralRealtimeModelConfig& config,
    Stage<VoxtralMelChunk>* absl_nonnull upstream,
    CompiledModel* absl_nonnull encoder_model, EncodeBinding encode_binding)
    : config_(config),
      upstream_(upstream),
      encoder_model_(encoder_model),
      encode_binding_(std::move(encode_binding)) {}

absl::Status CausalAudioEncoderStage::ZeroAllStateBuffers() {
  for (int bank = 0; bank < 2; ++bank) {
    auto& bank_in = encode_binding_.inputs[bank];
    for (size_t in_idx : encode_binding_.state_in_idx) {
      ABSL_RETURN_IF_ERROR(ZeroTensorBuffer(bank_in[in_idx]));
    }
  }
  return absl::OkStatus();
}

void CausalAudioEncoderStage::ResetInternal() {
  active_bank_ = 0;
  encoder_pos_ = 0;
  if (absl::Status s = ZeroAllStateBuffers(); !s.ok()) {
    ABSL_LOG(ERROR) << "Failed to zero causal audio encoder state buffers: "
                    << s;
  }
}

bool CausalAudioEncoderStage::NeedScheduleInternal() const {
  return upstream_->HasOutput();
}

absl::Status CausalAudioEncoderStage::RunSingleStep(
    const VoxtralMelChunk& chunk) {
  const size_t expected_mel_elems =
      static_cast<size_t>(config_.n_mels) *
      static_cast<size_t>(config_.mel_frames_per_token);
  if (chunk.mel_features.size() != expected_mel_elems) {
    return absl::InvalidArgumentError(
        absl::StrCat("VoxtralMelChunk has ", chunk.mel_features.size(),
                     " mel elements, expected ", expected_mel_elems, "."));
  }

  auto& inputs = encode_binding_.inputs[active_bank_];
  auto& outputs = encode_binding_.outputs[active_bank_];

  LITERT_RETURN_IF_ERROR(inputs[encode_binding_.mel_in_idx].Write<float>(
      absl::MakeConstSpan(chunk.mel_features)));
  LITERT_RETURN_IF_ERROR(inputs[encode_binding_.pos_in_idx].Write<int32_t>(
      absl::MakeConstSpan(&encoder_pos_, 1)));

  LITERT_RETURN_IF_ERROR(
      encoder_model_->Run(encode_binding_.signature_index, inputs, outputs));

  active_bank_ = 1 - active_bank_;
  encoder_pos_ += config_.encoder_downsample_factor;

  VoxtralAudioToken token;
  token.embedding.resize(static_cast<size_t>(config_.llm_hidden_size));
  LITERT_RETURN_IF_ERROR(outputs[encode_binding_.embeds_out_idx].Read<float>(
      absl::MakeSpan(token.embedding)));
  token.token_index = chunk.token_index;
  token.is_last = chunk.is_last;
  PushOutput(std::move(token));
  return absl::OkStatus();
}

absl::Status CausalAudioEncoderStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  if (!upstream_->HasOutput()) {
    return absl::NotFoundError("No mel chunk ready for causal audio encoder.");
  }
  while (upstream_->HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(VoxtralMelChunk chunk, upstream_->GetOutput());
    ABSL_RETURN_IF_ERROR(RunSingleStep(chunk));
  }
  return absl::OkStatus();
}

absl::Status CausalAudioEncoderStage::FlushInternal() {
  while (upstream_->HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(VoxtralMelChunk chunk, upstream_->GetOutput());
    ABSL_RETURN_IF_ERROR(RunSingleStep(chunk));
  }
  return absl::OkStatus();
}

}  // namespace litert::omni::speech2text
