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

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/streaming_conformer_stage.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/io_types.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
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

namespace litert::omni::asr {
namespace {

constexpr size_t kEncodeInputCount = 10;
constexpr size_t kEncodeOutputCount = 7;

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

absl::Status ValidateEncodeBuffers(
    const Nemotron35AsrStreamingModelConfig& config,
    const StreamingConformerInputIndices& in_idx,
    const StreamingConformerOutputIndices& out_idx,
    absl::Span<const TensorBuffer> inputs,
    absl::Span<const TensorBuffer> outputs) {
  if (inputs.size() != kEncodeInputCount ||
      outputs.size() != kEncodeOutputCount) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unexpected buffer count for signature '", kSigEncode, "': got ",
        inputs.size(), " inputs and ", outputs.size(), " outputs."));
  }
  const size_t mel_elems = static_cast<size_t>(config.mel_frames_per_chunk()) *
                           static_cast<size_t>(config.num_mel_bins);
  const size_t enc_elems = static_cast<size_t>(config.encoder_chunk_frames()) *
                           static_cast<size_t>(config.decoder_hidden_size);

  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(inputs[in_idx.mel_chunk], mel_elems,
                                           kEncodeInMelChunk));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(inputs[in_idx.is_first_chunk], 1,
                                           kEncodeInIsFirstChunk));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      inputs[in_idx.cache_len], ElementType::Int32, 1, kEncodeInCacheLen));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      inputs[in_idx.prompt_one_hot], static_cast<size_t>(config.num_prompts),
      kEncodeInPromptOneHot));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(outputs[out_idx.enc_out], enc_elems,
                                           kEncodeOutEncOut));

  // Validate all 6 opaque ping-pong state pairs directly against each other.
  struct StatePair {
    size_t in;
    size_t out;
    absl::string_view name;
  };
  const std::array<StatePair, 6> pairs = {{
      {in_idx.cache_k, out_idx.cache_k_out, kEncodeInCacheK},
      {in_idx.cache_v, out_idx.cache_v_out, kEncodeInCacheV},
      {in_idx.cache_conv, out_idx.cache_conv_out, kEncodeInCacheConv},
      {in_idx.sub_cache_0, out_idx.sub_cache_0_out, kEncodeInSubCache0},
      {in_idx.sub_cache_1, out_idx.sub_cache_1_out, kEncodeInSubCache1},
      {in_idx.sub_cache_2, out_idx.sub_cache_2_out, kEncodeInSubCache2},
  }};
  for (const StatePair& p : pairs) {
    ABSL_RETURN_IF_ERROR(
        ValidateOpaqueFloatStatePair(inputs[p.in], outputs[p.out], p.name));
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<StreamingConformerStage::InputIndices>
StreamingConformerStage::ResolveInputIndices(const CompiledModel& model) {
  InputIndices idx;
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, kSigEncode,
      {
          {kEncodeInMelChunk, {kEncodeInMelChunk}, &idx.mel_chunk},
          {kEncodeInIsFirstChunk, {kEncodeInIsFirstChunk}, &idx.is_first_chunk},
          {kEncodeInCacheK, {kEncodeInCacheK}, &idx.cache_k},
          {kEncodeInCacheV, {kEncodeInCacheV}, &idx.cache_v},
          {kEncodeInCacheConv, {kEncodeInCacheConv}, &idx.cache_conv},
          {kEncodeInSubCache0, {kEncodeInSubCache0}, &idx.sub_cache_0},
          {kEncodeInSubCache1, {kEncodeInSubCache1}, &idx.sub_cache_1},
          {kEncodeInSubCache2, {kEncodeInSubCache2}, &idx.sub_cache_2},
          {kEncodeInCacheLen, {kEncodeInCacheLen}, &idx.cache_len},
          {kEncodeInPromptOneHot, {kEncodeInPromptOneHot}, &idx.prompt_one_hot},
      }));
  return idx;
}

absl::StatusOr<StreamingConformerStage::OutputIndices>
StreamingConformerStage::ResolveOutputIndices(const CompiledModel& model) {
  OutputIndices idx;
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, kSigEncode, {},
      {
          {kEncodeOutEncOut, {kEncodeOutEncOut}, &idx.enc_out},
          {kEncodeOutCacheK, {kEncodeOutCacheK}, &idx.cache_k_out},
          {kEncodeOutCacheV, {kEncodeOutCacheV}, &idx.cache_v_out},
          {kEncodeOutCacheConv, {kEncodeOutCacheConv}, &idx.cache_conv_out},
          {kEncodeOutSubCache0, {kEncodeOutSubCache0}, &idx.sub_cache_0_out},
          {kEncodeOutSubCache1, {kEncodeOutSubCache1}, &idx.sub_cache_1_out},
          {kEncodeOutSubCache2, {kEncodeOutSubCache2}, &idx.sub_cache_2_out},
      }));
  return idx;
}

absl::StatusOr<std::unique_ptr<StreamingConformerStage>>
StreamingConformerStage::Create(
    const Nemotron35AsrStreamingModelConfig& config, int32_t prompt_id,
    Stage<MelChunk>* absl_nonnull mel_stage,
    std::unique_ptr<LiteRtRunner> absl_nonnull encoder_runner,
    const InputIndices& input_indices, const OutputIndices& output_indices) {
  if (mel_stage == nullptr || encoder_runner == nullptr) {
    return absl::InvalidArgumentError(
        "mel_stage and encoder_runner must not be null.");
  }
  ABSL_RETURN_IF_ERROR(config.Validate());
  if (prompt_id < 0 || prompt_id >= config.num_prompts) {
    return absl::InvalidArgumentError(absl::StrCat("prompt_id (", prompt_id,
                                                   ") out of range [0, ",
                                                   config.num_prompts, ")."));
  }

  const std::array<size_t, kEncodeInputCount> in_arr = {
      input_indices.mel_chunk,   input_indices.is_first_chunk,
      input_indices.cache_k,     input_indices.cache_v,
      input_indices.cache_conv,  input_indices.sub_cache_0,
      input_indices.sub_cache_1, input_indices.sub_cache_2,
      input_indices.cache_len,   input_indices.prompt_one_hot,
  };
  ABSL_RETURN_IF_ERROR(
      ValidateDistinctIndices(in_arr, kEncodeInputCount, "encode input"));

  const std::array<size_t, kEncodeOutputCount> out_arr = {
      output_indices.enc_out,         output_indices.cache_k_out,
      output_indices.cache_v_out,     output_indices.cache_conv_out,
      output_indices.sub_cache_0_out, output_indices.sub_cache_1_out,
      output_indices.sub_cache_2_out,
  };
  ABSL_RETURN_IF_ERROR(
      ValidateDistinctIndices(out_arr, kEncodeOutputCount, "encode output"));

  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> input_buffers,
                        encoder_runner->CreateInputBuffers(kSigEncode));
  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> output_buffers,
                        encoder_runner->CreateOutputBuffers(kSigEncode));
  ABSL_RETURN_IF_ERROR(ValidateEncodeBuffers(
      config, input_indices, output_indices, input_buffers, output_buffers));

  auto stage = absl::WrapUnique(new StreamingConformerStage(
      config, prompt_id, mel_stage, std::move(encoder_runner), input_indices,
      output_indices, std::move(input_buffers), std::move(output_buffers)));
  ABSL_RETURN_IF_ERROR(stage->ClearAndInitStateBuffers());
  return stage;
}

StreamingConformerStage::StreamingConformerStage(
    const Nemotron35AsrStreamingModelConfig& config, int32_t prompt_id,
    Stage<MelChunk>* absl_nonnull mel_stage,
    std::unique_ptr<LiteRtRunner> absl_nonnull encoder_runner,
    const InputIndices& input_indices, const OutputIndices& output_indices,
    std::vector<TensorBuffer> input_buffers,
    std::vector<TensorBuffer> output_buffers)
    : expected_mel_elems_(static_cast<size_t>(config.mel_frames_per_chunk()) *
                          static_cast<size_t>(config.num_mel_bins)),
      encoder_chunk_frames_(config.encoder_chunk_frames()),
      left_context_frames_(config.left_context_frames),
      num_prompts_(config.num_prompts),
      decoder_hidden_size_(config.decoder_hidden_size),
      prompt_id_(prompt_id),
      mel_stage_(mel_stage),
      encoder_runner_(std::move(encoder_runner)),
      input_indices_(input_indices),
      output_indices_(output_indices),
      input_buffers_(std::move(input_buffers)),
      output_buffers_(std::move(output_buffers)) {}

bool StreamingConformerStage::NeedScheduleInternal() const {
  return mel_stage_->HasOutput();
}

absl::Status StreamingConformerStage::ValidateMelChunk(
    const MelChunk& chunk) const {
  if (chunk.mel_features.size() != expected_mel_elems_) {
    return absl::InvalidArgumentError(
        absl::StrCat("MelChunk size mismatch: expected ", expected_mel_elems_,
                     " floats, got ", chunk.mel_features.size(), "."));
  }
  if (chunk.valid_enc_frames <= 0 ||
      chunk.valid_enc_frames > encoder_chunk_frames_) {
    return absl::InvalidArgumentError(
        absl::StrCat("MelChunk.valid_enc_frames (", chunk.valid_enc_frames,
                     ") must be in [1, ", encoder_chunk_frames_, "]."));
  }
  return absl::OkStatus();
}

absl::StatusOr<EncoderChunk> StreamingConformerStage::RunEncodeStep(
    const MelChunk& chunk) {
  const float is_first_val = chunk.is_first_chunk ? 1.0f : 0.0f;
  const int32_t cache_len_val = cache_len_;
  LITERT_RETURN_IF_ERROR(input_buffers_[input_indices_.mel_chunk].Write<float>(
      absl::MakeConstSpan(chunk.mel_features)));
  LITERT_RETURN_IF_ERROR(
      input_buffers_[input_indices_.is_first_chunk].Write<float>(
          absl::MakeConstSpan(&is_first_val, 1)));
  LITERT_RETURN_IF_ERROR(
      input_buffers_[input_indices_.cache_len].Write<int32_t>(
          absl::MakeConstSpan(&cache_len_val, 1)));

  ABSL_RETURN_IF_ERROR(
      encoder_runner_->Run(kSigEncode, input_buffers_, output_buffers_));

  EncoderChunk enc_chunk;
  const size_t enc_elems = static_cast<size_t>(encoder_chunk_frames_) *
                           static_cast<size_t>(decoder_hidden_size_);
  enc_chunk.encoder_frames.resize(enc_elems);
  LITERT_RETURN_IF_ERROR(output_buffers_[output_indices_.enc_out].Read<float>(
      absl::MakeSpan(enc_chunk.encoder_frames)));
  enc_chunk.valid_enc_frames = chunk.valid_enc_frames;

  // Ping-pong all 6 streaming state caches without host copies.
  std::swap(input_buffers_[input_indices_.cache_k],
            output_buffers_[output_indices_.cache_k_out]);
  std::swap(input_buffers_[input_indices_.cache_v],
            output_buffers_[output_indices_.cache_v_out]);
  std::swap(input_buffers_[input_indices_.cache_conv],
            output_buffers_[output_indices_.cache_conv_out]);
  std::swap(input_buffers_[input_indices_.sub_cache_0],
            output_buffers_[output_indices_.sub_cache_0_out]);
  std::swap(input_buffers_[input_indices_.sub_cache_1],
            output_buffers_[output_indices_.sub_cache_1_out]);
  std::swap(input_buffers_[input_indices_.sub_cache_2],
            output_buffers_[output_indices_.sub_cache_2_out]);

  cache_len_ = std::min<int32_t>(cache_len_ + encoder_chunk_frames_,
                                 static_cast<int32_t>(left_context_frames_));
  return enc_chunk;
}

absl::Status StreamingConformerStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup set_idle = [this] { SetState(State::kIdle); };

  if (needs_state_reset_) {
    ABSL_RETURN_IF_ERROR(ClearAndInitStateBuffers());
    needs_state_reset_ = false;
  }
  ABSL_ASSIGN_OR_RETURN(MelChunk chunk, mel_stage_->GetOutput());
  ABSL_RETURN_IF_ERROR(ValidateMelChunk(chunk));
  ABSL_ASSIGN_OR_RETURN(EncoderChunk enc_chunk, RunEncodeStep(chunk));
  PushOutput(std::move(enc_chunk));
  return absl::OkStatus();
}

void StreamingConformerStage::ResetInternal() {
  cache_len_ = 0;
  needs_state_reset_ = true;
}

absl::Status StreamingConformerStage::ClearAndInitStateBuffers() {
  cache_len_ = 0;
  for (size_t idx : {input_indices_.cache_k, input_indices_.cache_v,
                     input_indices_.cache_conv, input_indices_.sub_cache_0,
                     input_indices_.sub_cache_1, input_indices_.sub_cache_2}) {
    LITERT_RETURN_IF_ERROR(input_buffers_[idx].Clear());
  }
  for (size_t idx :
       {output_indices_.cache_k_out, output_indices_.cache_v_out,
        output_indices_.cache_conv_out, output_indices_.sub_cache_0_out,
        output_indices_.sub_cache_1_out, output_indices_.sub_cache_2_out}) {
    LITERT_RETURN_IF_ERROR(output_buffers_[idx].Clear());
  }
  std::vector<float> prompt_one_hot(static_cast<size_t>(num_prompts_), 0.0f);
  prompt_one_hot[static_cast<size_t>(prompt_id_)] = 1.0f;
  LITERT_RETURN_IF_ERROR(
      input_buffers_[input_indices_.prompt_one_hot].Write<float>(
          absl::MakeConstSpan(prompt_one_hot)));
  return absl::OkStatus();
}

}  // namespace litert::omni::asr
