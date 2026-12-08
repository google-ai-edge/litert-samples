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

#include "models/nemotron/nemotron_parse_2/runner/vision_encoder_stage.h"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/io_types.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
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
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::any2any::nemotron_parse_2 {
namespace {

absl::StatusOr<size_t> GetFloatElementCount(const TensorBuffer& buffer,
                                            absl::string_view buffer_name) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType tensor_type,
                          buffer.TensorType());
  if (tensor_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s must have Float32 element type.", buffer_name));
  }
  LITERT_ASSIGN_OR_RETURN(const size_t num_elements,
                          tensor_type.Layout().NumElements());
  if (num_elements == 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s must be non-empty.", buffer_name));
  }
  return num_elements;
}

absl::Status PrepareVisionStage0Buffers(LiteRtRunner& runner,
                                        size_t pixel_input_idx,
                                        size_t hidden_output_idx,
                                        const NemotronParse2ModelConfig& config,
                                        std::vector<TensorBuffer>& vision_in,
                                        std::vector<TensorBuffer>& vision_out) {
  ABSL_ASSIGN_OR_RETURN(vision_in, runner.CreateInputBuffers(""));
  ABSL_ASSIGN_OR_RETURN(vision_out, runner.CreateOutputBuffers(""));
  if (pixel_input_idx >= vision_in.size() ||
      hidden_output_idx >= vision_out.size()) {
    return absl::InvalidArgumentError(
        "Vision encoder tensor index out of bounds.");
  }
  const size_t expected_pixels =
      static_cast<size_t>(3) * config.image_height * config.image_width;
  return ValidateFloatBuffer(vision_in[pixel_input_idx], expected_pixels,
                             "NemotronParse2VisionEncoderStage pixel_values");
}

absl::Status PrepareVisionStage1Buffers(
    LiteRtRunner* absl_nullable stage1_runner,
    const TensorBuffer& stage0_output, size_t stage1_in_idx,
    size_t stage1_out_idx, size_t expected_encoder_elements,
    size_t& stage0_output_elements, std::vector<TensorBuffer>& stage1_in,
    std::vector<TensorBuffer>& stage1_out) {
  if (stage1_runner == nullptr) {
    stage0_output_elements = 0;
    return ValidateFloatBuffer(
        stage0_output, expected_encoder_elements,
        "NemotronParse2VisionEncoderStage encoder_hidden_states");
  }
  ABSL_ASSIGN_OR_RETURN(
      stage0_output_elements,
      GetFloatElementCount(stage0_output,
                           "NemotronParse2VisionEncoderStage stage0 output"));
  ABSL_ASSIGN_OR_RETURN(stage1_in, stage1_runner->CreateInputBuffers(""));
  ABSL_ASSIGN_OR_RETURN(stage1_out, stage1_runner->CreateOutputBuffers(""));
  if (stage1_in_idx >= stage1_in.size() ||
      stage1_out_idx >= stage1_out.size()) {
    return absl::InvalidArgumentError(
        "vision_encoder_stage1 tensor index out of bounds.");
  }
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      stage1_in[stage1_in_idx], stage0_output_elements,
      "NemotronParse2VisionEncoderStage stage1 vit_hidden_states"));
  return ValidateFloatBuffer(
      stage1_out[stage1_out_idx], expected_encoder_elements,
      "NemotronParse2VisionEncoderStage stage1 encoder_hidden_states");
}

absl::Status PrepareCrossKvProjectorBuffers(
    LiteRtRunner& runner, size_t hidden_in_idx,
    absl::Span<const size_t> cross_k_outputs,
    absl::Span<const size_t> cross_v_outputs,
    const NemotronParse2ModelConfig& config,
    std::vector<TensorBuffer>& proj_in) {
  ABSL_ASSIGN_OR_RETURN(proj_in, runner.CreateInputBuffers(""));
  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> proj_out_probe,
                        runner.CreateOutputBuffers(""));
  if (hidden_in_idx >= proj_in.size()) {
    return absl::InvalidArgumentError(
        "cross_kv_projector input index out of bounds.");
  }
  const size_t expected_encoder_elements =
      static_cast<size_t>(config.num_encoder_tokens) * config.hidden_size;
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      proj_in[hidden_in_idx], expected_encoder_elements,
      "NemotronParse2VisionEncoderStage projector encoder_hidden_states"));

  const size_t expected_outputs =
      static_cast<size_t>(2) * config.decoder_num_layers;
  if (proj_out_probe.size() != expected_outputs) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "cross_kv_projector must provide %d output buffers, got %d.",
        expected_outputs, proj_out_probe.size()));
  }

  const size_t expected_kv_elements =
      static_cast<size_t>(config.decoder_num_heads) *
      config.num_encoder_tokens * config.decoder_head_dim;
  std::vector<size_t> output_indices;
  output_indices.reserve(expected_outputs);
  for (int layer = 0; layer < config.decoder_num_layers; ++layer) {
    output_indices.push_back(cross_k_outputs[layer]);
    output_indices.push_back(cross_v_outputs[layer]);
  }
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(
      output_indices, proj_out_probe.size(), "cross_kv_projector output"));
  for (int layer = 0; layer < config.decoder_num_layers; ++layer) {
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        proj_out_probe[cross_k_outputs[layer]], expected_kv_elements,
        absl::StrCat("cross_kv_projector cross_k_", layer)));
    ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
        proj_out_probe[cross_v_outputs[layer]], expected_kv_elements,
        absl::StrCat("cross_kv_projector cross_v_", layer)));
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<NemotronParse2VisionEncoderStage::Indices>
NemotronParse2VisionEncoderStage::ResolveIndices(
    const CompiledModel& vision_encoder_model,
    const CompiledModel* absl_nullable stage1_model,
    const CompiledModel& cross_kv_projector_model, int decoder_num_layers) {
  if (decoder_num_layers <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "decoder_num_layers must be positive, got %d.", decoder_num_layers));
  }

  Indices indices;
  ABSL_ASSIGN_OR_RETURN(
      indices.vision_pixel_input,
      ResolveInputIndex(vision_encoder_model, kTensorPixelValues));
  if (stage1_model != nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        indices.vision_hidden_output,
        ResolveOutputIndex(vision_encoder_model, kTensorVitHiddenStates));
    ABSL_ASSIGN_OR_RETURN(
        indices.stage1_hidden_input,
        ResolveInputIndex(*stage1_model, kTensorVitHiddenStates));
    ABSL_ASSIGN_OR_RETURN(
        indices.stage1_hidden_output,
        ResolveOutputIndex(*stage1_model, kTensorEncoderHiddenStates));
  } else {
    ABSL_ASSIGN_OR_RETURN(
        indices.vision_hidden_output,
        ResolveOutputIndex(vision_encoder_model, kTensorEncoderHiddenStates));
  }

  ABSL_ASSIGN_OR_RETURN(
      indices.proj_hidden_input,
      ResolveInputIndex(cross_kv_projector_model, kTensorEncoderHiddenStates));
  indices.proj_cross_k_outputs.reserve(decoder_num_layers);
  indices.proj_cross_v_outputs.reserve(decoder_num_layers);
  for (int layer = 0; layer < decoder_num_layers; ++layer) {
    ABSL_ASSIGN_OR_RETURN(
        const size_t k_idx,
        ResolveOutputIndex(cross_kv_projector_model,
                           absl::StrCat(kTensorCrossKPrefix, layer)));
    ABSL_ASSIGN_OR_RETURN(
        const size_t v_idx,
        ResolveOutputIndex(cross_kv_projector_model,
                           absl::StrCat(kTensorCrossVPrefix, layer)));
    indices.proj_cross_k_outputs.push_back(k_idx);
    indices.proj_cross_v_outputs.push_back(v_idx);
  }
  return indices;
}

absl::StatusOr<std::unique_ptr<NemotronParse2VisionEncoderStage>>
NemotronParse2VisionEncoderStage::Create(
    Stage<ParsedDocumentRequest>* absl_nonnull input_stage,
    CompiledModel* absl_nonnull vision_encoder_model,
    CompiledModel* absl_nullable stage1_model,
    CompiledModel* absl_nonnull cross_kv_projector_model,
    const NemotronParse2ModelConfig& config) {
  if (vision_encoder_model == nullptr || cross_kv_projector_model == nullptr) {
    return absl::InvalidArgumentError(
        "vision_encoder_model and cross_kv_projector_model must not be null.");
  }
  ABSL_ASSIGN_OR_RETURN(
      Indices indices,
      ResolveIndices(*vision_encoder_model, stage1_model,
                     *cross_kv_projector_model, config.decoder_num_layers));
  std::unique_ptr<LiteRtRunner> stage1_runner;
  if (stage1_model != nullptr) {
    stage1_runner = std::make_unique<LiteRtRunnerImpl>(stage1_model);
  }
  return CreateFromRunners(
      input_stage, std::make_unique<LiteRtRunnerImpl>(vision_encoder_model),
      std::move(stage1_runner),
      std::make_unique<LiteRtRunnerImpl>(cross_kv_projector_model),
      std::move(indices), config);
}

absl::StatusOr<std::unique_ptr<NemotronParse2VisionEncoderStage>>
NemotronParse2VisionEncoderStage::CreateFromRunners(
    Stage<ParsedDocumentRequest>* absl_nonnull input_stage,
    std::unique_ptr<LiteRtRunner> absl_nonnull vision_encoder_runner,
    std::unique_ptr<LiteRtRunner> absl_nullable stage1_runner,
    std::unique_ptr<LiteRtRunner> absl_nonnull cross_kv_projector_runner,
    Indices indices, const NemotronParse2ModelConfig& config) {
  ABSL_RETURN_IF_ERROR(ValidateNemotronParse2ModelConfig(config));
  if (input_stage == nullptr || vision_encoder_runner == nullptr ||
      cross_kv_projector_runner == nullptr) {
    return absl::InvalidArgumentError(
        "NemotronParse2VisionEncoderStage requires non-null input_stage, "
        "vision_encoder_runner, and cross_kv_projector_runner.");
  }

  std::vector<TensorBuffer> vision_in;
  std::vector<TensorBuffer> vision_out;
  ABSL_RETURN_IF_ERROR(PrepareVisionStage0Buffers(
      *vision_encoder_runner, indices.vision_pixel_input,
      indices.vision_hidden_output, config, vision_in, vision_out));

  const size_t expected_encoder_elements =
      static_cast<size_t>(config.num_encoder_tokens) * config.hidden_size;
  size_t stage0_output_elements = 0;
  std::vector<TensorBuffer> stage1_in;
  std::vector<TensorBuffer> stage1_out;
  ABSL_RETURN_IF_ERROR(PrepareVisionStage1Buffers(
      stage1_runner.get(), vision_out[indices.vision_hidden_output],
      indices.stage1_hidden_input, indices.stage1_hidden_output,
      expected_encoder_elements, stage0_output_elements, stage1_in,
      stage1_out));

  std::vector<TensorBuffer> proj_in;
  ABSL_RETURN_IF_ERROR(PrepareCrossKvProjectorBuffers(
      *cross_kv_projector_runner, indices.proj_hidden_input,
      indices.proj_cross_k_outputs, indices.proj_cross_v_outputs, config,
      proj_in));

  return absl::WrapUnique(new NemotronParse2VisionEncoderStage(
      input_stage, std::move(vision_encoder_runner), std::move(vision_in),
      std::move(vision_out), std::move(stage1_runner), std::move(stage1_in),
      std::move(stage1_out), std::move(cross_kv_projector_runner),
      std::move(proj_in), std::move(indices), stage0_output_elements, config));
}

NemotronParse2VisionEncoderStage::NemotronParse2VisionEncoderStage(
    Stage<ParsedDocumentRequest>* absl_nonnull input_stage,
    std::unique_ptr<LiteRtRunner> absl_nonnull vision_encoder_runner,
    std::vector<TensorBuffer> vision_input_buffers,
    std::vector<TensorBuffer> vision_output_buffers,
    std::unique_ptr<LiteRtRunner> absl_nullable stage1_runner,
    std::vector<TensorBuffer> stage1_input_buffers,
    std::vector<TensorBuffer> stage1_output_buffers,
    std::unique_ptr<LiteRtRunner> absl_nonnull cross_kv_projector_runner,
    std::vector<TensorBuffer> proj_input_buffers, Indices indices,
    size_t stage0_output_elements, NemotronParse2ModelConfig config)
    : input_stage_(*input_stage),
      vision_encoder_runner_(std::move(vision_encoder_runner)),
      vision_input_buffers_(std::move(vision_input_buffers)),
      vision_output_buffers_(std::move(vision_output_buffers)),
      stage1_runner_(std::move(stage1_runner)),
      stage1_input_buffers_(std::move(stage1_input_buffers)),
      stage1_output_buffers_(std::move(stage1_output_buffers)),
      cross_kv_projector_runner_(std::move(cross_kv_projector_runner)),
      proj_input_buffers_(std::move(proj_input_buffers)),
      indices_(std::move(indices)),
      config_(std::move(config)),
      stage0_hidden_scratch_(stage0_output_elements, 0.0f),
      encoder_hidden_scratch_(
          static_cast<size_t>(config_.num_encoder_tokens) * config_.hidden_size,
          0.0f) {}

bool NemotronParse2VisionEncoderStage::NeedScheduleInternal() const {
  return input_stage_.HasOutput();
}

absl::Status NemotronParse2VisionEncoderStage::RunVisionBackbone(
    absl::Span<const float> pixel_values) {
  LITERT_RETURN_IF_ERROR(
      vision_input_buffers_[indices_.vision_pixel_input].Write<float>(
          pixel_values));
  ABSL_RETURN_IF_ERROR(vision_encoder_runner_->Run("", vision_input_buffers_,
                                                   vision_output_buffers_));
  if (stage1_runner_ == nullptr) {
    LITERT_RETURN_IF_ERROR(
        vision_output_buffers_[indices_.vision_hidden_output].Read<float>(
            absl::MakeSpan(encoder_hidden_scratch_)));
    return absl::OkStatus();
  }
  LITERT_RETURN_IF_ERROR(
      vision_output_buffers_[indices_.vision_hidden_output].Read<float>(
          absl::MakeSpan(stage0_hidden_scratch_)));
  LITERT_RETURN_IF_ERROR(
      stage1_input_buffers_[indices_.stage1_hidden_input].Write<float>(
          absl::MakeConstSpan(stage0_hidden_scratch_)));
  ABSL_RETURN_IF_ERROR(
      stage1_runner_->Run("", stage1_input_buffers_, stage1_output_buffers_));
  LITERT_RETURN_IF_ERROR(
      stage1_output_buffers_[indices_.stage1_hidden_output].Read<float>(
          absl::MakeSpan(encoder_hidden_scratch_)));
  return absl::OkStatus();
}

absl::StatusOr<std::vector<TensorBuffer>>
NemotronParse2VisionEncoderStage::RunCrossKvProjector() {
  LITERT_RETURN_IF_ERROR(
      proj_input_buffers_[indices_.proj_hidden_input].Write<float>(
          absl::MakeConstSpan(encoder_hidden_scratch_)));
  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> proj_outputs,
                        cross_kv_projector_runner_->CreateOutputBuffers(""));
  ABSL_RETURN_IF_ERROR(
      cross_kv_projector_runner_->Run("", proj_input_buffers_, proj_outputs));

  std::vector<TensorBuffer> ordered_kv;
  ordered_kv.reserve(static_cast<size_t>(2) * config_.decoder_num_layers);
  for (int layer = 0; layer < config_.decoder_num_layers; ++layer) {
    ordered_kv.push_back(
        std::move(proj_outputs[indices_.proj_cross_k_outputs[layer]]));
    ordered_kv.push_back(
        std::move(proj_outputs[indices_.proj_cross_v_outputs[layer]]));
  }
  return ordered_kv;
}

absl::StatusOr<EncodedDocumentFeatures>
NemotronParse2VisionEncoderStage::EncodePage(ParsedDocumentRequest request) {
  const size_t expected_pixel_elements =
      static_cast<size_t>(3) * config_.image_height * config_.image_width;
  if (request.pixel_values.size() != expected_pixel_elements) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "ParsedDocumentRequest pixel_values size (%d) does not match "
        "3 * %d * %d (%d).",
        request.pixel_values.size(), config_.image_height, config_.image_width,
        expected_pixel_elements));
  }
  if (request.prompt_token_ids.empty()) {
    return absl::InvalidArgumentError(
        "ParsedDocumentRequest prompt_token_ids must not be empty.");
  }

  ABSL_RETURN_IF_ERROR(RunVisionBackbone(request.pixel_values));
  ABSL_ASSIGN_OR_RETURN(std::vector<TensorBuffer> cross_kv_buffers,
                        RunCrossKvProjector());
  return EncodedDocumentFeatures{
      .cross_kv_buffers = std::move(cross_kv_buffers),
      .prompt_token_ids = std::move(request.prompt_token_ids),
  };
}

absl::Status NemotronParse2VisionEncoderStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  if (!input_stage_.HasOutput()) {
    return absl::NotFoundError(
        "NemotronParse2VisionEncoderStage has no ready request.");
  }
  while (input_stage_.HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(ParsedDocumentRequest request,
                          input_stage_.GetOutput());
    ABSL_ASSIGN_OR_RETURN(EncodedDocumentFeatures features,
                          EncodePage(std::move(request)));
    PushOutput(std::move(features));
  }
  return absl::OkStatus();
}

}  // namespace litert::omni::any2any::nemotron_parse_2
