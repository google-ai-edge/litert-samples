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

#ifndef MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_VISION_ENCODER_STAGE_H_
#define MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_VISION_ENCODER_STAGE_H_

#include <cstddef>
#include <memory>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/io_types.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"

namespace litert::omni::any2any::nemotron_parse_2 {

// Second pipeline stage for Nemotron-Parse-2.0: executes `vision_encoder`
// (plus optional `vision_encoder_stage1`) and `cross_kv_projector` once per
// document page, emitting `2 * decoder_num_layers` static cross-attention KV
// `TensorBuffer`s in canonical `[cross_k_0, cross_v_0, ...]` order.
class NemotronParse2VisionEncoderStage
    : public SingleThreadedStageWithDeque<EncodedDocumentFeatures> {
 public:
  static absl::StatusOr<std::unique_ptr<NemotronParse2VisionEncoderStage>>
  Create(Stage<ParsedDocumentRequest>* absl_nonnull input_stage,
         CompiledModel* absl_nonnull vision_encoder_model,
         CompiledModel* absl_nullable stage1_model,
         CompiledModel* absl_nonnull cross_kv_projector_model,
         const NemotronParse2ModelConfig& config);

  ~NemotronParse2VisionEncoderStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;

 private:
  friend class NemotronParse2VisionEncoderStageTest;

  struct Indices {
    size_t vision_pixel_input = 0;
    size_t vision_hidden_output = 0;
    size_t stage1_hidden_input = 0;
    size_t stage1_hidden_output = 0;
    size_t proj_hidden_input = 0;
    std::vector<size_t> proj_cross_k_outputs;
    std::vector<size_t> proj_cross_v_outputs;
  };

  static absl::StatusOr<Indices> ResolveIndices(
      const CompiledModel& vision_encoder_model,
      const CompiledModel* absl_nullable stage1_model,
      const CompiledModel& cross_kv_projector_model, int decoder_num_layers);

  static absl::StatusOr<std::unique_ptr<NemotronParse2VisionEncoderStage>>
  CreateFromRunners(
      Stage<ParsedDocumentRequest>* absl_nonnull input_stage,
      std::unique_ptr<LiteRtRunner> absl_nonnull vision_encoder_runner,
      std::unique_ptr<LiteRtRunner> absl_nullable stage1_runner,
      std::unique_ptr<LiteRtRunner> absl_nonnull cross_kv_projector_runner,
      Indices indices, const NemotronParse2ModelConfig& config);

  NemotronParse2VisionEncoderStage(
      Stage<ParsedDocumentRequest>* absl_nonnull input_stage,
      std::unique_ptr<LiteRtRunner> absl_nonnull vision_encoder_runner,
      std::vector<TensorBuffer> vision_input_buffers,
      std::vector<TensorBuffer> vision_output_buffers,
      std::unique_ptr<LiteRtRunner> absl_nullable stage1_runner,
      std::vector<TensorBuffer> stage1_input_buffers,
      std::vector<TensorBuffer> stage1_output_buffers,
      std::unique_ptr<LiteRtRunner> absl_nonnull cross_kv_projector_runner,
      std::vector<TensorBuffer> proj_input_buffers, Indices indices,
      size_t stage0_output_elements, NemotronParse2ModelConfig config);

  absl::Status RunVisionBackbone(absl::Span<const float> pixel_values);
  absl::StatusOr<std::vector<TensorBuffer>> RunCrossKvProjector();
  absl::StatusOr<EncodedDocumentFeatures> EncodePage(
      ParsedDocumentRequest request);

  Stage<ParsedDocumentRequest>& input_stage_;
  std::unique_ptr<LiteRtRunner> vision_encoder_runner_;
  std::vector<TensorBuffer> vision_input_buffers_;
  std::vector<TensorBuffer> vision_output_buffers_;
  std::unique_ptr<LiteRtRunner> stage1_runner_;
  std::vector<TensorBuffer> stage1_input_buffers_;
  std::vector<TensorBuffer> stage1_output_buffers_;
  std::unique_ptr<LiteRtRunner> cross_kv_projector_runner_;
  std::vector<TensorBuffer> proj_input_buffers_;
  Indices indices_;
  NemotronParse2ModelConfig config_;
  std::vector<float> stage0_hidden_scratch_;
  std::vector<float> encoder_hidden_scratch_;
};

}  // namespace litert::omni::any2any::nemotron_parse_2

#endif  // MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_VISION_ENCODER_STAGE_H_
