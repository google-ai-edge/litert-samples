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

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_factory.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/decoder_stage.h"
#include "models/nemotron/nemotron_parse_2/runner/input_stage.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "models/nemotron/nemotron_parse_2/runner/vision_encoder_stage.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::nemotron_parse_2 {
namespace {

void AppendCrossKvExternalTensorPatterns(int decoder_num_layers,
                                         std::vector<std::string>& patterns) {
  patterns.reserve(patterns.size() +
                   static_cast<size_t>(2) * decoder_num_layers);
  for (int layer = 0; layer < decoder_num_layers; ++layer) {
    patterns.push_back(absl::StrCat(kTensorCrossKPrefix, layer));
    patterns.push_back(absl::StrCat(kTensorCrossVPrefix, layer));
  }
}

void AppendStatefulDecoderExternalTensorPatterns(
    int decoder_num_layers, std::vector<std::string>& patterns) {
  AppendCrossKvExternalTensorPatterns(decoder_num_layers, patterns);
  patterns.push_back(std::string(kTensorStep));
  patterns.push_back(std::string(kTensorNextStep));
  for (int layer = 0; layer < decoder_num_layers; ++layer) {
    patterns.push_back(absl::StrCat(kTensorSelfKPrefix, layer));
    patterns.push_back(absl::StrCat(kTensorNextSelfKPrefix, layer));
    patterns.push_back(absl::StrCat(kTensorSelfVPrefix, layer));
    patterns.push_back(absl::StrCat(kTensorNextSelfVPrefix, layer));
  }
}

NemotronParse2ResolvedGpuPrecisions ResolveNemotronParse2GpuPrecisions(
    const NemotronParse2ModelConfig& config) {
  return {
      .vision = ResolveGpuPrecision(
          config.vision_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
      .projector = ResolveGpuPrecision(
          config.projector_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
      .decoder = ResolveGpuPrecision(
          config.decoder_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
  };
}

}  // namespace

NemotronParse2ResolvedGpuPrecisions
ResolveNemotronParse2GpuPrecisionsForTesting(
    const NemotronParse2ModelConfig& config) {
  return ResolveNemotronParse2GpuPrecisions(config);
}

absl::StatusOr<ModelResources> CreateNemotronParse2Resources(
    const NemotronParse2ModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  ABSL_RETURN_IF_ERROR(ValidateNemotronParse2ModelConfig(config));
  if (env == nullptr) {
    return absl::InvalidArgumentError(
        "Nemotron-Parse-2.0 Environment must not be null.");
  }

  ABSL_ASSIGN_OR_RETURN(lm_resources, ResolveOrOpenLmResources(
                                          model_path, std::move(lm_resources),
                                          "Nemotron-Parse-2.0"));
  if (lm_resources == nullptr) {
    return absl::InternalError("ResolveOrOpenLmResources returned null.");
  }

  // Attach `env` and `lm_resources` before compiling sub-models so
  // `ModelResources`'s member declaration order destroys `CompiledModel`
  // instances ahead of the mmap'd `.litertlm` buffers and `Environment`.
  ModelResources resources(env);
  resources.SetLmModelResources(lm_resources);

  const NemotronParse2ResolvedGpuPrecisions precisions =
      ResolveNemotronParse2GpuPrecisions(config);

  const ModelOptions vision_options = MakeModelOptions(
      model_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.vision);
  ModelOptions projector_options = MakeModelOptions(
      model_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.projector);
  ModelOptions decoder_options = MakeModelOptions(
      model_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.decoder);
  if (backend == lm::Backend::GPU) {
    AppendCrossKvExternalTensorPatterns(
        config.decoder_num_layers, projector_options.external_tensor_patterns);
    AppendStatefulDecoderExternalTensorPatterns(
        config.decoder_num_layers, decoder_options.external_tensor_patterns);
  }

  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, lm_resources, vision_options,
      lm::proto::Any2AnyMetadata::TF_LITE_VISION_ENCODER,
      kResourceVisionEncoder, resources));

  if (absl::Status stage1_status = CompileAndRegisterGenericBinarySection(
          *env, lm_resources, vision_options, kSectionVisionEncoderStage1,
          kResourceVisionEncoderStage1, resources);
      !stage1_status.ok() && !absl::IsNotFound(stage1_status)) {
    return stage1_status;
  }

  ABSL_RETURN_IF_ERROR(CompileAndRegisterGenericBinarySection(
      *env, lm_resources, projector_options, kSectionCrossKvProjector,
      kResourceCrossKvProjector, resources));

  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, lm_resources, decoder_options,
      lm::proto::Any2AnyMetadata::TF_LITE_LLM_BACKBONE, kResourceDecoder,
      resources));

  return resources;
}

absl::StatusOr<Stage<Output>* absl_nonnull> CreateNemotronParse2Components(
    const NemotronParse2ModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages) {
  ABSL_RETURN_IF_ERROR(ValidateNemotronParse2ModelConfig(config));
  if (input_source == nullptr) {
    return absl::InvalidArgumentError(
        "Nemotron-Parse-2.0 input_source must not be null.");
  }
  if (resources == nullptr || !resources->HasLmModelResources()) {
    return absl::InvalidArgumentError(
        "Nemotron-Parse-2.0 requires initialized LmModelResources.");
  }

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<lm::Tokenizer> lm_tokenizer,
                        resources->GetLmModelResources()->GetTokenizer());
  std::shared_ptr<support::Tokenizer> tokenizer = std::move(lm_tokenizer);

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vision_model,
                        resources->GetCompiledModel(kResourceVisionEncoder));
  std::shared_ptr<CompiledModel> stage1_model;
  if (resources->HasCompiledModel(kResourceVisionEncoderStage1)) {
    ABSL_ASSIGN_OR_RETURN(stage1_model, resources->GetCompiledModel(
                                            kResourceVisionEncoderStage1));
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> projector_model,
                        resources->GetCompiledModel(kResourceCrossKvProjector));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> decoder_model,
                        resources->GetCompiledModel(kResourceDecoder));

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<NemotronParse2InputStage> input_stage,
      NemotronParse2InputStage::Create(input_source.get(), tokenizer, config));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<NemotronParse2VisionEncoderStage> vision_stage,
      NemotronParse2VisionEncoderStage::Create(
          input_stage.get(), vision_model.get(),
          stage1_model != nullptr ? stage1_model.get() : nullptr,
          projector_model.get(), config));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<NemotronParse2DecoderStage> decoder_stage,
      NemotronParse2DecoderStage::Create(vision_stage.get(),
                                         std::move(tokenizer),
                                         decoder_model.get(), config));

  Stage<Output>* output_stage = decoder_stage.get();
  stages.push_back(std::move(input_source));
  stages.push_back(std::move(input_stage));
  stages.push_back(std::move(vision_stage));
  stages.push_back(std::move(decoder_stage));
  return output_stage;
}

}  // namespace litert::omni::any2any::nemotron_parse_2
