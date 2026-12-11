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

#include "models/deepseek/janus_pro/runner/janus_pro_factory.h"

#include <memory>
#include <utility>
#include <vector>

#include "models/deepseek/janus_pro/runner/frontend_stage.h"
#include "models/deepseek/janus_pro/runner/image_gen_stage.h"
#include "models/deepseek/janus_pro/runner/image_stage.h"
#include "models/deepseek/janus_pro/runner/janus_pro_model_config.h"
#include "models/deepseek/janus_pro/runner/llm_stage.h"
#include "models/deepseek/janus_pro/runner/text_stage.h"
#include "absl/base/nullability.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/any2any/any2any_input_fan_out_stage.h"
#include "omni/any2any/any2any_resources.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_lm_runner.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {
namespace {

absl::StatusOr<std::unique_ptr<LiteRtRunner>> MaybeCreateSubmodelRunner(
    ModelResources& resources, absl::string_view key, bool required) {
  if (!resources.HasCompiledModel(key)) {
    if (required) {
      return absl::NotFoundError(
          absl::StrCat(key, " is required when generate_image is enabled."));
    }
    return nullptr;
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> model,
                        resources.GetCompiledModel(key));
  return std::make_unique<LiteRtRunnerImpl>(model.get());
}

absl::StatusOr<std::shared_ptr<LiteRtLmRunner>> MaybeCreateUncondLlmRunner(
    ModelResources& resources, bool required) {
  if (!resources.HasLmRunner("uncond_llm_backbone")) {
    if (required) {
      return absl::NotFoundError(
          "uncond_llm_backbone is required when generate_image is enabled.");
    }
    return nullptr;
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<LiteRtLmRunner> runner,
                        resources.GetLmRunner("uncond_llm_backbone"));
  ABSL_RETURN_IF_ERROR(runner->Reset());
  return runner;
}

absl::StatusOr<JanusProResolvedGpuPrecisions> ResolveJanusProGpuPrecisions(
    const JanusProModelConfig& config) {
  if (config.llm_gpu_precision == GpuOptions::Precision::kFp16WithFp32Accum) {
    return absl::InvalidArgumentError(
        "llm_gpu_precision=fp16_32 is not supported by llm_backbone; use fp16 "
        "or fp32.");
  }
  GpuOptions::Precision llm_precision = ResolveGpuPrecision(
      config.llm_gpu_precision, config.gpu_precision, config.force_fp32_on_gpu,
      GpuOptions::Precision::kFp16);
  if (llm_precision == GpuOptions::Precision::kFp16WithFp32Accum) {
    ABSL_LOG(WARNING)
        << "Janus-Pro llm_backbone does not support fp16_32 (LlmExecutor only "
           "supports fp16 or fp32); running llm_backbone in fp16.";
    llm_precision = GpuOptions::Precision::kFp16;
  }
  return JanusProResolvedGpuPrecisions{
      .vision = ResolveGpuPrecision(
          config.vision_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
      .llm = llm_precision,
      .vq_decoder = ResolveGpuPrecision(
          config.vq_decoder_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
  };
}

absl::Status EnsureJanusProGenerationResourcesWithPrecisions(
    const JanusProModelConfig& config,
    const JanusProResolvedGpuPrecisions& precisions,
    absl::string_view model_path, absl::string_view cache_dir,
    lm::Backend backend, int num_threads, ModelResources& resources) {
  std::shared_ptr<Environment> env = resources.environment();
  std::shared_ptr<lm::ModelResources> resolved_lm_resources =
      resources.GetLmModelResources();
  if (env == nullptr || resolved_lm_resources == nullptr) {
    return absl::InvalidArgumentError(
        "Janus-Pro generation resources require initialized Environment and "
        "lm::ModelResources.");
  }

  const ModelOptions cpu_options =
      MakeModelOptions(model_path, cache_dir, lm::Backend::CPU, num_threads,
                       /*force_fp32_on_gpu=*/false);
  const ModelOptions llm_options = MakeModelOptions(
      model_path, cache_dir, config.llm_backend.value_or(backend), num_threads,
      /*force_fp32_on_gpu=*/false, precisions.llm);
  const ModelOptions image_gen_options = MakeModelOptions(
      model_path, cache_dir, config.image_gen_backend.value_or(backend),
      num_threads, /*force_fp32_on_gpu=*/false, precisions.vq_decoder);

  if (!resources.HasCompiledModel("vq_image_embedder")) {
    ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
        *env, resolved_lm_resources, cpu_options,
        lm::proto::Any2AnyMetadata::TF_LITE_VQ_IMAGE_EMBEDDER,
        "vq_image_embedder", resources));
  }
  if (!resources.HasCompiledModel("gen_head")) {
    ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
        *env, resolved_lm_resources, cpu_options,
        lm::proto::Any2AnyMetadata::TF_LITE_GEN_HEAD, "gen_head", resources));
  }
  if (!resources.HasCompiledModel("vq_image_decoder")) {
    ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
        *env, resolved_lm_resources, image_gen_options,
        lm::proto::Any2AnyMetadata::TF_LITE_VQ_IMAGE_DECODER,
        "vq_image_decoder", resources));
  }
  if (!resources.HasLmRunner("uncond_llm_backbone")) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<LiteRtLmRunner> uncond_runner,
        CreateBackboneLmRunner(*env, llm_options,
                               std::move(resolved_lm_resources)));
    ABSL_RETURN_IF_ERROR(
        resources.AddLmRunner("uncond_llm_backbone", std::move(uncond_runner)));
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<JanusProResolvedGpuPrecisions>
ResolveJanusProGpuPrecisionsForTesting(const JanusProModelConfig& config) {
  return ResolveJanusProGpuPrecisions(config);
}

absl::StatusOr<ModelResources> CreateJanusProResources(
    const JanusProModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  ABSL_ASSIGN_OR_RETURN(const JanusProResolvedGpuPrecisions precisions,
                        ResolveJanusProGpuPrecisions(config));
  const Any2AnyResourceOptions base_options{
      .model_display_name = "Janus-Pro",
      .generate_audio = false,
      .vision_backend = config.vision_backend,
      .llm_backend = config.llm_backend,
      .force_fp32_on_gpu = config.force_fp32_on_gpu,
      .llm_gpu_precision = precisions.llm,
      .vision_gpu_precision = precisions.vision,
  };
  ABSL_ASSIGN_OR_RETURN(
      ModelResources resources,
      CreateAny2AnyResources(base_options, model_path, cache_dir, backend,
                             num_threads, std::move(env),
                             std::move(lm_resources)));
  if (config.generate_image) {
    ABSL_RETURN_IF_ERROR(EnsureJanusProGenerationResourcesWithPrecisions(
        config, precisions, model_path, cache_dir, backend, num_threads,
        resources));
  }
  return resources;
}

absl::Status EnsureJanusProGenerationResources(
    const JanusProModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ModelResources& resources) {
  ABSL_ASSIGN_OR_RETURN(const JanusProResolvedGpuPrecisions precisions,
                        ResolveJanusProGpuPrecisions(config));
  return EnsureJanusProGenerationResourcesWithPrecisions(
      config, precisions, model_path, cache_dir, backend, num_threads,
      resources);
}

absl::StatusOr<Stage<Output>* absl_nonnull> CreateJanusProComponents(
    const JanusProModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages) {
  if (resources == nullptr) {
    return absl::InvalidArgumentError("ModelResources must not be null.");
  }
  if (!resources->HasLmModelResources()) {
    return absl::FailedPreconditionError(
        "LmModelResources must be initialized for Janus-Pro.");
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> text_embedder_model,
                        resources->GetCompiledModel("text_embedder"));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<lm::Tokenizer> lm_tokenizer,
                        resources->GetLmModelResources()->GetTokenizer());
  std::shared_ptr<support::Tokenizer> tokenizer = std::move(lm_tokenizer);

  const bool has_vision_encoder = resources->HasCompiledModel("vision_encoder");
  auto fan_out = std::make_unique<Any2AnyInputFanOutStage>(
      input_source.get(), /*has_audio_encoder=*/false, has_vision_encoder);
  auto text_embedder_runner =
      std::make_shared<LiteRtRunnerImpl>(text_embedder_model.get());
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<JanusProTextStage> text_stage,
                        JanusProTextStage::Create(
                            &fan_out->TextQueue(), &fan_out->EndOfTurnQueue(),
                            &fan_out->EndOfInputQueue(), tokenizer,
                            text_embedder_runner, config));

  std::unique_ptr<JanusProImageStage> image_stage;
  if (has_vision_encoder) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vision_encoder_model,
                          resources->GetCompiledModel("vision_encoder"));
    ABSL_ASSIGN_OR_RETURN(
        image_stage,
        JanusProImageStage::Create(
            &fan_out->ImageQueue(),
            std::make_unique<LiteRtRunnerImpl>(vision_encoder_model.get()),
            config));
  }

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<JanusProFrontendStage> frontend,
      JanusProFrontendStage::Create(text_stage.get(), image_stage.get(),
                                    tokenizer, text_embedder_runner, config));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<LiteRtLmRunner> llm_runner,
                        resources->GetLmRunner("llm_backbone"));
  ABSL_RETURN_IF_ERROR(llm_runner->Reset());
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<LiteRtLmRunner> uncond_llm_runner,
      MaybeCreateUncondLlmRunner(*resources, config.generate_image));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LiteRtRunner> vq_image_embedder_runner,
      MaybeCreateSubmodelRunner(*resources, "vq_image_embedder",
                                config.generate_image));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LiteRtRunner> gen_head_runner,
      MaybeCreateSubmodelRunner(*resources, "gen_head", config.generate_image));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<JanusProLlmStage> llm,
      JanusProLlmStage::Create(frontend.get(), tokenizer, std::move(llm_runner),
                               std::move(uncond_llm_runner),
                               std::move(vq_image_embedder_runner),
                               std::move(gen_head_runner), config));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LiteRtRunner> vq_image_decoder_runner,
      MaybeCreateSubmodelRunner(*resources, "vq_image_decoder",
                                config.generate_image));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<JanusProImageGenStage> image_gen,
      JanusProImageGenStage::Create(llm.get(), config,
                                    std::move(vq_image_decoder_runner)));

  Stage<Output>* output_stage = image_gen.get();
  // The first stage must be `InputSource`.
  stages.push_back(std::move(input_source));
  stages.push_back(std::move(fan_out));
  stages.push_back(std::move(text_stage));
  if (image_stage != nullptr) {
    stages.push_back(std::move(image_stage));
  }
  stages.push_back(std::move(frontend));
  stages.push_back(std::move(llm));
  stages.push_back(std::move(image_gen));
  return output_stage;
}

}  // namespace litert::omni::any2any
