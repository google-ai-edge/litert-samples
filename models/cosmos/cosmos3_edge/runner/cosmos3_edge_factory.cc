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

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_factory.h"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_text_embedder.h"
#include "models/cosmos/cosmos3_edge/runner/fan_out_stage.h"
#include "models/cosmos/cosmos3_edge/runner/frontend_stage.h"
#include "models/cosmos/cosmos3_edge/runner/gen_denoiser_stage.h"
#include "models/cosmos/cosmos3_edge/runner/image_stage.h"
#include "models/cosmos/cosmos3_edge/runner/text_stage.h"
#include "models/cosmos/cosmos3_edge/runner/und_llm_stage.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/any2any/any2any_resources.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/text2image/io_types.h"
#include "omni/text2image/text2image_math.h"
#include "omni/text2image/vae_decoder_stage.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {
namespace {

absl::Status CompileAndRegisterSection(
    Environment& env, lm::ModelResources& lm_resources,
    lm::proto::Any2AnyMetadata::TfLiteModelType section_type,
    const ModelOptions& options, absl::string_view resource_key,
    ModelResources& resources, bool required) {
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> compiled,
                        TryCompileSection(env, lm_resources, section_type,
                                          resource_key, options, required));
  if (compiled == nullptr) return absl::OkStatus();
  return resources.AddCompiledModel(resource_key, std::move(compiled));
}

absl::StatusOr<std::unique_ptr<text2image::VaeDecoderStage>>
CreateModeBVaeDecoderStage(Cosmos3EdgeGenDenoiserStage* absl_nonnull denoiser,
                           ModelResources& resources,
                           const Cosmos3EdgeModelConfig& config) {
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<CompiledModel> vae_model,
      resources.GetCompiledModel(cosmos3_edge::kSectionVaeDecoder));
  const int latent_size = config.gen_latent_size();
  const size_t expected_latent_elems =
      static_cast<size_t>(config.latent_channels) *
      static_cast<size_t>(latent_size) * static_cast<size_t>(latent_size);
  text2image::VaeDecoderStage::Config vae_cfg{
      .image_width = config.gen_image_size,
      .image_height = config.gen_image_size,
      .expected_latent_elements = expected_latent_elems,
      .stage_name = "Cosmos3EdgeVaeDecoderStage",
  };
  return text2image::VaeDecoderStage::Create(
      denoiser, std::move(vae_cfg),
      std::make_unique<LiteRtRunnerImpl>(vae_model.get()),
      [config](const text2image::DenoisedLatents& denoised)
          -> absl::StatusOr<std::vector<float>> {
        const int lat = config.gen_latent_size();
        return text2image::UnpackPatchLatents(
            denoised.packed_latents, config.latent_channels, lat, lat,
            config.latent_patch_size, config.vae_latents_mean,
            config.vae_latents_std);
      });
}

absl::StatusOr<std::unique_ptr<Cosmos3EdgeImageStage>> CreateOptionalImageStage(
    Cosmos3EdgeInputFanOutStage& fan_out, ModelResources& resources,
    const Cosmos3EdgeModelConfig& config) {
  if (config.generate_image || !resources.HasCompiledModel("vision_encoder")) {
    return nullptr;
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vis_model,
                        resources.GetCompiledModel("vision_encoder"));
  return Cosmos3EdgeImageStage::Create(
      fan_out.image_queue(),
      std::make_unique<LiteRtRunnerImpl>(vis_model.get()), config);
}

absl::StatusOr<Stage<Output>* absl_nonnull> AppendModeBTailStages(
    Cosmos3EdgeUndLlmStage* absl_nonnull und_llm, ModelResources& resources,
    const Cosmos3EdgeModelConfig& config,
    std::vector<std::unique_ptr<internal::StageBase>>& stages) {
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<CompiledModel> gen_dit_model,
      resources.GetCompiledModel(cosmos3_edge::kSectionGenDit));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Cosmos3EdgeGenDenoiserStage> gen_denoiser,
      Cosmos3EdgeGenDenoiserStage::Create(und_llm->gen_conditioning_output(),
                                          std::move(gen_dit_model), config));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<text2image::VaeDecoderStage> vae_decoder,
      CreateModeBVaeDecoderStage(gen_denoiser.get(), resources, config));
  Stage<Output>* output_stage = vae_decoder.get();
  stages.push_back(std::move(gen_denoiser));
  stages.push_back(std::move(vae_decoder));
  return output_stage;
}

Cosmos3EdgeResolvedGpuPrecisions ResolveCosmos3EdgeGpuPrecisions(
    const Cosmos3EdgeModelConfig& config) {
  return {
      .vision = ResolveGpuPrecision(
          config.vision_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp16),
      .llm = ResolveGpuPrecision(config.llm_gpu_precision, config.gpu_precision,
                                 config.force_fp32_on_gpu,
                                 GpuOptions::Precision::kFp16),
      .dit = ResolveGpuPrecision(config.dit_gpu_precision, config.gpu_precision,
                                 config.force_fp32_on_gpu,
                                 GpuOptions::Precision::kFp16),
      .vae = ResolveGpuPrecision(config.vae_gpu_precision, config.gpu_precision,
                                 config.force_fp32_on_gpu,
                                 GpuOptions::Precision::kFp16),
  };
}

}  // namespace

Cosmos3EdgeResolvedGpuPrecisions ResolveCosmos3EdgeGpuPrecisionsForTesting(
    const Cosmos3EdgeModelConfig& config) {
  return ResolveCosmos3EdgeGpuPrecisions(config);
}

absl::StatusOr<ModelResources> CreateCosmos3EdgeResources(
    const Cosmos3EdgeModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  ABSL_RETURN_IF_ERROR(ValidateCosmos3EdgeModelConfig(config));
  if (env == nullptr) {
    return absl::InvalidArgumentError(
        "Cosmos3-Edge Environment must not be null.");
  }
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<lm::ModelResources> resolved_lm_resources,
      ResolveOrOpenLmResources(model_path, std::move(lm_resources),
                               "Cosmos3-Edge"));

  ModelResources resources(env);
  resources.SetLmModelResources(resolved_lm_resources);

  const Cosmos3EdgeResolvedGpuPrecisions precisions =
      ResolveCosmos3EdgeGpuPrecisions(config);

  const ModelOptions cpu_options =
      MakeModelOptions(model_path, cache_dir, lm::Backend::CPU, num_threads,
                       /*force_fp32_on_gpu=*/false);
  const ModelOptions vision_options = MakeModelOptions(
      model_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.vision);
  const ModelOptions llm_options = MakeModelOptions(
      model_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.llm);

  ABSL_RETURN_IF_ERROR(CompileAndRegisterSection(
      *env, *resolved_lm_resources,
      lm::proto::Any2AnyMetadata::TF_LITE_TEXT_EMBEDDER, cpu_options,
      "text_embedder", resources, /*required=*/true));
  ABSL_RETURN_IF_ERROR(CompileAndRegisterSection(
      *env, *resolved_lm_resources,
      lm::proto::Any2AnyMetadata::TF_LITE_VISION_ENCODER, vision_options,
      "vision_encoder", resources, /*required=*/false));
  ABSL_RETURN_IF_ERROR(CompileAndRegisterSection(
      *env, *resolved_lm_resources,
      lm::proto::Any2AnyMetadata::TF_LITE_LLM_BACKBONE, llm_options,
      "llm_backbone", resources, /*required=*/true));
  if (config.generate_image) {
    ABSL_RETURN_IF_ERROR(EnsureCosmos3EdgeGenerationResources(
        config, model_path, cache_dir, backend, num_threads, resources));
  }
  return resources;
}

absl::Status EnsureCosmos3EdgeGenerationResources(
    const Cosmos3EdgeModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    ModelResources& resources) {
  std::shared_ptr<Environment> env = resources.environment();
  std::shared_ptr<lm::ModelResources> lm_resources =
      resources.GetLmModelResources();
  if (env == nullptr || lm_resources == nullptr) {
    return absl::InvalidArgumentError(
        "Cosmos3-Edge generation resources require initialized Environment "
        "and lm::ModelResources.");
  }
  const Cosmos3EdgeResolvedGpuPrecisions precisions =
      ResolveCosmos3EdgeGpuPrecisions(config);
  const ModelOptions dit_options = MakeModelOptions(
      model_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.dit);
  const ModelOptions vae_options = MakeModelOptions(
      model_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.vae);
  if (!resources.HasCompiledModel(cosmos3_edge::kSectionGenDit)) {
    ABSL_RETURN_IF_ERROR(CompileAndRegisterGenericBinarySection(
        *env, lm_resources, dit_options, cosmos3_edge::kSectionGenDit,
        cosmos3_edge::kSectionGenDit, resources));
  }
  if (!resources.HasCompiledModel(cosmos3_edge::kSectionVaeDecoder)) {
    ABSL_RETURN_IF_ERROR(CompileAndRegisterGenericBinarySection(
        *env, lm_resources, vae_options, cosmos3_edge::kSectionVaeDecoder,
        cosmos3_edge::kSectionVaeDecoder, resources));
  }
  return absl::OkStatus();
}

absl::StatusOr<Stage<Output>* absl_nonnull> CreateCosmos3EdgeComponents(
    const Cosmos3EdgeModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages) {
  ABSL_RETURN_IF_ERROR(ValidateCosmos3EdgeModelConfig(config));
  if (input_source == nullptr || resources == nullptr ||
      !resources->HasLmModelResources()) {
    return absl::InvalidArgumentError(
        "Cosmos3-Edge requires non-null input_source and initialized "
        "ModelResources.");
  }

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> text_embedder_model,
                        resources->GetCompiledModel("text_embedder"));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> llm_backbone_model,
                        resources->GetCompiledModel("llm_backbone"));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<lm::Tokenizer> lm_tokenizer,
                        resources->GetLmModelResources()->GetTokenizer());
  std::shared_ptr<support::Tokenizer> tokenizer = std::move(lm_tokenizer);
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<Cosmos3EdgeTextEmbedder> text_embedder,
      Cosmos3EdgeTextEmbedder::Create(
          std::make_shared<LiteRtRunnerImpl>(text_embedder_model.get()),
          Cosmos3EdgeTextEmbedder::Options{
              .hidden_size = config.hidden_size,
              .vocab_size = config.vocab_size,
          }));

  const bool has_vision = resources->HasCompiledModel("vision_encoder");
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Cosmos3EdgeInputFanOutStage> fan_out,
                        Cosmos3EdgeInputFanOutStage::Create(
                            input_source.get(), has_vision, config));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Cosmos3EdgeTextStage> text_stage,
      Cosmos3EdgeTextStage::Create(
          fan_out->text_queue(), fan_out->image_gen_metadata_queue(),
          fan_out->end_of_turn_queue(), fan_out->end_of_input_queue(),
          tokenizer, text_embedder, config));

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Cosmos3EdgeImageStage> image_stage,
                        CreateOptionalImageStage(*fan_out, *resources, config));

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Cosmos3EdgeFrontendStage> frontend,
      Cosmos3EdgeFrontendStage::Create(text_stage.get(), image_stage.get(),
                                       tokenizer, text_embedder, config));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Cosmos3EdgeUndLlmStage> und_llm,
                        Cosmos3EdgeUndLlmStage::Create(
                            frontend.get(), tokenizer,
                            config.generate_image ? nullptr : text_embedder,
                            std::move(llm_backbone_model), config));

  Cosmos3EdgeUndLlmStage* und_llm_ptr = und_llm.get();
  stages.push_back(std::move(input_source));
  stages.push_back(std::move(fan_out));
  stages.push_back(std::move(text_stage));
  if (image_stage != nullptr) {
    stages.push_back(std::move(image_stage));
  }
  stages.push_back(std::move(frontend));
  stages.push_back(std::move(und_llm));

  if (config.generate_image) {
    return AppendModeBTailStages(und_llm_ptr, *resources, config, stages);
  }
  return und_llm_ptr;
}

}  // namespace litert::omni::any2any
