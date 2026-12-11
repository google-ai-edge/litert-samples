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

#include "models/omnigen/omnigen2/runner/omnigen2_factory.h"

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

#include "models/omnigen/omnigen2/runner/denoiser_stage.h"
#include "models/omnigen/omnigen2/runner/omnigen2_model_config.h"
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
#include "omni/base/litert_runner.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/text2image/io_types.h"
#include "omni/text2image/prompt_source.h"
#include "omni/text2image/text2image_math.h"
#include "omni/text2image/text_encoder_stage.h"
#include "omni/text2image/vae_decoder_stage.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::text2image::omnigen2 {
namespace {

constexpr std::array<lm::proto::Text2ImageMetadata::TfLiteModelType, 4>
    kStandardMainBlockTypes = {
        lm::proto::Text2ImageMetadata::
            TF_LITE_DIFFUSION_TRANSFORMER_SINGLE_BLOCK_0,
        lm::proto::Text2ImageMetadata::
            TF_LITE_DIFFUSION_TRANSFORMER_SINGLE_BLOCK_1,
        lm::proto::Text2ImageMetadata::
            TF_LITE_DIFFUSION_TRANSFORMER_SINGLE_BLOCK_2,
        lm::proto::Text2ImageMetadata::
            TF_LITE_DIFFUSION_TRANSFORMER_SINGLE_BLOCK_3,
    };

constexpr std::array<absl::string_view, 2> kExtraMainBlockSectionNames = {
    kSectionDitSingleBlock4,
    kSectionDitSingleBlock5,
};

absl::Status BuildDitRunnersAndIndices(
    const ModelResources& resources, OmniGen2DenoiserStage::Runners& runners,
    OmniGen2DenoiserStage::InputIndices& indices) {
  auto bind_runner =
      [&](absl::string_view key, std::unique_ptr<LiteRtRunner>& out_runner,
          std::initializer_list<std::pair<absl::string_view, size_t*>> args)
      -> absl::Status {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> model,
                          resources.GetCompiledModel(key));
    size_t pos = 0;
    for (const auto& [fallback, target] : args) {
      ABSL_ASSIGN_OR_RETURN(
          *target, ResolveSignatureArgInputIndex(*model, pos++, fallback));
    }
    out_runner = std::make_unique<LiteRtRunnerImpl>(model.get());
    return absl::OkStatus();
  };

  ABSL_RETURN_IF_ERROR(bind_runner("omnigen2_dit_cap_embedder",
                                   runners.cap_embedder,
                                   {{"cap_feats", &indices.cap_embedder.cap}}));
  ABSL_RETURN_IF_ERROR(bind_runner("omnigen2_dit_context_refiner",
                                   runners.context_refiner,
                                   {{"cap", &indices.context_refiner.cap},
                                    {"cos", &indices.context_refiner.cos},
                                    {"sin", &indices.context_refiner.sin},
                                    {"mask", &indices.context_refiner.mask}}));
  ABSL_RETURN_IF_ERROR(bind_runner(
      "omnigen2_dit_x_embedder", runners.x_embedder,
      {{"x", &indices.x_embedder.x}, {"t", &indices.x_embedder.t}}));
  ABSL_RETURN_IF_ERROR(bind_runner("omnigen2_dit_noise_refiner",
                                   runners.noise_refiner,
                                   {{"x", &indices.noise_refiner.x},
                                    {"cos", &indices.noise_refiner.cos},
                                    {"sin", &indices.noise_refiner.sin},
                                    {"temb", &indices.noise_refiner.temb}}));
  for (size_t i = 0; i < kNumMainBlockShards; ++i) {
    ABSL_RETURN_IF_ERROR(bind_runner(absl::StrCat("omnigen2_dit_main_", i),
                                     runners.main_blocks[i],
                                     {{"joint", &indices.main_blocks[i].joint},
                                      {"cos", &indices.main_blocks[i].cos},
                                      {"sin", &indices.main_blocks[i].sin},
                                      {"mask", &indices.main_blocks[i].mask},
                                      {"temb", &indices.main_blocks[i].temb}}));
  }
  return bind_runner("omnigen2_dit_final", runners.final_stage,
                     {{"joint", &indices.final_stage.joint},
                      {"temb", &indices.final_stage.temb}});
}

OmniGen2ResolvedGpuPrecisions ResolveOmniGen2GpuPrecisions(
    const OmniGen2ModelConfig& config) {
  return {
      .textenc = ResolveGpuPrecision(
          config.textenc_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp16),
      .dit = ResolveGpuPrecision(config.dit_gpu_precision, config.gpu_precision,
                                 config.force_fp32_on_gpu,
                                 GpuOptions::Precision::kFp32),
      .vae = ResolveGpuPrecision(config.vae_gpu_precision, config.gpu_precision,
                                 config.force_fp32_on_gpu,
                                 GpuOptions::Precision::kFp32),
  };
}

}  // namespace

OmniGen2ResolvedGpuPrecisions ResolveOmniGen2GpuPrecisionsForTesting(
    const OmniGen2ModelConfig& config) {
  return ResolveOmniGen2GpuPrecisions(config);
}

absl::StatusOr<ModelResources> CreateOmniGen2Resources(
    const OmniGen2ModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  ABSL_RETURN_IF_ERROR(ValidateOmniGen2ModelConfig(config));
  if (env == nullptr) {
    return absl::InvalidArgumentError("OmniGen2 Environment must not be null.");
  }

  ABSL_ASSIGN_OR_RETURN(lm_resources,
                        ResolveOrOpenLmResources(
                            model_path, std::move(lm_resources), "OmniGen2"));

  ModelResources resources(env);
  resources.SetLmModelResources(lm_resources);

  const OmniGen2ResolvedGpuPrecisions precisions =
      ResolveOmniGen2GpuPrecisions(config);

  const ModelOptions textenc_options = MakeModelOptions(
      model_path, cache_dir, config.textenc_backend.value_or(backend),
      num_threads, /*force_fp32_on_gpu=*/false, precisions.textenc);
  const ModelOptions dit_options = MakeModelOptions(
      model_path, cache_dir, config.dit_backend.value_or(backend), num_threads,
      /*force_fp32_on_gpu=*/false, precisions.dit);
  const ModelOptions vae_options = MakeModelOptions(
      model_path, cache_dir, config.vae_backend.value_or(backend), num_threads,
      /*force_fp32_on_gpu=*/false, precisions.vae);

  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, lm_resources, textenc_options,
      lm::proto::Text2ImageMetadata::TF_LITE_TEXT_ENCODER, "omnigen2_textenc",
      resources));
  for (const auto& [section, key] : {
           std::pair{kSectionDitCapEmbedder, "omnigen2_dit_cap_embedder"},
           std::pair{kSectionDitContextRefiner, "omnigen2_dit_context_refiner"},
           std::pair{kSectionDitXEmbedder, "omnigen2_dit_x_embedder"},
           std::pair{kSectionDitNoiseRefiner, "omnigen2_dit_noise_refiner"},
       }) {
    ABSL_RETURN_IF_ERROR(CompileAndRegisterGenericBinarySection(
        *env, lm_resources, dit_options, section, key, resources));
  }
  ABSL_RETURN_IF_ERROR(CompileIndexedTfLiteSections<
                       lm::proto::Text2ImageMetadata::TfLiteModelType>(
      *env, lm_resources, dit_options, kStandardMainBlockTypes,
      "omnigen2_dit_main_", resources));
  for (size_t i = 0; i < kExtraMainBlockSectionNames.size(); ++i) {
    ABSL_RETURN_IF_ERROR(CompileAndRegisterGenericBinarySection(
        *env, lm_resources, dit_options, kExtraMainBlockSectionNames[i],
        absl::StrCat("omnigen2_dit_main_", kStandardMainBlockTypes.size() + i),
        resources));
  }
  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, lm_resources, dit_options,
      lm::proto::Text2ImageMetadata::TF_LITE_DIFFUSION_TRANSFORMER_FINAL,
      "omnigen2_dit_final", resources));
  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, lm_resources, vae_options,
      lm::proto::Text2ImageMetadata::TF_LITE_IMAGE_DECODER, "omnigen2_vae",
      resources));

  return resources;
}

absl::StatusOr<std::unique_ptr<VaeDecoderStage>> CreateOmniGen2VaeDecoderStage(
    Stage<DenoisedLatents>* absl_nonnull denoiser,
    const OmniGen2ModelConfig& config,
    std::unique_ptr<LiteRtRunner> absl_nonnull runner) {
  ABSL_RETURN_IF_ERROR(ValidateOmniGen2ModelConfig(config));
  const int latent_dim = config.img_size / 8;
  const size_t expected_latent_elements =
      static_cast<size_t>(config.in_channels) *
      static_cast<size_t>(latent_dim) * static_cast<size_t>(latent_dim);
  VaeDecoderStage::Config vae_config{
      .image_width = config.img_size,
      .image_height = config.img_size,
      .expected_latent_elements = expected_latent_elements,
      .stage_name = "OmniGen2VaeDecoderStage",
  };
  return VaeDecoderStage::Create(
      denoiser, std::move(vae_config), std::move(runner),
      [in_channels = config.in_channels, latent_dim,
       patch_size = config.patch_size,
       vae_scaling_factor = config.vae_scaling_factor,
       vae_shift_factor =
           config.vae_shift_factor](const DenoisedLatents& denoised)
          -> absl::StatusOr<std::vector<float>> {
        return UnpackPatchLatents(denoised.packed_latents, in_channels,
                                  latent_dim, latent_dim, patch_size,
                                  vae_scaling_factor, vae_shift_factor);
      });
}

absl::StatusOr<Stage<Output>* absl_nonnull> CreateOmniGen2Components(
    const OmniGen2ModelConfig& config,
    std::unique_ptr<PromptSource> absl_nonnull prompt_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages) {
  ABSL_RETURN_IF_ERROR(ValidateOmniGen2ModelConfig(config));
  if (prompt_source == nullptr) {
    return absl::InvalidArgumentError(
        "OmniGen2 prompt_source must not be null.");
  }
  if (resources == nullptr || !resources->HasLmModelResources()) {
    return absl::InvalidArgumentError(
        "OmniGen2 requires a .litertlm model container in ModelResources.");
  }

  auto lm_resources = resources->GetLmModelResources();
  auto tok = lm_resources->GetTokenizer();
  if (!tok.ok()) {
    tok = lm_resources->GetTokenizer(
        lm::proto::Text2ImageMetadata::TF_LITE_TEXT_ENCODER);
  }
  if (!tok.ok()) {
    return tok.status();
  }
  std::unique_ptr<support::Tokenizer> tokenizer = *std::move(tok);

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> textenc_model,
                        resources->GetCompiledModel("omnigen2_textenc"));
  TextEncoderStage::Config textenc_config;
  textenc_config.seq_len = config.seq_len;
  textenc_config.pad_token_id = ResolveOmniGen2PadTokenId(tokenizer.get());
  textenc_config.prompt_prefix = "user\n";
  textenc_config.prefix_token_ids =
      ResolveOmniGen2PrefixTokenIds(tokenizer.get());
  textenc_config.suffix_token_ids =
      ResolveOmniGen2SuffixTokenIds(tokenizer.get());
  textenc_config.encode_negative_prompt = config.text_guidance_scale > 1.0f;
  ABSL_ASSIGN_OR_RETURN(
      textenc_config.input_indices.input_ids,
      ResolveSignatureArgInputIndex(*textenc_model, 0, "input_ids"));
  ABSL_ASSIGN_OR_RETURN(
      textenc_config.input_indices.attention_mask,
      ResolveSignatureArgInputIndex(*textenc_model, 1, "attention_mask"));

  ABSL_ASSIGN_OR_RETURN(
      auto text_encoder,
      TextEncoderStage::Create(
          prompt_source.get(), std::move(tokenizer),
          std::make_unique<LiteRtRunnerImpl>(textenc_model.get()),
          textenc_config));

  OmniGen2DenoiserStage::Runners dit_runners;
  OmniGen2DenoiserStage::InputIndices dit_indices;
  ABSL_RETURN_IF_ERROR(
      BuildDitRunnersAndIndices(*resources, dit_runners, dit_indices));

  ABSL_ASSIGN_OR_RETURN(
      auto denoiser,
      OmniGen2DenoiserStage::Create(text_encoder.get(), config,
                                    std::move(dit_runners), dit_indices));

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vae_model,
                        resources->GetCompiledModel("omnigen2_vae"));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<VaeDecoderStage> vae_decoder,
      CreateOmniGen2VaeDecoderStage(
          denoiser.get(), config,
          std::make_unique<LiteRtRunnerImpl>(vae_model.get())));

  Stage<Output>* output_stage = vae_decoder.get();
  stages.push_back(std::move(prompt_source));
  stages.push_back(std::move(text_encoder));
  stages.push_back(std::move(denoiser));
  stages.push_back(std::move(vae_decoder));
  return output_stage;
}

}  // namespace litert::omni::text2image::omnigen2
