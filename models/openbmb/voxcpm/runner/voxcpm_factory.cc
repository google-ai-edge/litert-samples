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

#include "models/openbmb/voxcpm/runner/voxcpm_factory.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/openbmb/voxcpm/runner/audio_vae_decoder_stage.h"
#include "models/openbmb/voxcpm/runner/latent_generator_stage.h"
#include "models/openbmb/voxcpm/runner/text_frontend_stage.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/text2speech/stream_text_source.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/text2speech_metadata.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::tts::voxcpm {
namespace {

absl::Status ResolveTslmIndices(
    const CompiledModel& model, absl::string_view signature_key,
    LatentGeneratorStage::TslmInputIndices& in_indices,
    LatentGeneratorStage::TslmOutputIndices& out_indices) {
  return ResolveSignatureTensorIndices(
      model, signature_key,
      {
          {"tslm.inputs_embeds", {"inputs_embeds"}, &in_indices.inputs_embeds},
          {"tslm.position", {"positions", "position"}, &in_indices.position},
          {"tslm.apply_fsq", {"apply_fsq"}, &in_indices.apply_fsq},
          {"tslm.k_cache", {"k_cache"}, &in_indices.k_cache},
          {"tslm.v_cache", {"v_cache"}, &in_indices.v_cache},
      },
      {
          {"tslm.lm_hidden", {"lm_hidden"}, &out_indices.lm_hidden},
          {"tslm.dit_cond", {"dit_cond"}, &out_indices.dit_cond},
          {"tslm.stop_logits", {"stop_logits"}, &out_indices.stop_logits},
          {"tslm.k_cache_out", {"k_cache_out"}, &out_indices.k_cache_out},
          {"tslm.v_cache_out", {"v_cache_out"}, &out_indices.v_cache_out},
      });
}

absl::Status ResolveRalmIndices(
    const CompiledModel& model, absl::string_view signature_key,
    LatentGeneratorStage::RalmInputIndices& in_indices,
    LatentGeneratorStage::RalmOutputIndices& out_indices) {
  return ResolveSignatureTensorIndices(
      model, signature_key,
      {
          {"ralm.inputs_embeds", {"inputs_embeds"}, &in_indices.inputs_embeds},
          {"ralm.position", {"positions", "position"}, &in_indices.position},
          {"ralm.k_cache", {"k_cache"}, &in_indices.k_cache},
          {"ralm.v_cache", {"v_cache"}, &in_indices.v_cache},
      },
      {
          {"ralm.dit_cond", {"dit_cond"}, &out_indices.dit_cond},
          {"ralm.k_cache_out", {"k_cache_out"}, &out_indices.k_cache_out},
          {"ralm.v_cache_out", {"v_cache_out"}, &out_indices.v_cache_out},
      });
}

absl::Status ResolveLocDitIndices(
    const CompiledModel& model,
    LatentGeneratorStage::LocDitInputIndices& in_indices) {
  return ResolveSignatureTensorIndices(
      model, /*signature_key=*/"",
      {
          {"loc_dit.x", {"x"}, &in_indices.x},
          {"loc_dit.mu", {"mu"}, &in_indices.mu},
          {"loc_dit.t", {"t"}, &in_indices.t},
          {"loc_dit.cond", {"cond"}, &in_indices.cond},
      });
}

absl::Status ResolveLatentSignaturesAndIndices(
    const CompiledModel& tslm_model, const CompiledModel& ralm_model,
    const CompiledModel& loc_dit_model,
    LatentGeneratorStage::Signatures& signatures,
    LatentGeneratorStage::TensorIndices& indices) {
  signatures.tslm_decode = HasSignature(tslm_model, kSignatureDecode)
                               ? std::string(kSignatureDecode)
                               : "";
  signatures.tslm_prefill = HasSignature(tslm_model, kSignaturePrefill)
                                ? std::string(kSignaturePrefill)
                                : "";
  signatures.ralm_decode = HasSignature(ralm_model, kSignatureDecode)
                               ? std::string(kSignatureDecode)
                               : "";
  signatures.ralm_prefill = HasSignature(ralm_model, kSignaturePrefill)
                                ? std::string(kSignaturePrefill)
                                : "";

  ABSL_RETURN_IF_ERROR(ResolveTslmIndices(tslm_model, signatures.tslm_decode,
                                          indices.tslm_decode_in,
                                          indices.tslm_decode_out));
  if (!signatures.tslm_prefill.empty()) {
    ABSL_RETURN_IF_ERROR(ResolveTslmIndices(tslm_model, signatures.tslm_prefill,
                                            indices.tslm_prefill_in,
                                            indices.tslm_prefill_out));
  }
  ABSL_RETURN_IF_ERROR(ResolveRalmIndices(ralm_model, signatures.ralm_decode,
                                          indices.ralm_decode_in,
                                          indices.ralm_decode_out));
  if (!signatures.ralm_prefill.empty()) {
    ABSL_RETURN_IF_ERROR(ResolveRalmIndices(ralm_model, signatures.ralm_prefill,
                                            indices.ralm_prefill_in,
                                            indices.ralm_prefill_out));
  }
  return ResolveLocDitIndices(loc_dit_model, indices.loc_dit_in);
}

absl::StatusOr<std::unique_ptr<support::Tokenizer>> ResolveVoxCpmTokenizer(
    lm::ModelResources& lm_resources) {
  absl::StatusOr<std::unique_ptr<support::Tokenizer>> tokenizer =
      lm_resources.GetTokenizer();
  if (!tokenizer.ok()) {
    return lm_resources.GetTokenizer(
        lm::proto::Text2SpeechMetadata::TF_LITE_TEXT_EMBEDDING);
  }
  return tokenizer;
}

VoxCpmResolvedGpuPrecisions ResolveVoxCpmGpuPrecisions(
    const VoxCpmModelConfig& config) {
  return {
      .tslm = ResolveGpuPrecision(
          config.tslm_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
      .ralm = ResolveGpuPrecision(
          config.ralm_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
      .loc_enc = ResolveGpuPrecision(
          config.loc_enc_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp16),
      .loc_dit = ResolveGpuPrecision(
          config.loc_dit_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp16),
  };
}

}  // namespace

VoxCpmResolvedGpuPrecisions ResolveVoxCpmGpuPrecisionsForTesting(
    const VoxCpmModelConfig& config) {
  return ResolveVoxCpmGpuPrecisions(config);
}

absl::StatusOr<ModelResources> CreateVoxCpmResources(
    const VoxCpmModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  ABSL_RETURN_IF_ERROR(ValidateVoxCpmModelConfig(config));
  if (env == nullptr) {
    return absl::InvalidArgumentError("VoxCPM Environment must not be null.");
  }

  ABSL_ASSIGN_OR_RETURN(
      lm_resources,
      ResolveOrOpenLmResources(model_path, std::move(lm_resources), "VoxCPM"));

  ModelResources resources(env);
  resources.SetLmModelResources(lm_resources);

  const VoxCpmResolvedGpuPrecisions precisions =
      ResolveVoxCpmGpuPrecisions(config);

  const ModelOptions cpu_options =
      MakeModelOptions(model_path, cache_dir, lm::Backend::CPU, num_threads,
                       /*force_fp32_on_gpu=*/false);
  const ModelOptions tslm_options = MakeModelOptions(
      model_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.tslm);
  const ModelOptions ralm_options = MakeModelOptions(
      model_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.ralm);
  const ModelOptions loc_enc_options = MakeModelOptions(
      model_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.loc_enc);
  const ModelOptions loc_dit_options = MakeModelOptions(
      model_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.loc_dit);

  // `text_embedder` (table lookup) and `audio_vae_decoder` (long 1D causal
  // convs exceeding mobile OpenCL 16,384 texture width limits) always compile
  // on CPU.
  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, lm_resources, cpu_options,
      lm::proto::Text2SpeechMetadata::TF_LITE_TEXT_EMBEDDING,
      kResourceTextEmbedder, resources));
  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, lm_resources, tslm_options,
      lm::proto::Text2SpeechMetadata::TF_LITE_TALKER, kResourceTslm,
      resources));
  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, lm_resources, ralm_options,
      lm::proto::Text2SpeechMetadata::TF_LITE_MTP_DRAFTER, kResourceRalm,
      resources));
  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, lm_resources, loc_enc_options,
      lm::proto::Text2SpeechMetadata::TF_LITE_CODEC_EMBEDDING, kResourceLocEnc,
      resources));
  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, lm_resources, loc_dit_options,
      lm::proto::Text2SpeechMetadata::TF_LITE_ACOUSTIC, kResourceLocDit,
      resources));
  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, lm_resources, cpu_options,
      lm::proto::Text2SpeechMetadata::TF_LITE_VOCODER, kResourceAudioVaeDecoder,
      resources));

  return resources;
}

absl::StatusOr<Stage<Output>* absl_nonnull> CreateVoxCpmComponents(
    const VoxCpmModelConfig& config,
    std::unique_ptr<StreamTextSource> absl_nonnull text_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages) {
  ABSL_RETURN_IF_ERROR(ValidateVoxCpmModelConfig(config));
  if (text_source == nullptr) {
    return absl::InvalidArgumentError("VoxCPM text_source must not be null.");
  }
  if (resources == nullptr || !resources->HasLmModelResources()) {
    return absl::InvalidArgumentError(
        "VoxCPM requires a .litertlm model container in ModelResources.");
  }

  std::shared_ptr<lm::ModelResources> lm_resources =
      resources->GetLmModelResources();
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<support::Tokenizer> tokenizer,
                        ResolveVoxCpmTokenizer(*lm_resources));

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> text_embedder_model,
                        resources->GetCompiledModel(kResourceTextEmbedder));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> tslm_model,
                        resources->GetCompiledModel(kResourceTslm));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> ralm_model,
                        resources->GetCompiledModel(kResourceRalm));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> loc_enc_model,
                        resources->GetCompiledModel(kResourceLocEnc));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> loc_dit_model,
                        resources->GetCompiledModel(kResourceLocDit));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vae_model,
                        resources->GetCompiledModel(kResourceAudioVaeDecoder));

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<TextFrontendStage> text_frontend,
      TextFrontendStage::Create(
          text_source.get(), std::move(tokenizer),
          std::make_unique<LiteRtRunnerImpl>(text_embedder_model.get()),
          config));

  LatentGeneratorStage::Signatures latent_signatures;
  LatentGeneratorStage::TensorIndices latent_indices;
  ABSL_RETURN_IF_ERROR(ResolveLatentSignaturesAndIndices(
      *tslm_model, *ralm_model, *loc_dit_model, latent_signatures,
      latent_indices));

  LatentGeneratorStage::Runners latent_runners{
      .tslm = std::make_unique<LiteRtRunnerImpl>(tslm_model.get()),
      .ralm = std::make_unique<LiteRtRunnerImpl>(ralm_model.get()),
      .loc_enc = std::make_unique<LiteRtRunnerImpl>(loc_enc_model.get()),
      .loc_dit = std::make_unique<LiteRtRunnerImpl>(loc_dit_model.get()),
  };
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LatentGeneratorStage> latent_generator,
      LatentGeneratorStage::Create(
          text_frontend.get(), config, std::move(latent_runners),
          std::move(latent_signatures), latent_indices));

  AudioVaeDecoderStage::Config vae_config;
  vae_config.model_config = config;
  vae_config.chunk_signature = HasSignature(*vae_model, kSignatureVaeChunk)
                                   ? std::string(kSignatureVaeChunk)
                                   : "";
  if (HasSignature(*vae_model, kSignatureVaeShort)) {
    vae_config.short_signature = std::string(kSignatureVaeShort);
  }
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<AudioVaeDecoderStage> vae_decoder,
      AudioVaeDecoderStage::Create(
          latent_generator.get(), std::move(vae_config),
          std::make_unique<LiteRtRunnerImpl>(vae_model.get())));

  Stage<Output>* output_stage = vae_decoder.get();
  stages.push_back(std::move(text_source));
  stages.push_back(std::move(text_frontend));
  stages.push_back(std::move(latent_generator));
  stages.push_back(std::move(vae_decoder));
  return output_stage;
}

}  // namespace litert::omni::tts::voxcpm
