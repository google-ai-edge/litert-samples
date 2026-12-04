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

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_factory.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming.pb.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/rnnt_decoder_stage.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/streaming_conformer_stage.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/streaming_detokenizer_stage.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/streaming_mel_frontend_stage.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/base/custom_model_utils.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_engine.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::asr {
namespace {

void ApplyFrontendProtoFields(const lm::proto::Nemotron35AsrStreaming& proto,
                              Nemotron35AsrStreamingModelConfig& config) {
  if (proto.has_sample_rate_hz()) {
    config.sample_rate_hz = proto.sample_rate_hz();
  }
  if (proto.has_num_mel_bins()) {
    config.num_mel_bins = proto.num_mel_bins();
  }
  if (proto.has_win_length()) {
    config.win_length = proto.win_length();
  }
  if (proto.has_hop_length()) {
    config.hop_length = proto.hop_length();
  }
  if (proto.has_n_fft()) {
    config.n_fft = proto.n_fft();
  }
  if (proto.has_preemphasis()) {
    config.preemphasis = proto.preemphasis();
  }
  if (proto.has_log_zero_guard()) {
    config.log_zero_guard = proto.log_zero_guard();
  }
}

void ApplyEncoderAndPromptProtoFields(
    const lm::proto::Nemotron35AsrStreaming& proto,
    Nemotron35AsrStreamingModelConfig& config) {
  if (proto.has_subsampling_factor()) {
    config.subsampling_factor = proto.subsampling_factor();
  }
  if (proto.has_left_context_frames()) {
    config.left_context_frames = proto.left_context_frames();
  }
  if (proto.has_num_lookahead_tokens()) {
    config.num_lookahead_tokens = proto.num_lookahead_tokens();
  }
  if (proto.has_num_prompts()) {
    config.num_prompts = proto.num_prompts();
  }
  if (proto.has_default_prompt_id()) {
    config.default_prompt_id = proto.default_prompt_id();
  }
  if (!proto.prompt_dictionary().empty()) {
    config.prompt_dictionary.clear();
    config.prompt_dictionary.reserve(proto.prompt_dictionary().size());
    for (const auto& [lang, id] : proto.prompt_dictionary()) {
      config.prompt_dictionary.emplace(lang, id);
    }
  }
}

void ApplyDecoderProtoFields(const lm::proto::Nemotron35AsrStreaming& proto,
                             Nemotron35AsrStreamingModelConfig& config) {
  if (proto.has_decoder_hidden_size()) {
    config.decoder_hidden_size = proto.decoder_hidden_size();
  }
  if (proto.has_vocab_size()) {
    config.vocab_size = proto.vocab_size();
  }
  if (proto.has_blank_token_id()) {
    config.blank_token_id = proto.blank_token_id();
  }
  if (proto.has_max_symbols_per_step()) {
    config.max_symbols_per_step = proto.max_symbols_per_step();
  }
  if (proto.has_skip_special_tokens()) {
    config.skip_special_tokens = proto.skip_special_tokens();
  }
}

absl::StatusOr<std::unique_ptr<CompiledModel>> CompileEncoderModel(
    const OmniEngine::Settings& settings, Environment& env,
    ::litert::Options& encoder_options,
    lm::ModelResources* absl_nonnull lm_resources) {
  ABSL_RETURN_IF_ERROR(SetSelectedSignatures(encoder_options, {kSigEncode}));
  if (settings.backend == OmniEngine::Settings::Backend::kGpu) {
    LITERT_ASSIGN_OR_RETURN(auto& gpu_options,
                            encoder_options.GetOptions<::litert::GpuOptions>());
    constexpr absl::string_view kGpuBufferPatterns[] = {
        kEncodeInCacheK,     kEncodeInCacheV,     kEncodeInCacheConv,
        kEncodeInSubCache0,  kEncodeInSubCache1,  kEncodeInSubCache2,
        kEncodeOutEncOut,    kEncodeOutCacheK,    kEncodeOutCacheV,
        kEncodeOutCacheConv, kEncodeOutSubCache0, kEncodeOutSubCache1,
        kEncodeOutSubCache2,
    };
    for (absl::string_view pattern : kGpuBufferPatterns) {
      const std::string pattern_str(pattern);
      gpu_options.AddExternalTensorPattern(pattern_str.c_str());
      gpu_options.AddBufferStorageTensorPattern(pattern_str.c_str());
    }
  }
  return CreateCompiledModel(
      settings, env, encoder_options, lm_resources,
      lm::proto::Speech2TextMetadata::TF_LITE_ENCODER_DECODER);
}

// Compiles the autoregressive single-step RNN-T decoder signatures (`"predict"`
// and `"joint"`), forcing CPU execution on CPU/GPU engines to avoid per-step
// GPU dispatch overhead on `T=1` LSTM/joint loops while preserving NPU support.
absl::StatusOr<std::unique_ptr<CompiledModel>> CompileDecoderModel(
    absl::string_view model_name, const OmniEngine::Settings& settings,
    Environment& env, lm::ModelResources* absl_nonnull lm_resources) {
  const std::string decoder_cache_name = absl::StrCat(model_name, "_decoder");
  if (settings.backend == OmniEngine::Settings::Backend::kNpu) {
    ModelOptions dec_opts = ToLmModelOptions(settings);
    ABSL_ASSIGN_OR_RETURN(Options npu_dec_options,
                          CreateCompilationOptions(dec_opts, decoder_cache_name,
                                                   settings.model_path));
    ABSL_RETURN_IF_ERROR(
        SetSelectedSignatures(npu_dec_options, {kSigPredict, kSigJoint}));
    return CreateCompiledModel(
        settings, env, npu_dec_options, lm_resources,
        lm::proto::Speech2TextMetadata::TF_LITE_ENCODER_DECODER);
  }
  return CreateCpuSubmodelCompiledModel(
      decoder_cache_name, settings, env, lm_resources,
      lm::proto::Speech2TextMetadata::TF_LITE_ENCODER_DECODER,
      {kSigPredict, kSigJoint});
}

absl::Status ValidateCompiledModelSignatures(
    const CompiledModel& encoder_model, const CompiledModel& decoder_model) {
  ABSL_RETURN_IF_ERROR(
      StreamingConformerStage::ResolveInputIndices(encoder_model).status());
  ABSL_RETURN_IF_ERROR(
      StreamingConformerStage::ResolveOutputIndices(encoder_model).status());
  ABSL_RETURN_IF_ERROR(
      RnntDecoderStage::ResolvePredictInputIndices(decoder_model).status());
  ABSL_RETURN_IF_ERROR(
      RnntDecoderStage::ResolvePredictOutputIndices(decoder_model).status());
  ABSL_RETURN_IF_ERROR(
      RnntDecoderStage::ResolveJointInputIndices(decoder_model).status());
  return RnntDecoderStage::ResolveJointOutputIndices(decoder_model).status();
}

}  // namespace

absl::StatusOr<Nemotron35AsrStreamingModelConfig>
ResolveNemotron35AsrStreamingConfig(const MessageLite* absl_nullable metadata) {
  ABSL_ASSIGN_OR_RETURN(
      auto unpacked,
      (ResolveAndUnpackCustomMetadata<lm::proto::Speech2TextMetadata,
                                      lm::proto::Nemotron35AsrStreaming>(
          metadata)));
  const lm::proto::Speech2TextMetadata& resolved = unpacked.metadata;

  Nemotron35AsrStreamingModelConfig config;
  if (resolved.has_sample_rate_hz() && resolved.sample_rate_hz() > 0) {
    config.sample_rate_hz = resolved.sample_rate_hz();
  }
  if (resolved.has_vocab_size() && resolved.vocab_size() > 0) {
    config.vocab_size = resolved.vocab_size();
  }
  if (resolved.has_blank_token_id() && resolved.blank_token_id() >= 0) {
    config.blank_token_id = resolved.blank_token_id();
  }

  ApplyFrontendProtoFields(unpacked.custom, config);
  ApplyEncoderAndPromptProtoFields(unpacked.custom, config);
  ApplyDecoderProtoFields(unpacked.custom, config);
  ABSL_RETURN_IF_ERROR(config.Validate());
  return config;
}

absl::StatusOr<Nemotron35AsrStreamingBundle>
CreateNemotron35AsrStreamingResources(
    absl::string_view model_name,
    const Nemotron35AsrStreamingModelConfig& config,
    const OmniEngine::Settings& settings,
    std::shared_ptr<Environment> absl_nonnull env,
    ::litert::Options& encoder_options,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  if (env == nullptr) {
    return absl::InvalidArgumentError("env must not be null.");
  }
  ABSL_RETURN_IF_ERROR(config.Validate());
  ABSL_ASSIGN_OR_RETURN(
      lm_resources,
      ResolveOrOpenLmResources(settings.model_path, std::move(lm_resources),
                               "Nemotron-3.5-ASR-Streaming"));

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<CompiledModel> encoder_compiled,
      CompileEncoderModel(settings, *env, encoder_options, lm_resources.get()));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<CompiledModel> decoder_compiled,
      CompileDecoderModel(model_name, settings, *env, lm_resources.get()));
  ABSL_RETURN_IF_ERROR(
      ValidateCompiledModelSignatures(*encoder_compiled, *decoder_compiled));

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<::litert::support::Tokenizer> tokenizer,
      CreateTokenizer(lm_resources.get(), settings.tokenizer_path));

  auto resources = std::make_shared<ModelResources>(std::move(env));
  resources->SetLmModelResources(std::move(lm_resources));
  ABSL_RETURN_IF_ERROR(resources->AddCompiledModel(
      kResourceEncoder,
      std::shared_ptr<CompiledModel>(std::move(encoder_compiled))));
  ABSL_RETURN_IF_ERROR(resources->AddCompiledModel(
      kResourceDecoder,
      std::shared_ptr<CompiledModel>(std::move(decoder_compiled))));

  return Nemotron35AsrStreamingBundle{
      .model_resources = std::move(resources),
      .tokenizer = std::move(tokenizer),
  };
}

absl::StatusOr<Stage<Output>* absl_nonnull>
CreateNemotron35AsrStreamingComponents(
    const Nemotron35AsrStreamingModelConfig& config, absl::string_view language,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull model_resources,
    ::litert::support::Tokenizer* absl_nonnull tokenizer,
    std::vector<std::unique_ptr<internal::StageBase>>& stages) {
  if (input_source == nullptr || model_resources == nullptr ||
      tokenizer == nullptr) {
    return absl::InvalidArgumentError(
        "input_source, model_resources, and tokenizer must not be null.");
  }
  ABSL_RETURN_IF_ERROR(config.Validate());
  ABSL_ASSIGN_OR_RETURN(const int32_t prompt_id,
                        config.ResolvePromptId(language));

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> encoder_model,
                        model_resources->GetCompiledModel(kResourceEncoder));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> decoder_model,
                        model_resources->GetCompiledModel(kResourceDecoder));

  ABSL_ASSIGN_OR_RETURN(
      const auto enc_in_idx,
      StreamingConformerStage::ResolveInputIndices(*encoder_model));
  ABSL_ASSIGN_OR_RETURN(
      const auto enc_out_idx,
      StreamingConformerStage::ResolveOutputIndices(*encoder_model));
  ABSL_ASSIGN_OR_RETURN(
      const auto pred_in_idx,
      RnntDecoderStage::ResolvePredictInputIndices(*decoder_model));
  ABSL_ASSIGN_OR_RETURN(
      const auto pred_out_idx,
      RnntDecoderStage::ResolvePredictOutputIndices(*decoder_model));
  ABSL_ASSIGN_OR_RETURN(
      const auto joint_in_idx,
      RnntDecoderStage::ResolveJointInputIndices(*decoder_model));
  ABSL_ASSIGN_OR_RETURN(
      const auto joint_out_idx,
      RnntDecoderStage::ResolveJointOutputIndices(*decoder_model));

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<StreamingMelFrontendStage> mel_stage,
      StreamingMelFrontendStage::Create(config, std::move(input_source)));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<StreamingConformerStage> conformer_stage,
      StreamingConformerStage::Create(
          config, prompt_id, mel_stage.get(),
          std::make_unique<LiteRtRunnerImpl>(encoder_model.get()), enc_in_idx,
          enc_out_idx));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<RnntDecoderStage> decoder_stage,
      RnntDecoderStage::Create(
          config, conformer_stage.get(),
          std::make_unique<LiteRtRunnerImpl>(decoder_model.get()),
          std::make_unique<LiteRtRunnerImpl>(decoder_model.get()), pred_in_idx,
          pred_out_idx, joint_in_idx, joint_out_idx));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<StreamingDetokenizerStage> detok_stage,
                        StreamingDetokenizerStage::Create(
                            config, decoder_stage.get(), tokenizer));
  Stage<Output>* output_ptr = detok_stage.get();

  stages.push_back(std::move(mel_stage));
  stages.push_back(std::move(conformer_stage));
  stages.push_back(std::move(decoder_stage));
  stages.push_back(std::move(detok_stage));
  return output_ptr;
}

}  // namespace litert::omni::asr
