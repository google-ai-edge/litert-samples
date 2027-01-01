// Copyright 2027 The ODML Authors.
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

#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_factory.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/detokenizer_stage.h"
#include "models/underdog/underdog_bark_3/runner/encoder_stage.h"
#include "models/underdog/underdog_bark_3/runner/mel_frontend_stage.h"
#include "models/underdog/underdog_bark_3/runner/tdt_decoder_stage.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3.pb.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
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
#include "omni/base/model_cache.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_engine.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::asr::bark {
namespace {

void ApplyProtoFields(const lm::proto::UnderdogBark3& proto,
                      UnderdogBark3ModelConfig& config) {
  if (proto.has_sample_rate_hz()) {
    config.sample_rate_hz = proto.sample_rate_hz();
  }
  if (proto.has_num_mel_bins()) {
    config.num_mel_bins = proto.num_mel_bins();
  }
  if (proto.has_hop_length()) {
    config.hop_length = proto.hop_length();
  }
  if (!proto.window_mel_frames().empty()) {
    config.window_mel_frames.assign(proto.window_mel_frames().begin(),
                                    proto.window_mel_frames().end());
  }
  if (proto.has_subsampling_factor()) {
    config.subsampling_factor = proto.subsampling_factor();
  }
  if (proto.has_decoder_hidden_size()) {
    config.decoder_hidden_size = proto.decoder_hidden_size();
  }
  if (proto.has_vocab_size()) {
    config.vocab_size = proto.vocab_size();
  }
  if (proto.has_blank_token_id()) {
    config.blank_token_id = proto.blank_token_id();
  }
  if (proto.has_eos_token_id()) {
    config.eos_token_id = proto.eos_token_id();
  }
  if (proto.has_num_durations()) {
    config.num_durations = proto.num_durations();
  }
  if (proto.has_max_symbols_per_step()) {
    config.max_symbols_per_step = proto.max_symbols_per_step();
  }
  if (proto.has_skip_special_tokens()) {
    config.skip_special_tokens = proto.skip_special_tokens();
  }
}

std::vector<std::string> FeaturesSignatures(
    const UnderdogBark3ModelConfig& config) {
  std::vector<std::string> signatures;
  for (size_t i = 0; i < config.num_windows(); ++i) {
    signatures.push_back(config.FeaturesSignature(i));
  }
  return signatures;
}

std::vector<std::string> EncodeSignatures(
    const UnderdogBark3ModelConfig& config) {
  std::vector<std::string> signatures;
  for (size_t i = 0; i < config.num_windows(); ++i) {
    signatures.push_back(config.EncodeSignature(i));
  }
  return signatures;
}

// Runs the encoder in FP32 on GPU unless the caller picks another precision:
// its attention and normalization layers leave the FP16 range.
absl::Status ConfigureEncoderGpuPrecision(const OmniEngine::Settings& settings,
                                          ::litert::Options& options) {
  if (settings.backend != OmniEngine::Settings::Backend::kGpu) {
    return absl::OkStatus();
  }
  LITERT_ASSIGN_OR_RETURN(auto& gpu_options,
                          options.GetOptions<::litert::GpuOptions>());
  return SetGpuPrecisionAndUpdateCacheKey(
      gpu_options, ResolveGpuPrecision(/*subgraph_override=*/std::nullopt,
                                       EffectiveGpuPrecision(settings),
                                       /*force_fp32_on_gpu=*/false,
                                       ::litert::GpuOptions::Precision::kFp32));
}

absl::StatusOr<std::unique_ptr<CompiledModel>> CompileCpuModel(
    absl::string_view cache_name, const OmniEngine::Settings& settings,
    Environment& env, lm::ModelResources* absl_nonnull lm_resources,
    const std::vector<absl::string_view>& signatures) {
  return CreateCpuSubmodelCompiledModel(
      cache_name, settings, env, lm_resources,
      lm::proto::Speech2TextMetadata::TF_LITE_ENCODER_DECODER, signatures);
}

absl::StatusOr<std::vector<FeaturesTensorIndices>> ResolveFeaturesIndices(
    const UnderdogBark3ModelConfig& config, const CompiledModel& model) {
  std::vector<FeaturesTensorIndices> indices;
  for (const std::string& signature : FeaturesSignatures(config)) {
    ABSL_ASSIGN_OR_RETURN(FeaturesTensorIndices idx,
                          MelFrontendStage::ResolveIndices(model, signature));
    indices.push_back(idx);
  }
  return indices;
}

absl::StatusOr<std::vector<EncodeTensorIndices>> ResolveEncodeIndices(
    const UnderdogBark3ModelConfig& config, const CompiledModel& model) {
  std::vector<EncodeTensorIndices> indices;
  for (const std::string& signature : EncodeSignatures(config)) {
    ABSL_ASSIGN_OR_RETURN(EncodeTensorIndices idx,
                          EncoderStage::ResolveIndices(model, signature));
    indices.push_back(idx);
  }
  return indices;
}

}  // namespace

absl::StatusOr<UnderdogBark3ModelConfig> ResolveUnderdogBark3Config(
    const MessageLite* absl_nullable metadata) {
  ABSL_ASSIGN_OR_RETURN(
      auto unpacked,
      (ResolveAndUnpackCustomMetadata<lm::proto::Speech2TextMetadata,
                                      lm::proto::UnderdogBark3>(metadata)));
  const lm::proto::Speech2TextMetadata& resolved = unpacked.metadata;

  UnderdogBark3ModelConfig config;
  if (resolved.sample_rate_hz() > 0) {
    config.sample_rate_hz = resolved.sample_rate_hz();
  }
  if (resolved.vocab_size() > 0) {
    config.vocab_size = resolved.vocab_size();
  }
  if (resolved.has_blank_token_id()) {
    config.blank_token_id = resolved.blank_token_id();
  }
  ApplyProtoFields(unpacked.custom, config);
  ABSL_RETURN_IF_ERROR(config.Validate());
  return config;
}

absl::StatusOr<UnderdogBark3Bundle> CreateUnderdogBark3Resources(
    absl::string_view model_name, const UnderdogBark3ModelConfig& config,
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
                               "Underdog Bark 3.0"));

  const std::vector<std::string> encode_signatures = EncodeSignatures(config);
  const std::vector<absl::string_view> encode_views(encode_signatures.begin(),
                                                    encode_signatures.end());
  ABSL_RETURN_IF_ERROR(SetSelectedSignatures(encoder_options, encode_views));
  ABSL_RETURN_IF_ERROR(ConfigureEncoderGpuPrecision(settings, encoder_options));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<CompiledModel> encoder,
      CreateCompiledModel(
          settings, *env, encoder_options, lm_resources.get(),
          lm::proto::Speech2TextMetadata::TF_LITE_ENCODER_DECODER));
  ABSL_RETURN_IF_ERROR(ResolveEncodeIndices(config, *encoder).status());

  const std::vector<std::string> features_signatures =
      FeaturesSignatures(config);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CompiledModel> frontend,
                        CompileCpuModel(absl::StrCat(model_name, "_frontend"),
                                        settings, *env, lm_resources.get(),
                                        {features_signatures.begin(),
                                         features_signatures.end()}));
  ABSL_RETURN_IF_ERROR(ResolveFeaturesIndices(config, *frontend).status());

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<CompiledModel> decoder,
      CompileCpuModel(absl::StrCat(model_name, "_decoder"), settings, *env,
                      lm_resources.get(), {kSigPredict, kSigJoint}));
  ABSL_RETURN_IF_ERROR(
      TdtDecoderStage::ResolvePredictIndices(*decoder).status());
  ABSL_RETURN_IF_ERROR(TdtDecoderStage::ResolveJointIndices(*decoder).status());

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<::litert::support::Tokenizer> tokenizer,
      CreateTokenizer(lm_resources.get(), settings.tokenizer_path));

  auto resources = std::make_shared<ModelResources>(std::move(env));
  resources->SetLmModelResources(std::move(lm_resources));
  ABSL_RETURN_IF_ERROR(resources->AddCompiledModel(
      kResourceFrontend, std::shared_ptr<CompiledModel>(std::move(frontend))));
  ABSL_RETURN_IF_ERROR(resources->AddCompiledModel(
      kResourceEncoder, std::shared_ptr<CompiledModel>(std::move(encoder))));
  ABSL_RETURN_IF_ERROR(resources->AddCompiledModel(
      kResourceDecoder, std::shared_ptr<CompiledModel>(std::move(decoder))));
  return UnderdogBark3Bundle{
      .model_resources = std::move(resources),
      .tokenizer = std::move(tokenizer),
  };
}

absl::StatusOr<Stage<Output>* absl_nonnull> CreateUnderdogBark3Components(
    const UnderdogBark3ModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull model_resources,
    ::litert::support::Tokenizer* absl_nonnull tokenizer,
    std::vector<std::unique_ptr<internal::StageBase>>& stages) {
  if (input_source == nullptr || model_resources == nullptr ||
      tokenizer == nullptr) {
    return absl::InvalidArgumentError(
        "input_source, model_resources, and tokenizer must not be null.");
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> frontend,
                        model_resources->GetCompiledModel(kResourceFrontend));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> encoder,
                        model_resources->GetCompiledModel(kResourceEncoder));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> decoder,
                        model_resources->GetCompiledModel(kResourceDecoder));

  ABSL_ASSIGN_OR_RETURN(const auto features_indices,
                        ResolveFeaturesIndices(config, *frontend));
  ABSL_ASSIGN_OR_RETURN(const auto encode_indices,
                        ResolveEncodeIndices(config, *encoder));
  ABSL_ASSIGN_OR_RETURN(const auto predict_indices,
                        TdtDecoderStage::ResolvePredictIndices(*decoder));
  ABSL_ASSIGN_OR_RETURN(const auto joint_indices,
                        TdtDecoderStage::ResolveJointIndices(*decoder));

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<MelFrontendStage> mel_stage,
                        MelFrontendStage::Create(
                            config, std::move(input_source),
                            std::make_unique<LiteRtRunnerImpl>(frontend.get()),
                            features_indices));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<EncoderStage> encoder_stage,
      EncoderStage::Create(config, mel_stage.get(),
                           std::make_unique<LiteRtRunnerImpl>(encoder.get()),
                           encode_indices));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<TdtDecoderStage> decoder_stage,
      TdtDecoderStage::Create(config, encoder_stage.get(),
                              std::make_unique<LiteRtRunnerImpl>(decoder.get()),
                              predict_indices, joint_indices));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<DetokenizerStage> detokenizer_stage,
      DetokenizerStage::Create(config, decoder_stage.get(), tokenizer));
  Stage<Output>* output_stage = detokenizer_stage.get();

  stages.push_back(std::move(mel_stage));
  stages.push_back(std::move(encoder_stage));
  stages.push_back(std::move(decoder_stage));
  stages.push_back(std::move(detokenizer_stage));
  return output_stage;
}

}  // namespace litert::omni::asr::bark
