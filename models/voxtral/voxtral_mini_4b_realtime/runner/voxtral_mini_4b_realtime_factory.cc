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

#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_factory.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/causal_audio_encoder_stage.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/delayed_streams_decoder_stage.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/streaming_mel_stage.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime.pb.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/any2any/any2any_resources.h"
#include "omni/base/custom_model_utils.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_lm_runner.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::speech2text {
namespace {

constexpr absl::string_view kSupportedPrimaryLanguages[] = {
    "ar", "de", "en", "es", "fr", "hi", "it",
    "ja", "ko", "nl", "pt", "ru", "zh",
};

void ApplyVoxtralCustomProtoFields(const lm::proto::VoxtralRealtime& proto,
                                   VoxtralRealtimeModelConfig& config) {
  if (proto.has_n_fft()) config.n_fft = proto.n_fft();
  if (proto.has_hop_length()) config.hop_length = proto.hop_length();
  if (proto.has_n_mels()) config.n_mels = proto.n_mels();
  if (proto.has_global_log_mel_max()) {
    config.global_log_mel_max = proto.global_log_mel_max();
  }
  if (proto.has_mel_frames_per_token()) {
    config.mel_frames_per_token = proto.mel_frames_per_token();
  }
  if (proto.has_encoder_dim()) config.encoder_dim = proto.encoder_dim();
  if (proto.has_encoder_layers()) {
    config.encoder_layers = proto.encoder_layers();
  }
  if (proto.has_encoder_heads()) config.encoder_heads = proto.encoder_heads();
  if (proto.has_encoder_head_dim()) {
    config.encoder_head_dim = proto.encoder_head_dim();
  }
  if (proto.has_encoder_sliding_window()) {
    config.encoder_sliding_window = proto.encoder_sliding_window();
  }
  if (proto.has_encoder_downsample_factor()) {
    config.encoder_downsample_factor = proto.encoder_downsample_factor();
  }
  if (proto.has_llm_hidden_size()) {
    config.llm_hidden_size = proto.llm_hidden_size();
  }
  if (proto.has_delay_tokens()) config.delay_tokens = proto.delay_tokens();
  if (proto.has_left_pad_tokens()) {
    config.left_pad_tokens = proto.left_pad_tokens();
  }
  if (proto.has_right_pad_extra_tokens()) {
    config.right_pad_extra_tokens = proto.right_pad_extra_tokens();
  }
  if (proto.has_bos_token_id()) config.bos_token_id = proto.bos_token_id();
  if (proto.has_streaming_pad_token_id()) {
    config.streaming_pad_token_id = proto.streaming_pad_token_id();
  }
  if (proto.has_num_special_tokens()) {
    config.num_special_tokens = proto.num_special_tokens();
  }
  if (proto.has_max_cache_length()) {
    config.max_cache_length = proto.max_cache_length();
  }
}

absl::StatusOr<VoxtralRealtimeResolvedGpuPrecisions>
ResolveVoxtralRealtimeGpuPrecisions(const VoxtralRealtimeModelConfig& config) {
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
        << "Voxtral-Realtime llm_backbone does not support fp16_32 "
           "(LlmExecutor only supports fp16 or fp32); running llm_backbone "
           "in fp16.";
    llm_precision = GpuOptions::Precision::kFp16;
  }
  return VoxtralRealtimeResolvedGpuPrecisions{
      .audio_encoder = ResolveGpuPrecision(
          config.audio_encoder_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
      .llm = llm_precision,
  };
}

}  // namespace

absl::StatusOr<VoxtralRealtimeResolvedGpuPrecisions>
ResolveVoxtralRealtimeGpuPrecisionsForTesting(
    const VoxtralRealtimeModelConfig& config) {
  return ResolveVoxtralRealtimeGpuPrecisions(config);
}

absl::Status ValidateVoxtralRealtimeLanguage(absl::string_view language) {
  const absl::string_view trimmed = absl::StripAsciiWhitespace(language);
  if (trimmed.empty() || absl::EqualsIgnoreCase(trimmed, "auto")) {
    return absl::OkStatus();
  }
  const size_t sep = trimmed.find_first_of("-_");
  const std::string primary = absl::AsciiStrToLower(
      sep == absl::string_view::npos ? trimmed : trimmed.substr(0, sep));
  if (!absl::c_linear_search(kSupportedPrimaryLanguages, primary)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unsupported language '", language,
        "' for Voxtral-Mini-4B-Realtime; expected 'auto' or one of "
        "{ar, de, en, es, fr, hi, it, ja, ko, nl, pt, ru, zh}."));
  }
  return absl::OkStatus();
}

absl::Status PopulateVoxtralRealtimeConfigFromProto(
    const lm::proto::Speech2TextMetadata& metadata,
    VoxtralRealtimeModelConfig& config) {
  if (metadata.has_sample_rate_hz()) {
    config.sample_rate_hz = metadata.sample_rate_hz();
  }
  if (metadata.has_vocab_size() && metadata.vocab_size() > 0) {
    config.llm_vocab_size = metadata.vocab_size();
  }
  if (metadata.has_decode_stop_token_id() &&
      metadata.decode_stop_token_id() >= 0) {
    config.eos_token_id = metadata.decode_stop_token_id();
  }

  ABSL_ASSIGN_OR_RETURN(
      std::optional<lm::proto::VoxtralRealtime> maybe_proto,
      UnpackCustomModel<lm::proto::VoxtralRealtime>(metadata.asr_model_type()));
  if (maybe_proto.has_value()) {
    ApplyVoxtralCustomProtoFields(*maybe_proto, config);
  }

  return ValidateVoxtralRealtimeModelConfig(config);
}

absl::StatusOr<ModelResources> CreateVoxtralRealtimeResources(
    const VoxtralRealtimeModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  if (env == nullptr) {
    return absl::InvalidArgumentError("Environment must not be null.");
  }
  ABSL_RETURN_IF_ERROR(ValidateVoxtralRealtimeModelConfig(config));
  ABSL_ASSIGN_OR_RETURN(const VoxtralRealtimeResolvedGpuPrecisions precisions,
                        ResolveVoxtralRealtimeGpuPrecisions(config));

  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<lm::ModelResources> resolved_lm_resources,
      ResolveOrOpenLmResources(model_path, std::move(lm_resources),
                               "Voxtral-Mini-4B-Realtime"));
  if (resolved_lm_resources == nullptr) {
    return absl::InternalError("ResolveOrOpenLmResources returned null.");
  }
  const std::string resolved_path = ResolveLitertLmPath(model_path);
  const absl::string_view bundle_path =
      resolved_path.empty() ? model_path : absl::string_view(resolved_path);

  ModelResources resources(env);
  resources.SetLmModelResources(resolved_lm_resources);

  const ModelOptions cpu_options =
      MakeModelOptions(bundle_path, cache_dir, lm::Backend::CPU, num_threads,
                       /*force_fp32_on_gpu=*/false);
  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, resolved_lm_resources, cpu_options,
      lm::proto::Any2AnyMetadata::TF_LITE_TEXT_EMBEDDER,
      kTextEmbedderResourceKey, resources));

  ModelOptions audio_enc_options = MakeModelOptions(
      bundle_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.audio_encoder);
  if (audio_enc_options.backend == lm::Backend::GPU) {
    audio_enc_options.external_tensor_patterns = {
        "conv1_state",     "conv2_state",     "cache_k",     "cache_v",
        "conv1_state_out", "conv2_state_out", "cache_k_out", "cache_v_out",
    };
  }
  ABSL_RETURN_IF_ERROR(CompileAndRegisterTfLiteSection(
      *env, resolved_lm_resources, audio_enc_options,
      lm::proto::Any2AnyMetadata::TF_LITE_AUDIO_ENCODER,
      kAudioEncoderResourceKey, resources));

  const ModelOptions llm_options = MakeModelOptions(
      bundle_path, cache_dir, backend, num_threads,
      /*force_fp32_on_gpu=*/false, precisions.llm);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<LiteRtLmRunner> llm_runner,
                        any2any::CreateBackboneLmRunner(*env, llm_options,
                                                        resolved_lm_resources));
  ABSL_RETURN_IF_ERROR(
      resources.AddLmRunner(kLlmBackboneResourceKey, std::move(llm_runner)));

  return resources;
}

absl::StatusOr<Stage<Output>* absl_nonnull> CreateVoxtralRealtimeComponents(
    const VoxtralRealtimeModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages) {
  if (input_source == nullptr) {
    return absl::InvalidArgumentError("input_source must not be null.");
  }
  if (resources == nullptr) {
    return absl::InvalidArgumentError("resources must not be null.");
  }
  ABSL_RETURN_IF_ERROR(ValidateVoxtralRealtimeModelConfig(config));

  std::shared_ptr<lm::ModelResources> lm_resources =
      resources->GetLmModelResources();
  if (lm_resources == nullptr) {
    return absl::FailedPreconditionError(
        "ModelResources is missing lm::ModelResources.");
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<support::Tokenizer> owned_tokenizer,
                        lm_resources->GetTokenizer());
  std::shared_ptr<support::Tokenizer> tokenizer(std::move(owned_tokenizer));

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> audio_encoder,
                        resources->GetCompiledModel(kAudioEncoderResourceKey));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> text_embedder,
                        resources->GetCompiledModel(kTextEmbedderResourceKey));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<LiteRtLmRunner> llm_runner,
                        resources->GetLmRunner(kLlmBackboneResourceKey));
  ABSL_RETURN_IF_ERROR(llm_runner->Reset());

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<StreamingMelStage> mel_stage,
      StreamingMelStage::Create(config, std::move(input_source)));
  StreamingMelStage* raw_mel_stage = mel_stage.get();

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CausalAudioEncoderStage> encoder_stage,
                        CausalAudioEncoderStage::Create(config, raw_mel_stage,
                                                        audio_encoder.get()));
  CausalAudioEncoderStage* raw_encoder_stage = encoder_stage.get();

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<DelayedStreamsDecoderStage> decoder_stage,
      DelayedStreamsDecoderStage::Create(
          config, raw_encoder_stage, text_embedder.get(), std::move(llm_runner),
          std::move(tokenizer)));
  Stage<Output>* output_stage = decoder_stage.get();

  stages.push_back(std::move(mel_stage));
  stages.push_back(std::move(encoder_stage));
  stages.push_back(std::move(decoder_stage));
  return output_stage;
}

}  // namespace litert::omni::speech2text
