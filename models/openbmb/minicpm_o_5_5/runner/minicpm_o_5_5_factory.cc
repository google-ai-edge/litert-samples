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

#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_factory.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "models/openbmb/minicpm_o_5_5/runner/audio_stage.h"
#include "models/openbmb/minicpm_o_5_5/runner/frontend_stage.h"
#include "models/openbmb/minicpm_o_5_5/runner/llm_stage.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5.pb.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "models/openbmb/minicpm_o_5_5/runner/text_stage.h"
#include "models/openbmb/minicpm_o_5_5/runner/tts_stage.h"
#include "models/openbmb/minicpm_o_5_5/runner/vision_stage.h"
#include "models/openbmb/minicpm_o_5_5/runner/vocoder_stage.h"
#include "absl/base/nullability.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/c/litert_environment_options.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/options/litert_cpu_options.h"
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
#include "runtime/executor/litert_compiled_model_executor_utils.h"
#include "runtime/executor/llm_executor.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/llm_litert_compiled_model_executor_factory.h"
#include "runtime/executor/magic_number_configs_helper.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/scoped_file.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::minicpm_o_5_5 {
namespace {

absl::Status ApplyPrecisionOverride(
    absl::string_view precision_str,
    std::optional<GpuOptions::Precision>& target) {
  ABSL_ASSIGN_OR_RETURN(std::optional<GpuOptions::Precision> parsed,
                        ParseGpuPrecision(precision_str));
  if (parsed.has_value()) {
    target = *parsed;
  }
  return absl::OkStatus();
}

absl::Status ApplyLlmPrecisionOverride(
    absl::string_view precision_str,
    std::optional<GpuOptions::Precision>& target) {
  ABSL_ASSIGN_OR_RETURN(std::optional<GpuOptions::Precision> parsed,
                        ParseGpuPrecision(precision_str));
  if (parsed == GpuOptions::Precision::kFp16WithFp32Accum) {
    return absl::InvalidArgumentError(
        "llm_gpu_precision=fp16_32 is not supported by llm_backbone; use fp16 "
        "or fp32.");
  }
  if (parsed.has_value()) {
    target = *parsed;
  }
  return absl::OkStatus();
}

absl::StatusOr<std::shared_ptr<CompiledModel> absl_nullable>
TryCompileSectionWithExternalWeights(
    Environment& env, lm::ModelResources& lm_resources,
    lm::proto::Any2AnyMetadata::TfLiteModelType section_type,
    absl::string_view model_name, const ModelOptions& options, bool required) {
  absl::StatusOr<absl::string_view> buf =
      lm_resources.GetTFLiteModelBuffer(section_type);
  if (!buf.ok()) {
    if (!required && absl::IsNotFound(buf.status())) {
      return nullptr;
    }
    return buf.status();
  }
  ABSL_ASSIGN_OR_RETURN(
      Options comp_options,
      CreateCompilationOptions(options, model_name,
                               ResolveLitertLmPath(options.model_dir)));
  if (options.backend == lm::Backend::GPU) {
    LITERT_ASSIGN_OR_RETURN(auto& gpu_opts,
                            comp_options.GetOptions<GpuOptions>());
    // Enable multi-threaded WebGPU weight upload & shader compilation (upstream
    // `CreateCompilationOptions` leaves both at 0 = single-threaded, which
    // dominates warm load for multi-stage submodels like FlowDit audio_vocoder).
    gpu_opts.SetNumThreadsToUpload(4);
    gpu_opts.SetNumThreadsToCompile(4);
  }
  // Bind externalized `TFLiteWeights` section (required for >2 GB / external
  // weight `.litertlm` bundles; upstream `any2any_resources.cc` omits this).
  ABSL_RETURN_IF_ERROR(lm::SetExternalWeightOptions(
      lm_resources, lm::TfLiteModelTypeToWireString(section_type),
      comp_options));
  BufferRef<uint8_t> buffer_ref(reinterpret_cast<const uint8_t*>(buf->data()),
                                buf->size());
  auto compiled = CompiledModel::Create(env, buffer_ref, comp_options);
  if (!compiled && options.backend == lm::Backend::GPU) {
    // Allow partial GPU+CPU delegation when an auxiliary submodel contains
    // ops (e.g., per-channel quantized Conv1d/Conv2d in audio/vocoder) that
    // cannot be delegated to a single GPU delegate.
    ABSL_LOG(WARNING)
        << "Full GPU delegation failed for MiniCPM-o 5.5 section '"
        << model_name << "' (" << compiled.Error().Message()
        << "); retrying with hybrid GPU+CPU delegation.";
    ABSL_ASSIGN_OR_RETURN(
        Options hybrid_options,
        CreateCompilationOptions(options, model_name,
                                 ResolveLitertLmPath(options.model_dir)));
    LITERT_ASSIGN_OR_RETURN(auto& gpu_opts,
                            hybrid_options.GetOptions<GpuOptions>());
    gpu_opts.SetHintFullyDelegatedToSingleDelegate(false);
    LITERT_RETURN_IF_ERROR(hybrid_options.SetHardwareAccelerators(
        HwAccelerators::kGpu | HwAccelerators::kCpu));
    LITERT_ASSIGN_OR_RETURN(auto& cpu_opts,
                            hybrid_options.GetOptions<CpuOptions>());
    ABSL_RETURN_IF_ERROR(lm::SetCpuOptions(cpu_opts, options.num_threads));
    ABSL_RETURN_IF_ERROR(lm::SetExternalWeightOptions(
        lm_resources, lm::TfLiteModelTypeToWireString(section_type),
        hybrid_options));
    compiled = CompiledModel::Create(env, buffer_ref, hybrid_options);
    if (!compiled) {
      ABSL_LOG(WARNING) << "Hybrid GPU+CPU compilation failed for '"
                        << model_name << "' (" << compiled.Error().Message()
                        << "); falling back to CPU.";
      ModelOptions cpu_fallback = options;
      cpu_fallback.backend = lm::Backend::CPU;
      ABSL_ASSIGN_OR_RETURN(
          Options cpu_comp_options,
          CreateCompilationOptions(cpu_fallback, model_name,
                                   ResolveLitertLmPath(options.model_dir)));
      ABSL_RETURN_IF_ERROR(lm::SetExternalWeightOptions(
          lm_resources, lm::TfLiteModelTypeToWireString(section_type),
          cpu_comp_options));
      compiled = CompiledModel::Create(env, buffer_ref, cpu_comp_options);
    }
  }
  LITERT_ASSIGN_OR_RETURN(CompiledModel final_compiled, std::move(compiled));
  return std::make_shared<CompiledModel>(std::move(final_compiled));
}

bool ReadVarint(const std::string& bytes, size_t& pos, uint64_t& value) {
  value = 0;
  int shift = 0;
  while (pos < bytes.size() && shift < 64) {
    const uint8_t byte = static_cast<uint8_t>(bytes[pos++]);
    value |= static_cast<uint64_t>(byte & 0x7Fu) << shift;
    if ((byte & 0x80u) == 0) {
      return true;
    }
    shift += 7;
  }
  return false;
}

// Reads MiniCPM-o 5.5 extension varint fields (21..25) directly from the
// serialized `MiniCpmO` proto wire bytes so bundles written by `export_hf` work
// both before and after those fields land in `any2any_model_type.proto`.
void ApplyMiniCpmOWireExtensionFields(const lm::proto::MiniCpmO& proto,
                                      MiniCpmO5_5ModelConfig& config) {
  constexpr uint32_t kTtsTextEosTokenIdField = 21;
  constexpr uint32_t kTtsAudioBosTokenIdField = 22;
  constexpr uint32_t kVisionSizeDivisorField = 23;
  constexpr uint32_t kVisionUseSuperblock4x4Field = 24;
  constexpr uint32_t kMaxNumTokensField = 25;

  std::string wire;
  if (!proto.SerializeToString(&wire)) {
    return;
  }
  size_t pos = 0;
  while (pos < wire.size()) {
    uint64_t tag = 0;
    if (!ReadVarint(wire, pos, tag)) {
      break;
    }
    const uint32_t field_number = static_cast<uint32_t>(tag >> 3);
    const uint32_t wire_type = static_cast<uint32_t>(tag & 0x7u);
    if (wire_type == 0) {
      uint64_t val = 0;
      if (!ReadVarint(wire, pos, val)) {
        break;
      }
      const int32_t sval = static_cast<int32_t>(val);
      switch (field_number) {
        case kTtsTextEosTokenIdField:
          if (sval >= 0) config.tts_text_eos_token_id = sval;
          break;
        case kTtsAudioBosTokenIdField:
          if (sval >= 0) config.tts_audio_bos_token_id = sval;
          break;
        case kVisionSizeDivisorField:
          if (sval > 0) config.vision_size_divisor = sval;
          break;
        case kVisionUseSuperblock4x4Field:
          config.vision_use_superblock_4x4 = (val != 0);
          break;
        case kMaxNumTokensField:
          if (sval > 0) config.max_num_tokens = sval;
          break;
        default:
          break;
      }
    } else if (wire_type == 1) {
      if (wire.size() - pos < 8) break;
      pos += 8;
    } else if (wire_type == 2) {
      uint64_t len = 0;
      if (!ReadVarint(wire, pos, len) || wire.size() - pos < len) break;
      pos += static_cast<size_t>(len);
    } else if (wire_type == 5) {
      if (wire.size() - pos < 4) break;
      pos += 4;
    } else {
      break;
    }
  }
}

// Wraps a `LiteRtLmRunner` together with a dedicated `litert::Environment` and
// `lm::MagicNumberConfigsHelper` so magic-number dynamic-context options apply
// strictly to `llm_backbone` and outlive the compiled executor.
class OwnedEnvLiteRtLmRunner : public LiteRtLmRunner {
 public:
  OwnedEnvLiteRtLmRunner(
      std::unique_ptr<lm::MagicNumberConfigsHelper> absl_nonnull magic_helper,
      std::unique_ptr<Environment> absl_nonnull owned_env,
      std::unique_ptr<LiteRtLmRunner> absl_nonnull inner)
      : magic_helper_(std::move(magic_helper)),
        owned_env_(std::move(owned_env)),
        inner_(std::move(inner)) {}

  ~OwnedEnvLiteRtLmRunner() override = default;

  absl::Status Prefill(const lm::ExecutorInputs& inputs) override {
    return inner_->Prefill(inputs);
  }

  absl::StatusOr<TensorBuffer> Decode(
      const lm::ExecutorInputs& inputs) override {
    return inner_->Decode(inputs);
  }

  absl::Status Reset() override { return inner_->Reset(); }

  const lm::ModelResources* model_resources() const override {
    return inner_->model_resources();
  }

  lm::ModelResources* mutable_model_resources() override {
    return inner_->mutable_model_resources();
  }

 private:
  // Destruction order (reverse): `inner_` -> `owned_env_` -> `magic_helper_`.
  std::unique_ptr<lm::MagicNumberConfigsHelper> absl_nonnull magic_helper_;
  std::unique_ptr<Environment> absl_nonnull owned_env_;
  std::unique_ptr<LiteRtLmRunner> absl_nonnull inner_;
};

absl::StatusOr<std::unique_ptr<LiteRtLmRunner> absl_nonnull>
CreateBackboneLmRunnerWithMaxNumTokens(
    Environment& env, const ModelOptions& options,
    std::shared_ptr<lm::ModelResources> absl_nonnull lm_resources,
    int max_num_tokens) {
  if (lm_resources == nullptr) {
    return absl::InvalidArgumentError("lm::ModelResources must not be null.");
  }
  std::optional<lm::ModelAssets> model_assets;
  absl::StatusOr<std::reference_wrapper<lm::ScopedFile>> scoped_file =
      lm_resources->GetScopedFile();
  if (scoped_file.ok()) {
    LITERT_ASSIGN_OR_RETURN(lm::ScopedFile dup_file,
                            scoped_file->get().Duplicate());
    auto shared_scoped_file =
        std::make_shared<lm::ScopedFile>(std::move(dup_file));
    ABSL_ASSIGN_OR_RETURN(
        model_assets,
        lm::ModelAssets::Create(shared_scoped_file, options.model_dir));
  } else {
    ABSL_ASSIGN_OR_RETURN(model_assets,
                          lm::ModelAssets::Create(options.model_dir));
  }
  ABSL_ASSIGN_OR_RETURN(lm::LlmExecutorSettings executor_settings,
                        lm::LlmExecutorSettings::CreateDefault(
                            std::move(*model_assets), options.backend,
                            /*sampler_backend=*/lm::Backend::CPU));
  if (max_num_tokens > 0) {
    executor_settings.SetMaxNumTokens(static_cast<uint32_t>(max_num_tokens));
  }
  if (options.backend == lm::Backend::CPU && options.num_threads > 0) {
    lm::CpuConfig cpu_config;
    cpu_config.number_of_threads = options.num_threads;
    executor_settings.SetBackendConfig(cpu_config);
  } else if (options.backend == lm::Backend::GPU) {
    const std::optional<std::string> prefer_activation =
        lm_resources->GetTFLiteModelPreferActivationType(
            lm::proto::Any2AnyMetadata::TF_LITE_LLM_BACKBONE);
    if (!options.gpu_precision.has_value() && !options.force_fp32_on_gpu &&
        prefer_activation.has_value()) {
      ABSL_RETURN_IF_ERROR(
          executor_settings.ApplyActivationPreference(*prefer_activation));
    } else {
      executor_settings.SetActivationDataType(
          ResolveGpuActivationDataType(options));
    }
  }
  if (!options.cache_dir.empty()) {
    executor_settings.SetCacheDir(options.cache_dir);
  }
  auto backbone_resources =
      std::make_unique<BackboneLmModelResources>(std::move(lm_resources));
  if (options.backend == lm::Backend::CPU ||
      options.backend == lm::Backend::GPU) {
    auto magic_helper = std::make_unique<lm::MagicNumberConfigsHelper>();
    std::vector<EnvironmentOptions::Option> magic_env_options =
        magic_helper->GetLiteRtEnvOptions(*backbone_resources,
                                          executor_settings);
    if (!magic_env_options.empty()) {
      std::vector<EnvironmentOptions::Option> merged_options;
      Expected<EnvironmentOptions> existing_options = env.GetOptions();
      if (existing_options.HasValue()) {
        for (const auto& opt : existing_options->GetOptions()) {
          if (opt.tag == EnvironmentOptions::Tag::kMagicNumberConfigs ||
              opt.tag == EnvironmentOptions::Tag::kMagicNumberVerifications ||
              opt.tag == EnvironmentOptions::Tag::kCallbackOnGpuEnvDestroy ||
              opt.tag ==
                  EnvironmentOptions::Tag::kCallbackUserDataOnGpuEnvDestroy ||
              static_cast<int>(opt.tag) ==
                  kLiteRtEnvOptionTagRuntimeAbiVersion) {
            continue;
          }
          merged_options.push_back(opt);
        }
      }
      merged_options.insert(merged_options.end(), magic_env_options.begin(),
                            magic_env_options.end());
      LITERT_ASSIGN_OR_RETURN(Environment owned_env,
                              Environment::Create(EnvironmentOptions(
                                  absl::MakeConstSpan(merged_options))));
      auto owned_env_ptr = std::make_unique<Environment>(std::move(owned_env));
      ABSL_ASSIGN_OR_RETURN(
          std::unique_ptr<lm::LlmExecutor> executor,
          lm::CreateLlmLiteRtCompiledModelExecutor(
              executor_settings, *owned_env_ptr, *backbone_resources));
      auto inner = std::make_unique<LiteRtLmRunnerImpl>(
          std::move(executor), std::move(backbone_resources));
      return std::make_unique<OwnedEnvLiteRtLmRunner>(
          std::move(magic_helper), std::move(owned_env_ptr), std::move(inner));
    }
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<lm::LlmExecutor> executor,
                        lm::CreateLlmLiteRtCompiledModelExecutor(
                            executor_settings, env, *backbone_resources));
  return std::make_unique<LiteRtLmRunnerImpl>(std::move(executor),
                                              std::move(backbone_resources));
}

}  // namespace

absl::Status PopulateConfigFromProto(const lm::proto::Any2AnyMetadata& metadata,
                                     const lm::proto::MiniCpmO5_5& proto,
                                     MiniCpmO5_5ModelConfig& config) {
  if (metadata.has_input_sample_rate_hz() &&
      metadata.input_sample_rate_hz() > 0) {
    config.audio_input_sample_rate_hz = metadata.input_sample_rate_hz();
  }
  if (metadata.has_output_sample_rate_hz() &&
      metadata.output_sample_rate_hz() > 0) {
    config.audio_output_sample_rate_hz = metadata.output_sample_rate_hz();
  }
  if (metadata.has_system_prompt() && !metadata.system_prompt().empty()) {
    config.system_prompt = metadata.system_prompt();
  }
  if (proto.has_llm_hidden_size() && proto.llm_hidden_size() > 0) {
    config.llm_hidden_size = proto.llm_hidden_size();
  }
  if (proto.has_llm_vocab_size() && proto.llm_vocab_size() > 0) {
    config.llm_vocab_size = proto.llm_vocab_size();
  }
  if (proto.has_num_experts() && proto.num_experts() > 0) {
    config.num_experts = proto.num_experts();
  }
  if (proto.has_num_experts_per_tok() && proto.num_experts_per_tok() > 0) {
    config.num_experts_per_tok = proto.num_experts_per_tok();
  }
  if (proto.has_vision_scale_resolution() &&
      proto.vision_scale_resolution() > 0) {
    config.vision_scale_resolution = proto.vision_scale_resolution();
  }
  if (proto.has_vision_patch_size() && proto.vision_patch_size() > 0) {
    config.vision_patch_size = proto.vision_patch_size();
  }
  if (proto.has_vision_max_slice_nums() && proto.vision_max_slice_nums() > 0) {
    config.vision_max_slice_nums = proto.vision_max_slice_nums();
  }
  if (proto.has_num_image_queries() && proto.num_image_queries() > 0) {
    config.num_image_queries = proto.num_image_queries();
  }
  if (proto.has_vision_insert_layer_id() &&
      proto.vision_insert_layer_id() >= 0) {
    config.vision_insert_layer_id = proto.vision_insert_layer_id();
  }
  if (proto.has_vision_downsample_factor() &&
      proto.vision_downsample_factor() > 0) {
    config.vision_downsample_factor = proto.vision_downsample_factor();
  }
  if (proto.has_audio_pool_step() && proto.audio_pool_step() > 0) {
    config.audio_pool_step = proto.audio_pool_step();
  }
  if (proto.has_tts_hidden_size() && proto.tts_hidden_size() > 0) {
    config.tts_hidden_size = proto.tts_hidden_size();
  }
  if (proto.has_tts_vocab_size() && proto.tts_vocab_size() > 0) {
    config.tts_vocab_size = proto.tts_vocab_size();
  }
  if (proto.has_tts_num_layers() && proto.tts_num_layers() > 0) {
    config.tts_num_layers = proto.tts_num_layers();
  }
  if (proto.has_tts_max_cache_len() && proto.tts_max_cache_len() > 0) {
    config.tts_max_cache_len = proto.tts_max_cache_len();
  }
  if (proto.has_tts_text_chunk_size() && proto.tts_text_chunk_size() > 0) {
    config.tts_text_chunk_size = proto.tts_text_chunk_size();
  }
  if (proto.has_tts_use_llm_hidden_state()) {
    config.tts_use_llm_hidden_state = proto.tts_use_llm_hidden_state();
  }
  if (proto.has_tts_text_eos_token_id() && proto.tts_text_eos_token_id() >= 0) {
    config.tts_text_eos_token_id = proto.tts_text_eos_token_id();
  }
  if (proto.has_tts_audio_bos_token_id() &&
      proto.tts_audio_bos_token_id() >= 0) {
    config.tts_audio_bos_token_id = proto.tts_audio_bos_token_id();
  }
  if (proto.has_generate_audio()) {
    config.generate_audio = proto.generate_audio();
  }
  if (proto.has_max_new_tokens() && proto.max_new_tokens() > 0) {
    config.max_new_tokens = proto.max_new_tokens();
  }
  if (proto.has_max_tts_tokens() && proto.max_tts_tokens() > 0) {
    config.max_tts_tokens = proto.max_tts_tokens();
  }
  if (proto.has_voice() && !proto.voice().empty() &&
      !absl::EqualsIgnoreCase(proto.voice(), "default")) {
    config.voice_name = proto.voice();
  }
  if (proto.has_language() && !proto.language().empty()) {
    config.language = proto.language();
  }
  if (proto.has_llm_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyLlmPrecisionOverride(proto.llm_gpu_precision(),
                                                   config.llm_gpu_precision));
  }
  if (proto.has_vision_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.vision_gpu_precision(),
                                                config.vision_gpu_precision));
  }
  if (proto.has_audio_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.audio_gpu_precision(),
                                                config.audio_gpu_precision));
  }
  if (proto.has_tts_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.tts_gpu_precision(),
                                                config.tts_gpu_precision));
  }
  if (proto.has_vocoder_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.vocoder_gpu_precision(),
                                                config.vocoder_gpu_precision));
  }
  if (proto.has_vision_size_divisor() && proto.vision_size_divisor() > 0) {
    config.vision_size_divisor = proto.vision_size_divisor();
  }
  if (proto.has_vision_use_superblock_4x4()) {
    config.vision_use_superblock_4x4 = proto.vision_use_superblock_4x4();
  }
  if (proto.has_max_num_tokens() && proto.max_num_tokens() > 0) {
    config.max_num_tokens = proto.max_num_tokens();
  }
  return absl::OkStatus();
}

absl::Status PopulateConfigFromMiniCpmOProto(
    const lm::proto::Any2AnyMetadata& metadata,
    const lm::proto::MiniCpmO& proto, MiniCpmO5_5ModelConfig& config) {
  if (metadata.has_input_sample_rate_hz() &&
      metadata.input_sample_rate_hz() > 0) {
    config.audio_input_sample_rate_hz = metadata.input_sample_rate_hz();
  }
  if (metadata.has_output_sample_rate_hz() &&
      metadata.output_sample_rate_hz() > 0) {
    config.audio_output_sample_rate_hz = metadata.output_sample_rate_hz();
  }
  if (metadata.has_system_prompt() && !metadata.system_prompt().empty()) {
    config.system_prompt = metadata.system_prompt();
  }
  if (proto.has_llm_hidden_size() && proto.llm_hidden_size() > 0) {
    config.llm_hidden_size = proto.llm_hidden_size();
  }
  if (proto.has_llm_vocab_size() && proto.llm_vocab_size() > 0) {
    config.llm_vocab_size = proto.llm_vocab_size();
  }
  if (proto.has_vision_scale_resolution() &&
      proto.vision_scale_resolution() > 0) {
    config.vision_scale_resolution = proto.vision_scale_resolution();
  }
  if (proto.has_vision_patch_size() && proto.vision_patch_size() > 0) {
    config.vision_patch_size = proto.vision_patch_size();
  }
  if (proto.has_vision_max_slice_nums() && proto.vision_max_slice_nums() > 0) {
    config.vision_max_slice_nums = proto.vision_max_slice_nums();
  }
  if (proto.has_num_image_queries() && proto.num_image_queries() > 0) {
    config.num_image_queries = proto.num_image_queries();
  }
  if (proto.has_audio_pool_step() && proto.audio_pool_step() > 0) {
    config.audio_pool_step = proto.audio_pool_step();
  }
  if (proto.has_tts_hidden_size() && proto.tts_hidden_size() > 0) {
    config.tts_hidden_size = proto.tts_hidden_size();
  }
  if (proto.has_tts_vocab_size() && proto.tts_vocab_size() > 0) {
    config.tts_vocab_size = proto.tts_vocab_size();
  }
  if (proto.has_generate_audio()) {
    config.generate_audio = proto.generate_audio();
  }
  if (proto.has_max_new_tokens() && proto.max_new_tokens() > 0) {
    config.max_new_tokens = proto.max_new_tokens();
  }
  if (proto.has_max_tts_tokens() && proto.max_tts_tokens() > 0) {
    config.max_tts_tokens = proto.max_tts_tokens();
  }
  ApplyMiniCpmOWireExtensionFields(proto, config);
  if (proto.has_voice() && !proto.voice().empty() &&
      !absl::EqualsIgnoreCase(proto.voice(), "default")) {
    config.voice_name = proto.voice();
  }
  if (proto.has_language() && !proto.language().empty()) {
    config.language = proto.language();
  }
  if (proto.has_llm_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyLlmPrecisionOverride(proto.llm_gpu_precision(),
                                                   config.llm_gpu_precision));
  }
  if (proto.has_vision_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.vision_gpu_precision(),
                                                config.vision_gpu_precision));
  }
  if (proto.has_audio_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.audio_gpu_precision(),
                                                config.audio_gpu_precision));
  }
  if (proto.has_tts_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.tts_gpu_precision(),
                                                config.tts_gpu_precision));
  }
  if (proto.has_vocoder_gpu_precision()) {
    ABSL_RETURN_IF_ERROR(ApplyPrecisionOverride(proto.vocoder_gpu_precision(),
                                                config.vocoder_gpu_precision));
  }
  return absl::OkStatus();
}

void ApplySessionConfigToModelConfig(
    const lm::proto::Any2AnySessionConfig& session_config,
    MiniCpmO5_5ModelConfig& config) {
  if (session_config.has_generate_audio()) {
    config.generate_audio = session_config.generate_audio();
  }
  if (session_config.has_max_new_tokens() &&
      session_config.max_new_tokens() > 0) {
    config.max_new_tokens = session_config.max_new_tokens();
  }
  if (session_config.has_max_tts_tokens() &&
      session_config.max_tts_tokens() > 0) {
    config.max_tts_tokens = session_config.max_tts_tokens();
  }
  if (session_config.has_temperature()) {
    config.temperature = session_config.temperature();
    config.do_sample = session_config.temperature() > 0.0f;
  }
  if (session_config.has_top_p() && session_config.top_p() > 0.0f) {
    config.top_p = session_config.top_p();
  }
  if (session_config.has_top_k() && session_config.top_k() > 0) {
    config.top_k = session_config.top_k();
  }
  if (session_config.has_tts_temperature()) {
    config.tts_temperature = session_config.tts_temperature();
    config.tts_do_sample = session_config.tts_temperature() > 0.0f;
  }
  if (session_config.has_tts_top_p() && session_config.tts_top_p() > 0.0f) {
    config.tts_top_p = session_config.tts_top_p();
  }
  if (session_config.has_tts_top_k() && session_config.tts_top_k() > 0) {
    config.tts_top_k = session_config.tts_top_k();
  }
  if (session_config.has_system_prompt()) {
    config.system_prompt = session_config.system_prompt();
  }
  if (session_config.has_voice() && !session_config.voice().empty()) {
    config.voice_name = session_config.voice();
  }
  if (session_config.has_language() && !session_config.language().empty()) {
    config.language = session_config.language();
  }
  if (session_config.has_seed()) {
    config.seed = static_cast<uint64_t>(session_config.seed());
  }
}

absl::StatusOr<Any2AnyResourceOptions> BuildResourceOptions(
    const MiniCpmO5_5ModelConfig& config, lm::Backend backend) {
  ABSL_RETURN_IF_ERROR(ValidateMiniCpmO5_5ModelConfig(config));
  std::optional<GpuOptions::Precision> resolved_llm_gpu_precision =
      config.llm_gpu_precision.has_value() ? config.llm_gpu_precision
                                           : config.gpu_precision;
  if (resolved_llm_gpu_precision == GpuOptions::Precision::kFp16WithFp32Accum) {
    ABSL_LOG(WARNING)
        << "MiniCPM-o 5.5 llm_backbone does not support fp16_32 (LlmExecutor "
           "only supports fp16 or fp32); falling back to fp16.";
    resolved_llm_gpu_precision = GpuOptions::Precision::kFp16;
  }
  return Any2AnyResourceOptions{
      .model_display_name = "MiniCPM-o-5.5",
      .generate_audio = config.generate_audio,
      .vision_backend = config.vision_backend,
      .audio_encoder_backend = config.audio_encoder_backend,
      .llm_backend = config.llm_backend,
      .tts_backend = config.tts_backend.value_or(backend),
      .vocoder_backend = config.vocoder_backend,
      .force_fp32_on_gpu = config.force_fp32_on_gpu,
      .llm_gpu_precision = resolved_llm_gpu_precision,
      .vision_gpu_precision = ResolveGpuPrecision(
          config.vision_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
      .audio_gpu_precision = config.audio_gpu_precision.has_value()
                                 ? config.audio_gpu_precision
                                 : config.gpu_precision,
      .tts_gpu_precision = config.tts_gpu_precision.has_value()
                               ? config.tts_gpu_precision
                               : config.gpu_precision,
      .vocoder_gpu_precision = ResolveGpuPrecision(
          config.vocoder_gpu_precision, config.gpu_precision,
          config.force_fp32_on_gpu, GpuOptions::Precision::kFp32),
  };
}

absl::StatusOr<ModelResources> CreateMiniCpmO5_5Resources(
    const MiniCpmO5_5ModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  ABSL_ASSIGN_OR_RETURN(const Any2AnyResourceOptions options,
                        BuildResourceOptions(config, backend));
  if (env == nullptr) {
    return absl::InvalidArgumentError("Environment must not be null.");
  }
  if (lm_resources == nullptr) {
    if (!absl::EndsWithIgnoreCase(model_path, ".litertlm")) {
      return absl::InvalidArgumentError(absl::StrCat(
          "MiniCPM-o-5.5 requires a .litertlm model file, got: ", model_path));
    }
    ABSL_ASSIGN_OR_RETURN(lm_resources, CreateLmModelResources(model_path));
  }
  std::shared_ptr<lm::ModelResources> absl_nonnull resolved_lm_resources =
      std::move(lm_resources);

  ModelResources resources(env);
  resources.SetLmModelResources(resolved_lm_resources);

  const ModelOptions cpu_options =
      MakeModelOptions(model_path, cache_dir, lm::Backend::CPU, num_threads,
                       options.force_fp32_on_gpu);
  const ModelOptions vision_options = MakeModelOptions(
      model_path, cache_dir, options.vision_backend.value_or(backend),
      num_threads, options.force_fp32_on_gpu, options.vision_gpu_precision);
  const ModelOptions audio_enc_options = MakeModelOptions(
      model_path, cache_dir, options.audio_encoder_backend.value_or(backend),
      num_threads, options.force_fp32_on_gpu, options.audio_gpu_precision);
  const ModelOptions llm_options = MakeModelOptions(
      model_path, cache_dir, options.llm_backend.value_or(backend), num_threads,
      options.force_fp32_on_gpu, options.llm_gpu_precision);

  auto compile_and_add =
      [&](lm::proto::Any2AnyMetadata::TfLiteModelType section_type,
          absl::string_view key, const ModelOptions& section_options,
          bool required) -> absl::Status {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> model,
                          TryCompileSectionWithExternalWeights(
                              *env, *resolved_lm_resources, section_type, key,
                              section_options, required));
    if (model != nullptr) {
      return resources.AddCompiledModel(key, std::move(model));
    }
    return absl::OkStatus();
  };

  ABSL_RETURN_IF_ERROR(
      compile_and_add(lm::proto::Any2AnyMetadata::TF_LITE_TEXT_EMBEDDER,
                      "text_embedder", cpu_options, /*required=*/true));
  ABSL_RETURN_IF_ERROR(
      compile_and_add(lm::proto::Any2AnyMetadata::TF_LITE_VISION_ENCODER,
                      "vision_encoder", vision_options, /*required=*/false));
  ABSL_RETURN_IF_ERROR(
      compile_and_add(lm::proto::Any2AnyMetadata::TF_LITE_AUDIO_ENCODER,
                      "audio_encoder", audio_enc_options, /*required=*/false));

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<LiteRtLmRunner> runner,
      CreateBackboneLmRunnerWithMaxNumTokens(
          *env, llm_options, resolved_lm_resources, config.max_num_tokens));
  ABSL_RETURN_IF_ERROR(
      resources.AddLmRunner("llm_backbone", std::move(runner)));

  if (options.generate_audio) {
    const ModelOptions tts_options = MakeModelOptions(
        model_path, cache_dir, options.tts_backend.value_or(lm::Backend::CPU),
        num_threads, options.force_fp32_on_gpu, options.tts_gpu_precision);
    const ModelOptions vocoder_options = MakeModelOptions(
        model_path, cache_dir, options.vocoder_backend.value_or(backend),
        num_threads, options.force_fp32_on_gpu, options.vocoder_gpu_precision);
    ABSL_RETURN_IF_ERROR(
        compile_and_add(lm::proto::Any2AnyMetadata::TF_LITE_TTS_PROJECTOR,
                        "tts_projector", tts_options, /*required=*/true));
    ABSL_RETURN_IF_ERROR(
        compile_and_add(lm::proto::Any2AnyMetadata::TF_LITE_TTS_DECODER,
                        "tts_decoder", tts_options, /*required=*/true));
    ABSL_RETURN_IF_ERROR(
        compile_and_add(lm::proto::Any2AnyMetadata::TF_LITE_AUDIO_VOCODER,
                        "audio_vocoder", vocoder_options, /*required=*/true));
  }
  return resources;
}

absl::StatusOr<Stage<Output>* absl_nonnull> CreateMiniCpmO5_5Components(
    const MiniCpmO5_5ModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages) {
  if (resources == nullptr) {
    return absl::InvalidArgumentError("ModelResources must not be null.");
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> text_embedder_model,
                        resources->GetCompiledModel("text_embedder"));
  if (!resources->HasLmModelResources()) {
    return absl::FailedPreconditionError(
        "LmModelResources must be initialized for MiniCPM-o 5.5.");
  }
  // Every session shares one tokenizer: parsing it again takes over 100 ms.
  std::shared_ptr<lm::ModelResources> lm_resources =
      resources->GetLmModelResources();
  ABSL_ASSIGN_OR_RETURN(const support::Tokenizer* cached_tokenizer,
                        lm_resources->GetOrCreateTokenizer(
                            lm::proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  // The stages want it mutable, as `Tokenizer` has non-const lookups. The
  // object itself is not const, only this accessor is.
  std::shared_ptr<support::Tokenizer> tokenizer(
      std::move(lm_resources),
      const_cast<support::Tokenizer*>(cached_tokenizer));

  auto fan_out = std::make_unique<Any2AnyInputFanOutStage>(
      input_source.get(), resources->HasCompiledModel("audio_encoder"),
      resources->HasCompiledModel("vision_encoder"));
  ABSL_ASSIGN_OR_RETURN(
      auto text_stage,
      TextStage::Create(
          &fan_out->TextQueue(), &fan_out->EndOfTurnQueue(),
          &fan_out->EndOfInputQueue(), tokenizer,
          std::make_unique<LiteRtRunnerImpl>(text_embedder_model.get()),
          config));

  std::unique_ptr<AudioStage> audio_stage;
  if (resources->HasCompiledModel("audio_encoder")) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> audio_encoder_model,
                          resources->GetCompiledModel("audio_encoder"));
    ABSL_ASSIGN_OR_RETURN(
        audio_stage,
        AudioStage::Create(
            &fan_out->AudioQueue(), &fan_out->AudioInputMetadataQueue(),
            std::make_unique<LiteRtRunnerImpl>(audio_encoder_model.get()),
            config));
  }

  std::unique_ptr<VisionStage> vision_stage;
  if (resources->HasCompiledModel("vision_encoder")) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vision_encoder_model,
                          resources->GetCompiledModel("vision_encoder"));
    VisionStage::InputIndices input_indices{
        .images = ResolveInputIndex(*vision_encoder_model, "images")
                      .value_or(ResolveInputIndex(*vision_encoder_model,
                                                  "pixel_values")
                                    .value_or(0)),
        .positions_xy = ResolveInputIndex(*vision_encoder_model, "positions_xy")
                            .value_or(ResolveInputIndex(*vision_encoder_model,
                                                        "position_ids")
                                          .value_or(1)),
        .vit_positions =
            ResolveInputIndex(*vision_encoder_model, "vit_positions")
                .value_or(2),
    };
    ABSL_ASSIGN_OR_RETURN(
        vision_stage, VisionStage::Create(&fan_out->ImageQueue(),
                                          std::make_unique<LiteRtRunnerImpl>(
                                              vision_encoder_model.get()),
                                          config, input_indices));
  }

  auto frontend = std::make_unique<FrontendStage>(
      text_stage.get(), audio_stage.get(), vision_stage.get(), config);

  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<LiteRtLmRunner> llm_runner,
                        resources->GetLmRunner("llm_backbone"));
  ABSL_RETURN_IF_ERROR(llm_runner->Reset());
  ABSL_ASSIGN_OR_RETURN(auto llm,
                        LlmStage::Create(frontend.get(), tokenizer,
                                         std::move(llm_runner), config));

  std::unique_ptr<LiteRtRunner> tts_projector_runner;
  if (resources->HasCompiledModel("tts_projector")) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> tts_projector_model,
                          resources->GetCompiledModel("tts_projector"));
    tts_projector_runner =
        std::make_unique<LiteRtRunnerImpl>(tts_projector_model.get());
  }
  std::unique_ptr<LiteRtRunner> tts_decoder_runner;
  if (resources->HasCompiledModel("tts_decoder")) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> tts_decoder_model,
                          resources->GetCompiledModel("tts_decoder"));
    tts_decoder_runner =
        std::make_unique<LiteRtRunnerImpl>(tts_decoder_model.get());
  }
  ABSL_ASSIGN_OR_RETURN(
      auto tts,
      TtsStage::Create(llm.get(), config, std::move(tts_projector_runner),
                       std::move(tts_decoder_runner), tokenizer));

  std::unique_ptr<LiteRtRunner> vocoder_runner;
  if (resources->HasCompiledModel("audio_vocoder")) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<CompiledModel> vocoder_model,
                          resources->GetCompiledModel("audio_vocoder"));
    vocoder_runner = std::make_unique<LiteRtRunnerImpl>(vocoder_model.get());
  }
  ABSL_ASSIGN_OR_RETURN(
      auto vocoder,
      VocoderStage::Create(tts.get(), config, std::move(vocoder_runner)));

  Stage<Output>* output_stage = vocoder.get();
  stages.push_back(std::move(input_source));
  stages.push_back(std::move(fan_out));
  stages.push_back(std::move(text_stage));
  if (audio_stage != nullptr) {
    stages.push_back(std::move(audio_stage));
  }
  if (vision_stage != nullptr) {
    stages.push_back(std::move(vision_stage));
  }
  stages.push_back(std::move(frontend));
  stages.push_back(std::move(llm));
  stages.push_back(std::move(tts));
  stages.push_back(std::move(vocoder));
  return output_stage;
}

}  // namespace litert::omni::any2any::minicpm_o_5_5
