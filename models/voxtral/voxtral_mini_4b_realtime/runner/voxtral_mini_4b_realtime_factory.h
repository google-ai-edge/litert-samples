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

#ifndef MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_VOXTRAL_MINI_4B_REALTIME_FACTORY_H_
#define MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_VOXTRAL_MINI_4B_REALTIME_FACTORY_H_

#include <memory>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/speech2text_metadata.pb.h"

namespace litert::omni::speech2text {

// Resource lookup keys stored in `omni::ModelResources`.
inline constexpr absl::string_view kAudioEncoderResourceKey = "audio_encoder";
inline constexpr absl::string_view kTextEmbedderResourceKey = "text_embedder";
inline constexpr absl::string_view kLlmBackboneResourceKey = "llm_backbone";

// Populates `config` from `Speech2TextMetadata` and its packed
// `litert.lm.proto.VoxtralRealtime` `custom_model` payload, then validates all
// architectural invariants.
absl::Status PopulateVoxtralRealtimeConfigFromProto(
    const lm::proto::Speech2TextMetadata& metadata,
    VoxtralRealtimeModelConfig& config);

// Effective per-subgraph GPU precisions for Voxtral-Mini-4B-Realtime. By
// default `audio_encoder` uses FP32 and `llm` runs in pure FP16.
struct VoxtralRealtimeResolvedGpuPrecisions {
  GpuOptions::Precision audio_encoder = GpuOptions::Precision::kFp32;
  GpuOptions::Precision llm = GpuOptions::Precision::kFp16;
};

// Resolves effective per-subgraph GPU precisions with precedence:
// per-subgraph override > model-wide `gpu_precision` > `force_fp32_on_gpu` >
// per-subgraph default (`audio_encoder` FP32, `llm` FP16). Rejects explicit
// `llm_gpu_precision = kFp16WithFp32Accum` because `LlmExecutor` only supports
// FP16 and FP32; when inherited from `gpu_precision`, logs a warning and falls
// back to FP16 for `llm`.
absl::StatusOr<VoxtralRealtimeResolvedGpuPrecisions>
ResolveVoxtralRealtimeGpuPrecisionsForTesting(
    const VoxtralRealtimeModelConfig& config);

// Validates `language` from `Speech2TextSessionConfig` (accepts empty, "auto",
// or BCP-47 tags matching Voxtral-Mini-4B-Realtime's 13 supported languages).
absl::Status ValidateVoxtralRealtimeLanguage(absl::string_view language);

// Compiles and returns shared `ModelResources` for Voxtral-Mini-4B-Realtime
// from a `.litertlm` bundle (`tf_lite_audio_encoder`, `tf_lite_text_embedder`
// on CPU, and `tf_lite_llm_backbone` via `CreateBackboneLmRunner`).
absl::StatusOr<ModelResources> CreateVoxtralRealtimeResources(
    const VoxtralRealtimeModelConfig& config, absl::string_view model_path,
    absl::string_view cache_dir, lm::Backend backend, int num_threads,
    std::shared_ptr<Environment> absl_nonnull env,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources = nullptr);

// Assembles the 3-stage Voxtral-Mini-4B-Realtime streaming ASR pipeline
// (`StreamingMelStage -> CausalAudioEncoderStage ->
// DelayedStreamsDecoderStage`), appends the stages in upstream-to-downstream
// order to `stages`, and returns the terminal `Stage<Output>*`.
absl::StatusOr<Stage<Output>* absl_nonnull> CreateVoxtralRealtimeComponents(
    const VoxtralRealtimeModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull resources,
    std::vector<std::unique_ptr<internal::StageBase>>& stages);

}  // namespace litert::omni::speech2text

#endif  // MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_VOXTRAL_MINI_4B_REALTIME_FACTORY_H_
