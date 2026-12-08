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

#ifndef MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_NEMOTRON_3_5_ASR_STREAMING_FACTORY_H_
#define MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_NEMOTRON_3_5_ASR_STREAMING_FACTORY_H_

#include <memory>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/stage.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::asr {

struct Nemotron35AsrStreamingBundle {
  std::shared_ptr<ModelResources> absl_nonnull model_resources;
  std::unique_ptr<::litert::support::Tokenizer> absl_nonnull tokenizer;
};

// Resolves and validates `Nemotron35AsrStreamingModelConfig` from optional
// `Speech2TextMetadata` (filling a default `Nemotron35AsrStreaming` custom
// model proto when unset).
absl::StatusOr<Nemotron35AsrStreamingModelConfig>
ResolveNemotron35AsrStreamingConfig(const MessageLite* absl_nullable metadata);

// Compiles the split encoder (`"encode"`) and RNN-T decoder (`"predict"` +
// `"joint"`) `CompiledModel` instances—routing `"encode"` to the requested
// accelerator and `"predict"`/`"joint"` to CPU when `settings.backend` is GPU—
// validates all named signature tensors, and loads the embedded tokenizer.
absl::StatusOr<Nemotron35AsrStreamingBundle>
CreateNemotron35AsrStreamingResources(
    absl::string_view model_name,
    const Nemotron35AsrStreamingModelConfig& config,
    const OmniEngine::Settings& settings,
    std::shared_ptr<Environment> absl_nonnull env,
    ::litert::Options& encoder_options,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources);

// Assembles the 4-stage streaming ASR pipeline (`StreamingMelFrontendStage` ->
// `StreamingConformerStage` -> `RnntDecoderStage` ->
// `StreamingDetokenizerStage`) into `stages` and returns the terminal output
// stage pointer.
absl::StatusOr<Stage<Output>* absl_nonnull>
CreateNemotron35AsrStreamingComponents(
    const Nemotron35AsrStreamingModelConfig& config, absl::string_view language,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull model_resources,
    ::litert::support::Tokenizer* absl_nonnull tokenizer,
    std::vector<std::unique_ptr<internal::StageBase>>& stages);

}  // namespace litert::omni::asr

#endif  // MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_NEMOTRON_3_5_ASR_STREAMING_FACTORY_H_
