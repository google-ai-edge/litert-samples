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

#ifndef MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_UNDERDOG_BARK_3_FACTORY_H_
#define MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_UNDERDOG_BARK_3_FACTORY_H_

#include <memory>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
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

namespace litert::omni::asr::bark {

struct UnderdogBark3Bundle {
  std::shared_ptr<ModelResources> absl_nonnull model_resources;
  std::unique_ptr<::litert::support::Tokenizer> absl_nonnull tokenizer;
};

// Builds the model config from `Speech2TextMetadata` carrying an
// `UnderdogBark3` custom model message.
absl::StatusOr<UnderdogBark3ModelConfig> ResolveUnderdogBark3Config(
    const MessageLite* absl_nullable metadata);

// Compiles the encoder signatures on the configured backend, and the mel
// frontend and decoder signatures on the CPU.
absl::StatusOr<UnderdogBark3Bundle> CreateUnderdogBark3Resources(
    absl::string_view model_name, const UnderdogBark3ModelConfig& config,
    const OmniEngine::Settings& settings,
    std::shared_ptr<Environment> absl_nonnull env,
    ::litert::Options& encoder_options,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources);

// Appends the pipeline stages to `stages` and returns the output stage.
absl::StatusOr<Stage<Output>* absl_nonnull> CreateUnderdogBark3Components(
    const UnderdogBark3ModelConfig& config,
    std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
    std::shared_ptr<ModelResources> absl_nonnull model_resources,
    ::litert::support::Tokenizer* absl_nonnull tokenizer,
    std::vector<std::unique_ptr<internal::StageBase>>& stages);

}  // namespace litert::omni::asr::bark

#endif  // MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_UNDERDOG_BARK_3_FACTORY_H_
