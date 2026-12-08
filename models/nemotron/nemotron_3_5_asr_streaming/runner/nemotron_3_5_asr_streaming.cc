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

#include <algorithm>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_factory.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "omni/base/model_resources.h"
#include "omni/base/stage.h"
#include "omni/leased_session.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/speech2text_session_config.pb.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::asr {
namespace {

constexpr absl::string_view kModelNames[] = {
    "nemotron-3.5-asr-streaming-0.6b",
    "nvidia/nemotron-3.5-asr-streaming-0.6b",
    "nemotron_3_5_asr_streaming",
    "nemotron-asr-streaming",
};

absl::StatusOr<std::unique_ptr<OmniSessionFactory>>
GetNemotron35AsrStreamingSessionFactory(
    absl::string_view model_name, const OmniEngine::Settings& settings,
    const MessageLite* absl_nullable session_config,
    const MessageLite* absl_nullable metadata, ::litert::Environment& env,
    ::litert::Options& options,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  if (!absl::c_linear_search(kModelNames, model_name)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected model_name: ", model_name));
  }

  ABSL_ASSIGN_OR_RETURN(Nemotron35AsrStreamingModelConfig config,
                        ResolveNemotron35AsrStreamingConfig(metadata));

  std::string language;
  if (session_config != nullptr) {
    lm::proto::Speech2TextSessionConfig asr_session_cfg;
    asr_session_cfg.CheckTypeAndMergeFrom(*session_config);
    if (asr_session_cfg.has_language()) {
      language = asr_session_cfg.language();
    }
  }
  // Validate language -> prompt_id mapping upfront before compiling submodels.
  ABSL_RETURN_IF_ERROR(config.ResolvePromptId(language).status());

  auto shared_env = std::make_shared<Environment>(std::move(env));
  ABSL_ASSIGN_OR_RETURN(Nemotron35AsrStreamingBundle bundle,
                        CreateNemotron35AsrStreamingResources(
                            model_name, config, settings, std::move(shared_env),
                            options, std::move(lm_resources)));

  std::shared_ptr<::litert::support::Tokenizer> shared_tokenizer(
      std::move(bundle.tokenizer));
  // Allocate at least 4 worker threads so AsyncStageScheduler's self-reschedule
  // loop and concurrent pipeline stages never starve on single-thread configs.
  const int pool_threads = std::max(settings.num_threads, 4);
  return std::make_unique<LeasedOmniSessionFactory>(
      std::move(bundle.model_resources), pool_threads,
      "Nemotron-3.5-ASR-Streaming",
      [config = std::move(config), language = std::move(language),
       shared_tokenizer](
          std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
          std::shared_ptr<ModelResources> absl_nonnull model_resources,
          std::vector<std::unique_ptr<internal::StageBase>>& stages) {
        return CreateNemotron35AsrStreamingComponents(
            config, language, std::move(input_source),
            std::move(model_resources), shared_tokenizer.get(), stages);
      },
      shared_tokenizer, "nemotron_asr_session");
}

[[maybe_unused]] const bool kNemotron35AsrStreamingRegistered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &GetNemotron35AsrStreamingSessionFactory,
      .session_config_type_id = "Speech2Text",
  }));
  return true;
}();

}  // namespace
}  // namespace litert::omni::asr
