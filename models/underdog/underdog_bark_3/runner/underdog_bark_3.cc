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

#include <algorithm>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_factory.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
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
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::asr::bark {
namespace {

constexpr absl::string_view kModelNames[] = {
    "underdog-bark-3.0",
    "LoyalAI/Underdog-Bark-3.0",
    "underdog_bark_3",
    "underdog-bark",
};

// One worker per pipeline stage, so a long encoder run never starves the
// others.
constexpr int kMinPoolThreads = 4;

absl::StatusOr<std::unique_ptr<OmniSessionFactory>>
GetUnderdogBark3SessionFactory(
    absl::string_view model_name, const OmniEngine::Settings& settings,
    const MessageLite* absl_nullable session_config,
    const MessageLite* absl_nullable metadata, ::litert::Environment& env,
    ::litert::Options& options,
    std::shared_ptr<lm::ModelResources> absl_nullable lm_resources) {
  // The model transcribes English only, so no session option applies.
  (void)session_config;
  if (!absl::c_linear_search(kModelNames, model_name)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected model_name: ", model_name));
  }
  ABSL_ASSIGN_OR_RETURN(UnderdogBark3ModelConfig config,
                        ResolveUnderdogBark3Config(metadata));
  ABSL_ASSIGN_OR_RETURN(UnderdogBark3Bundle bundle,
                        CreateUnderdogBark3Resources(
                            model_name, config, settings,
                            std::make_shared<Environment>(std::move(env)),
                            options, std::move(lm_resources)));

  std::shared_ptr<::litert::support::Tokenizer> tokenizer(
      std::move(bundle.tokenizer));
  return std::make_unique<LeasedOmniSessionFactory>(
      std::move(bundle.model_resources),
      std::max(settings.num_threads, kMinPoolThreads), "Underdog Bark 3.0",
      [config = std::move(config), tokenizer](
          std::unique_ptr<OmniSession::InputSource> absl_nonnull input_source,
          std::shared_ptr<ModelResources> absl_nonnull model_resources,
          std::vector<std::unique_ptr<internal::StageBase>>& stages) {
        return CreateUnderdogBark3Components(config, std::move(input_source),
                                             std::move(model_resources),
                                             tokenizer.get(), stages);
      },
      tokenizer, "underdog_bark_session");
}

[[maybe_unused]] const bool kUnderdogBark3Registered = [] {
  ABSL_CHECK_OK(OmniRegistry::Get().RegisterSessionFactory(RegistrySpec{
      .model_names = {std::begin(kModelNames), std::end(kModelNames)},
      .get_session_factory = &GetUnderdogBark3SessionFactory,
      .session_config_type_id = "Speech2Text",
  }));
  return true;
}();

}  // namespace
}  // namespace litert::omni::asr::bark
