/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// Keeps one model of LiteRT Omni loaded and answers requests from stdin on
// stdout. See omni_stdio.h for the lines.

#include <iostream>
#include <string>
#include <utility>

#include "absl/base/log_severity.h"
#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/log/globals.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "models/stdio/omni/omni_stdio.h"
#include "omni/base/model_utils.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"

ABSL_FLAG(std::string, model_path, "", "The .litertlm file.");
ABSL_FLAG(std::string, model_name, "",
          "One of --list_models. Empty finds it by the name of the file.");
ABSL_FLAG(std::string, backend, "cpu", "cpu or gpu.");
ABSL_FLAG(std::string, gpu_precision, "fp32",
          "fp32 or fp16. Some models are wrong in fp16.");
ABSL_FLAG(int, num_threads, 4, "Threads on the CPU.");
ABSL_FLAG(std::string, cache_dir, "",
          "Where to keep what is compiled. :nocache for nowhere.");
ABSL_FLAG(bool, serve_stdio, true, "Does nothing: this program always does.");
ABSL_FLAG(bool, list_models, false, "Print the names of the known models.");

namespace {

absl::Status Main() {
  litert::omni::OmniEngine::Settings settings;
  settings.model_path = absl::GetFlag(FLAGS_model_path);
  settings.num_threads = absl::GetFlag(FLAGS_num_threads);
  settings.cache_dir = absl::GetFlag(FLAGS_cache_dir);
  ABSL_ASSIGN_OR_RETURN(settings.backend, litert::omni::ParseOmniBackend(
                                              absl::GetFlag(FLAGS_backend)));
  ABSL_ASSIGN_OR_RETURN(
      settings.gpu_precision,
      litert::omni::ParseGpuPrecision(absl::GetFlag(FLAGS_gpu_precision)));
  return litert::omni::ServeOmni(absl::GetFlag(FLAGS_model_name),
                                 std::move(settings), std::cin, std::cout);
}

}  // namespace

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  absl::SetStderrThreshold(absl::LogSeverityAtLeast::kWarning);
  if (absl::GetFlag(FLAGS_list_models)) {
    for (const std::string& name :
         litert::omni::OmniRegistry::Get().GetRegisteredModels()) {
      std::cout << name << "\n";
    }
    return 0;
  }
  if (const absl::Status status = Main(); !status.ok()) {
    // Without the places in the code, which would hide the reason.
    std::cerr << status.message() << "\n";
    return 1;
  }
  return 0;
}
