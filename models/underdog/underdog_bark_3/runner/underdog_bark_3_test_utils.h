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

#ifndef MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_UNDERDOG_BARK_3_TEST_UTILS_H_
#define MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_UNDERDOG_BARK_3_TEST_UTILS_H_

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/speech2text_metadata.pb.h"

namespace litert::omni::asr::bark {

// Token ids of `MinimalTokenizerJson()`.
inline constexpr int32_t kTestTokenHello = 1;
inline constexpr int32_t kTestTokenWorld = 2;
inline constexpr int32_t kTestTokenEos = 3;
inline constexpr int32_t kTestTokenLy = 4;
inline constexpr int32_t kTestTokenPeriod = 5;
inline constexpr int32_t kTestTokenBlank = 7;

absl::string_view MinimalTokenizerJson();

// Two windows of 16 and 32 mel frames (2560 and 5120 samples), 4 mel bins,
// hidden size 4, 8 tokens, and 3 durations.
UnderdogBark3ModelConfig BuildTinyTestModelConfig();

absl::StatusOr<lm::proto::Speech2TextMetadata> BuildTestMetadata(
    const UnderdogBark3ModelConfig& config);

// Signatures of the tiny model. Every joint step returns `token_id` with
// duration 1.
std::vector<TestSignatureSpec> BuildTestSignatures(
    const UnderdogBark3ModelConfig& config, int32_t token_id = kTestTokenHello);

struct TestBundleOptions {
  const lm::proto::Speech2TextMetadata* absl_nullable metadata = nullptr;
  // Replaces the default signatures when non-empty.
  std::vector<TestSignatureSpec> signatures;
};

// Writes a tiny `.litertlm` bundle to the test temp directory.
absl::StatusOr<std::string> WriteTestBundle(
    absl::string_view filename, const TestBundleOptions& options = {});

// `LiteRtRunner` that allocates buffers from signature specs and delegates
// `Run` to a callback.
class FakeRunner : public LiteRtRunner {
 public:
  using RunFn = std::function<absl::Status(
      absl::string_view signature, absl::Span<const TensorBuffer> inputs,
      absl::Span<const TensorBuffer> outputs)>;

  FakeRunner(std::vector<TestSignatureSpec> signatures, RunFn run_fn)
      : signatures_(std::move(signatures)), run_fn_(std::move(run_fn)) {}

  absl::StatusOr<std::vector<TensorBuffer>> CreateInputBuffers(
      absl::string_view signature_name) override;
  absl::StatusOr<std::vector<TensorBuffer>> CreateOutputBuffers(
      absl::string_view signature_name) override;
  absl::Status Run(absl::string_view signature_name,
                   absl::Span<const TensorBuffer> inputs,
                   absl::Span<const TensorBuffer> outputs) override;

 private:
  absl::StatusOr<const TestSignatureSpec*> Find(
      absl::string_view signature_name) const;

  const std::vector<TestSignatureSpec> signatures_;
  const RunFn run_fn_;
};

}  // namespace litert::omni::asr::bark

#endif  // MODELS_UNDERDOG_UNDERDOG_BARK_3_RUNNER_UNDERDOG_BARK_3_TEST_UTILS_H_
