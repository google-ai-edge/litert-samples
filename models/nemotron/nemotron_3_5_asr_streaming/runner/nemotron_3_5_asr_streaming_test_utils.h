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

#ifndef MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_NEMOTRON_3_5_ASR_STREAMING_TEST_UTILS_H_
#define MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_NEMOTRON_3_5_ASR_STREAMING_TEST_UTILS_H_

#include <cstdint>
#include <string>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/speech2text_metadata.pb.h"

namespace litert::omni::asr {

// Returns a compact Metaspace BPE HuggingFace `tokenizer.json` string with 31
// BPE/special tokens (IDs `0..30`, excluding RNN-T blank `31`), including
// `<en-US>`, `<zh-CN>`, English subwords (`▁Hello`, `▁world`, `▁unfor`,
// `tunately`), and CJK characters/punctuation (`你好`, `世界`, `。`).
absl::string_view MinimalNemotronTokenizerJson();

// Builds compact synthetic `Nemotron35AsrStreamingModelConfig` dimensions
// suitable for fast hermetic tests on Linux, ASAN, and macOS.
Nemotron35AsrStreamingModelConfig BuildTinyTestModelConfig();

// Builds a `Speech2TextMetadata` message packing `Nemotron35AsrStreaming`
// matching `BuildTinyTestModelConfig()`.
absl::StatusOr<lm::proto::Speech2TextMetadata> BuildDefaultTestMetadata();

// Builds a 3-signature (`encode`, `predict`, `joint`) TFLite FlatBuffer
// matching `config`, with `joint` peaking at `emitted_token_id`.
std::string BuildTestEncoderDecoderTfliteBuffer(
    const Nemotron35AsrStreamingModelConfig& config,
    int32_t emitted_token_id = 3);

struct NemotronTestBundleOptions {
  const lm::proto::Speech2TextMetadata* absl_nullable custom_meta = nullptr;
  int32_t emitted_token_id =
      3;  // "\u2581Hello" in MinimalNemotronTokenizerJson
  std::string tflite_override_bytes;
};

// Writes a valid `.litertlm` container to `::testing::TempDir() / filename`
// containing `Speech2TextMetadataProto`, `HF_Tokenizer_Zlib`, and
// `tf_lite_encoder_decoder`.
absl::StatusOr<std::string> WriteNemotronTestBundle(
    absl::string_view filename, const NemotronTestBundleOptions& options = {});

}  // namespace litert::omni::asr

#endif  // MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_NEMOTRON_3_5_ASR_STREAMING_TEST_UTILS_H_
