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

#ifndef MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_STREAMING_DETOKENIZER_STAGE_H_
#define MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_STREAMING_DETOKENIZER_STAGE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/io_types.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::asr {

// Terminal ASR output stage (`Stage<Output>`) that incrementally detokenizes
// RNN-T token streams via `Tokenizer::TokenIdsToText(..., skip_special_tokens)`
// (stripping `<xx-XX>` language tags when `skip_special_tokens == true`) and
// buffers subword pieces until safe word or CJK sentence boundaries so
// `omni_runner_lib`'s space-joining collector never splits subwords or
// non-spaced CJK words. Committed prefix tokens are trimmed after each emission
// to keep memory and per-chunk decode time bounded on long streams.
class StreamingDetokenizerStage : public SingleThreadedStageWithDeque<Output> {
 public:
  static absl::StatusOr<std::unique_ptr<StreamingDetokenizerStage>> Create(
      const Nemotron35AsrStreamingModelConfig& config,
      Stage<DecodedTokensChunk>* absl_nonnull decoder_stage,
      ::litert::support::Tokenizer* absl_nonnull tokenizer);

  ~StreamingDetokenizerStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;
  void ResetInternal() override;

 private:
  StreamingDetokenizerStage(
      const Nemotron35AsrStreamingModelConfig& config,
      Stage<DecodedTokensChunk>* absl_nonnull decoder_stage,
      ::litert::support::Tokenizer* absl_nonnull tokenizer);

  absl::StatusOr<bool> AppendNonBlankTokens(
      absl::Span<const int32_t> token_ids);
  absl::StatusOr<std::string> DecodeAndExtractConfirmed();
  void TrimCommittedPrefixTokens(absl::string_view decoded, size_t new_emitted);

  const int32_t blank_token_id_;
  const bool skip_special_tokens_;
  Stage<DecodedTokensChunk>* absl_nonnull const decoder_stage_;
  ::litert::support::Tokenizer* absl_nonnull const tokenizer_;

  std::vector<int> accumulated_token_ids_;
  size_t emitted_bytes_ = 0;
};

}  // namespace litert::omni::asr

#endif  // MODELS_NEMOTRON_NEMOTRON_3_5_ASR_STREAMING_RUNNER_STREAMING_DETOKENIZER_STAGE_H_
