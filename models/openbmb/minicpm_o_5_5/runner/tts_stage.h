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

#ifndef MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_TTS_STAGE_H_
#define MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_TTS_STAGE_H_

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "models/openbmb/minicpm_o_5_5/runner/io_types.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "omni/any2any/any2any_tts_decoder.h"
#include "omni/any2any/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::minicpm_o_5_5 {

// Splits a reply into speech segments of at most `max_segment_tokens` tokens
// and returns the token count of each segment. `token_texts` holds the decoded
// text of each token. Whole sentences are packed together when they fit; a
// longer sentence is split near its middle, preferably at a clause or word
// boundary.
std::vector<int> PlanSpeechSegments(absl::Span<const std::string> token_texts,
                                    int max_segment_tokens);

// Generates 25 Hz CosyVoice2 discrete speech tokens from MiniCPM-o 5.5 LLM
// tokens (and optional hidden states) using the 20-layer Llama TTS decoder.
class TtsStage : public SingleThreadedStageWithDeque<Any2AnyTtsOutput> {
 public:
  static absl::StatusOr<std::unique_ptr<TtsStage>> Create(
      Stage<MiniCpmO5_5LlmOutput>* absl_nonnull llm_stage,
      const MiniCpmO5_5ModelConfig& config,
      std::unique_ptr<LiteRtRunner> absl_nullable tts_projector_runner =
          nullptr,
      std::unique_ptr<LiteRtRunner> absl_nullable tts_decoder_runner = nullptr,
      std::shared_ptr<support::Tokenizer> absl_nullable tokenizer = nullptr);

  ~TtsStage() override = default;

 protected:
  bool NeedScheduleInternal() const override {
    return reply_.has_value() || llm_stage_.HasOutput();
  }
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;
  void ResetInternal() override;

 private:
  TtsStage(Stage<MiniCpmO5_5LlmOutput>* absl_nonnull llm_stage,
           MiniCpmO5_5ModelConfig config,
           std::unique_ptr<Any2AnyTtsDecoder> absl_nonnull tts_decoder,
           std::shared_ptr<support::Tokenizer> absl_nullable tokenizer);

  // Emits one output per call: first the reply text, then the speech codes of
  // one segment, so that playback can start before the whole reply is decoded.
  absl::Status EmitNextOutput();

  struct SegmentCodes {
    std::vector<int> codes;
    // False if the KV cache filled up before the decoder emitted end-of-speech.
    bool fits_in_cache = true;
  };

  // Builds `[text | text_eos | audio_bos]` conditioning for one segment.
  absl::StatusOr<std::vector<float>> BuildSegmentConditioning(
      const MiniCpmO5_5LlmOutput& llm_out, int start, int num_tokens);

  // Decodes at most `max_codes` speech codes for one segment.
  absl::StatusOr<SegmentCodes> DecodeSegment(absl::Span<const float> cond,
                                             int max_codes);

  // Returns the decoded text of each token.
  std::vector<std::string> DecodeTokenTexts(absl::Span<const int> token_ids);

  // A reply whose speech is still being decoded.
  struct Reply {
    MiniCpmO5_5LlmOutput llm_out;
    std::vector<std::string> token_texts;
    // Remaining segment sizes in reverse order, so the next one is at the back.
    std::vector<int> segments;
    int start = 0;
    int remaining_codes = 0;
  };

  // Splits `llm_out` into segments. The reply has none if it is not spoken.
  absl::StatusOr<Reply> PlanReply(MiniCpmO5_5LlmOutput llm_out);

  // Decodes the next spoken segment of `reply`, or returns no codes at its end.
  absl::StatusOr<std::vector<int>> DecodeNextSegment(Reply& reply);

  Stage<MiniCpmO5_5LlmOutput>& llm_stage_;
  MiniCpmO5_5ModelConfig config_;
  std::unique_ptr<Any2AnyTtsDecoder> tts_decoder_;
  std::shared_ptr<support::Tokenizer> absl_nullable tokenizer_;
  std::optional<Reply> reply_;
};

}  // namespace litert::omni::any2any::minicpm_o_5_5

#endif  // MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_TTS_STAGE_H_
