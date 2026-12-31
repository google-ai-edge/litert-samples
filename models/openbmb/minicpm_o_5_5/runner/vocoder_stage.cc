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

#include "models/openbmb/minicpm_o_5_5/runner/vocoder_stage.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>

#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "omni/any2any/any2any_vocoder_stage.h"
#include "omni/any2any/io_types.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"

namespace litert::omni::any2any::minicpm_o_5_5 {
namespace {

// 2 ms de-clicking seam crossfade cap at 24 kHz.
constexpr size_t kMaxSeamCrossfadeSamples = 48;

}  // namespace

VocoderStage::VocoderStage(
    std::unique_ptr<Any2AnyVocoderStage> absl_nonnull vocoder_stage)
    : vocoder_stage_(std::move(vocoder_stage)) {}

absl::StatusOr<std::unique_ptr<VocoderStage>> VocoderStage::Create(
    Stage<Any2AnyTtsOutput>* absl_nonnull tts_stage,
    const MiniCpmO5_5ModelConfig& config,
    std::unique_ptr<LiteRtRunner> absl_nullable vocoder_runner) {
  const int max_valid_code = std::min(config.tts_vocab_size, kTtsEosTokenId);
  const int pad_token_id =
      (kTtsSilenceTokenId < max_valid_code) ? kTtsSilenceTokenId : 0;
  Any2AnyVocoderStage::Options options{
      .history_tokens = config.vocoder_history_tokens,
      .chunk_tokens = config.vocoder_chunk_tokens,
      .lookahead_tokens = config.vocoder_lookahead_tokens,
      .samples_per_token = config.vocoder_samples_per_token,
      .audio_output_sample_rate_hz = config.audio_output_sample_rate_hz,
      .generate_audio = config.generate_audio,
      .padding_mode = Any2AnyVocoderStage::PaddingMode::kConstant,
      .pad_token_id = pad_token_id,
      .max_seam_crossfade_samples = kMaxSeamCrossfadeSamples,
      .max_valid_code = max_valid_code,
      .allow_inferred_layout = false,
  };
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Any2AnyVocoderStage> vocoder_stage,
                        Any2AnyVocoderStage::Create(tts_stage, options,
                                                    std::move(vocoder_runner)));
  return absl::WrapUnique(new VocoderStage(std::move(vocoder_stage)));
}

bool VocoderStage::NeedScheduleInternal() const {
  return vocoder_stage_->NeedSchedule() || vocoder_stage_->HasOutput();
}

void VocoderStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  vocoder_stage_->Reset();
}

absl::Status VocoderStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };
  absl::Status status = vocoder_stage_->Schedule();
  while (vocoder_stage_->HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(Output out, vocoder_stage_->GetOutput());
    PushOutput(std::move(out));
  }
  return status;
}

absl::Status VocoderStage::FlushInternal() {
  absl::Status status = vocoder_stage_->Flush();
  while (vocoder_stage_->HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(Output out, vocoder_stage_->GetOutput());
    PushOutput(std::move(out));
  }
  return status;
}

}  // namespace litert::omni::any2any::minicpm_o_5_5
