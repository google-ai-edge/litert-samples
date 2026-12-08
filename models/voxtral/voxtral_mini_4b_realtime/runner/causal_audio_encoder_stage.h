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

#ifndef MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_CAUSAL_AUDIO_ENCODER_STAGE_H_
#define MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_CAUSAL_AUDIO_ENCODER_STAGE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/io_types.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/stage.h"

namespace litert::omni::speech2text {

// Stateful streaming causal audio encoder stage for Voxtral-Mini-4B-Realtime.
//
// Wraps the `tf_lite_audio_encoder` `CompiledModel` (`"encode"` signature)
// using strict named tensor lookup (zero positional fallback) and zero-copy
// ping-pong double buffering across:
//   - `conv1_state`: `Float32 [1, n_mels, 2]` (`[1, 128, 2]`)
//   - `conv2_state`: `Float32 [1, encoder_dim, 1]` (`[1, 1280, 1]`)
//   - `cache_k`: `Float32 [1, encoder_layers * encoder_heads,
//                         encoder_sliding_window, encoder_head_dim]`
//   - `cache_v`: `Float32 [1, encoder_layers * encoder_heads,
//                         encoder_sliding_window, encoder_head_dim]`
//   - `pos`: `Int32 [1]` (advancing by `encoder_downsample_factor = 4` per
//            80 ms audio token)
//
// Handles one utterance per `Reset()`.
class CausalAudioEncoderStage
    : public SingleThreadedStageWithDeque<VoxtralAudioToken> {
 public:
  static absl::StatusOr<std::unique_ptr<CausalAudioEncoderStage>> Create(
      const VoxtralRealtimeModelConfig& config,
      Stage<VoxtralMelChunk>* absl_nonnull upstream,
      CompiledModel* absl_nonnull encoder_model);

  ~CausalAudioEncoderStage() override = default;

 protected:
  void ResetInternal() override;
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;

 private:
  static constexpr size_t kNumStateTensors = 4;

  struct EncodeBinding {
    size_t signature_index = 0;
    size_t mel_in_idx = 0;
    size_t pos_in_idx = 0;
    size_t embeds_out_idx = 0;
    std::array<size_t, kNumStateTensors> state_in_idx{};
    std::array<size_t, kNumStateTensors> state_out_idx{};
    std::array<std::vector<TensorBuffer>, 2> inputs;
    std::array<std::vector<TensorBuffer>, 2> outputs;
  };

  static absl::Status ResolveEncodeIndices(const CompiledModel& encoder_model,
                                           size_t signature_index,
                                           EncodeBinding& binding);
  static absl::Status ValidateEncodeBuffers(
      const VoxtralRealtimeModelConfig& config, const EncodeBinding& binding);
  static absl::Status WirePingPongBank(EncodeBinding& binding);
  static absl::StatusOr<EncodeBinding> BuildEncodeBinding(
      const VoxtralRealtimeModelConfig& config,
      const CompiledModel& encoder_model);

  CausalAudioEncoderStage(const VoxtralRealtimeModelConfig& config,
                          Stage<VoxtralMelChunk>* absl_nonnull upstream,
                          CompiledModel* absl_nonnull encoder_model,
                          EncodeBinding encode_binding);

  absl::Status ZeroAllStateBuffers();
  absl::Status RunSingleStep(const VoxtralMelChunk& chunk);

  const VoxtralRealtimeModelConfig config_;
  Stage<VoxtralMelChunk>* const absl_nonnull upstream_;
  CompiledModel* const absl_nonnull encoder_model_;
  EncodeBinding encode_binding_;

  int active_bank_ = 0;
  int32_t encoder_pos_ = 0;
};

}  // namespace litert::omni::speech2text

#endif  // MODELS_VOXTRAL_VOXTRAL_MINI_4B_REALTIME_RUNNER_CAUSAL_AUDIO_ENCODER_STAGE_H_
