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

#ifndef MODELS_OPENBMB_VOXCPM_RUNNER_AUDIO_VAE_DECODER_STAGE_H_
#define MODELS_OPENBMB_VOXCPM_RUNNER_AUDIO_VAE_DECODER_STAGE_H_

#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "models/openbmb/voxcpm/runner/io_types.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"
#include "omni/text2speech/vocoder.h"

namespace litert::omni::tts::voxcpm {

// Causal overlap-streaming AudioVAE decoder stage for OpenBMB VoxCPM1.5.
//
// Consumes channel-first `LatentPatch` frames (`[feat_dim, patch_size]`),
// maintains a rolling left-context history of up to `vae_overlap_frames`
// previously decoded latent frames, runs `decode_short` (when available and
// `context + new <= vae_short_chunk_frames`) or `decode_chunk`, slices out only
// the newly decoded samples `[context * hop, (context + new) * hop)`, and emits
// `AudioOutput` chunks at `sample_rate_hz` (default 44,100 Hz).
class AudioVaeDecoderStage : public Vocoder {
 public:
  // Configuration for AudioVAE signature selection and overlap streaming.
  struct Config {
    VoxCpmModelConfig model_config;
    // Primary AudioVAE chunk signature (`[1, D, vae_chunk_frames]`). Empty
    // selects the model's default signature.
    std::string chunk_signature = std::string(kSignatureVaeChunk);
    // Optional short-chunk signature (`[1, D, vae_short_chunk_frames]`) used
    // when `context_frames + new_frames <= vae_short_chunk_frames`.
    std::optional<std::string> short_signature;
  };

  // Creates an `AudioVaeDecoderStage` consuming patches from `latent_source`.
  //
  // `latent_source` must outlive this stage.
  static absl::StatusOr<std::unique_ptr<AudioVaeDecoderStage>> Create(
      Stage<LatentPatch>* absl_nonnull latent_source, Config config,
      std::unique_ptr<LiteRtRunner> absl_nonnull vae_runner);

  ~AudioVaeDecoderStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;
  void ResetInternal() override;

 private:
  AudioVaeDecoderStage(Stage<LatentPatch>* absl_nonnull latent_source,
                       Config config,
                       std::unique_ptr<LiteRtRunner> absl_nonnull vae_runner);

  absl::Status InitBuffers();
  absl::Status IngestPatch(const LatentPatch& patch);
  absl::Status DecodeReadyChunks(bool flush);
  absl::Status DecodeWindow(int new_frames);

  Stage<LatentPatch>& latent_source_;
  const Config config_;
  std::unique_ptr<LiteRtRunner> vae_runner_;

  std::vector<TensorBuffer> chunk_in_;
  std::vector<TensorBuffer> chunk_out_;
  std::vector<TensorBuffer> short_in_;
  std::vector<TensorBuffer> short_out_;

  // Rolling causal left-context frames (each length `feat_dim`), size at most
  // `vae_overlap_frames`.
  std::deque<std::vector<float>> history_frames_;
  // Newly received, not-yet-decoded frames (each length `feat_dim`).
  std::deque<std::vector<float>> pending_frames_;
};

}  // namespace litert::omni::tts::voxcpm

#endif  // MODELS_OPENBMB_VOXCPM_RUNNER_AUDIO_VAE_DECODER_STAGE_H_
