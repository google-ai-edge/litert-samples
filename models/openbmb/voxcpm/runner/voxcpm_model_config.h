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

#ifndef MODELS_OPENBMB_VOXCPM_RUNNER_VOXCPM_MODEL_CONFIG_H_
#define MODELS_OPENBMB_VOXCPM_RUNNER_VOXCPM_MODEL_CONFIG_H_

#include <cstdint>
#include <optional>

#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "litert/cc/options/litert_gpu_options.h"

namespace litert::omni::tts::voxcpm {

// Default `openbmb/VoxCPM1.5` hyperparameters.
inline constexpr int kDefaultHiddenSize = 1024;
inline constexpr int kDefaultFeatDim = 64;
inline constexpr int kDefaultPatchSize = 4;
inline constexpr int kDefaultAudioStartTokenId = 101;
inline constexpr int kDefaultMaxCacheLength = 512;
inline constexpr int kDefaultPrefillChunkSize = 64;
inline constexpr int kDefaultMinPatches = 2;
inline constexpr int kDefaultMaxPatches = 400;
inline constexpr int kDefaultCfmNumTimesteps = 10;
inline constexpr float kDefaultCfmCfgValue = 2.0f;
inline constexpr float kDefaultCfmSwayCoef = 1.0f;
inline constexpr bool kDefaultUseCfgZeroStar = true;
inline constexpr int kDefaultVaeHopLength = 1764;
inline constexpr int kDefaultVaeOverlapFrames = 21;
inline constexpr int kDefaultVaeChunkFrames = 32;
inline constexpr int kDefaultVaeShortChunkFrames = 12;
inline constexpr int kDefaultSampleRateHz = 44100;
inline constexpr uint64_t kDefaultSeed = 0;

// Upper bound on UnifiedCFM Euler denoising steps per patch.
inline constexpr int kMaxCfmNumTimesteps = 10000;

// `ModelResources` keys for the 6 compiled VoxCPM1.5 TFLite subgraphs.
inline constexpr absl::string_view kResourceTextEmbedder =
    "voxcpm_text_embedder";
inline constexpr absl::string_view kResourceTslm = "voxcpm_tslm";
inline constexpr absl::string_view kResourceRalm = "voxcpm_ralm";
inline constexpr absl::string_view kResourceLocEnc = "voxcpm_loc_enc";
inline constexpr absl::string_view kResourceLocDit = "voxcpm_loc_dit";
inline constexpr absl::string_view kResourceAudioVaeDecoder =
    "voxcpm_audio_vae_decoder";

// Canonical TFLite signature names.
inline constexpr absl::string_view kSignaturePrefill = "prefill";
inline constexpr absl::string_view kSignatureDecode = "decode";
inline constexpr absl::string_view kSignatureVaeChunk = "decode_chunk";
inline constexpr absl::string_view kSignatureVaeShort = "decode_short";

// Runtime configuration for OpenBMB VoxCPM1.5 zero-shot TTS inference.
struct VoxCpmModelConfig {
  int hidden_size = kDefaultHiddenSize;
  int feat_dim = kDefaultFeatDim;
  int patch_size = kDefaultPatchSize;
  int audio_start_token_id = kDefaultAudioStartTokenId;
  int max_cache_length = kDefaultMaxCacheLength;
  int prefill_chunk_size = kDefaultPrefillChunkSize;
  int min_patches = kDefaultMinPatches;
  int max_patches = kDefaultMaxPatches;
  int cfm_num_timesteps = kDefaultCfmNumTimesteps;
  float cfm_cfg_value = kDefaultCfmCfgValue;
  float cfm_sway_coef = kDefaultCfmSwayCoef;
  bool use_cfg_zero_star = kDefaultUseCfgZeroStar;
  int vae_hop_length = kDefaultVaeHopLength;
  int vae_overlap_frames = kDefaultVaeOverlapFrames;
  int vae_chunk_frames = kDefaultVaeChunkFrames;
  int vae_short_chunk_frames = kDefaultVaeShortChunkFrames;
  int sample_rate_hz = kDefaultSampleRateHz;
  uint64_t default_seed = kDefaultSeed;
  // If true, forces FP32 precision on GPU unless overridden per subgraph.
  bool force_fp32_on_gpu = false;
  // Optional GPU precision overrides (model-wide and per subgraph).
  std::optional<GpuOptions::Precision> gpu_precision;
  std::optional<GpuOptions::Precision> tslm_gpu_precision;
  std::optional<GpuOptions::Precision> ralm_gpu_precision;
  std::optional<GpuOptions::Precision> loc_enc_gpu_precision;
  std::optional<GpuOptions::Precision> loc_dit_gpu_precision;
};

// Validates that all VoxCPM1.5 configuration fields are in range and that
// derived buffer sizes do not overflow `size_t`.
absl::Status ValidateVoxCpmModelConfig(const VoxCpmModelConfig& config);

}  // namespace litert::omni::tts::voxcpm

#endif  // MODELS_OPENBMB_VOXCPM_RUNNER_VOXCPM_MODEL_CONFIG_H_
