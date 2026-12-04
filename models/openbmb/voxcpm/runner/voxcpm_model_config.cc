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

#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"

#include <cmath>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::tts::voxcpm {
namespace {

absl::Status CheckPositive(int value, absl::string_view name) {
  if (value <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat(name, " must be positive, got ", value));
  }
  return absl::OkStatus();
}

absl::Status CheckNonNegative(int value, absl::string_view name) {
  if (value < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat(name, " must be non-negative, got ", value));
  }
  return absl::OkStatus();
}

absl::Status ValidateBufferBounds(const VoxCpmModelConfig& config) {
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({2, config.feat_dim, config.patch_size},
                           kMaxFloatBufferElements, "2 * feat_dim * patch_size")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({config.prefill_chunk_size, config.hidden_size},
                           kMaxFloatBufferElements,
                           "prefill_chunk_size * hidden_size")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({config.vae_chunk_frames, config.feat_dim},
                           kMaxFloatBufferElements,
                           "vae_chunk_frames * feat_dim")
          .status());
  return CheckedProductAtMost({config.vae_chunk_frames, config.vae_hop_length},
                              kMaxFloatBufferElements,
                              "vae_chunk_frames * vae_hop_length")
      .status();
}

}  // namespace

absl::Status ValidateVoxCpmModelConfig(const VoxCpmModelConfig& config) {
  ABSL_RETURN_IF_ERROR(CheckPositive(config.hidden_size, "hidden_size"));
  ABSL_RETURN_IF_ERROR(CheckPositive(config.feat_dim, "feat_dim"));
  ABSL_RETURN_IF_ERROR(CheckPositive(config.patch_size, "patch_size"));
  ABSL_RETURN_IF_ERROR(
      CheckNonNegative(config.audio_start_token_id, "audio_start_token_id"));
  ABSL_RETURN_IF_ERROR(
      CheckPositive(config.max_cache_length, "max_cache_length"));
  if (config.prefill_chunk_size <= 0 ||
      config.prefill_chunk_size > config.max_cache_length) {
    return absl::InvalidArgumentError(absl::StrCat(
        "prefill_chunk_size (", config.prefill_chunk_size,
        ") must be in [1, max_cache_length=", config.max_cache_length, "]."));
  }
  ABSL_RETURN_IF_ERROR(CheckNonNegative(config.min_patches, "min_patches"));
  ABSL_RETURN_IF_ERROR(CheckPositive(config.max_patches, "max_patches"));
  if (config.min_patches > config.max_patches) {
    return absl::InvalidArgumentError(absl::StrCat(
        "min_patches (", config.min_patches, ") must not exceed max_patches (",
        config.max_patches, ")."));
  }
  if (config.cfm_num_timesteps <= 0 ||
      config.cfm_num_timesteps > kMaxCfmNumTimesteps) {
    return absl::InvalidArgumentError(
        absl::StrCat("cfm_num_timesteps (", config.cfm_num_timesteps,
                     ") must be in [1, ", kMaxCfmNumTimesteps, "]."));
  }
  if (!std::isfinite(config.cfm_cfg_value) || config.cfm_cfg_value < 0.0f) {
    return absl::InvalidArgumentError(
        absl::StrCat("cfm_cfg_value must be finite and non-negative, got ",
                     config.cfm_cfg_value));
  }
  if (!std::isfinite(config.cfm_sway_coef)) {
    return absl::InvalidArgumentError("cfm_sway_coef must be finite.");
  }
  ABSL_RETURN_IF_ERROR(CheckPositive(config.vae_hop_length, "vae_hop_length"));
  ABSL_RETURN_IF_ERROR(
      CheckNonNegative(config.vae_overlap_frames, "vae_overlap_frames"));
  if (config.vae_chunk_frames <= config.vae_overlap_frames) {
    return absl::InvalidArgumentError(absl::StrCat(
        "vae_chunk_frames (", config.vae_chunk_frames,
        ") must exceed vae_overlap_frames (", config.vae_overlap_frames, ")."));
  }
  if (config.vae_short_chunk_frames <= 0 ||
      config.vae_short_chunk_frames > config.vae_chunk_frames) {
    return absl::InvalidArgumentError(absl::StrCat(
        "vae_short_chunk_frames (", config.vae_short_chunk_frames,
        ") must be in [1, vae_chunk_frames=", config.vae_chunk_frames, "]."));
  }
  ABSL_RETURN_IF_ERROR(CheckPositive(config.sample_rate_hz, "sample_rate_hz"));
  return ValidateBufferBounds(config);
}

}  // namespace litert::omni::tts::voxcpm
