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

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge.pb.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::any2any {
namespace cosmos3_edge {
namespace {

absl::Status FillImageMropeBlock(absl::Span<const int> token_ids, size_t idx,
                                 int llm_grid_h, int llm_grid_w,
                                 int32_t start_s, std::vector<int32_t>& pos) {
  const size_t seq_len = token_ids.size();
  const uint64_t tokens_per_image_u64 =
      static_cast<uint64_t>(llm_grid_h) * static_cast<uint64_t>(llm_grid_w);
  if (tokens_per_image_u64 > static_cast<uint64_t>(seq_len - idx)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "BuildVlmMropePositionIds: truncated image sentinel run starting at "
        "index ",
        idx, " (expected ", tokens_per_image_u64, " tokens)."));
  }
  const size_t tokens_per_image = static_cast<size_t>(tokens_per_image_u64);
  for (size_t k = 0; k < tokens_per_image; ++k) {
    if (token_ids[idx + k] != kImageEmbedSentinelTokenId) {
      return absl::InvalidArgumentError(absl::StrCat(
          "BuildVlmMropePositionIds: image sentinel run at index ", idx,
          " has only ", k, " tokens (expected ", tokens_per_image, ")."));
    }
  }
  size_t offset = 0;
  for (int r = 0; r < llm_grid_h; ++r) {
    for (int c = 0; c < llm_grid_w; ++c) {
      const size_t p = idx + offset;
      pos[p] = start_s;
      pos[seq_len + p] = start_s + r;
      pos[2 * seq_len + p] = start_s + c;
      ++offset;
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<VlmMropeResult> BuildVlmMropePositionIds(
    absl::Span<const int> token_ids, int llm_grid_h, int llm_grid_w,
    int32_t start_pos) {
  if (llm_grid_h <= 0 || llm_grid_w <= 0 || start_pos < 0) {
    return absl::InvalidArgumentError(
        "BuildVlmMropePositionIds: llm_grid_h/w must be > 0 and start_pos >= "
        "0.");
  }

  const size_t seq_len = token_ids.size();
  const uint64_t tokens_per_image_u64 =
      static_cast<uint64_t>(llm_grid_h) * static_cast<uint64_t>(llm_grid_w);
  std::vector<int32_t> pos(3 * seq_len, 0);
  int32_t current_pos = start_pos;

  size_t idx = 0;
  while (idx < seq_len) {
    if (token_ids[idx] != kImageEmbedSentinelTokenId) {
      pos[idx] = current_pos;
      pos[seq_len + idx] = current_pos;
      pos[2 * seq_len + idx] = current_pos;
      ++current_pos;
      ++idx;
      continue;
    }
    ABSL_RETURN_IF_ERROR(FillImageMropeBlock(token_ids, idx, llm_grid_h,
                                             llm_grid_w, current_pos, pos));
    current_pos += std::max(llm_grid_h, llm_grid_w);
    idx += static_cast<size_t>(tokens_per_image_u64);
  }

  return VlmMropeResult{
      .position_ids = std::move(pos),
      .next_pos = current_pos,
  };
}

absl::StatusOr<std::vector<int32_t>> BuildGenTextMropePositionIds(
    int active_und_len, int gen_seq_len) {
  if (gen_seq_len <= 0) {
    return absl::InvalidArgumentError(
        "BuildGenTextMropePositionIds: gen_seq_len must be > 0.");
  }
  if (active_und_len < 0 || active_und_len > gen_seq_len) {
    return absl::InvalidArgumentError(
        absl::StrCat("BuildGenTextMropePositionIds: active_und_len (",
                     active_und_len, ") must be in [0, ", gen_seq_len, "]."));
  }
  const size_t seq = static_cast<size_t>(gen_seq_len);
  std::vector<int32_t> pos(3 * seq, 0);
  for (int i = 0; i < active_und_len; ++i) {
    const size_t idx = static_cast<size_t>(i);
    pos[idx] = i;
    pos[seq + idx] = i;
    pos[2 * seq + idx] = i;
  }
  return pos;
}

absl::StatusOr<std::vector<int32_t>> BuildGenVisionMropePositionIds(
    int active_und_len, int patch_grid_h, int patch_grid_w,
    int temporal_modality_margin) {
  if (active_und_len < 0) {
    return absl::InvalidArgumentError(
        "BuildGenVisionMropePositionIds: active_und_len must be >= 0.");
  }
  if (patch_grid_h <= 0 || patch_grid_w <= 0) {
    return absl::InvalidArgumentError(
        "BuildGenVisionMropePositionIds: patch_grid_h and patch_grid_w must be "
        "> 0.");
  }
  if (temporal_modality_margin < 0) {
    return absl::InvalidArgumentError(
        "BuildGenVisionMropePositionIds: temporal_modality_margin must be >= "
        "0.");
  }

  if (static_cast<int64_t>(active_und_len) >
      std::numeric_limits<int32_t>::max() - temporal_modality_margin) {
    return absl::InvalidArgumentError(
        "BuildGenVisionMropePositionIds: active_und_len + "
        "temporal_modality_margin overflows int32.");
  }
  const uint64_t num_tokens_u64 =
      static_cast<uint64_t>(patch_grid_h) * static_cast<uint64_t>(patch_grid_w);
  if (num_tokens_u64 >
      std::numeric_limits<size_t>::max() / (3 * sizeof(int32_t))) {
    return absl::InvalidArgumentError(
        "BuildGenVisionMropePositionIds: patch grid overflows position buffer "
        "bounds.");
  }
  const size_t num_tokens = static_cast<size_t>(num_tokens_u64);
  std::vector<int32_t> pos(3 * num_tokens, 0);
  const int32_t t_val = active_und_len + temporal_modality_margin;
  size_t idx = 0;
  for (int r = 0; r < patch_grid_h; ++r) {
    for (int c = 0; c < patch_grid_w; ++c) {
      pos[idx] = t_val;
      pos[num_tokens + idx] = r;
      pos[2 * num_tokens + idx] = c;
      ++idx;
    }
  }
  return pos;
}

}  // namespace cosmos3_edge

namespace {

constexpr int64_t kMaxInt32 = std::numeric_limits<int>::max();
constexpr int64_t kMaxFloatTensorElems =
    static_cast<int64_t>(kMaxFloatBufferElements);
constexpr int kMaxAutoFillLatentChannels = 4096;

absl::Status ValidateLlmAndMropeConfig(const Cosmos3EdgeModelConfig& config) {
  if (config.hidden_size <= 0 || config.vocab_size <= 0 ||
      config.num_hidden_layers <= 0 || config.num_key_value_heads <= 0) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeModelConfig: LLM dimensions must all be positive.");
  }
  if (config.head_dim <= 0 || config.head_dim % 2 != 0) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeModelConfig: head_dim must be positive and even.");
  }
  if (config.temporal_modality_margin < 0) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeModelConfig: temporal_modality_margin must be >= 0.");
  }
  ABSL_RETURN_IF_ERROR(CheckedProductAtMost({2, config.num_hidden_layers},
                                            kMaxInt32, "2 * num_hidden_layers")
                           .status());
  ABSL_RETURN_IF_ERROR(
      CheckedNonNegSum(config.gen_seq_len, config.temporal_modality_margin,
                       kMaxInt32, "gen_seq_len + temporal_modality_margin")
          .status());
  return absl::OkStatus();
}

absl::Status ValidateVisionAndGenGridConfig(
    const Cosmos3EdgeModelConfig& config) {
  if (config.vision_image_size <= 0 || config.vision_patch_size <= 0 ||
      config.spatial_merge_size <= 0) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeModelConfig: vision dimensions must be positive.");
  }
  const int64_t vision_stride = static_cast<int64_t>(config.vision_patch_size) *
                                static_cast<int64_t>(config.spatial_merge_size);
  if (vision_stride > config.vision_image_size ||
      config.vision_image_size % vision_stride != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Cosmos3EdgeModelConfig: vision_image_size (", config.vision_image_size,
        ") must be divisible by vision_patch_size * spatial_merge_size (",
        vision_stride, ")."));
  }
  if (config.gen_image_size <= 0 || config.gen_seq_len <= 0 ||
      config.latent_channels <= 0 || config.vae_scale_factor_spatial <= 0 ||
      config.latent_patch_size <= 0) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeModelConfig: generation dimensions must be positive.");
  }
  const int64_t gen_stride =
      static_cast<int64_t>(config.vae_scale_factor_spatial) *
      static_cast<int64_t>(config.latent_patch_size);
  if (gen_stride > config.gen_image_size ||
      config.gen_image_size % gen_stride != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Cosmos3EdgeModelConfig: gen_image_size (", config.gen_image_size,
        ") must be divisible by vae_scale_factor_spatial * latent_patch_size (",
        gen_stride, ")."));
  }
  if (config.vae_latents_mean.size() !=
          static_cast<size_t>(config.latent_channels) ||
      config.vae_latents_std.size() !=
          static_cast<size_t>(config.latent_channels)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Cosmos3EdgeModelConfig: vae_latents_mean (",
        config.vae_latents_mean.size(), ") and vae_latents_std (",
        config.vae_latents_std.size(), ") must match latent_channels (",
        config.latent_channels, ")."));
  }
  return absl::OkStatus();
}

absl::Status ValidateDerivedTensorBounds(const Cosmos3EdgeModelConfig& config) {
  const int64_t v_grid = config.vision_image_size / config.vision_patch_size;
  const int64_t v_llm = v_grid / config.spatial_merge_size;
  const int64_t g_lat = config.gen_image_size / config.vae_scale_factor_spatial;
  const int64_t g_grid = g_lat / config.latent_patch_size;

  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({v_grid, v_grid}, kMaxInt32, "vision_raw_patches")
          .status());
  ABSL_RETURN_IF_ERROR(CheckedProductAtMost({config.vision_patch_size,
                                             config.vision_patch_size, 3},
                                            kMaxInt32, "vision_patch_dim")
                           .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({v_llm, v_llm}, kMaxInt32, "num_vision_tokens")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({g_grid, g_grid}, kMaxInt32, "num_gen_tokens")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({config.latent_channels, config.latent_patch_size,
                            config.latent_patch_size},
                           kMaxInt32, "patch_latent_dim")
          .status());

  const int64_t num_gen = g_grid * g_grid;
  const int64_t patch_dim = static_cast<int64_t>(config.latent_channels) *
                            config.latent_patch_size * config.latent_patch_size;
  ABSL_RETURN_IF_ERROR(CheckedNonNegSum(config.gen_seq_len, num_gen,
                                        kMaxFloatTensorElems,
                                        "gen_seq_len + num_gen_tokens")
                           .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost(
          {config.num_hidden_layers, config.num_key_value_heads,
           config.gen_seq_len, config.head_dim},
          kMaxFloatTensorElems, "gen_und_kv_elems")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost(
          {config.num_key_value_heads, config.cache_length, config.head_dim},
          kMaxFloatTensorElems, "vlm_kv_elems")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({config.prefill_chunk_size, config.hidden_size},
                           kMaxFloatTensorElems, "prefill_embeds_elems")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({config.prefill_chunk_size, config.cache_length},
                           kMaxFloatTensorElems, "prefill_mask_elems")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({config.gen_seq_len, config.gen_seq_len},
                           kMaxFloatTensorElems, "gen_causal_mask_elems")
          .status());
  ABSL_RETURN_IF_ERROR(CheckedProductAtMost({num_gen, patch_dim},
                                            kMaxFloatTensorElems,
                                            "gen_latent_elems")
                           .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({config.gen_image_size, config.gen_image_size, 3},
                           kMaxFloatTensorElems, "gen_image_rgb_elems")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost(
          {config.vision_image_size, config.vision_image_size, 3},
          kMaxFloatTensorElems, "vision_image_rgb_elems")
          .status());
  return absl::OkStatus();
}

absl::Status ValidateSchedulerAndRuntimeConfig(
    const Cosmos3EdgeModelConfig& config) {
  if (config.default_steps <= 0) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeModelConfig: default_steps must be positive.");
  }
  if (!(config.cfg_weight >= 0.0f) || !std::isfinite(config.cfg_weight)) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeModelConfig: cfg_weight must be finite and >= 0.");
  }
  if (!(config.flow_shift > 0.0f) || !std::isfinite(config.flow_shift) ||
      !(config.sigma_min > 0.0f) || !(config.sigma_max > config.sigma_min) ||
      !std::isfinite(config.sigma_min) || !std::isfinite(config.sigma_max) ||
      config.num_train_timesteps <= 1 || !(config.timestep_scale > 0.0f) ||
      !std::isfinite(config.timestep_scale)) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeModelConfig: invalid UniPC scheduler parameters.");
  }
  if (config.cache_length <= 0 || config.prefill_chunk_size <= 0 ||
      config.prefill_chunk_size > config.cache_length ||
      config.cache_length % config.prefill_chunk_size != 0) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeModelConfig: cache_length must be a positive multiple of "
        "prefill_chunk_size.");
  }
  if (config.max_new_tokens <= 0) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeModelConfig: max_new_tokens must be positive.");
  }
  return absl::OkStatus();
}

void PopulateLlmAndVisionProtoFields(const lm::proto::Cosmos3Edge& proto,
                                     Cosmos3EdgeModelConfig& config) {
  if (proto.has_hidden_size() && proto.hidden_size() > 0) {
    config.hidden_size = proto.hidden_size();
  }
  if (proto.has_vocab_size() && proto.vocab_size() > 0) {
    config.vocab_size = proto.vocab_size();
  }
  if (proto.has_num_hidden_layers() && proto.num_hidden_layers() > 0) {
    config.num_hidden_layers = proto.num_hidden_layers();
  }
  if (proto.has_num_key_value_heads() && proto.num_key_value_heads() > 0) {
    config.num_key_value_heads = proto.num_key_value_heads();
  }
  if (proto.has_head_dim() && proto.head_dim() > 0) {
    config.head_dim = proto.head_dim();
  }
  if (proto.has_temporal_modality_margin() &&
      proto.temporal_modality_margin() >= 0) {
    config.temporal_modality_margin = proto.temporal_modality_margin();
  }
  if (proto.has_vision_image_size() && proto.vision_image_size() > 0) {
    config.vision_image_size = proto.vision_image_size();
  }
  if (proto.has_vision_patch_size() && proto.vision_patch_size() > 0) {
    config.vision_patch_size = proto.vision_patch_size();
  }
  if (proto.has_spatial_merge_size() && proto.spatial_merge_size() > 0) {
    config.spatial_merge_size = proto.spatial_merge_size();
  }
}

void PopulateGenAndVaeProtoFields(const lm::proto::Cosmos3Edge& proto,
                                  Cosmos3EdgeModelConfig& config) {
  if (proto.has_gen_image_size() && proto.gen_image_size() > 0) {
    config.gen_image_size = proto.gen_image_size();
  }
  if (proto.has_gen_seq_len() && proto.gen_seq_len() > 0) {
    config.gen_seq_len = proto.gen_seq_len();
  }
  if (proto.has_latent_channels() && proto.latent_channels() > 0) {
    config.latent_channels = proto.latent_channels();
    if (config.latent_channels <= kMaxAutoFillLatentChannels) {
      if (proto.vae_latents_mean_size() == 0 &&
          config.vae_latents_mean.size() !=
              static_cast<size_t>(config.latent_channels)) {
        config.vae_latents_mean.assign(
            static_cast<size_t>(config.latent_channels), 0.0f);
      }
      if (proto.vae_latents_std_size() == 0 &&
          config.vae_latents_std.size() !=
              static_cast<size_t>(config.latent_channels)) {
        config.vae_latents_std.assign(
            static_cast<size_t>(config.latent_channels), 1.0f);
      }
    }
  }
  if (proto.has_vae_scale_factor_spatial() &&
      proto.vae_scale_factor_spatial() > 0) {
    config.vae_scale_factor_spatial = proto.vae_scale_factor_spatial();
  }
  if (proto.has_latent_patch_size() && proto.latent_patch_size() > 0) {
    config.latent_patch_size = proto.latent_patch_size();
  }
  if (proto.vae_latents_mean_size() > 0) {
    config.vae_latents_mean.assign(proto.vae_latents_mean().begin(),
                                   proto.vae_latents_mean().end());
  }
  if (proto.vae_latents_std_size() > 0) {
    config.vae_latents_std.assign(proto.vae_latents_std().begin(),
                                  proto.vae_latents_std().end());
  }
}

void PopulateSchedulerAndRuntimeProtoFields(const lm::proto::Cosmos3Edge& proto,
                                            Cosmos3EdgeModelConfig& config) {
  if (proto.has_default_steps() && proto.default_steps() > 0) {
    config.default_steps = proto.default_steps();
  }
  if (proto.has_cfg_weight() && proto.cfg_weight() >= 0.0f) {
    config.cfg_weight = proto.cfg_weight();
  }
  if (proto.has_use_karras_sigmas()) {
    config.use_karras_sigmas = proto.use_karras_sigmas();
  }
  if (proto.has_flow_shift() && proto.flow_shift() > 0.0f) {
    config.flow_shift = proto.flow_shift();
  }
  if (proto.has_sigma_min() && proto.sigma_min() > 0.0f) {
    config.sigma_min = proto.sigma_min();
  }
  if (proto.has_sigma_max() && proto.sigma_max() > 0.0f) {
    config.sigma_max = proto.sigma_max();
  }
  if (proto.has_num_train_timesteps() && proto.num_train_timesteps() > 1) {
    config.num_train_timesteps = proto.num_train_timesteps();
  }
  if (proto.has_timestep_scale() && proto.timestep_scale() > 0.0f) {
    config.timestep_scale = proto.timestep_scale();
  }
  if (proto.has_enable_thinking()) {
    config.enable_thinking = proto.enable_thinking();
  }
  if (proto.has_cache_length() && proto.cache_length() > 0) {
    config.cache_length = proto.cache_length();
  }
  if (proto.has_prefill_chunk_size() && proto.prefill_chunk_size() > 0) {
    config.prefill_chunk_size = proto.prefill_chunk_size();
  }
  if (proto.has_max_new_tokens() && proto.max_new_tokens() > 0) {
    config.max_new_tokens = proto.max_new_tokens();
  }
  if (proto.has_generate_image()) {
    config.generate_image = proto.generate_image();
  }
  if (proto.has_negative_prompt()) {
    config.negative_prompt = proto.negative_prompt();
  }
  if (proto.has_add_resolution_template()) {
    config.add_resolution_template = proto.add_resolution_template();
  }
}

}  // namespace

absl::Status ValidateCosmos3EdgeModelConfig(
    const Cosmos3EdgeModelConfig& config) {
  ABSL_RETURN_IF_ERROR(ValidateLlmAndMropeConfig(config));
  ABSL_RETURN_IF_ERROR(ValidateVisionAndGenGridConfig(config));
  ABSL_RETURN_IF_ERROR(ValidateSchedulerAndRuntimeConfig(config));
  return ValidateDerivedTensorBounds(config);
}

void PopulateCosmos3EdgeConfigFromProto(const lm::proto::Cosmos3Edge& proto,
                                        Cosmos3EdgeModelConfig& config) {
  PopulateLlmAndVisionProtoFields(proto, config);
  PopulateGenAndVaeProtoFields(proto, config);
  PopulateSchedulerAndRuntimeProtoFields(proto, config);
}

}  // namespace litert::omni::any2any
