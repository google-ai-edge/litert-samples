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

#ifndef MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_MODEL_CONFIG_H_
#define MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_MODEL_CONFIG_H_

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge.pb.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/options/litert_gpu_options.h"

namespace litert::omni::any2any {
namespace cosmos3_edge {

// Named `GenericBinaryData` section keys inside the `.litertlm` container.
inline constexpr absl::string_view kSectionGenDit = "cosmos3_gen_dit";
inline constexpr absl::string_view kSectionVaeDecoder = "cosmos3_vae_decoder";

// Multi-signature names on `tf_lite_llm_backbone`.
inline constexpr absl::string_view kSigPrefill = "prefill";
inline constexpr absl::string_view kSigDecode = "decode";
inline constexpr absl::string_view kSigEncodeForGen = "encode_for_gen";

// `nvidia/Cosmos3-Edge` special token literals and fallback IDs
// (`tokenizer_config.json`).
inline constexpr absl::string_view kPadToken = "<unk>";
inline constexpr absl::string_view kBosToken = "<s>";
inline constexpr absl::string_view kImStartToken = "<|im_start|>";
inline constexpr absl::string_view kImEndToken = "<|im_end|>";
inline constexpr absl::string_view kThinkStartToken = "<think>";
inline constexpr absl::string_view kThinkEndToken = "</think>";
inline constexpr absl::string_view kVideoPadToken = "<|video_pad|>";
inline constexpr absl::string_view kImagePadToken = "<|image_pad|>";
inline constexpr absl::string_view kVisionStartToken = "<|vision_start|>";
inline constexpr absl::string_view kVisionEndToken = "<|vision_end|>";

inline constexpr int kPadTokenId = 0;
inline constexpr int kBosTokenId = 1;
inline constexpr int kImStartTokenId = 10;
inline constexpr int kImEndTokenId = 11;
inline constexpr int kEosTokenId = kImEndTokenId;
inline constexpr int kThinkStartTokenId = 12;
inline constexpr int kThinkEndTokenId = 13;
inline constexpr int kVideoPadTokenId = 18;
inline constexpr int kImagePadTokenId = 19;
inline constexpr int kVisionStartTokenId = 20;
inline constexpr int kVisionEndTokenId = 21;

// Internal non-vocab sentinel marking a continuous vision embedding slot inside
// `Cosmos3EdgeEmbeddingSegment::token_ids` and `Cosmos3EdgeFrontendChunk`.
inline constexpr int kImageEmbedSentinelTokenId = -100;

// Additive attention mask fill value safe in both FP16 GPU (leaves margin
// below `-65504` when summed with negative scores) and FP32 CPU
// (`exp(-1e4) == 0`).
inline constexpr float kMaskedAttentionLogit = -1e4f;

// Default `nvidia/Cosmos3-Edge` understanding / MoT hyperparameters.
inline constexpr int kDefaultHiddenSize = 2048;
inline constexpr int kDefaultVocabSize = 131072;
inline constexpr int kDefaultNumHiddenLayers = 28;
inline constexpr int kDefaultNumKeyValueHeads = 8;
inline constexpr int kDefaultHeadDim = 128;
inline constexpr int kDefaultTemporalModalityMargin = 15000;

// Default vision encoder hyperparameters (`256 / 16 = 16` raw grid, `16 / 2 =
// 8` merged grid -> `64` vision tokens of dim `2048`).
inline constexpr int kDefaultVisionImageSize = 256;
inline constexpr int kDefaultVisionPatchSize = 16;
inline constexpr int kDefaultSpatialMergeSize = 2;

// Default generation expert and Wan2.2 48-channel VAE hyperparameters.
inline constexpr int kDefaultGenImageSize = 256;
inline constexpr int kDefaultGenSeqLen = 128;
inline constexpr int kDefaultLatentChannels = 48;
inline constexpr int kDefaultVaeScaleFactorSpatial = 16;
inline constexpr int kDefaultLatentPatchSize = 2;

// Default UniPC-2 flow-matching scheduler hyperparameters.
inline constexpr int kDefaultInferenceSteps = 20;
inline constexpr float kDefaultCfgWeight = 6.0f;
inline constexpr bool kDefaultUseKarrasSigmas = true;
inline constexpr float kDefaultFlowShift = 1.0f;
inline constexpr float kDefaultSigmaMin = 0.147f;
inline constexpr float kDefaultSigmaMax = 200.0f;
inline constexpr int kDefaultNumTrainTimesteps = 1000;
inline constexpr float kDefaultTimestepScale = 0.001f;

// Default KV cache and generation settings.
inline constexpr int kDefaultCacheLength = 512;
inline constexpr int kDefaultPrefillChunkSize = 128;
inline constexpr int kDefaultMaxNewTokens = 256;

// Wan2.2 48-channel VAE per-channel mean (`vae/config.json`).
inline constexpr std::array<float, 48> kDefaultWan22LatentsMean = {
    -0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f,  0.1838f,
    0.1557f,  -0.1382f, 0.0542f,  0.2813f,  0.0891f,  0.157f,   -0.0098f,
    0.0375f,  -0.1825f, -0.2246f, -0.1207f, -0.0698f, 0.5109f,  0.2665f,
    -0.2108f, -0.2158f, 0.2502f,  -0.2055f, -0.0322f, 0.1109f,  0.1567f,
    -0.0729f, 0.0899f,  -0.2799f, -0.123f,  -0.0313f, -0.1649f, 0.0117f,
    0.0723f,  -0.2839f, -0.2083f, -0.052f,  0.3748f,  0.0152f,  0.1957f,
    0.1433f,  -0.2944f, 0.3573f,  -0.0548f, -0.1681f, -0.0667f,
};

// Wan2.2 48-channel VAE per-channel standard deviation (`vae/config.json`).
inline constexpr std::array<float, 48> kDefaultWan22LatentsStd = {
    0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.499f,  0.4818f, 0.5013f,
    0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f,
    0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f,
    0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f,
    0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f,
    0.3971f, 1.06f,   0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f,
};

// Output of `BuildVlmMropePositionIds`.
struct VlmMropeResult {
  // Flattened `[3, 1, seq_len]` position IDs (`[t_0..t_{S-1}, h_0..h_{S-1},
  // w_0..w_{S-1}]`).
  std::vector<int32_t> position_ids;
  // Next 1D M-RoPE position index after consuming this sequence.
  int32_t next_pos = 0;
};

// Builds Mode A VLM 3D M-RoPE position IDs `[3, 1, seq_len]` matching
// `Cosmos3EdgeModel.get_rope_index`:
// - Text tokens (including `<|vision_start|>` and `<|vision_end|>`) receive
//   `[pos, pos, pos]` and advance `pos += 1`.
// - Each contiguous block of `llm_grid_h * llm_grid_w` sentinel vision tokens
//   (`kImageEmbedSentinelTokenId`) starting at `s = pos` receives `t = s`,
//   `h = s + r`, `w = s + c` and advances `pos = s + max(llm_grid_h,
//   llm_grid_w)`.
absl::StatusOr<VlmMropeResult> BuildVlmMropePositionIds(
    absl::Span<const int> token_ids, int llm_grid_h, int llm_grid_w,
    int32_t start_pos = 0);

// Builds `[3, 1, 1]` decode M-RoPE position IDs `[pos, pos, pos]`.
constexpr std::array<int32_t, 3> BuildDecodeMropePositionIds(int32_t pos) {
  return {pos, pos, pos};
}

// Builds Mode B understanding text prefix 3D M-RoPE position IDs
// `[3, 1, gen_seq_len]`: `[i, i, i]` for `0 <= i < active_und_len` and
// `[0, 0, 0]` for padded slots `i >= active_und_len`.
absl::StatusOr<std::vector<int32_t>> BuildGenTextMropePositionIds(
    int active_und_len, int gen_seq_len);

// Builds Mode B generated image latent 3D M-RoPE position IDs
// `[3, 1, patch_grid_h * patch_grid_w]` for single-frame (`grid_t = 1`)
// generation:
// - `t = active_und_len + temporal_modality_margin`
// - `h = r` (`0 <= r < patch_grid_h`)
// - `w = c` (`0 <= c < patch_grid_w`)
absl::StatusOr<std::vector<int32_t>> BuildGenVisionMropePositionIds(
    int active_und_len, int patch_grid_h, int patch_grid_w,
    int temporal_modality_margin = kDefaultTemporalModalityMargin);

}  // namespace cosmos3_edge

// Configuration parameters for the Cosmos3-Edge Any-to-Any pipeline.
struct Cosmos3EdgeModelConfig {
  // Understanding / MoT text backbone dimensions.
  int hidden_size = cosmos3_edge::kDefaultHiddenSize;
  int vocab_size = cosmos3_edge::kDefaultVocabSize;
  int num_hidden_layers = cosmos3_edge::kDefaultNumHiddenLayers;
  int num_key_value_heads = cosmos3_edge::kDefaultNumKeyValueHeads;
  int head_dim = cosmos3_edge::kDefaultHeadDim;
  int temporal_modality_margin = cosmos3_edge::kDefaultTemporalModalityMargin;

  // Vision encoder dimensions (`256 -> 16x16 raw -> 8x8 = 64 merged tokens`).
  int vision_image_size = cosmos3_edge::kDefaultVisionImageSize;
  int vision_patch_size = cosmos3_edge::kDefaultVisionPatchSize;
  int spatial_merge_size = cosmos3_edge::kDefaultSpatialMergeSize;

  // Generation expert and Wan2.2 48-channel VAE dimensions.
  int gen_image_size = cosmos3_edge::kDefaultGenImageSize;
  int gen_seq_len = cosmos3_edge::kDefaultGenSeqLen;
  int latent_channels = cosmos3_edge::kDefaultLatentChannels;
  int vae_scale_factor_spatial = cosmos3_edge::kDefaultVaeScaleFactorSpatial;
  int latent_patch_size = cosmos3_edge::kDefaultLatentPatchSize;

  // UniPC-2 flow-matching scheduler settings.
  int default_steps = cosmos3_edge::kDefaultInferenceSteps;
  float cfg_weight = cosmos3_edge::kDefaultCfgWeight;
  bool use_karras_sigmas = cosmos3_edge::kDefaultUseKarrasSigmas;
  float flow_shift = cosmos3_edge::kDefaultFlowShift;
  float sigma_min = cosmos3_edge::kDefaultSigmaMin;
  float sigma_max = cosmos3_edge::kDefaultSigmaMax;
  int num_train_timesteps = cosmos3_edge::kDefaultNumTrainTimesteps;
  float timestep_scale = cosmos3_edge::kDefaultTimestepScale;

  // Per-channel Wan2.2 VAE normalization vectors (`size == latent_channels`).
  std::vector<float> vae_latents_mean = {
      cosmos3_edge::kDefaultWan22LatentsMean.begin(),
      cosmos3_edge::kDefaultWan22LatentsMean.end()};
  std::vector<float> vae_latents_std = {
      cosmos3_edge::kDefaultWan22LatentsStd.begin(),
      cosmos3_edge::kDefaultWan22LatentsStd.end()};

  // Chat template and runtime mode settings.
  std::string system_prompt;
  bool enable_thinking = false;
  int cache_length = cosmos3_edge::kDefaultCacheLength;
  int prefill_chunk_size = cosmos3_edge::kDefaultPrefillChunkSize;
  int max_new_tokens = cosmos3_edge::kDefaultMaxNewTokens;
  bool generate_image = false;
  std::string negative_prompt;
  bool add_resolution_template = true;

  // Sampling parameters for Mode A autoregressive text decoding and Mode B RNG.
  bool do_sample = false;
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 50;
  uint64_t seed = 42;

  // If true, forces FP32 precision on GPU unless overridden per subgraph.
  bool force_fp32_on_gpu = false;
  // Optional GPU precision overrides (model-wide and per subgraph).
  std::optional<GpuOptions::Precision> gpu_precision;
  std::optional<GpuOptions::Precision> vision_gpu_precision;
  std::optional<GpuOptions::Precision> llm_gpu_precision;
  std::optional<GpuOptions::Precision> dit_gpu_precision;
  std::optional<GpuOptions::Precision> vae_gpu_precision;

  // Derived helper dimensions.
  int vision_grid_size() const { return vision_image_size / vision_patch_size; }
  int vision_raw_patches() const {
    return vision_grid_size() * vision_grid_size();
  }
  int vision_patch_dim() const {
    return vision_patch_size * vision_patch_size * 3;
  }
  int vision_llm_grid_size() const {
    return vision_grid_size() / spatial_merge_size;
  }
  int num_vision_tokens() const {
    return vision_llm_grid_size() * vision_llm_grid_size();
  }
  int gen_latent_size() const {
    return gen_image_size / vae_scale_factor_spatial;
  }
  int gen_patch_grid_size() const {
    return gen_latent_size() / latent_patch_size;
  }
  int num_gen_tokens() const {
    return gen_patch_grid_size() * gen_patch_grid_size();
  }
  int patch_latent_dim() const {
    return latent_channels * latent_patch_size * latent_patch_size;
  }
};

// Validates all `Cosmos3EdgeModelConfig` invariants and divisibility rules.
absl::Status ValidateCosmos3EdgeModelConfig(
    const Cosmos3EdgeModelConfig& config);

// Populates `config` from `proto` (`lm::proto::Cosmos3Edge`). When
// `latent_channels` changes from 48 without explicit `vae_latents_mean` /
// `vae_latents_std` overrides, resizes them to neutral `(0.0f, 1.0f)` defaults
// so synthetic tiny configs validate cleanly.
void PopulateCosmos3EdgeConfigFromProto(const lm::proto::Cosmos3Edge& proto,
                                        Cosmos3EdgeModelConfig& config);

}  // namespace litert::omni::any2any

#endif  // MODELS_COSMOS_COSMOS3_EDGE_RUNNER_COSMOS3_EDGE_MODEL_CONFIG_H_
