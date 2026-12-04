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

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2.pb.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_format.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::any2any::nemotron_parse_2 {
namespace {

constexpr int64_t kMaxInt = std::numeric_limits<int>::max();

absl::Status ValidateVisionConfig(const NemotronParse2ModelConfig& config) {
  if (config.patch_size <= 0 || static_cast<int64_t>(config.patch_size) >
                                    kMaxInt / kNeckHorizontalStride) {
    return absl::InvalidArgumentError(
        absl::StrFormat("patch_size (%d) must be in [1, %d].",
                        config.patch_size, kMaxInt / kNeckHorizontalStride));
  }
  const int width_divisor = config.patch_size * kNeckHorizontalStride;
  if (config.image_height <= 0 ||
      config.image_height % config.patch_size != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "image_height (%d) must be a positive multiple of patch_size (%d).",
        config.image_height, config.patch_size));
  }
  if (config.image_width <= 0 || config.image_width % width_divisor != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "image_width (%d) must be a positive multiple of 4 * patch_size (%d).",
        config.image_width, width_divisor));
  }
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({3, config.image_height, config.image_width},
                           kMaxFloatBufferElements,
                           "Image buffer element count")
          .status());
  if (config.num_encoder_tokens <= 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("num_encoder_tokens must be positive, got %d.",
                        config.num_encoder_tokens));
  }
  return CheckedProductAtMost({config.num_encoder_tokens, config.hidden_size},
                              kMaxFloatBufferElements,
                              "Encoder hidden buffer element count")
      .status();
}

absl::Status ValidateDecoderConfig(const NemotronParse2ModelConfig& config) {
  if (config.hidden_size <= 0 || config.decoder_num_layers <= 0 ||
      config.decoder_num_heads <= 0 || config.decoder_head_dim <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Decoder dimensions must all be positive (hidden_size=%d, "
        "decoder_num_layers=%d, decoder_num_heads=%d, decoder_head_dim=%d).",
        config.hidden_size, config.decoder_num_layers, config.decoder_num_heads,
        config.decoder_head_dim));
  }
  if (static_cast<int64_t>(config.decoder_num_layers) > kMaxInt / 2) {
    return absl::InvalidArgumentError(
        absl::StrFormat("decoder_num_layers (%d) must not exceed %d.",
                        config.decoder_num_layers, kMaxInt / 2));
  }
  if (config.vocab_size <= 0 ||
      static_cast<int64_t>(config.vocab_size) > kMaxFloatBufferElements) {
    return absl::InvalidArgumentError(
        absl::StrFormat("vocab_size (%d) must be in [1, %d].",
                        config.vocab_size, kMaxFloatBufferElements));
  }
  if (config.max_cache_length <= 0 || config.max_new_tokens <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "max_cache_length (%d) and max_new_tokens (%d) must be positive.",
        config.max_cache_length, config.max_new_tokens));
  }
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({config.decoder_num_heads, config.num_encoder_tokens,
                            config.decoder_head_dim},
                           kMaxFloatBufferElements,
                           "Cross-KV buffer element count")
          .status());
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({config.decoder_num_heads, config.max_cache_length,
                            config.decoder_head_dim},
                           kMaxFloatBufferElements,
                           "Self-KV buffer element count")
          .status());
  if (config.bos_token_id < 0 || config.bos_token_id >= config.vocab_size ||
      config.pad_token_id < 0 || config.pad_token_id >= config.vocab_size ||
      config.eos_token_id < 0 || config.eos_token_id >= config.vocab_size) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Special token IDs (bos=%d, pad=%d, eos=%d) must lie in [0, %d).",
        config.bos_token_id, config.pad_token_id, config.eos_token_id,
        config.vocab_size));
  }
  if (!std::isfinite(config.repetition_penalty) ||
      config.repetition_penalty <= 0.0f) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "repetition_penalty must be finite and positive, got %f.",
        config.repetition_penalty));
  }
  if (config.default_prompt.empty()) {
    return absl::InvalidArgumentError("default_prompt must not be empty.");
  }
  return absl::OkStatus();
}

}  // namespace

int ComputeExpectedEncoderTokens(int image_height, int image_width,
                                 int patch_size) {
  if (image_height <= 0 || image_width <= 0 || patch_size <= 0) {
    return 0;
  }
  const int64_t width_divisor =
      static_cast<int64_t>(patch_size) * kNeckHorizontalStride;
  const int64_t h_patches = image_height / patch_size;
  const int64_t w_patches = image_width / width_divisor;
  const std::optional<int64_t> spatial_tokens =
      CheckedMultiplyAtMost(h_patches, w_patches, kMaxInt - 1);
  if (!spatial_tokens.has_value()) {
    return 0;
  }
  return static_cast<int>(*spatial_tokens + 1);
}

void PopulateNemotronParse2ConfigFromProto(
    const lm::proto::NemotronParse2& proto, NemotronParse2ModelConfig& config) {
  if (proto.has_image_height()) {
    config.image_height = proto.image_height();
  }
  if (proto.has_image_width()) {
    config.image_width = proto.image_width();
  }
  if (proto.has_patch_size()) {
    config.patch_size = proto.patch_size();
  }
  if ((proto.has_image_height() || proto.has_image_width() ||
       proto.has_patch_size()) &&
      !proto.has_num_encoder_tokens()) {
    config.num_encoder_tokens = ComputeExpectedEncoderTokens(
        config.image_height, config.image_width, config.patch_size);
  }
  if (proto.has_num_encoder_tokens()) {
    config.num_encoder_tokens = proto.num_encoder_tokens();
  }
  if (proto.has_hidden_size()) {
    config.hidden_size = proto.hidden_size();
  }
  if (proto.has_decoder_num_layers()) {
    config.decoder_num_layers = proto.decoder_num_layers();
  }
  if (proto.has_decoder_num_heads()) {
    config.decoder_num_heads = proto.decoder_num_heads();
  }
  if (proto.has_decoder_head_dim()) {
    config.decoder_head_dim = proto.decoder_head_dim();
  }
  if (proto.has_vocab_size()) {
    config.vocab_size = proto.vocab_size();
  }
  if (proto.has_max_cache_length()) {
    config.max_cache_length = proto.max_cache_length();
  }
  if (proto.has_max_new_tokens()) {
    config.max_new_tokens = proto.max_new_tokens();
  }
  if (proto.has_bos_token_id()) {
    config.bos_token_id = proto.bos_token_id();
  }
  if (proto.has_pad_token_id()) {
    config.pad_token_id = proto.pad_token_id();
  }
  if (proto.has_eos_token_id()) {
    config.eos_token_id = proto.eos_token_id();
  }
  if (proto.has_repetition_penalty()) {
    config.repetition_penalty = proto.repetition_penalty();
  }
  if (proto.has_default_prompt()) {
    config.default_prompt = proto.default_prompt();
  }
}

absl::Status ValidateNemotronParse2ModelConfig(
    const NemotronParse2ModelConfig& config) {
  if (config.generate_audio) {
    return absl::UnimplementedError(
        "Nemotron-Parse-2.0 does not support audio generation "
        "(--generate_audio=true).");
  }
  if (config.generate_image) {
    return absl::UnimplementedError(
        "Nemotron-Parse-2.0 does not support image generation "
        "(--generate_image=true).");
  }
  ABSL_RETURN_IF_ERROR(ValidateVisionConfig(config));
  return ValidateDecoderConfig(config);
}

}  // namespace litert::omni::any2any::nemotron_parse_2
