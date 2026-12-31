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

#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "litert/cc/options/litert_gpu_options.h"

namespace litert::omni::any2any::minicpm_o_5_5 {

absl::Status ValidateMiniCpmO5_5ModelConfig(
    const MiniCpmO5_5ModelConfig& config) {
  if (config.llm_hidden_size <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "llm_hidden_size must be positive, got ", config.llm_hidden_size));
  }
  if (config.llm_vocab_size <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "llm_vocab_size must be positive, got ", config.llm_vocab_size));
  }
  if (config.num_experts <= 0 || config.num_experts_per_tok <= 0 ||
      config.num_experts_per_tok > config.num_experts) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid MoE expert counts: num_experts=", config.num_experts,
        ", num_experts_per_tok=", config.num_experts_per_tok));
  }
  if (config.vision_patch_size <= 0 || config.vision_scale_resolution <= 0 ||
      config.vision_max_slice_nums <= 0 || config.num_image_queries <= 0 ||
      config.vision_size_divisor <= 0) {
    return absl::InvalidArgumentError(
        "Vision geometry parameters must be positive.");
  }
  if (config.vision_downsample_factor != 4 &&
      config.vision_downsample_factor != 16) {
    return absl::InvalidArgumentError(
        absl::StrCat("vision_downsample_factor must be 4 or 16, got ",
                     config.vision_downsample_factor));
  }
  if (config.audio_input_sample_rate_hz <= 0 ||
      config.audio_output_sample_rate_hz <= 0 || config.audio_pool_step <= 0) {
    return absl::InvalidArgumentError(
        "Audio sample rates and audio_pool_step must be positive.");
  }
  if (config.tts_hidden_size <= 0 || config.tts_vocab_size <= 0 ||
      config.tts_num_layers <= 0 || config.tts_max_cache_len <= 0 ||
      config.tts_text_chunk_size <= 0) {
    return absl::InvalidArgumentError(
        "TTS architecture parameters must be positive.");
  }
  if (config.tts_text_eos_token_id < 0 ||
      config.tts_text_eos_token_id >= config.llm_vocab_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("tts_text_eos_token_id (", config.tts_text_eos_token_id,
                     ") must be in [0, ", config.llm_vocab_size, ")."));
  }
  if (config.tts_audio_bos_token_id < 0 ||
      config.tts_audio_bos_token_id >= config.llm_vocab_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("tts_audio_bos_token_id (", config.tts_audio_bos_token_id,
                     ") must be in [0, ", config.llm_vocab_size, ")."));
  }
  if (config.vocoder_history_tokens < 0 || config.vocoder_chunk_tokens <= 0 ||
      config.vocoder_lookahead_tokens < 0 ||
      config.vocoder_samples_per_token <= 0) {
    return absl::InvalidArgumentError(
        "Vocoder window parameters must be valid.");
  }
  if (config.max_new_tokens <= 0 || config.max_tts_tokens <= 0) {
    return absl::InvalidArgumentError(
        "max_new_tokens and max_tts_tokens must be positive.");
  }
  if (config.max_num_tokens < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "max_num_tokens must be non-negative, got ", config.max_num_tokens));
  }
  if (config.llm_gpu_precision == GpuOptions::Precision::kFp16WithFp32Accum) {
    return absl::InvalidArgumentError(
        "llm_gpu_precision=fp16_32 is not supported by llm_backbone; use fp16 "
        "or fp32.");
  }
  return absl::OkStatus();
}

}  // namespace litert::omni::any2any::minicpm_o_5_5
