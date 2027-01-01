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

#ifndef MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_MINICPM_O_5_5_MODEL_CONFIG_H_
#define MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_MINICPM_O_5_5_MODEL_CONFIG_H_

#include <cstdint>
#include <optional>
#include <string>

#include "absl/status/status.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "runtime/executor/executor_settings_base.h"

namespace litert::omni::any2any::minicpm_o_5_5 {

// Architectural constants matching `openbmb/MiniCPM-o-5_5` `config.json` and
// `tokenizer.json`.
inline constexpr int kLlmHiddenSize = 2048;
inline constexpr int kLlmVocabSize = 248168;
inline constexpr int kNumExperts = 256;
inline constexpr int kNumExpertsPerTok = 8;

inline constexpr int kVisionScaleResolution = 448;
inline constexpr int kVisionPatchSize = 14;
inline constexpr int kVisionMaxSliceNums = 9;
inline constexpr int kNumImageQueries = 64;
inline constexpr int kVisionInsertLayerId = 6;
inline constexpr int kVisionDownsampleFactor = 16;
inline constexpr int kVisionSizeDivisor = 56;
inline constexpr bool kVisionUseSuperblock4x4 = true;

inline constexpr int kAudioInputSampleRateHz = 16000;
inline constexpr int kAudioOutputSampleRateHz = 24000;
inline constexpr int kAudioMelBins = 80;
inline constexpr int kAudioChunkFrames = 100;
inline constexpr int kAudioPoolStep = 5;

inline constexpr int kTtsHiddenSize = 768;
inline constexpr int kTtsVocabSize = 6562;
inline constexpr int kTtsNumLayers = 20;
inline constexpr int kTtsMaxCacheLen = 256;
inline constexpr int kTtsTextChunkSize = 20;
inline constexpr bool kTtsUseLlmHiddenState = false;
inline constexpr int kTtsEosTokenId = 6561;
inline constexpr int kTtsSilenceTokenId = 4218;

inline constexpr int kVocoderHistoryTokens = 4;
inline constexpr int kVocoderChunkTokens = 25;
inline constexpr int kVocoderLookaheadTokens = 3;
inline constexpr int kVocoderSamplesPerToken = 960;

// Exact special token IDs from `openbmb/MiniCPM-o-5_5/tokenizer.json`.
inline constexpr int kEosTokenId = 248044;           // `<|endoftext|>`
inline constexpr int kImStartTokenId = 248045;       // `<|im_start|>`
inline constexpr int kImEndTokenId = 248046;         // `<|im_end|>`
inline constexpr int kThinkStartTokenId = 248068;    // `<think>`
inline constexpr int kThinkEndTokenId = 248069;      // `</think>`
inline constexpr int kAudioStartTokenId = 248070;    // `<|audio_start|>`
inline constexpr int kAudioEndTokenId = 248071;      // `<|audio_end|>`
inline constexpr int kImageStartTokenId = 248078;    // `<image>`
inline constexpr int kImageEndTokenId = 248079;      // `</image>`
inline constexpr int kSliceStartTokenId = 248088;    // `<slice>`
inline constexpr int kSliceEndTokenId = 248089;      // `</slice>`
inline constexpr int kImageIdStartTokenId = 248090;  // `<image_id>`
inline constexpr int kImageIdEndTokenId = 248091;    // `</image_id>`
inline constexpr int kTtsBosTokenId = 248100;        // `<|tts_bos|>`
inline constexpr int kTtsTextEosTokenId = 248101;    // `<|tts_eos|>`
inline constexpr int kTtsAudioBosTokenId = 248100;   // `audio_bos_token_id`

// Internal sentinel token IDs placed in
// `MiniCpmO5_5EmbeddingSegment::token_ids` for continuous modality embeddings
// and high-res slice row breaks.
inline constexpr int kImageEmbedPlaceholderTokenId = -1;
inline constexpr int kAudioEmbedPlaceholderTokenId = -2;
inline constexpr int kImageSliceRowBreakTokenId = -3;

struct MiniCpmO5_5ModelConfig {
  int llm_hidden_size = kLlmHiddenSize;
  int llm_vocab_size = kLlmVocabSize;
  int num_experts = kNumExperts;
  int num_experts_per_tok = kNumExpertsPerTok;

  int vision_scale_resolution = kVisionScaleResolution;
  int vision_patch_size = kVisionPatchSize;
  int vision_max_slice_nums = kVisionMaxSliceNums;
  int num_image_queries = kNumImageQueries;
  int vision_insert_layer_id = kVisionInsertLayerId;
  int vision_downsample_factor = kVisionDownsampleFactor;
  int vision_size_divisor = kVisionSizeDivisor;
  bool vision_use_superblock_4x4 = kVisionUseSuperblock4x4;

  int audio_input_sample_rate_hz = kAudioInputSampleRateHz;
  int audio_output_sample_rate_hz = kAudioOutputSampleRateHz;
  int audio_pool_step = kAudioPoolStep;

  int tts_hidden_size = kTtsHiddenSize;
  int tts_vocab_size = kTtsVocabSize;
  int tts_num_layers = kTtsNumLayers;
  int tts_max_cache_len = kTtsMaxCacheLen;
  // Maximum text tokens per independently synthesized speech segment.
  int tts_text_chunk_size = kTtsTextChunkSize;
  bool tts_use_llm_hidden_state = kTtsUseLlmHiddenState;
  int tts_text_eos_token_id = kTtsTextEosTokenId;
  int tts_audio_bos_token_id = kTtsAudioBosTokenId;

  int vocoder_history_tokens = kVocoderHistoryTokens;
  int vocoder_chunk_tokens = kVocoderChunkTokens;
  int vocoder_lookahead_tokens = kVocoderLookaheadTokens;
  int vocoder_samples_per_token = kVocoderSamplesPerToken;

  bool generate_audio = false;
  bool enable_thinking = false;
  int max_new_tokens = 512;
  int max_tts_tokens = 1024;
  // Runtime KV-cache capacity override for magic-number dynamic-context
  // bundles (0 = keep the model's compiled cache length).
  int max_num_tokens = 0;
  bool do_sample = false;
  float temperature = 0.7f;
  float top_p = 0.8f;
  int top_k = 20;
  // Decoupled from LLM `do_sample` so greedy text/tool decoding
  // (`temperature == 0.0`) still uses stochastic CosyVoice2 acoustic sampling
  // to avoid greedy vowel stretching and repetition stalls.
  bool tts_do_sample = true;
  float tts_temperature = 0.8f;
  float tts_top_p = 0.85f;
  int tts_top_k = 25;
  float tts_repetition_penalty = 1.05f;
  int tts_repetition_window = 16;
  std::optional<uint64_t> seed = 42;

  std::string system_prompt = "You are a helpful multimodal assistant.";
  std::string voice_name = "default";
  std::string language = "en-US";

  std::optional<lm::Backend> vision_backend;
  std::optional<lm::Backend> audio_encoder_backend;
  std::optional<lm::Backend> llm_backend;
  std::optional<lm::Backend> tts_backend;
  std::optional<lm::Backend> vocoder_backend;

  bool force_fp32_on_gpu = false;
  std::optional<GpuOptions::Precision> gpu_precision;
  std::optional<GpuOptions::Precision> llm_gpu_precision;
  std::optional<GpuOptions::Precision> vision_gpu_precision;
  std::optional<GpuOptions::Precision> audio_gpu_precision;
  std::optional<GpuOptions::Precision> tts_gpu_precision;
  std::optional<GpuOptions::Precision> vocoder_gpu_precision;
};

absl::Status ValidateMiniCpmO5_5ModelConfig(
    const MiniCpmO5_5ModelConfig& config);

}  // namespace litert::omni::any2any::minicpm_o_5_5

#endif  // MODELS_OPENBMB_MINICPM_O_5_5_RUNNER_MINICPM_O_5_5_MODEL_CONFIG_H_
