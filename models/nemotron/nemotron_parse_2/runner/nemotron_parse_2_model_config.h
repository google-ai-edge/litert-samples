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

#ifndef MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_NEMOTRON_PARSE_2_MODEL_CONFIG_H_
#define MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_NEMOTRON_PARSE_2_MODEL_CONFIG_H_

#include <cstdint>
#include <optional>
#include <string>

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2.pb.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "litert/cc/options/litert_gpu_options.h"

namespace litert::omni::any2any::nemotron_parse_2 {

// Recommended fast default resolution (1280x1024; full native upstream
// resolution is 2048x1664) for `nvidia/NVIDIA-Nemotron-Parse-2.0`.
inline constexpr int kDefaultImageHeight = 1280;
inline constexpr int kDefaultImageWidth = 1024;
inline constexpr int kDefaultPatchSize = 16;
// `RadioWithNeck.conv2` compresses the horizontal patch grid by 4x (`k=(1,4),
// s=(1,4)`), so valid widths must be divisible by `patch_size * 4` (64).
inline constexpr int kNeckHorizontalStride = 4;

// Computes the number of vision encoder output tokens emitted by
// `RadioWithNeck` (compressed 2D spatial tokens plus 1 projected summary
// token). Returns 0 if any input is non-positive or the result overflows int32.
int ComputeExpectedEncoderTokens(int image_height, int image_width,
                                 int patch_size);

inline constexpr int kDefaultNumEncoderTokens =
    (kDefaultImageHeight / kDefaultPatchSize) *
        (kDefaultImageWidth / (kDefaultPatchSize * kNeckHorizontalStride)) +
    1;  // 1281
inline constexpr int kDefaultHiddenSize = 1024;
inline constexpr int kDefaultDecoderNumLayers = 10;
inline constexpr int kDefaultDecoderNumHeads = 16;
inline constexpr int kDefaultDecoderHeadDim = 64;
inline constexpr int kDefaultVocabSize = 72256;
inline constexpr int kDefaultMaxCacheLength = 4096;
inline constexpr int kDefaultMaxNewTokens = 4096;

// Special token IDs in `nvidia/NVIDIA-Nemotron-Parse-2.0` (`tokenizer.json` and
// `generation_config.json`: `bos=0`, `pad=1`, `eos=2`, `decoder_start=2`).
inline constexpr int kDefaultBosTokenId = 0;
inline constexpr int kDefaultPadTokenId = 1;
inline constexpr int kDefaultEosTokenId = 2;

inline constexpr float kDefaultRepetitionPenalty = 1.1f;
inline constexpr absl::string_view kDefaultPrompt =
    "</s><s><predict_bbox><predict_classes><output_markdown>"
    "<predict_no_text_in_pic>";

// Center canvas padding value (white RGB 255) and OpenAI CLIP channelwise
// normalization constants from `hf_nemotron_parse_processor.py`.
inline constexpr uint8_t kCanvasPadValue = 255;
inline constexpr float kClipMeanR = 0.48145466f;
inline constexpr float kClipMeanG = 0.4578275f;
inline constexpr float kClipMeanB = 0.40821073f;
inline constexpr float kClipStdR = 0.26862954f;
inline constexpr float kClipStdG = 0.26130258f;
inline constexpr float kClipStdB = 0.27577711f;

// Named `GenericBinaryData` section identifiers inside `.litertlm` bundles.
inline constexpr absl::string_view kSectionVisionEncoderStage1 =
    "vision_encoder_stage1";
inline constexpr absl::string_view kSectionCrossKvProjector =
    "cross_kv_projector";

// Keys under which compiled subgraphs are stored in `omni::ModelResources`.
inline constexpr absl::string_view kResourceVisionEncoder =
    "nemotron_parse_2_vision_encoder";
inline constexpr absl::string_view kResourceVisionEncoderStage1 =
    "nemotron_parse_2_vision_encoder_stage1";
inline constexpr absl::string_view kResourceCrossKvProjector =
    "nemotron_parse_2_cross_kv_projector";
inline constexpr absl::string_view kResourceDecoder =
    "nemotron_parse_2_decoder";

// Canonical signature tensor names shared across C++ runtime and Python export.
inline constexpr absl::string_view kTensorPixelValues = "pixel_values";
inline constexpr absl::string_view kTensorVitHiddenStates = "vit_hidden_states";
inline constexpr absl::string_view kTensorEncoderHiddenStates =
    "encoder_hidden_states";
inline constexpr absl::string_view kTensorInputIds = "input_ids";
inline constexpr absl::string_view kTensorStep = "step";
inline constexpr absl::string_view kTensorNextStep = "next_step";
inline constexpr absl::string_view kTensorLogits = "logits";
inline constexpr absl::string_view kTensorCrossKPrefix = "cross_k_";
inline constexpr absl::string_view kTensorCrossVPrefix = "cross_v_";
inline constexpr absl::string_view kTensorSelfKPrefix = "self_k_";
inline constexpr absl::string_view kTensorSelfVPrefix = "self_v_";
inline constexpr absl::string_view kTensorNextSelfKPrefix = "next_self_k_";
inline constexpr absl::string_view kTensorNextSelfVPrefix = "next_self_v_";

// Runtime configuration for the Nemotron-Parse-2.0 Any2Any pipeline.
struct NemotronParse2ModelConfig {
  int image_height = kDefaultImageHeight;
  int image_width = kDefaultImageWidth;
  int patch_size = kDefaultPatchSize;
  int num_encoder_tokens = kDefaultNumEncoderTokens;
  int hidden_size = kDefaultHiddenSize;
  int decoder_num_layers = kDefaultDecoderNumLayers;
  int decoder_num_heads = kDefaultDecoderNumHeads;
  int decoder_head_dim = kDefaultDecoderHeadDim;
  int vocab_size = kDefaultVocabSize;
  int max_cache_length = kDefaultMaxCacheLength;
  int max_new_tokens = kDefaultMaxNewTokens;

  int bos_token_id = kDefaultBosTokenId;
  int pad_token_id = kDefaultPadTokenId;
  int eos_token_id = kDefaultEosTokenId;

  float repetition_penalty = kDefaultRepetitionPenalty;
  std::string default_prompt = std::string(kDefaultPrompt);

  // Per-session decoding overrides from `Any2AnySessionConfig`.
  bool do_sample = false;
  float temperature = 0.0f;
  int top_k = 0;
  float top_p = 1.0f;
  std::optional<uint64_t> seed;

  // Unsupported generative output flags rejected by
  // `ValidateNemotronParse2ModelConfig`.
  bool generate_audio = false;
  bool generate_image = false;

  // If true, forces FP32 precision on GPU unless overridden per subgraph.
  bool force_fp32_on_gpu = false;
  // Optional GPU precision overrides (model-wide and per subgraph).
  std::optional<GpuOptions::Precision> gpu_precision;
  std::optional<GpuOptions::Precision> vision_gpu_precision;
  std::optional<GpuOptions::Precision> projector_gpu_precision;
  std::optional<GpuOptions::Precision> decoder_gpu_precision;
};

// Copies all explicitly populated fields from `proto` onto `config`.
void PopulateNemotronParse2ConfigFromProto(
    const lm::proto::NemotronParse2& proto, NemotronParse2ModelConfig& config);

// Validates all model, decoding, and output-modality fields in `config`.
absl::Status ValidateNemotronParse2ModelConfig(
    const NemotronParse2ModelConfig& config);

}  // namespace litert::omni::any2any::nemotron_parse_2

#endif  // MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_NEMOTRON_PARSE_2_MODEL_CONFIG_H_
