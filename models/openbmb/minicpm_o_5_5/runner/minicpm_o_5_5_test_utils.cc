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

#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_test_utils.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"  // IWYU pragma: keep
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5.pb.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "omni/any2any/any2any_test_utils.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "tflite/schema/schema_generated.h"

namespace litert::omni::any2any::minicpm_o_5_5 {

namespace {

void AppendVarint(std::string& out, uint64_t val) {
  while (val >= 0x80u) {
    out.push_back(static_cast<char>((val & 0x7Fu) | 0x80u));
    val >>= 7;
  }
  out.push_back(static_cast<char>(val));
}

void AppendVarintField(std::string& out, uint32_t field_number, uint64_t val) {
  AppendVarint(out, (static_cast<uint64_t>(field_number) << 3) | 0u);
  AppendVarint(out, val);
}

}  // namespace

std::string BuildTinyMiniCpmO5_5TokenizerJson() {
  return R"json({
    "version": "1.0",
    "truncation": null,
    "padding": null,
    "added_tokens": [
      {"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 3, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
      {"id": 4, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
      {"id": 5, "content": "<|audio_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 6, "content": "<|audio_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 7, "content": "<image>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 8, "content": "</image>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 9, "content": "<slice>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 10, "content": "</slice>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 11, "content": "<image_id>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 12, "content": "</image_id>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 13, "content": "<|tts_bos|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
      {"id": 14, "content": "<|tts_eos|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
    ],
    "normalizer": null,
    "pre_tokenizer": {"type": "WhitespaceSplit"},
    "post_processor": null,
    "decoder": null,
    "model": {
      "type": "WordLevel",
      "vocab": {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "<|audio_start|>": 5,
        "<|audio_end|>": 6,
        "<image>": 7,
        "</image>": 8,
        "<slice>": 9,
        "</slice>": 10,
        "<image_id>": 11,
        "</image_id>": 12,
        "<|tts_bos|>": 13,
        "<|tts_eos|>": 14,
        "<unk>": 15,
        "system": 16,
        "user": 17,
        "assistant": 18,
        "hello": 19,
        "world": 20,
        "0": 21,
        "1": 22
      },
      "unk_token": "<unk>"
    }
  })json";
}

absl::StatusOr<std::string> BuildSyntheticMiniCpmO5_5Bundle(
    absl::string_view filename, const SyntheticBundleOptions& opts) {
  lm::proto::MiniCpmO5_5 custom;
  custom.set_llm_hidden_size(opts.llm_hidden_size);
  custom.set_llm_vocab_size(opts.llm_vocab_size);
  custom.set_num_experts(4);
  custom.set_num_experts_per_tok(2);
  custom.set_vision_scale_resolution(opts.vision_side_px);
  custom.set_vision_patch_size(opts.vision_patch_size);
  custom.set_vision_max_slice_nums(1);
  custom.set_num_image_queries(opts.vision_output_tokens);
  custom.set_vision_insert_layer_id(0);
  custom.set_vision_downsample_factor(16);
  custom.set_audio_pool_step(5);
  custom.set_tts_hidden_size(opts.tts_hidden_size);
  custom.set_tts_vocab_size(opts.tts_vocab_size);
  custom.set_tts_num_layers(opts.tts_num_layers);
  custom.set_tts_max_cache_len(opts.tts_max_cache_len);
  custom.set_tts_text_chunk_size(4);
  custom.set_tts_use_llm_hidden_state(false);
  custom.set_tts_text_eos_token_id(14);
  custom.set_tts_audio_bos_token_id(13);
  custom.set_generate_audio(opts.generate_audio);
  custom.set_max_new_tokens(3);
  custom.set_max_tts_tokens(6);
  custom.set_voice("default");
  custom.set_language("en-US");

  lm::proto::Any2AnyMetadata metadata;
  metadata.set_input_sample_rate_hz(16000);
  metadata.set_output_sample_rate_hz(24000);
  metadata.add_supported_languages("en-US");
  metadata.add_supported_languages("zh-CN");
  if (opts.use_mainline_minicpm_o_metadata) {
    lm::proto::MiniCpmO* minicpm_o =
        metadata.mutable_any2any_model_type()->mutable_minicpm_o();
    minicpm_o->set_llm_hidden_size(opts.llm_hidden_size);
    minicpm_o->set_llm_vocab_size(opts.llm_vocab_size);
    minicpm_o->set_vision_scale_resolution(opts.vision_side_px);
    minicpm_o->set_vision_patch_size(opts.vision_patch_size);
    minicpm_o->set_vision_max_slice_nums(1);
    minicpm_o->set_num_image_queries(opts.vision_output_tokens);
    minicpm_o->set_audio_pool_step(5);
    minicpm_o->set_tts_hidden_size(opts.tts_hidden_size);
    minicpm_o->set_tts_vocab_size(opts.tts_vocab_size);
    minicpm_o->set_generate_audio(opts.generate_audio);
    minicpm_o->set_max_new_tokens(3);
    minicpm_o->set_max_tts_tokens(6);
    minicpm_o->set_voice("default");
    minicpm_o->set_language("en-US");
    // Encode MiniCPM-o 5.5 extension fields (21..25) directly in wire format
    // matching bundles emitted by `export_hf`.
    std::string wire = minicpm_o->SerializeAsString();
    // tts_text_eos_token_id = 14
    AppendVarintField(wire, /*field_number=*/21, /*val=*/14);
    // tts_audio_bos_token_id = 13
    AppendVarintField(wire, /*field_number=*/22, /*val=*/13);
    if (opts.vision_size_divisor > 0) {
      // vision_size_divisor
      AppendVarintField(wire, /*field_number=*/23,
                        static_cast<uint64_t>(opts.vision_size_divisor));
    }
    // vision_use_superblock_4x4
    AppendVarintField(wire, /*field_number=*/24,
                      opts.vision_use_superblock_4x4 ? 1u : 0u);
    if (opts.max_num_tokens > 0) {
      // max_num_tokens
      AppendVarintField(wire, /*field_number=*/25,
                        static_cast<uint64_t>(opts.max_num_tokens));
    }
    if (!minicpm_o->ParseFromString(wire)) {
      return absl::InternalError(
          "Failed to serialize MiniCpmO extension wire fields.");
    }
  } else {
    if (opts.vision_size_divisor > 0) {
      custom.set_vision_size_divisor(opts.vision_size_divisor);
    }
    if (opts.vision_use_superblock_4x4) {
      custom.set_vision_use_superblock_4x4(true);
    }
    if (opts.max_num_tokens > 0) {
      custom.set_max_num_tokens(opts.max_num_tokens);
    }
    if (!metadata.mutable_any2any_model_type()
             ->mutable_custom_model()
             ->PackFrom(custom)) {
      return absl::InternalError("Failed to pack MiniCpmO5_5 proto.");
    }
  }

  Any2AnyBundleOptions bundle_opts;
  bundle_opts.metadata = std::move(metadata);
  bundle_opts.tokenizer_json = BuildTinyMiniCpmO5_5TokenizerJson();

  if (opts.include_vision) {
    std::vector<TestTensorSpec> vision_inputs;
    if (opts.use_uhd_three_input_vision) {
      const int patches_per_side = opts.vision_side_px / opts.vision_patch_size;
      const int num_patches = patches_per_side * patches_per_side;
      vision_inputs = {
          TestTensorSpec{.name = "images",
                         .dims = {num_patches, 3 * opts.vision_patch_size *
                                                   opts.vision_patch_size},
                         .type = tflite::TensorType_FLOAT32},
          TestTensorSpec{.name = "positions_xy",
                         .dims = {num_patches, 2},
                         .type = tflite::TensorType_INT32},
          TestTensorSpec{.name = "vit_positions",
                         .dims = {num_patches, 2},
                         .type = tflite::TensorType_INT32},
      };
    } else if (opts.use_uhd_two_input_vision) {
      const int patches_per_side = opts.vision_side_px / opts.vision_patch_size;
      const int num_patches = patches_per_side * patches_per_side;
      vision_inputs = {
          TestTensorSpec{.name = "pixel_values",
                         .dims = {1, 3, opts.vision_patch_size,
                                  opts.vision_patch_size * num_patches},
                         .type = tflite::TensorType_FLOAT32},
          TestTensorSpec{.name = "position_ids",
                         .dims = {1, num_patches},
                         .type = tflite::TensorType_INT32},
      };
    } else {
      vision_inputs = {
          TestTensorSpec{
              .name = "pixel_values",
              .dims = {1, 3, opts.vision_side_px, opts.vision_side_px},
              .type = tflite::TensorType_FLOAT32},
      };
    }
    bundle_opts.extra_sections.push_back(BundleSectionPayload{
        .data_type = lm::schema::AnySectionDataType_TFLiteModel,
        .model_type = "tf_lite_vision_encoder",
        .bytes = BuildMinimalTfliteModelBuffer(
            vision_inputs,
            {TestTensorSpec{
                .name = "vision_embeds",
                .dims = {1, opts.vision_output_tokens, opts.llm_hidden_size},
                .type = tflite::TensorType_FLOAT32,
                .float_values = std::vector<float>(
                    static_cast<size_t>(opts.vision_output_tokens) *
                        opts.llm_hidden_size,
                    0.5f),
            }}),
    });
  }

  if (opts.include_audio) {
    bundle_opts.extra_sections.push_back(BundleSectionPayload{
        .data_type = lm::schema::AnySectionDataType_TFLiteModel,
        .model_type = "tf_lite_audio_encoder",
        .bytes = BuildMinimalTfliteModelBuffer(
            {TestTensorSpec{
                .name = "mel_features",
                .dims = {1, opts.audio_mel_bins, opts.audio_mel_frames},
                .type = tflite::TensorType_FLOAT32}},
            {TestTensorSpec{
                .name = "audio_embeds",
                .dims = {1, opts.audio_output_tokens, opts.llm_hidden_size},
                .type = tflite::TensorType_FLOAT32,
                .float_values = std::vector<float>(
                    static_cast<size_t>(opts.audio_output_tokens) *
                        opts.llm_hidden_size,
                    0.125f),
            }}),
    });
  }

  if (opts.include_tts || opts.generate_audio) {
    bundle_opts.extra_sections.push_back(BundleSectionPayload{
        .data_type = lm::schema::AnySectionDataType_TFLiteModel,
        .model_type = "tf_lite_tts_projector",
        .bytes = BuildMinimalTfliteModelBuffer(
            {TestTensorSpec{.name = "llm_hidden",
                            .dims = {1, 1, opts.llm_hidden_size},
                            .type = tflite::TensorType_FLOAT32},
             TestTensorSpec{.name = "token_id",
                            .dims = {1, 1},
                            .type = tflite::TensorType_INT32}},
            {TestTensorSpec{
                .name = "tts_cond",
                .dims = {1, 1, opts.tts_hidden_size},
                .type = tflite::TensorType_FLOAT32,
                .float_values = std::vector<float>(opts.tts_hidden_size, 0.1f),
            }}),
    });

    std::vector<float> code_logits(opts.tts_vocab_size, -1.0f);
    code_logits[1] = 5.0f;
    const size_t kv_size = static_cast<size_t>(2 * opts.tts_num_layers) *
                           opts.tts_max_cache_len * opts.tts_hidden_size;
    bundle_opts.extra_sections.push_back(BundleSectionPayload{
        .data_type = lm::schema::AnySectionDataType_TFLiteModel,
        .model_type = "tf_lite_tts_decoder",
        .bytes = BuildMinimalTfliteModelBuffer(
            {TestTensorSpec{.name = "cond_emb",
                            .dims = {1, 1, opts.tts_hidden_size},
                            .type = tflite::TensorType_FLOAT32},
             TestTensorSpec{.name = "prev_audio_code",
                            .dims = {1, 1},
                            .type = tflite::TensorType_INT32},
             TestTensorSpec{.name = "step_idx",
                            .dims = {1},
                            .type = tflite::TensorType_INT32},
             TestTensorSpec{
                 .name = "kv_cache",
                 .dims = {1, 2 * opts.tts_num_layers, opts.tts_max_cache_len,
                          opts.tts_hidden_size},
                 .type = tflite::TensorType_FLOAT32}},
            {TestTensorSpec{.name = "code_logits",
                            .dims = {1, 1, opts.tts_vocab_size},
                            .type = tflite::TensorType_FLOAT32,
                            .float_values = std::move(code_logits)},
             TestTensorSpec{
                 .name = "new_kv_cache",
                 .dims = {1, 2 * opts.tts_num_layers, opts.tts_max_cache_len,
                          opts.tts_hidden_size},
                 .type = tflite::TensorType_FLOAT32,
                 .float_values = std::vector<float>(kv_size, 0.0f)}}),
    });

    const int voc_in = opts.vocoder_history_tokens + opts.vocoder_chunk_tokens +
                       opts.vocoder_lookahead_tokens;
    const int voc_out =
        (opts.vocoder_history_tokens + opts.vocoder_chunk_tokens) *
        opts.vocoder_samples_per_token;
    bundle_opts.extra_sections.push_back(BundleSectionPayload{
        .data_type = lm::schema::AnySectionDataType_TFLiteModel,
        .model_type = "tf_lite_audio_vocoder",
        .bytes = BuildMinimalTfliteModelBuffer(
            {TestTensorSpec{.name = "audio_codes",
                            .dims = {1, voc_in},
                            .type = tflite::TensorType_INT32}},
            {TestTensorSpec{
                .name = "waveform",
                .dims = {1, voc_out},
                .type = tflite::TensorType_FLOAT32,
                .float_values = std::vector<float>(voc_out, 0.2f),
            }}),
    });
  }

  return WriteAny2AnyTestBundle(filename, std::move(bundle_opts));
}

}  // namespace litert::omni::any2any::minicpm_o_5_5
