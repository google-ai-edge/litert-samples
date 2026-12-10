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

#include "models/tongyi/z_image_turbo/runner/z_image_turbo_test_utils.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"  // IWYU pragma: keep
#include "models/tongyi/z_image_turbo/runner/z_image_turbo.pb.h"
#include "models/tongyi/z_image_turbo/runner/z_image_turbo_model_config.h"
#include <gtest/gtest.h>
#include "absl/base/nullability.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/litert_tensor_buffer_types.h"
#include "omni/base/custom_model_utils.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/image_gen_model_type.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "tflite/schema/schema_generated.h"

namespace litert::omni::text2image {
namespace {

constexpr absl::string_view kMinimalTokenizerJson = R"json({
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "\n", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<|endoftext|>": 0,
      "<|im_start|>": 1,
      "<|im_end|>": 2,
      "\n": 3,
      "assistant": 4,
      "user": 5,
      "a": 6,
      "red": 7,
      "fox": 8,
      "snow": 9,
      "sunset": 10,
      "cat": 11,
      "dog": 12,
      "hello": 13,
      "world": 14,
      "image": 15
    },
    "unk_token": "<|endoftext|>"
  }
})json";

}  // namespace

ZImageTurboModelConfig MakeTinyZImageTurboConfig() {
  ZImageTurboModelConfig cfg;
  cfg.seq_len = 8;
  cfg.img_size = 16;
  cfg.in_channels = 2;
  cfg.patch_size = 2;
  cfg.dim = 12;
  cfg.prompt_dim = 8;
  cfg.steps = 2;
  cfg.axes_dims = {4, 4, 4};
  cfg.rope_theta = 256.0f;
  cfg.vae_scaling_factor = 0.5f;
  cfg.vae_shift_factor = 0.1f;
  cfg.pad_token_id = 0;
  cfg.prefix_token_ids = {1};
  cfg.suffix_token_ids = {2, 3, 1, 4, 3};
  return cfg;
}

absl::StatusOr<TensorBuffer> MakeFloatTensorBuffer(Environment& env,
                                                   absl::Span<const int> dims) {
  size_t total = 1;
  for (int d : dims) {
    total *= static_cast<size_t>(d);
  }
  RankedTensorType tensor_type(ElementType::Float32,
                               Layout(Dimensions(dims.begin(), dims.end())));
  LITERT_ASSIGN_OR_RETURN(
      TensorBuffer buf,
      TensorBuffer::CreateManaged(env, TensorBufferType::kHostMemory,
                                  tensor_type, total * sizeof(float)));
  std::vector<float> zeros(total, 0.0f);
  LITERT_RETURN_IF_ERROR(buf.Write<float>(zeros));
  return buf;
}

absl::StatusOr<lm::proto::Text2ImageMetadata> BuildDefaultZImageTurboMetadata(
    const ZImageTurboModelConfig& config) {
  lm::proto::ZImageTurbo z_proto;
  z_proto.set_seq_len(config.seq_len);
  z_proto.set_img_size(config.img_size);
  z_proto.set_in_channels(config.in_channels);
  z_proto.set_patch_size(config.patch_size);
  z_proto.set_dim(config.dim);
  z_proto.set_prompt_dim(config.prompt_dim);
  z_proto.set_default_steps(config.steps);
  z_proto.set_vae_scaling_factor(config.vae_scaling_factor);
  z_proto.set_vae_shift_factor(config.vae_shift_factor);
  for (int axis_dim : config.axes_dims) {
    z_proto.add_axes_dims(axis_dim);
  }
  z_proto.set_rope_theta(config.rope_theta);
  z_proto.set_shift(config.shift);
  z_proto.set_use_dynamic_shifting(config.use_dynamic_shifting);
  z_proto.set_pad_token_id(config.pad_token_id);
  for (int32_t tok : config.prefix_token_ids) {
    z_proto.add_prefix_token_ids(tok);
  }
  for (int32_t tok : config.suffix_token_ids) {
    z_proto.add_suffix_token_ids(tok);
  }

  lm::proto::Text2ImageMetadata meta;
  ABSL_RETURN_IF_ERROR(
      EnsureDefaultCustomModel(*meta.mutable_image_gen_model_type(), z_proto));
  return meta;
}

absl::StatusOr<std::string> WriteZImageTurboBundle(
    absl::string_view filename, const ZImageTurboTestBundleOptions& options) {
  const ZImageTurboModelConfig& cfg = options.config;
  const int seq_len = cfg.seq_len;
  const int img_tokens = cfg.ImageTokens();
  const int total_tokens = cfg.TotalTokens();
  const int dim = cfg.dim;
  const int prompt_dim = cfg.prompt_dim;
  const int packed_ch = cfg.PackedChannels();
  const int head_dim = cfg.HeadDim();
  const int adaln_dim = cfg.AdalnDim();
  const int latent_size = cfg.LatentSize();

  lm::proto::Text2ImageMetadata t2i_meta;
  if (options.custom_meta != nullptr) {
    t2i_meta = *options.custom_meta;
  } else {
    ABSL_ASSIGN_OR_RETURN(t2i_meta, BuildDefaultZImageTurboMetadata(cfg));
  }

  ABSL_ASSIGN_OR_RETURN(
      TestBundleSection tok_section,
      MakeZlibTokenizerSection(lm::schema::AnySectionDataType_HF_Tokenizer_Zlib,
                               kMinimalTokenizerJson));

  std::vector<float> prompt_embed_vals(
      static_cast<size_t>(seq_len) * static_cast<size_t>(prompt_dim),
      options.prompt_embed_value);
  std::vector<float> final_vel_vals(
      static_cast<size_t>(img_tokens) * static_cast<size_t>(packed_ch),
      options.final_velocity_value);
  std::vector<float> vae_rgb_vals(static_cast<size_t>(3) *
                                      static_cast<size_t>(cfg.img_size) *
                                      static_cast<size_t>(cfg.img_size),
                                  options.vae_rgb_value);

  std::vector<TestBundleSection> sections = {
      {.data_type = lm::schema::AnySectionDataType_Text2ImageMetadataProto,
       .bytes = t2i_meta.SerializeAsString()},
      std::move(tok_section),
      MakeTfLiteModelSection(
          "tf_lite_text_encoder",
          BuildMinimalTfliteModelBuffer(
              {{"input_ids", {1, seq_len}, tflite::TensorType_INT32},
               {"attention_mask", {1, seq_len}, tflite::TensorType_INT32}},
              {{"prompt_embeds",
                {1, seq_len, prompt_dim},
                tflite::TensorType_FLOAT32,
                std::move(prompt_embed_vals)}})),
      MakeGenericBinarySection(
          z_image_turbo::kCapEmbedderSectionName,
          BuildMinimalTfliteModelBuffer(
              {{"cap_feats",
                {1, seq_len, prompt_dim},
                tflite::TensorType_FLOAT32}},
              {{"cap", {1, seq_len, dim}, tflite::TensorType_FLOAT32}})),
      MakeGenericBinarySection(
          z_image_turbo::kContextRefinerSectionName,
          BuildMinimalTfliteModelBuffer(
              {{"cap", {1, seq_len, dim}, tflite::TensorType_FLOAT32},
               {"cos", {1, seq_len, 1, head_dim}, tflite::TensorType_FLOAT32},
               {"sin", {1, seq_len, 1, head_dim}, tflite::TensorType_FLOAT32}},
              {{"cap_refined",
                {1, seq_len, dim},
                tflite::TensorType_FLOAT32}})),
      MakeGenericBinarySection(
          z_image_turbo::kXEmbedderSectionName,
          BuildMinimalTfliteModelBuffer(
              {{"x", {1, img_tokens, packed_ch}, tflite::TensorType_FLOAT32},
               {"t", {1}, tflite::TensorType_FLOAT32}},
              {{"x_emb", {1, img_tokens, dim}, tflite::TensorType_FLOAT32},
               {"adaln", {1, adaln_dim}, tflite::TensorType_FLOAT32}})),
      MakeGenericBinarySection(
          z_image_turbo::kNoiseRefinerSectionName,
          BuildMinimalTfliteModelBuffer(
              {{"x_emb", {1, img_tokens, dim}, tflite::TensorType_FLOAT32},
               {"cos",
                {1, img_tokens, 1, head_dim},
                tflite::TensorType_FLOAT32},
               {"sin",
                {1, img_tokens, 1, head_dim},
                tflite::TensorType_FLOAT32},
               {"adaln", {1, adaln_dim}, tflite::TensorType_FLOAT32}},
              {{"x_refined",
                {1, img_tokens, dim},
                tflite::TensorType_FLOAT32}})),
  };

  for (int i = 0; i < options.num_main_shards && i < 6; ++i) {
    std::string main_bytes = BuildMinimalTfliteModelBuffer(
        {{"unified", {1, total_tokens, dim}, tflite::TensorType_FLOAT32},
         {"cos", {1, total_tokens, 1, head_dim}, tflite::TensorType_FLOAT32},
         {"sin", {1, total_tokens, 1, head_dim}, tflite::TensorType_FLOAT32},
         {"adaln", {1, adaln_dim}, tflite::TensorType_FLOAT32}},
        {{"unified_out", {1, total_tokens, dim}, tflite::TensorType_FLOAT32}});
    if (i < 4) {
      sections.push_back(MakeTfLiteModelSection(
          absl::StrCat("tf_lite_diffusion_transformer_single_block_", i),
          std::move(main_bytes)));
    } else {
      sections.push_back(MakeGenericBinarySection(
          i == 4 ? z_image_turbo::kSingleBlock4SectionName
                 : z_image_turbo::kSingleBlock5SectionName,
          std::move(main_bytes)));
    }
  }

  sections.push_back(MakeTfLiteModelSection(
      "tf_lite_diffusion_transformer_final",
      BuildMinimalTfliteModelBuffer(
          {{"unified", {1, total_tokens, dim}, tflite::TensorType_FLOAT32},
           {"adaln", {1, adaln_dim}, tflite::TensorType_FLOAT32}},
          {{"model_out",
            {1, img_tokens, packed_ch},
            tflite::TensorType_FLOAT32,
            std::move(final_vel_vals)}})));
  sections.push_back(MakeTfLiteModelSection(
      "tf_lite_image_decoder",
      BuildMinimalTfliteModelBuffer(
          {{"latents",
            {1, cfg.in_channels, latent_size, latent_size},
            tflite::TensorType_FLOAT32}},
          {{"rgb",
            {1, 3, cfg.img_size, cfg.img_size},
            tflite::TensorType_FLOAT32,
            std::move(vae_rgb_vals)}})));

  const std::filesystem::path out_path =
      std::filesystem::path(::testing::TempDir()) / std::string(filename);
  ABSL_RETURN_IF_ERROR(WriteLitertLmTestBundle(out_path, sections));
  return out_path.string();
}

absl::StatusOr<std::string> WriteZImageTurboBundle(
    absl::string_view filename,
    const lm::proto::Text2ImageMetadata* absl_nullable custom_meta) {
  ZImageTurboTestBundleOptions options;
  options.config = MakeTinyZImageTurboConfig();
  options.custom_meta = custom_meta;
  return WriteZImageTurboBundle(filename, options);
}

}  // namespace litert::omni::text2image
