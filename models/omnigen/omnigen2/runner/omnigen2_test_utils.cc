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

#include "models/omnigen/omnigen2/runner/omnigen2_test_utils.h"

#include <cstddef>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"  // IWYU pragma: keep
#include "models/omnigen/omnigen2/runner/omnigen2.pb.h"
#include "models/omnigen/omnigen2/runner/omnigen2_model_config.h"
#include <gtest/gtest.h>
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "omni/base/custom_model_utils.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/image_gen_model_type.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "tflite/schema/schema_generated.h"

namespace litert::omni::text2image::omnigen2 {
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
      "system": 4,
      "user": 5,
      "You": 6,
      "are": 7,
      "a": 8,
      "helpful": 9,
      "assistant": 10,
      "that": 11,
      "generates": 12,
      "high-quality": 13,
      "images": 14,
      "based": 15,
      "on": 16,
      "instructions.": 17,
      "cat": 18,
      "robot": 19,
      "painting": 20,
      "canvas": 21,
      "sunset": 22,
      "mountain": 23
    },
    "unk_token": "<|endoftext|>"
  }
})json";

}  // namespace

absl::StatusOr<lm::proto::Text2ImageMetadata> BuildDefaultTestMetadata(
    const OmniGen2TestBundleOptions& options) {
  lm::proto::Text2ImageMetadata meta;
  lm::proto::OmniGen2 omnigen2;
  omnigen2.set_seq_len(options.seq_len);
  omnigen2.set_img_size(options.img_size);
  omnigen2.set_in_channels(options.in_channels);
  omnigen2.set_patch_size(options.patch_size);
  omnigen2.set_hidden_size(options.dit_hidden_size);
  omnigen2.set_prompt_dim(options.text_hidden_size);
  omnigen2.set_default_steps(options.steps);
  omnigen2.set_vae_scaling_factor(0.3611f);
  omnigen2.set_vae_shift_factor(0.1159f);
  omnigen2.set_timestep_scale(1000.0f);
  for (int axis_dim : options.axes_dims_rope) {
    omnigen2.add_axes_dim_rope(axis_dim);
  }
  omnigen2.set_dynamic_time_shift(true);
  omnigen2.set_text_guidance_scale(options.text_guidance_scale);

  ABSL_RETURN_IF_ERROR(EnsureDefaultCustomModel<lm::proto::OmniGen2>(
      *meta.mutable_image_gen_model_type(), omnigen2));
  return meta;
}

absl::StatusOr<std::string> WriteOmniGen2Bundle(
    absl::string_view filename, const OmniGen2TestBundleOptions& options) {
  const int latent_dim = options.img_size / 8;
  const int grid_dim = latent_dim / options.patch_size;
  const int img_tokens = grid_dim * grid_dim;
  const int joint_tokens = options.seq_len + img_tokens;
  const int packed_ch =
      options.in_channels * options.patch_size * options.patch_size;
  const int head_dim = options.axes_dims_rope[0] + options.axes_dims_rope[1] +
                       options.axes_dims_rope[2];

  std::vector<TestBundleSection> sections;
  auto maybe_add = [&](absl::string_view key_val, TestBundleSection section) {
    if (!options.omit_section.empty() && key_val == options.omit_section) {
      return;
    }
    sections.push_back(std::move(section));
  };

  if (options.include_metadata_section) {
    lm::proto::Text2ImageMetadata meta;
    if (options.custom_meta != nullptr) {
      meta = *options.custom_meta;
    } else {
      ABSL_ASSIGN_OR_RETURN(meta, BuildDefaultTestMetadata(options));
    }
    maybe_add("", {.data_type =
                       lm::schema::AnySectionDataType_Text2ImageMetadataProto,
                   .bytes = meta.SerializeAsString()});
  }

  if (options.include_tokenizer_section) {
    ABSL_ASSIGN_OR_RETURN(TestBundleSection tok_section,
                          MakeZlibTokenizerSection(
                              lm::schema::AnySectionDataType_HF_Tokenizer_Zlib,
                              kMinimalTokenizerJson));
    maybe_add("", std::move(tok_section));
  }

  // 1. Standard TFLiteModel section: `tf_lite_text_encoder`.
  std::vector<float> text_out_vals(
      static_cast<size_t>(options.seq_len) * options.text_hidden_size, 0.25f);
  maybe_add("tf_lite_text_encoder",
            MakeTfLiteModelSection(
                "tf_lite_text_encoder",
                BuildMinimalTfliteModelBuffer(
                    {{"args_0", {1, options.seq_len}, options.text_input_type},
                     {"args_1", {1, options.seq_len}, options.text_input_type}},
                    {{"prompt_embeds",
                      {1, options.seq_len, options.text_hidden_size},
                      tflite::TensorType_FLOAT32,
                      std::move(text_out_vals)}})));

  // 2. GenericBinaryData shards.
  maybe_add(kSectionDitCapEmbedder,
            MakeGenericBinarySection(
                kSectionDitCapEmbedder,
                BuildMinimalTfliteModelBuffer(
                    {{"args_0",
                      {1, options.seq_len, options.text_hidden_size},
                      tflite::TensorType_FLOAT32}},
                    {{"cap_emb",
                      {1, options.seq_len, options.dit_hidden_size},
                      tflite::TensorType_FLOAT32}})));

  maybe_add(kSectionDitContextRefiner,
            MakeGenericBinarySection(
                kSectionDitContextRefiner,
                BuildMinimalTfliteModelBuffer(
                    {{"args_0",
                      {1, options.seq_len, options.dit_hidden_size},
                      tflite::TensorType_FLOAT32},
                     {"args_1",
                      {1, options.seq_len, 1, head_dim},
                      tflite::TensorType_FLOAT32},
                     {"args_2",
                      {1, options.seq_len, 1, head_dim},
                      tflite::TensorType_FLOAT32},
                     {"args_3",
                      {1, 1, 1, options.seq_len},
                      tflite::TensorType_FLOAT32}},
                    {{"cap_refined",
                      {1, options.seq_len, options.dit_hidden_size},
                      tflite::TensorType_FLOAT32}})));

  maybe_add(
      kSectionDitXEmbedder,
      MakeGenericBinarySection(
          kSectionDitXEmbedder,
          BuildMinimalTfliteModelBuffer(
              {{"args_0",
                {1, img_tokens, packed_ch},
                tflite::TensorType_FLOAT32},
               {"args_1", {1}, tflite::TensorType_FLOAT32}},
              {{"x_emb",
                {1, img_tokens, options.dit_hidden_size},
                tflite::TensorType_FLOAT32},
               {"temb", {1, options.temb_dim}, tflite::TensorType_FLOAT32}})));

  maybe_add(
      kSectionDitNoiseRefiner,
      MakeGenericBinarySection(
          kSectionDitNoiseRefiner,
          BuildMinimalTfliteModelBuffer(
              {{"args_0",
                {1, img_tokens, options.dit_hidden_size},
                tflite::TensorType_FLOAT32},
               {"args_1",
                {1, img_tokens, 1, head_dim},
                tflite::TensorType_FLOAT32},
               {"args_2",
                {1, img_tokens, 1, head_dim},
                tflite::TensorType_FLOAT32},
               {"args_3", {1, options.temb_dim}, tflite::TensorType_FLOAT32}},
              {{"x_refined",
                {1, img_tokens, options.dit_hidden_size},
                tflite::TensorType_FLOAT32}})));

  // 3. Main blocks 0..3 (standard TFLiteModel) and 4..5 (GenericBinaryData).
  const std::string main_block_tflite = BuildMinimalTfliteModelBuffer(
      {{"args_0",
        {1, joint_tokens, options.dit_hidden_size},
        tflite::TensorType_FLOAT32},
       {"args_1", {1, joint_tokens, 1, head_dim}, tflite::TensorType_FLOAT32},
       {"args_2", {1, joint_tokens, 1, head_dim}, tflite::TensorType_FLOAT32},
       {"args_3", {1, 1, 1, joint_tokens}, tflite::TensorType_FLOAT32},
       {"args_4", {1, options.temb_dim}, tflite::TensorType_FLOAT32}},
      {{"joint_out",
        {1, joint_tokens, options.dit_hidden_size},
        tflite::TensorType_FLOAT32}});
  for (int i = 0; i < 4; ++i) {
    const std::string model_type =
        absl::StrCat("tf_lite_diffusion_transformer_single_block_", i);
    maybe_add(model_type,
              MakeTfLiteModelSection(model_type, main_block_tflite));
  }
  maybe_add(
      kSectionDitSingleBlock4,
      MakeGenericBinarySection(kSectionDitSingleBlock4, main_block_tflite));
  maybe_add(
      kSectionDitSingleBlock5,
      MakeGenericBinarySection(kSectionDitSingleBlock5, main_block_tflite));

  // 4. Standard TFLiteModel sections: final and VAE.
  std::vector<float> vel_vals(static_cast<size_t>(img_tokens) * packed_ch,
                              0.1f);
  maybe_add(
      "tf_lite_diffusion_transformer_final",
      MakeTfLiteModelSection(
          "tf_lite_diffusion_transformer_final",
          BuildMinimalTfliteModelBuffer(
              {{"args_0",
                {1, joint_tokens, options.dit_hidden_size},
                tflite::TensorType_FLOAT32},
               {"args_1", {1, options.temb_dim}, tflite::TensorType_FLOAT32}},
              {{"velocity",
                {1, img_tokens, packed_ch},
                tflite::TensorType_FLOAT32,
                std::move(vel_vals)}})));

  std::vector<float> vae_vals(
      static_cast<size_t>(3) * options.img_size * options.img_size,
      options.vae_output_value);
  maybe_add("tf_lite_image_decoder",
            MakeTfLiteModelSection(
                "tf_lite_image_decoder",
                BuildMinimalTfliteModelBuffer(
                    {{"args_0",
                      {1, options.in_channels, latent_dim, latent_dim},
                      tflite::TensorType_FLOAT32}},
                    {{"image",
                      {1, 3, options.img_size, options.img_size},
                      tflite::TensorType_FLOAT32,
                      std::move(vae_vals)}})));

  const auto out_path =
      std::filesystem::path(::testing::TempDir()) / std::string(filename);
  ABSL_RETURN_IF_ERROR(WriteLitertLmTestBundle(out_path, sections));
  return out_path.string();
}

}  // namespace litert::omni::text2image::omnigen2
