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

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_test_utils.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge.pb.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "support/tokenizer/huggingface_tokenizer.h"
#include "support/tokenizer/tokenizer.h"
#include "tflite/schema/schema_generated.h"

namespace litert::omni::any2any {
namespace {

constexpr absl::string_view kMinimalTokenizerJson = R"json({
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 10, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 11, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 12, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 13, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 18, "content": "<|video_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 19, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 20, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 21, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<unk>": 0, "<s>": 1, "\n": 2, "Hello": 3, "world": 4, "system": 5,
      "user": 6, "assistant": 7, "Describe": 8, "fox": 9, "<|im_start|>": 10,
      "<|im_end|>": 11, "<think>": 12, "</think>": 13, "This": 14, "image": 15,
      "is": 16, "of": 17, "<|video_pad|>": 18, "<|image_pad|>": 19,
      "<|vision_start|>": 20, "<|vision_end|>": 21, "not": 22, "resolution": 23,
      ".": 24, "red": 25, "cat": 26, "32x32": 27, "256x256": 28,
      "reasoning": 29, "answer": 30, "extra": 31
    },
    "unk_token": "<unk>"
  }
})json";

void SortSpecsByName(std::vector<TestTensorSpec>& specs) {
  absl::c_sort(specs, [](const TestTensorSpec& a, const TestTensorSpec& b) {
    return a.name < b.name;
  });
}

void AppendPerLayerKvSpecs(const Cosmos3EdgeTestBundleOptions& options,
                           std::vector<TestTensorSpec>& inputs,
                           std::vector<TestTensorSpec>& outputs) {
  const std::vector<int32_t> kv_dims = {1, options.num_key_value_heads,
                                        options.cache_length, options.head_dim};
  for (int l = 0; l < options.num_hidden_layers; ++l) {
    inputs.push_back(
        {absl::StrCat("kv_cache_k_", l), kv_dims, tflite::TensorType_FLOAT32});
    inputs.push_back(
        {absl::StrCat("kv_cache_v_", l), kv_dims, tflite::TensorType_FLOAT32});
    outputs.push_back(
        {absl::StrCat("kv_cache_k_", l), kv_dims, tflite::TensorType_FLOAT32});
    outputs.push_back(
        {absl::StrCat("kv_cache_v_", l), kv_dims, tflite::TensorType_FLOAT32});
  }
}

TestSignatureSpec BuildPrefillTestSignature(
    const Cosmos3EdgeTestBundleOptions& options) {
  TestSignatureSpec prefill;
  prefill.key = std::string(cosmos3_edge::kSigPrefill);
  prefill.inputs = {
      {"inputs_embeds",
       {1, options.prefill_chunk_size, options.hidden_size},
       tflite::TensorType_FLOAT32},
      {"position_ids",
       {3, 1, options.prefill_chunk_size},
       tflite::TensorType_INT32},
      {"attention_mask",
       {1, 1, options.prefill_chunk_size, options.cache_length},
       tflite::TensorType_FLOAT32},
      {"cache_pos", {1}, tflite::TensorType_INT32},
  };
  AppendPerLayerKvSpecs(options, prefill.inputs, prefill.outputs);
  SortSpecsByName(prefill.inputs);
  SortSpecsByName(prefill.outputs);
  return prefill;
}

TestSignatureSpec BuildDecodeTestSignature(
    const Cosmos3EdgeTestBundleOptions& options) {
  TestSignatureSpec decode;
  decode.key = std::string(cosmos3_edge::kSigDecode);
  decode.inputs = {
      {"inputs_embeds",
       {1, 1, options.hidden_size},
       tflite::TensorType_FLOAT32},
      {"position_ids", {3, 1, 1}, tflite::TensorType_INT32},
      {"attention_mask",
       {1, 1, 1, options.cache_length},
       tflite::TensorType_FLOAT32},
      {"cache_pos", {1}, tflite::TensorType_INT32},
  };
  std::vector<float> logits_vals(static_cast<size_t>(options.vocab_size),
                                 -10.0f);
  if (options.preferred_decode_token_id >= 0 &&
      options.preferred_decode_token_id < options.vocab_size) {
    logits_vals[options.preferred_decode_token_id] = 20.0f;
  }
  decode.outputs.push_back({"logits",
                            {1, 1, options.vocab_size},
                            tflite::TensorType_FLOAT32,
                            std::move(logits_vals)});
  AppendPerLayerKvSpecs(options, decode.inputs, decode.outputs);
  SortSpecsByName(decode.inputs);
  SortSpecsByName(decode.outputs);
  return decode;
}

TestSignatureSpec BuildEncodeForGenTestSignature(
    const Cosmos3EdgeTestBundleOptions& options) {
  TestSignatureSpec enc;
  enc.key = std::string(cosmos3_edge::kSigEncodeForGen);
  enc.inputs = {
      {"inputs_embeds",
       {1, options.gen_seq_len, options.hidden_size},
       tflite::TensorType_FLOAT32},
      {"position_ids", {3, 1, options.gen_seq_len}, tflite::TensorType_INT32},
      {"attention_mask",
       {1, 1, options.gen_seq_len, options.gen_seq_len},
       tflite::TensorType_FLOAT32},
  };
  const std::vector<int32_t> und_kv_dims = {
      options.num_hidden_layers, options.num_key_value_heads,
      options.gen_seq_len, options.head_dim};
  const size_t und_kv_elems = static_cast<size_t>(options.num_hidden_layers) *
                              static_cast<size_t>(options.num_key_value_heads) *
                              static_cast<size_t>(options.gen_seq_len) *
                              static_cast<size_t>(options.head_dim);
  enc.outputs = {
      {"k_und_for_gen", und_kv_dims, tflite::TensorType_FLOAT32,
       std::vector<float>(und_kv_elems, 0.25f)},
      {"v_und", und_kv_dims, tflite::TensorType_FLOAT32,
       std::vector<float>(und_kv_elems, -0.25f)},
  };
  SortSpecsByName(enc.inputs);
  SortSpecsByName(enc.outputs);
  return enc;
}

void AppendGenBundleSections(const Cosmos3EdgeTestBundleOptions& options,
                             std::vector<TestBundleSection>& sections) {
  sections.push_back(MakeGenericBinarySection(
      cosmos3_edge::kSectionGenDit, BuildSyntheticCosmos3EdgeGenDit(options)));

  const int latent_size =
      options.gen_image_size / options.vae_scale_factor_spatial;
  const size_t plane = static_cast<size_t>(options.gen_image_size) *
                       static_cast<size_t>(options.gen_image_size);
  std::vector<float> vae_nchw(3 * plane, 0.0f);
  for (size_t i = 0; i < plane; ++i) {
    vae_nchw[i] = options.vae_r;
    vae_nchw[plane + i] = options.vae_g;
    vae_nchw[2 * plane + i] = options.vae_b;
  }
  sections.push_back(MakeGenericBinarySection(
      cosmos3_edge::kSectionVaeDecoder,
      BuildMinimalTfliteModelBuffer(
          {{"latents",
            {1, options.latent_channels, latent_size, latent_size},
            tflite::TensorType_FLOAT32}},
          {{"image",
            {1, 3, options.gen_image_size, options.gen_image_size},
            tflite::TensorType_FLOAT32,
            std::move(vae_nchw)}})));
}

absl::StatusOr<std::vector<TestBundleSection>> BuildCosmos3EdgeBundleSections(
    const Cosmos3EdgeTestBundleOptions& options) {
  std::vector<TestBundleSection> sections;
  lm::proto::Any2AnyMetadata meta;
  if (options.custom_meta != nullptr) {
    meta = *options.custom_meta;
  } else {
    ABSL_ASSIGN_OR_RETURN(meta, BuildDefaultTestMetadata(options));
  }
  sections.push_back(
      {.data_type = lm::schema::AnySectionDataType_Any2AnyMetadataProto,
       .bytes = meta.SerializeAsString()});

  ABSL_ASSIGN_OR_RETURN(
      TestBundleSection tok_section,
      MakeZlibTokenizerSection(lm::schema::AnySectionDataType_HF_Tokenizer_Zlib,
                               kMinimalTokenizerJson));
  sections.push_back(std::move(tok_section));

  std::vector<float> emb_vals(static_cast<size_t>(options.hidden_size), 0.1f);
  sections.push_back(MakeTfLiteModelSection(
      "tf_lite_text_embedder",
      BuildMinimalTfliteModelBuffer(
          {{"token_ids", {1, 1}, tflite::TensorType_INT32}},
          {{"embeddings",
            {1, 1, options.hidden_size},
            tflite::TensorType_FLOAT32,
            std::move(emb_vals)}})));

  const int raw_grid = options.vision_image_size / options.vision_patch_size;
  const int raw_patches = raw_grid * raw_grid;
  const int patch_dim =
      options.vision_patch_size * options.vision_patch_size * 3;
  const int llm_grid = raw_grid / options.spatial_merge_size;
  const int num_vis_tokens = llm_grid * llm_grid;
  std::vector<float> vis_vals(
      static_cast<size_t>(num_vis_tokens) * options.hidden_size, 0.2f);
  sections.push_back(MakeTfLiteModelSection(
      "tf_lite_vision_encoder",
      BuildMinimalTfliteModelBuffer({{"pixel_patches",
                                      {1, raw_patches, patch_dim},
                                      tflite::TensorType_FLOAT32}},
                                    {{"image_embeds",
                                      {1, num_vis_tokens, options.hidden_size},
                                      tflite::TensorType_FLOAT32,
                                      std::move(vis_vals)}})));

  sections.push_back(MakeTfLiteModelSection(
      "tf_lite_llm_backbone", BuildSyntheticCosmos3EdgeLlmBackbone(options)));

  if (options.include_gen_models) {
    AppendGenBundleSections(options, sections);
  }
  return sections;
}

}  // namespace

absl::string_view MinimalCosmos3EdgeTokenizerJson() {
  return kMinimalTokenizerJson;
}

absl::StatusOr<std::shared_ptr<support::Tokenizer>>
CreateMinimalTestTokenizer() {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<support::HuggingFaceTokenizer> tok,
                        support::HuggingFaceTokenizer::CreateFromJson(
                            std::string(kMinimalTokenizerJson)));
  return std::shared_ptr<support::Tokenizer>(std::move(tok));
}

Cosmos3EdgeModelConfig MakeTinyTestModelConfig(bool generate_image) {
  Cosmos3EdgeModelConfig cfg;
  cfg.hidden_size = 8;
  cfg.vocab_size = 32;
  cfg.num_hidden_layers = 2;
  cfg.num_key_value_heads = 1;
  cfg.head_dim = 6;
  cfg.vision_image_size = 16;
  cfg.vision_patch_size = 4;
  cfg.spatial_merge_size = 2;
  cfg.gen_image_size = 32;
  cfg.gen_seq_len = 32;
  cfg.latent_channels = 4;
  cfg.vae_scale_factor_spatial = 16;
  cfg.latent_patch_size = 1;
  cfg.vae_latents_mean.assign(4, 0.0f);
  cfg.vae_latents_std.assign(4, 1.0f);
  cfg.cache_length = 64;
  cfg.prefill_chunk_size = 16;
  cfg.max_new_tokens = 2;
  cfg.default_steps = 3;
  cfg.generate_image = generate_image;
  return cfg;
}

absl::StatusOr<CompiledCpuTestModel> CompileCpuModelBuffer(
    std::string tflite_bytes, absl::string_view /*tag*/) {
  auto pinned_bytes = std::make_unique<std::string>(std::move(tflite_bytes));
  Expected<Environment> env_res = Environment::Create({});
  if (!env_res.HasValue()) {
    return absl::InternalError("LiteRT Environment::Create failed.");
  }
  Environment env = std::move(*env_res);
  ABSL_ASSIGN_OR_RETURN(CompiledModel model,
                        CompileTestCpuModel(env, *pinned_bytes));
  return CompiledCpuTestModel{
      .flatbuffer_bytes = std::move(pinned_bytes),
      .env = std::move(env),
      .model = std::move(model),
  };
}

std::string BuildSyntheticCosmos3EdgeLlmBackbone(
    const Cosmos3EdgeTestBundleOptions& options) {
  std::vector<TestSignatureSpec> sigs = {
      BuildPrefillTestSignature(options),
      BuildDecodeTestSignature(options),
      BuildEncodeForGenTestSignature(options),
  };
  return BuildMultiSignatureTfliteModelBuffer(sigs);
}

std::string BuildSyntheticCosmos3EdgeGenDit(
    const Cosmos3EdgeTestBundleOptions& options) {
  const int latent_size =
      options.gen_image_size / options.vae_scale_factor_spatial;
  const int patch_grid = latent_size / options.latent_patch_size;
  const int num_gen_tokens = patch_grid * patch_grid;
  const int patch_dim = options.latent_channels * options.latent_patch_size *
                        options.latent_patch_size;

  std::vector<TestTensorSpec> inputs = {
      {"packed_latents",
       {1, num_gen_tokens, patch_dim},
       tflite::TensorType_FLOAT32},
      {"timestep", {1}, tflite::TensorType_FLOAT32},
      {"position_ids", {3, 1, num_gen_tokens}, tflite::TensorType_INT32},
      {"attention_mask",
       {1, 1, 1, options.gen_seq_len + num_gen_tokens},
       tflite::TensorType_FLOAT32},
      {"k_und_for_gen",
       {options.num_hidden_layers, options.num_key_value_heads,
        options.gen_seq_len, options.head_dim},
       tflite::TensorType_FLOAT32},
      {"v_und",
       {options.num_hidden_layers, options.num_key_value_heads,
        options.gen_seq_len, options.head_dim},
       tflite::TensorType_FLOAT32},
  };
  SortSpecsByName(inputs);

  std::vector<float> vel_vals(static_cast<size_t>(num_gen_tokens) * patch_dim,
                              0.125f);
  std::vector<TestTensorSpec> outputs = {
      {"velocity",
       {1, num_gen_tokens, patch_dim},
       tflite::TensorType_FLOAT32,
       std::move(vel_vals)},
  };
  return BuildMinimalTfliteModelBuffer(inputs, outputs);
}

absl::StatusOr<lm::proto::Any2AnyMetadata> BuildDefaultTestMetadata(
    const Cosmos3EdgeTestBundleOptions& options) {
  lm::proto::Any2AnyMetadata meta;
  meta.add_supported_languages("en-US");

  lm::proto::Cosmos3Edge proto;
  proto.set_hidden_size(options.hidden_size);
  proto.set_vocab_size(options.vocab_size);
  proto.set_num_hidden_layers(options.num_hidden_layers);
  proto.set_num_key_value_heads(options.num_key_value_heads);
  proto.set_head_dim(options.head_dim);
  proto.set_vision_image_size(options.vision_image_size);
  proto.set_vision_patch_size(options.vision_patch_size);
  proto.set_spatial_merge_size(options.spatial_merge_size);
  proto.set_gen_image_size(options.gen_image_size);
  proto.set_gen_seq_len(options.gen_seq_len);
  proto.set_latent_channels(options.latent_channels);
  proto.set_vae_scale_factor_spatial(options.vae_scale_factor_spatial);
  proto.set_latent_patch_size(options.latent_patch_size);
  proto.set_default_steps(options.default_steps);
  proto.set_cfg_weight(options.cfg_weight);
  proto.set_use_karras_sigmas(options.use_karras_sigmas);
  proto.set_cache_length(options.cache_length);
  proto.set_prefill_chunk_size(options.prefill_chunk_size);
  proto.set_max_new_tokens(options.max_new_tokens);
  proto.set_generate_image(options.generate_image);
  proto.set_enable_thinking(options.enable_thinking);
  for (int c = 0; c < options.latent_channels; ++c) {
    proto.add_vae_latents_mean(0.0f);
    proto.add_vae_latents_std(1.0f);
  }

  if (!meta.mutable_any2any_model_type()->mutable_custom_model()->PackFrom(
          proto)) {
    return absl::InternalError("Failed to pack Cosmos3Edge test metadata.");
  }
  return meta;
}

absl::StatusOr<std::string> WriteCosmos3EdgeBundle(
    absl::string_view filename, const Cosmos3EdgeTestBundleOptions& options) {
  ABSL_ASSIGN_OR_RETURN(std::vector<TestBundleSection> sections,
                        BuildCosmos3EdgeBundleSections(options));
  const std::filesystem::path out_path =
      std::filesystem::path(::testing::TempDir()) / std::string(filename);
  ABSL_RETURN_IF_ERROR(WriteLitertLmTestBundle(out_path, sections));
  return out_path.string();
}

}  // namespace litert::omni::any2any
