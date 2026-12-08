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

#include "models/openbmb/voxcpm/runner/voxcpm_test_utils.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"  // IWYU pragma: keep
#include "models/openbmb/voxcpm/runner/voxcpm.pb.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include <gtest/gtest.h>
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "omni/base/custom_model_utils.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/text2speech_metadata.pb.h"
#include "runtime/proto/text2speech_model_type.pb.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "tflite/schema/schema_generated.h"

namespace litert::omni::tts::voxcpm {
namespace {

constexpr absl::string_view kMinimalTokenizerJson = R"json({
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 15, "content": "<|audio_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "WhitespaceSplit"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<unk>": 0, "Hello": 1, "world": 2, "Hello.": 3, "World.": 4,
      "How": 5, "are": 6, "you?": 7, "你": 8, "好": 9, "世": 10, "界": 11,
      "你好": 12, "▁世界": 13, "你好world": 14, "<|audio_start|>": 15,
      "你好！": 16, "未": 17, "未见": 18, "▁你": 19, "▁": 20,
      "First.": 21, "Second.": 22, "test": 23, "speech": 24, "▁你好": 25
    },
    "unk_token": "<unk>"
  }
})json";

TestSignatureSpec MakeTslmSignature(absl::string_view key, int seq_len, int h,
                                    const std::vector<int32_t>& kv_dims,
                                    bool stop_head_fires) {
  const std::vector<int32_t> seq_dims =
      seq_len == 1 ? std::vector<int32_t>{1} : std::vector<int32_t>{1, seq_len};
  std::vector<float> stop_vals(static_cast<size_t>(seq_len) * 2, 0.0f);
  for (int i = 0; i < seq_len; ++i) {
    stop_vals[static_cast<size_t>(i) * 2 + 0] = stop_head_fires ? -5.0f : 5.0f;
    stop_vals[static_cast<size_t>(i) * 2 + 1] = stop_head_fires ? 5.0f : -5.0f;
  }
  return TestSignatureSpec{
      .key = std::string(key),
      .inputs =
          {
              {"inputs_embeds", {1, seq_len, h}, tflite::TensorType_FLOAT32},
              {seq_len == 1 ? "position" : "positions", seq_dims,
               tflite::TensorType_INT32},
              {"apply_fsq", seq_dims, tflite::TensorType_FLOAT32},
              {"k_cache", kv_dims, tflite::TensorType_FLOAT32},
              {"v_cache", kv_dims, tflite::TensorType_FLOAT32},
          },
      .outputs =
          {
              {"lm_hidden",
               {1, seq_len, h},
               tflite::TensorType_FLOAT32,
               std::vector<float>(static_cast<size_t>(seq_len) * h, 0.2f)},
              {"dit_cond",
               {1, seq_len, h},
               tflite::TensorType_FLOAT32,
               std::vector<float>(static_cast<size_t>(seq_len) * h, 0.3f)},
              {"stop_logits",
               {1, seq_len, 2},
               tflite::TensorType_FLOAT32,
               std::move(stop_vals)},
              {"k_cache_out", kv_dims, tflite::TensorType_FLOAT32},
              {"v_cache_out", kv_dims, tflite::TensorType_FLOAT32},
          },
  };
}

TestSignatureSpec MakeRalmSignature(absl::string_view key, int seq_len, int h,
                                    const std::vector<int32_t>& kv_dims) {
  const std::vector<int32_t> seq_dims =
      seq_len == 1 ? std::vector<int32_t>{1} : std::vector<int32_t>{1, seq_len};
  return TestSignatureSpec{
      .key = std::string(key),
      .inputs =
          {
              {"inputs_embeds", {1, seq_len, h}, tflite::TensorType_FLOAT32},
              {seq_len == 1 ? "position" : "positions", seq_dims,
               tflite::TensorType_INT32},
              {"k_cache", kv_dims, tflite::TensorType_FLOAT32},
              {"v_cache", kv_dims, tflite::TensorType_FLOAT32},
          },
      .outputs =
          {
              {"dit_cond",
               {1, seq_len, h},
               tflite::TensorType_FLOAT32,
               std::vector<float>(static_cast<size_t>(seq_len) * h, 0.1f)},
              {"k_cache_out", kv_dims, tflite::TensorType_FLOAT32},
              {"v_cache_out", kv_dims, tflite::TensorType_FLOAT32},
          },
  };
}

std::string BuildVocoderTestModelBuffer(
    const VoxCpmTestBundleOptions& options) {
  const int d = options.feat_dim;
  const int chunk_samples = options.vae_chunk_frames * options.vae_hop_length;
  std::vector<TestSignatureSpec> vae_sigs = {TestSignatureSpec{
      .key = std::string(kSignatureVaeChunk),
      .inputs = {{"latents",
                  {1, d, options.vae_chunk_frames},
                  tflite::TensorType_FLOAT32}},
      .outputs = {{"waveform",
                   {1, 1, chunk_samples},
                   tflite::TensorType_FLOAT32,
                   std::vector<float>(static_cast<size_t>(chunk_samples),
                                      options.vae_output_value)}},
  }};
  if (options.include_vae_short_signature) {
    const int short_samples =
        options.vae_short_chunk_frames * options.vae_hop_length;
    vae_sigs.push_back(TestSignatureSpec{
        .key = std::string(kSignatureVaeShort),
        .inputs = {{"latents",
                    {1, d, options.vae_short_chunk_frames},
                    tflite::TensorType_FLOAT32}},
        .outputs = {{"waveform",
                     {1, 1, short_samples},
                     tflite::TensorType_FLOAT32,
                     std::vector<float>(static_cast<size_t>(short_samples),
                                        options.vae_output_value)}},
    });
  }
  return BuildMultiSignatureTfliteModelBuffer(vae_sigs);
}

}  // namespace

absl::string_view MinimalVoxCpmTokenizerJson() { return kMinimalTokenizerJson; }

std::string BuildTslmTestModelBuffer(const VoxCpmTestBundleOptions& options) {
  const std::vector<int32_t> kv_dims = {
      1, options.tslm_kv_heads, options.max_cache_length, options.kv_head_dim};
  std::vector<TestSignatureSpec> sigs = {
      MakeTslmSignature(kSignatureDecode, /*seq_len=*/1, options.hidden_size,
                        kv_dims, options.stop_head_fires)};
  if (options.include_prefill_signatures) {
    sigs.push_back(MakeTslmSignature(
        kSignaturePrefill, options.prefill_chunk_size, options.hidden_size,
        kv_dims, options.stop_head_fires));
  }
  return BuildMultiSignatureTfliteModelBuffer(sigs);
}

std::string BuildRalmTestModelBuffer(const VoxCpmTestBundleOptions& options) {
  const std::vector<int32_t> kv_dims = {
      1, options.ralm_kv_heads, options.max_cache_length, options.kv_head_dim};
  std::vector<TestSignatureSpec> sigs = {MakeRalmSignature(
      kSignatureDecode, /*seq_len=*/1, options.hidden_size, kv_dims)};
  if (options.include_prefill_signatures) {
    sigs.push_back(MakeRalmSignature(kSignaturePrefill,
                                     options.prefill_chunk_size,
                                     options.hidden_size, kv_dims));
  }
  return BuildMultiSignatureTfliteModelBuffer(sigs);
}

VoxCpmModelConfig MakeSmallVoxCpmModelConfig(
    const VoxCpmTestBundleOptions& options) {
  VoxCpmModelConfig config;
  config.hidden_size = options.hidden_size;
  config.feat_dim = options.feat_dim;
  config.patch_size = options.patch_size;
  config.audio_start_token_id = options.audio_start_token_id;
  config.max_cache_length = options.max_cache_length;
  config.prefill_chunk_size = options.prefill_chunk_size;
  config.min_patches = options.min_patches;
  config.max_patches = options.max_patches;
  config.cfm_num_timesteps = options.cfm_num_timesteps;
  config.cfm_cfg_value = options.cfm_cfg_value;
  config.cfm_sway_coef = options.cfm_sway_coef;
  config.use_cfg_zero_star = options.use_cfg_zero_star;
  config.vae_hop_length = options.vae_hop_length;
  config.vae_overlap_frames = options.vae_overlap_frames;
  config.vae_chunk_frames = options.vae_chunk_frames;
  config.vae_short_chunk_frames = options.vae_short_chunk_frames;
  config.sample_rate_hz = options.sample_rate_hz;
  config.default_seed = options.default_seed;
  return config;
}

absl::StatusOr<lm::proto::Text2SpeechMetadata> BuildDefaultTestMetadata(
    const VoxCpmTestBundleOptions& options) {
  lm::proto::Text2SpeechMetadata meta;
  meta.set_output_sample_rate(options.sample_rate_hz);
  meta.add_supported_languages("en-US");
  meta.add_supported_languages("zh-CN");

  lm::proto::VoxCpm voxcpm;
  voxcpm.set_hidden_size(options.hidden_size);
  voxcpm.set_feat_dim(options.feat_dim);
  voxcpm.set_patch_size(options.patch_size);
  voxcpm.set_audio_start_token_id(options.audio_start_token_id);
  voxcpm.set_max_cache_length(options.max_cache_length);
  voxcpm.set_prefill_chunk_size(options.prefill_chunk_size);
  voxcpm.set_min_patches(options.min_patches);
  voxcpm.set_max_patches(options.max_patches);
  voxcpm.set_cfm_num_timesteps(options.cfm_num_timesteps);
  voxcpm.set_cfm_cfg_value(options.cfm_cfg_value);
  voxcpm.set_cfm_sway_coef(options.cfm_sway_coef);
  voxcpm.set_use_cfg_zero_star(options.use_cfg_zero_star);
  voxcpm.set_vae_hop_length(options.vae_hop_length);
  voxcpm.set_vae_overlap_frames(options.vae_overlap_frames);
  voxcpm.set_vae_chunk_frames(options.vae_chunk_frames);
  voxcpm.set_vae_short_chunk_frames(options.vae_short_chunk_frames);
  voxcpm.set_sample_rate_hz(options.sample_rate_hz);
  voxcpm.set_default_seed(options.default_seed);

  ABSL_RETURN_IF_ERROR(EnsureDefaultCustomModel<lm::proto::VoxCpm>(
      *meta.mutable_tts_model_type(), voxcpm));
  return meta;
}

absl::StatusOr<std::string> WriteVoxCpmBundle(
    absl::string_view filename, const VoxCpmTestBundleOptions& options) {
  std::vector<TestBundleSection> sections;
  auto maybe_add_tflite = [&](absl::string_view model_type, std::string bytes) {
    if (options.omit_section.empty() || model_type != options.omit_section) {
      sections.push_back(MakeTfLiteModelSection(model_type, std::move(bytes)));
    }
  };

  lm::proto::Text2SpeechMetadata meta;
  if (options.custom_meta != nullptr) {
    meta = *options.custom_meta;
  } else {
    ABSL_ASSIGN_OR_RETURN(meta, BuildDefaultTestMetadata(options));
  }
  sections.push_back(TestBundleSection{
      .data_type = lm::schema::AnySectionDataType_Text2SpeechMetadataProto,
      .bytes = meta.SerializeAsString(),
  });
  ABSL_ASSIGN_OR_RETURN(
      TestBundleSection tok_section,
      MakeZlibTokenizerSection(lm::schema::AnySectionDataType_HF_Tokenizer_Zlib,
                               kMinimalTokenizerJson));
  sections.push_back(std::move(tok_section));

  const int h = options.hidden_size;
  const int d = options.feat_dim;
  const int p = options.patch_size;

  maybe_add_tflite("tf_lite_text_embedding",
                   BuildMinimalTfliteModelBuffer(
                       {{"token_ids", {1, 1}, tflite::TensorType_INT32}},
                       {{"embeddings",
                         {1, 1, h},
                         tflite::TensorType_FLOAT32,
                         std::vector<float>(static_cast<size_t>(h), 0.1f)}}));
  maybe_add_tflite("tf_lite_talker", BuildTslmTestModelBuffer(options));
  maybe_add_tflite("tf_lite_mtp_drafter", BuildRalmTestModelBuffer(options));
  maybe_add_tflite("tf_lite_codec_embedding",
                   BuildMinimalTfliteModelBuffer(
                       {{"feat", {1, p, d}, tflite::TensorType_FLOAT32}},
                       {{"curr_embed",
                         {1, 1, h},
                         tflite::TensorType_FLOAT32,
                         std::vector<float>(static_cast<size_t>(h), 0.15f)}}));
  maybe_add_tflite(
      "tf_lite_acoustic",
      BuildMinimalTfliteModelBuffer(
          {{"x", {2, d, p}, tflite::TensorType_FLOAT32},
           {"mu", {2, h}, tflite::TensorType_FLOAT32},
           {"t", {2}, tflite::TensorType_FLOAT32},
           {"cond", {2, d, p}, tflite::TensorType_FLOAT32}},
          {{"velocity",
            {2, d, p},
            tflite::TensorType_FLOAT32,
            std::vector<float>(static_cast<size_t>(2) * d * p, 0.05f)}}));
  maybe_add_tflite("tf_lite_vocoder", BuildVocoderTestModelBuffer(options));

  const std::filesystem::path out_path =
      std::filesystem::path(::testing::TempDir()) / std::string(filename);
  ABSL_RETURN_IF_ERROR(WriteLitertLmTestBundle(out_path, sections));
  return out_path.string();
}

}  // namespace litert::omni::tts::voxcpm
