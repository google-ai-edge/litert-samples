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

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_test_utils.h"

#include <cstdint>
#include <filesystem>  // NOLINT: Required for test path manipulation.
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"  // IWYU pragma: keep
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2.pb.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include <gtest/gtest.h>
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "omni/base/custom_model_utils.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "support/tokenizer/huggingface_tokenizer.h"
#include "support/tokenizer/tokenizer.h"
#include "tflite/schema/schema_generated.h"

namespace litert::omni::any2any::nemotron_parse_2 {
namespace {

std::vector<float> BuildDecoderLogitsPayload(
    const StatefulDecoderTestSpec& spec) {
  if (!spec.logits_values.empty()) {
    ABSL_CHECK_EQ(static_cast<int>(spec.logits_values.size()), spec.vocab_size);
    return spec.logits_values;
  }
  std::vector<float> logits(spec.vocab_size, -5.0f);
  if (spec.vocab_size > 16) {
    logits[16] = 9.8f;  // "Invoice"
    logits[10] = 9.6f;  // "<x_0.10>" (non-special coordinate token)
  }
  if (spec.vocab_size > 2) {
    logits[2] = 9.9f;  // "</s>" (seen in prompt -> 9.0 under penalty=1.1)
  }
  return logits;
}

}  // namespace

std::string BuildMinimalNemotronTokenizerJson(int fixed_padding_len) {
  const std::string padding_json =
      fixed_padding_len > 0
          ? absl::StrFormat(
                R"json({"strategy":{"Fixed":%d},"direction":"Right","pad_to_multiple_of":null,"pad_id":1,"pad_type_id":0,"pad_token":"<pad>"})json",
                fixed_padding_len)
          : "null";
  return absl::StrCat(
      R"json({"version":"1.0","truncation":null,"padding":)json", padding_json,
      R"json(,"added_tokens":[
{"id":0,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
{"id":1,"content":"<pad>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
{"id":2,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
{"id":3,"content":"<unk>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
{"id":4,"content":"<output_markdown>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
{"id":5,"content":"<predict_bbox>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
{"id":6,"content":"<predict_classes>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
{"id":7,"content":"<predict_no_text_in_pic>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
{"id":8,"content":"<predict_text_in_pic>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
{"id":9,"content":"<output_plain>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
{"id":10,"content":"<x_0.10>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
{"id":11,"content":"<y_0.20>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
{"id":12,"content":"<x_0.80>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
{"id":13,"content":"<y_0.90>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
{"id":14,"content":"<class_Text>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
{"id":15,"content":"<class_Title>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}
],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
"model":{"type":"WordLevel","vocab":{
"<s>":0,"<pad>":1,"</s>":2,"<unk>":3,"<output_markdown>":4,"<predict_bbox>":5,
"<predict_classes>":6,"<predict_no_text_in_pic>":7,"<predict_text_in_pic>":8,
"<output_plain>":9,"<x_0.10>":10,"<y_0.20>":11,"<x_0.80>":12,"<y_0.90>":13,
"<class_Text>":14,"<class_Title>":15,"Invoice":16,"Total":17,"100":18,"USD":19,
"Page":20,"Header":21,"tok22":22,"tok23":23,"tok24":24,"tok25":25,"tok26":26,
"tok27":27,"tok28":28,"tok29":29,"tok30":30,"tok31":31},"unk_token":"<unk>"}})json");
}

absl::StatusOr<std::shared_ptr<support::Tokenizer>> CreateTestNemotronTokenizer(
    int fixed_padding_len) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<support::HuggingFaceTokenizer> tok,
      support::HuggingFaceTokenizer::CreateFromJson(
          BuildMinimalNemotronTokenizerJson(fixed_padding_len)));
  return std::shared_ptr<support::Tokenizer>(std::move(tok));
}

std::string BuildMinimalStatefulDecoderTfliteBuffer(
    const StatefulDecoderTestSpec& spec) {
  ABSL_CHECK_GT(spec.decoder_num_layers, 0);
  ABSL_CHECK_GT(spec.vocab_size, 0);

  const std::vector<int32_t> cross_kv_dims = {1, spec.decoder_num_heads,
                                              spec.num_encoder_tokens,
                                              spec.decoder_head_dim};
  const std::vector<int32_t> self_kv_dims = {
      1, spec.decoder_num_heads, spec.max_cache_length, spec.decoder_head_dim};

  std::vector<TestTensorSpec> inputs;
  if (spec.scramble_non_state_inputs) {
    for (int layer = spec.decoder_num_layers - 1; layer >= 0; --layer) {
      inputs.push_back(
          {absl::StrCat(kTensorCrossVPrefix, layer), cross_kv_dims});
      inputs.push_back(
          {absl::StrCat(kTensorCrossKPrefix, layer), cross_kv_dims});
    }
    inputs.push_back(
        {std::string(kTensorInputIds), {1, 1}, tflite::TensorType_INT32});
  } else {
    inputs.push_back(
        {std::string(kTensorInputIds), {1, 1}, tflite::TensorType_INT32});
    for (int layer = 0; layer < spec.decoder_num_layers; ++layer) {
      inputs.push_back(
          {absl::StrCat(kTensorCrossKPrefix, layer), cross_kv_dims});
      inputs.push_back(
          {absl::StrCat(kTensorCrossVPrefix, layer), cross_kv_dims});
    }
  }

  if (spec.reorder_state_alphabetical) {
    for (int layer = 0; layer < spec.decoder_num_layers; ++layer) {
      inputs.push_back({absl::StrCat(kTensorSelfKPrefix, layer), self_kv_dims});
    }
    for (int layer = 0; layer < spec.decoder_num_layers; ++layer) {
      inputs.push_back({absl::StrCat(kTensorSelfVPrefix, layer), self_kv_dims});
    }
    inputs.push_back({std::string(kTensorStep), {1}, tflite::TensorType_INT32});
  } else {
    inputs.push_back({std::string(kTensorStep), {1}, tflite::TensorType_INT32});
    for (int layer = 0; layer < spec.decoder_num_layers; ++layer) {
      inputs.push_back({absl::StrCat(kTensorSelfKPrefix, layer), self_kv_dims});
      inputs.push_back({absl::StrCat(kTensorSelfVPrefix, layer), self_kv_dims});
    }
  }

  std::vector<TestTensorSpec> outputs;
  outputs.push_back({std::string(kTensorLogits),
                     {1, 1, spec.vocab_size},
                     tflite::TensorType_FLOAT32,
                     BuildDecoderLogitsPayload(spec)});
  if (spec.reorder_state_alphabetical) {
    for (int layer = 0; layer < spec.decoder_num_layers; ++layer) {
      outputs.push_back(
          {absl::StrCat(kTensorNextSelfKPrefix, layer), self_kv_dims});
    }
    for (int layer = 0; layer < spec.decoder_num_layers; ++layer) {
      outputs.push_back(
          {absl::StrCat(kTensorNextSelfVPrefix, layer), self_kv_dims});
    }
    outputs.push_back({spec.step_output_name, {1}, tflite::TensorType_INT32});
  } else {
    outputs.push_back({spec.step_output_name, {1}, tflite::TensorType_INT32});
    for (int layer = 0; layer < spec.decoder_num_layers; ++layer) {
      outputs.push_back(
          {absl::StrCat(kTensorNextSelfKPrefix, layer), self_kv_dims});
      outputs.push_back(
          {absl::StrCat(kTensorNextSelfVPrefix, layer), self_kv_dims});
    }
  }
  return BuildMinimalTfliteModelBuffer(inputs, outputs);
}

NemotronParse2ModelConfig BuildTestModelConfig(
    const NemotronParse2TestBundleOptions& options) {
  NemotronParse2ModelConfig config;
  config.image_height = options.image_height;
  config.image_width = options.image_width;
  config.patch_size = options.patch_size;
  config.num_encoder_tokens = ComputeExpectedEncoderTokens(
      options.image_height, options.image_width, options.patch_size);
  config.hidden_size = options.hidden_size;
  config.decoder_num_layers = options.decoder_num_layers;
  config.decoder_num_heads = options.decoder_num_heads;
  config.decoder_head_dim = options.decoder_head_dim;
  config.vocab_size = options.vocab_size;
  config.max_cache_length = options.max_cache_length;
  config.max_new_tokens = options.max_new_tokens;
  config.repetition_penalty = options.repetition_penalty;
  return config;
}

absl::StatusOr<lm::proto::Any2AnyMetadata> BuildDefaultTestMetadata(
    const NemotronParse2TestBundleOptions& options) {
  const NemotronParse2ModelConfig cfg = BuildTestModelConfig(options);
  lm::proto::Any2AnyMetadata meta;
  meta.add_supported_languages("en-US");

  lm::proto::NemotronParse2 proto;
  proto.set_image_height(cfg.image_height);
  proto.set_image_width(cfg.image_width);
  proto.set_patch_size(cfg.patch_size);
  proto.set_num_encoder_tokens(cfg.num_encoder_tokens);
  proto.set_hidden_size(cfg.hidden_size);
  proto.set_decoder_num_layers(cfg.decoder_num_layers);
  proto.set_decoder_num_heads(cfg.decoder_num_heads);
  proto.set_decoder_head_dim(cfg.decoder_head_dim);
  proto.set_vocab_size(cfg.vocab_size);
  proto.set_max_cache_length(cfg.max_cache_length);
  proto.set_max_new_tokens(cfg.max_new_tokens);
  proto.set_bos_token_id(cfg.bos_token_id);
  proto.set_pad_token_id(cfg.pad_token_id);
  proto.set_eos_token_id(cfg.eos_token_id);
  proto.set_repetition_penalty(cfg.repetition_penalty);
  proto.set_default_prompt(cfg.default_prompt);

  ABSL_RETURN_IF_ERROR(EnsureDefaultCustomModel<lm::proto::NemotronParse2>(
      *meta.mutable_any2any_model_type(), proto));
  return meta;
}

absl::StatusOr<std::string> WriteNemotronParse2Bundle(
    absl::string_view filename,
    const NemotronParse2TestBundleOptions& options) {
  const NemotronParse2ModelConfig cfg = BuildTestModelConfig(options);
  std::vector<TestBundleSection> sections;
  auto maybe_add = [&](TestBundleSection section) {
    if (options.omit_section.empty() ||
        section.kv_val != options.omit_section) {
      sections.push_back(std::move(section));
    }
  };

  lm::proto::Any2AnyMetadata meta;
  if (options.custom_meta != nullptr) {
    meta = *options.custom_meta;
  } else {
    ABSL_ASSIGN_OR_RETURN(meta, BuildDefaultTestMetadata(options));
  }
  maybe_add({
      .data_type = lm::schema::AnySectionDataType_Any2AnyMetadataProto,
      .bytes = meta.SerializeAsString(),
  });

  ABSL_ASSIGN_OR_RETURN(
      TestBundleSection tok_section,
      MakeZlibTokenizerSection(lm::schema::AnySectionDataType_HF_Tokenizer_Zlib,
                               BuildMinimalNemotronTokenizerJson(
                                   options.tokenizer_fixed_padding_len)));
  maybe_add(std::move(tok_section));

  if (options.include_vision_stage1) {
    maybe_add(MakeTfLiteModelSection(
        "tf_lite_vision_encoder",
        BuildMinimalTfliteModelBuffer(
            {{std::string(kTensorPixelValues),
              {1, 3, cfg.image_height, cfg.image_width}}},
            {{std::string(kTensorVitHiddenStates),
              {1, options.vit_tokens, options.vit_hidden_size}}})));
    maybe_add(MakeGenericBinarySection(
        kSectionVisionEncoderStage1,
        BuildMinimalTfliteModelBuffer(
            {{std::string(kTensorVitHiddenStates),
              {1, options.vit_tokens, options.vit_hidden_size}}},
            {{std::string(kTensorEncoderHiddenStates),
              {1, cfg.num_encoder_tokens, cfg.hidden_size}}})));
  } else {
    maybe_add(MakeTfLiteModelSection(
        "tf_lite_vision_encoder",
        BuildMinimalTfliteModelBuffer(
            {{std::string(kTensorPixelValues),
              {1, 3, cfg.image_height, cfg.image_width}}},
            {{std::string(kTensorEncoderHiddenStates),
              {1, cfg.num_encoder_tokens, cfg.hidden_size}}})));
  }

  std::vector<TestTensorSpec> proj_outputs;
  for (int layer = 0; layer < cfg.decoder_num_layers; ++layer) {
    const std::vector<int32_t> kv_dims = {
        1, cfg.decoder_num_heads, cfg.num_encoder_tokens, cfg.decoder_head_dim};
    proj_outputs.push_back({absl::StrCat(kTensorCrossKPrefix, layer), kv_dims});
    proj_outputs.push_back({absl::StrCat(kTensorCrossVPrefix, layer), kv_dims});
  }
  maybe_add(MakeGenericBinarySection(
      kSectionCrossKvProjector,
      BuildMinimalTfliteModelBuffer(
          {{std::string(kTensorEncoderHiddenStates),
            {1, cfg.num_encoder_tokens, cfg.hidden_size}}},
          proj_outputs)));

  StatefulDecoderTestSpec dec_spec{
      .decoder_num_layers = cfg.decoder_num_layers,
      .decoder_num_heads = cfg.decoder_num_heads,
      .num_encoder_tokens = cfg.num_encoder_tokens,
      .decoder_head_dim = cfg.decoder_head_dim,
      .max_cache_length = cfg.max_cache_length,
      .vocab_size = cfg.vocab_size,
  };
  maybe_add(MakeTfLiteModelSection(
      "tf_lite_llm_backbone",
      BuildMinimalStatefulDecoderTfliteBuffer(dec_spec)));

  const std::filesystem::path out_path =
      std::filesystem::path(::testing::TempDir()) / std::string(filename);
  ABSL_RETURN_IF_ERROR(WriteLitertLmTestBundle(out_path, sections));
  return out_path.string();
}

}  // namespace litert::omni::any2any::nemotron_parse_2
