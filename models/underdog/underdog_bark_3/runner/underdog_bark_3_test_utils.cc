// Copyright 2027 The ODML Authors.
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

#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_test_utils.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3.pb.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "support/util/convert_tensor_buffer.h"
#include "tflite/schema/schema_generated.h"

namespace litert::omni::asr::bark {
namespace {

constexpr absl::string_view kTokenizerJson = R"json({
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {
    "type": "Metaspace",
    "replacement": "\u2581",
    "prepend_scheme": "always",
    "split": true
  },
  "post_processor": null,
  "decoder": {
    "type": "Metaspace",
    "replacement": "\u2581",
    "prepend_scheme": "always",
    "split": true
  },
  "model": {
    "type": "BPE",
    "dropout": null,
    "unk_token": "<unk>",
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "byte_fallback": false,
    "ignore_merges": false,
    "vocab": {
      "<unk>": 0,
      "\u2581Hello": 1,
      "\u2581world": 2,
      "<|endoftext|>": 3,
      "ly": 4,
      ".": 5,
      "t6": 6
    },
    "merges": []
  }
})json";

TestTensorSpec FloatSpec(absl::string_view name, std::vector<int32_t> dims,
                         std::vector<float> values = {}) {
  return TestTensorSpec{
      .name = std::string(name),
      .dims = std::move(dims),
      .type = tflite::TensorType_FLOAT32,
      .float_values = std::move(values),
  };
}

TestTensorSpec Int32Spec(absl::string_view name, std::vector<int32_t> dims) {
  return TestTensorSpec{
      .name = std::string(name),
      .dims = std::move(dims),
      .type = tflite::TensorType_INT32,
  };
}

absl::StatusOr<std::vector<TensorBuffer>> CreateBuffers(
    absl::Span<const TestTensorSpec> specs) {
  std::vector<TensorBuffer> buffers;
  for (const TestTensorSpec& spec : specs) {
    if (spec.type == tflite::TensorType_INT32) {
      LITERT_ASSIGN_OR_RETURN(
          auto buffer, support::CreateTensorBuffer<int32_t>(
                           Dimensions(spec.dims.begin(), spec.dims.end())));
      buffers.push_back(std::move(buffer));
    } else {
      LITERT_ASSIGN_OR_RETURN(
          auto buffer, support::CreateTensorBuffer<float>(
                           Dimensions(spec.dims.begin(), spec.dims.end())));
      buffers.push_back(std::move(buffer));
    }
  }
  return buffers;
}

}  // namespace

absl::string_view MinimalTokenizerJson() { return kTokenizerJson; }

UnderdogBark3ModelConfig BuildTinyTestModelConfig() {
  UnderdogBark3ModelConfig config;
  config.num_mel_bins = 4;
  config.window_mel_frames = {16, 32};
  config.decoder_hidden_size = 4;
  config.vocab_size = 8;
  config.blank_token_id = kTestTokenBlank;
  config.eos_token_id = kTestTokenEos;
  config.num_durations = 3;
  config.max_symbols_per_step = 3;
  return config;
}

absl::StatusOr<lm::proto::Speech2TextMetadata> BuildTestMetadata(
    const UnderdogBark3ModelConfig& config) {
  lm::proto::UnderdogBark3 bark;
  bark.set_sample_rate_hz(config.sample_rate_hz);
  bark.set_num_mel_bins(config.num_mel_bins);
  bark.set_hop_length(config.hop_length);
  for (const int frames : config.window_mel_frames) {
    bark.add_window_mel_frames(frames);
  }
  bark.set_subsampling_factor(config.subsampling_factor);
  bark.set_decoder_hidden_size(config.decoder_hidden_size);
  bark.set_vocab_size(config.vocab_size);
  bark.set_blank_token_id(config.blank_token_id);
  bark.set_eos_token_id(config.eos_token_id);
  bark.set_num_durations(config.num_durations);
  bark.set_max_symbols_per_step(config.max_symbols_per_step);
  bark.set_skip_special_tokens(config.skip_special_tokens);

  lm::proto::Speech2TextMetadata metadata;
  metadata.set_sample_rate_hz(config.sample_rate_hz);
  metadata.set_vocab_size(config.vocab_size);
  metadata.set_blank_token_id(config.blank_token_id);
  if (!metadata.mutable_asr_model_type()->mutable_custom_model()->PackFrom(
          bark)) {
    return absl::InternalError("Failed to pack UnderdogBark3 test metadata.");
  }
  return metadata;
}

std::vector<TestSignatureSpec> BuildTestSignatures(
    const UnderdogBark3ModelConfig& config, int32_t token_id) {
  std::vector<TestSignatureSpec> signatures;
  for (size_t i = 0; i < config.num_windows(); ++i) {
    const int32_t mel_frames = config.window_mel_frames[i];
    const int32_t enc_frames = config.encoder_frames(i);
    const int32_t samples = static_cast<int32_t>(config.window_samples(i));
    signatures.push_back(TestSignatureSpec{
        .key = config.FeaturesSignature(i),
        .inputs = {FloatSpec(kFeaturesInAudio, {1, samples}),
                   Int32Spec(kFeaturesInNumValid, {1})},
        .outputs = {FloatSpec(kFeaturesOutFeatures,
                              {1, config.num_mel_bins, mel_frames}),
                    FloatSpec(kFeaturesOutMelMask, {1, mel_frames}),
                    FloatSpec("frame_mask", {1, enc_frames})},
    });
    signatures.push_back(TestSignatureSpec{
        .key = config.EncodeSignature(i),
        .inputs = {FloatSpec(kEncodeInFeatures,
                             {1, config.num_mel_bins, mel_frames}),
                   FloatSpec(kEncodeInMelMask, {1, mel_frames})},
        .outputs = {FloatSpec(kEncodeOutEnc,
                              {1, enc_frames, config.decoder_hidden_size})},
    });
  }

  const std::vector<int32_t> state = {2, 1, config.decoder_hidden_size};
  signatures.push_back(TestSignatureSpec{
      .key = std::string(kSigPredict),
      .inputs = {Int32Spec(kPredictInToken, {1, 1}),
                 FloatSpec(kPredictInH, state), FloatSpec(kPredictInC, state)},
      .outputs = {FloatSpec(kPredictOutDecOut, {1, config.decoder_hidden_size}),
                  FloatSpec(kPredictOutH, state),
                  FloatSpec(kPredictOutC, state)},
  });

  const int32_t num_logits = config.vocab_size + config.num_durations;
  std::vector<float> logits(static_cast<size_t>(num_logits), -10.0f);
  logits[static_cast<size_t>(token_id)] = 10.0f;
  logits[static_cast<size_t>(config.vocab_size + 1)] = 10.0f;
  signatures.push_back(TestSignatureSpec{
      .key = std::string(kSigJoint),
      .inputs = {FloatSpec(kJointInEncFrame, {1, config.decoder_hidden_size}),
                 FloatSpec(kJointInDecOut, {1, config.decoder_hidden_size})},
      .outputs = {FloatSpec(kJointOutLogits, {1, num_logits},
                            std::move(logits))},
  });
  return signatures;
}

absl::StatusOr<std::string> WriteTestBundle(absl::string_view filename,
                                            const TestBundleOptions& options) {
  const UnderdogBark3ModelConfig config = BuildTinyTestModelConfig();
  lm::proto::Speech2TextMetadata metadata;
  if (options.metadata != nullptr) {
    metadata = *options.metadata;
  } else {
    ABSL_ASSIGN_OR_RETURN(metadata, BuildTestMetadata(config));
  }
  ABSL_ASSIGN_OR_RETURN(
      TestBundleSection tokenizer,
      MakeZlibTokenizerSection(lm::schema::AnySectionDataType_HF_Tokenizer_Zlib,
                               kTokenizerJson));
  const std::vector<TestBundleSection> sections = {
      TestBundleSection{
          .data_type = lm::schema::AnySectionDataType_Speech2TextMetadataProto,
          .bytes = metadata.SerializeAsString(),
      },
      std::move(tokenizer),
      MakeTfLiteModelSection(
          lm::TfLiteModelTypeToWireString(
              lm::proto::Speech2TextMetadata::TF_LITE_ENCODER_DECODER),
          BuildMultiSignatureTfliteModelBuffer(options.signatures.empty()
                                                   ? BuildTestSignatures(config)
                                                   : options.signatures)),
  };
  const std::filesystem::path path =
      std::filesystem::path(::testing::TempDir()) / std::string(filename);
  ABSL_RETURN_IF_ERROR(WriteLitertLmTestBundle(path, sections));
  return path.string();
}

absl::StatusOr<const TestSignatureSpec*> FakeRunner::Find(
    absl::string_view signature_name) const {
  for (const TestSignatureSpec& signature : signatures_) {
    if (signature.key == signature_name) {
      return &signature;
    }
  }
  return absl::NotFoundError(
      absl::StrCat("Unknown test signature: ", signature_name));
}

absl::StatusOr<std::vector<TensorBuffer>> FakeRunner::CreateInputBuffers(
    absl::string_view signature_name) {
  ABSL_ASSIGN_OR_RETURN(const TestSignatureSpec* signature,
                        Find(signature_name));
  return CreateBuffers(signature->inputs);
}

absl::StatusOr<std::vector<TensorBuffer>> FakeRunner::CreateOutputBuffers(
    absl::string_view signature_name) {
  ABSL_ASSIGN_OR_RETURN(const TestSignatureSpec* signature,
                        Find(signature_name));
  return CreateBuffers(signature->outputs);
}

absl::Status FakeRunner::Run(absl::string_view signature_name,
                             absl::Span<const TensorBuffer> inputs,
                             absl::Span<const TensorBuffer> outputs) {
  ABSL_RETURN_IF_ERROR(Find(signature_name).status());
  return run_fn_(signature_name, inputs, outputs);
}

}  // namespace litert::omni::asr::bark
