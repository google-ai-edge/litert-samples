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

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_test_utils.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming.pb.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/components/model_resources.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "tflite/schema/schema_generated.h"

namespace litert::omni::asr {
namespace {

// 31-token BPE + Metaspace tokenizer JSON (IDs 0..30). Token ID 31 is the
// out-of-tokenizer RNN-T blank token (`vocab_size = 32`, `blank_token_id =
// 31`), mirroring upstream `nvidia/nemotron-3.5-asr-streaming-0.6b`.
constexpr absl::string_view kMinimalNemotronTokenizerJson = R"json({
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<en-US>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<zh-CN>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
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
      "<en-US>": 1,
      "<zh-CN>": 2,
      "\u2581Hello": 3,
      "\u2581world": 4,
      "\u2581unfor": 5,
      "tunately": 6,
      "\u2581streaming": 7,
      "\u2581works": 8,
      ".": 9,
      "\u4f60\u597d": 10,
      "\u4e16\u754c": 11,
      "\u3002": 12,
      "\u6b22\u8fce": 13,
      "\u4f7f\u7528": 14,
      "\uff0c": 15,
      "t16": 16, "t17": 17, "t18": 18, "t19": 19,
      "t20": 20, "t21": 21, "t22": 22, "t23": 23,
      "t24": 24, "t25": 25, "t26": 26, "t27": 27,
      "t28": 28, "t29": 29, "t30": 30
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

TestSignatureSpec BuildEncodeSignatureSpec(
    const Nemotron35AsrStreamingModelConfig& cfg) {
  const std::vector<int32_t> kv_dims = {2, 2, cfg.left_context_frames, 4};
  const std::vector<int32_t> conv_dims = {2, 1, 8, 4};
  const std::vector<int32_t> s0_dims = {1, 1, 1, 19};
  const std::vector<int32_t> s1_dims = {1, 4, 1, 12};
  const std::vector<int32_t> s2_dims = {1, 4, 1, 8};

  return TestSignatureSpec{
      .key = std::string(kSigEncode),
      .inputs =
          {
              FloatSpec(kEncodeInMelChunk,
                        {1, cfg.mel_frames_per_chunk(), cfg.num_mel_bins}),
              FloatSpec(kEncodeInIsFirstChunk, {1}),
              FloatSpec(kEncodeInCacheK, kv_dims),
              FloatSpec(kEncodeInCacheV, kv_dims),
              FloatSpec(kEncodeInCacheConv, conv_dims),
              FloatSpec(kEncodeInSubCache0, s0_dims),
              FloatSpec(kEncodeInSubCache1, s1_dims),
              FloatSpec(kEncodeInSubCache2, s2_dims),
              Int32Spec(kEncodeInCacheLen, {1}),
              FloatSpec(kEncodeInPromptOneHot, {1, cfg.num_prompts}),
          },
      .outputs =
          {
              FloatSpec(kEncodeOutEncOut, {1, cfg.encoder_chunk_frames(),
                                           cfg.decoder_hidden_size}),
              FloatSpec(kEncodeOutCacheK, kv_dims),
              FloatSpec(kEncodeOutCacheV, kv_dims),
              FloatSpec(kEncodeOutCacheConv, conv_dims),
              FloatSpec(kEncodeOutSubCache0, s0_dims),
              FloatSpec(kEncodeOutSubCache1, s1_dims),
              FloatSpec(kEncodeOutSubCache2, s2_dims),
          },
  };
}

TestSignatureSpec BuildPredictSignatureSpec(
    const Nemotron35AsrStreamingModelConfig& cfg) {
  const std::vector<int32_t> state_dims = {2, 1, cfg.decoder_hidden_size};
  return TestSignatureSpec{
      .key = std::string(kSigPredict),
      .inputs =
          {
              Int32Spec(kPredictInTokenId, {1, 1}),
              FloatSpec(kPredictInH, state_dims),
              FloatSpec(kPredictInC, state_dims),
          },
      .outputs =
          {
              FloatSpec(kPredictOutDecOut, {1, cfg.decoder_hidden_size}),
              FloatSpec(kPredictOutH, state_dims),
              FloatSpec(kPredictOutC, state_dims),
          },
  };
}

TestSignatureSpec BuildJointSignatureSpec(
    const Nemotron35AsrStreamingModelConfig& cfg, int32_t emitted_token_id) {
  std::vector<float> logits(static_cast<size_t>(cfg.vocab_size), -50.0f);
  if (emitted_token_id >= 0 && emitted_token_id < cfg.vocab_size) {
    logits[static_cast<size_t>(emitted_token_id)] = 50.0f;
  }
  return TestSignatureSpec{
      .key = std::string(kSigJoint),
      .inputs =
          {
              FloatSpec(kJointInEncFrame, {1, cfg.decoder_hidden_size}),
              FloatSpec(kJointInDecOut, {1, cfg.decoder_hidden_size}),
          },
      .outputs =
          {
              FloatSpec(kJointOutLogits, {1, cfg.vocab_size},
                        std::move(logits)),
          },
  };
}

}  // namespace

absl::string_view MinimalNemotronTokenizerJson() {
  return kMinimalNemotronTokenizerJson;
}

Nemotron35AsrStreamingModelConfig BuildTinyTestModelConfig() {
  Nemotron35AsrStreamingModelConfig cfg;
  cfg.sample_rate_hz = 16000;
  cfg.num_mel_bins = 16;
  cfg.win_length = 400;
  cfg.hop_length = 160;
  cfg.n_fft = 512;
  cfg.preemphasis = 0.97f;
  cfg.log_zero_guard = kDefaultLogZeroGuard;

  cfg.subsampling_factor = 8;
  cfg.left_context_frames = 8;
  cfg.num_lookahead_tokens = 1;

  cfg.num_prompts = 128;
  cfg.default_prompt_id = 101;

  cfg.decoder_hidden_size = 8;
  cfg.vocab_size = 32;
  cfg.blank_token_id = 31;
  cfg.max_symbols_per_step = 1;
  cfg.skip_special_tokens = true;
  return cfg;
}

absl::StatusOr<lm::proto::Speech2TextMetadata> BuildDefaultTestMetadata() {
  const Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  lm::proto::Speech2TextMetadata meta;
  meta.set_sample_rate_hz(cfg.sample_rate_hz);
  meta.set_vocab_size(cfg.vocab_size);
  meta.set_blank_token_id(cfg.blank_token_id);

  lm::proto::Nemotron35AsrStreaming nemotron;
  nemotron.set_sample_rate_hz(cfg.sample_rate_hz);
  nemotron.set_num_mel_bins(cfg.num_mel_bins);
  nemotron.set_win_length(cfg.win_length);
  nemotron.set_hop_length(cfg.hop_length);
  nemotron.set_n_fft(cfg.n_fft);
  nemotron.set_preemphasis(cfg.preemphasis);
  nemotron.set_log_zero_guard(cfg.log_zero_guard);
  nemotron.set_subsampling_factor(cfg.subsampling_factor);
  nemotron.set_left_context_frames(cfg.left_context_frames);
  nemotron.set_num_lookahead_tokens(cfg.num_lookahead_tokens);
  nemotron.set_num_prompts(cfg.num_prompts);
  nemotron.set_default_prompt_id(cfg.default_prompt_id);
  nemotron.set_decoder_hidden_size(cfg.decoder_hidden_size);
  nemotron.set_vocab_size(cfg.vocab_size);
  nemotron.set_blank_token_id(cfg.blank_token_id);
  nemotron.set_max_symbols_per_step(cfg.max_symbols_per_step);
  nemotron.set_skip_special_tokens(cfg.skip_special_tokens);

  if (!meta.mutable_asr_model_type()->mutable_custom_model()->PackFrom(
          nemotron)) {
    return absl::InternalError(
        "Failed to pack Nemotron35AsrStreaming test metadata.");
  }
  return meta;
}

std::string BuildTestEncoderDecoderTfliteBuffer(
    const Nemotron35AsrStreamingModelConfig& config, int32_t emitted_token_id) {
  return BuildMultiSignatureTfliteModelBuffer({
      BuildEncodeSignatureSpec(config),
      BuildPredictSignatureSpec(config),
      BuildJointSignatureSpec(config, emitted_token_id),
  });
}

absl::StatusOr<std::string> WriteNemotronTestBundle(
    absl::string_view filename, const NemotronTestBundleOptions& options) {
  lm::proto::Speech2TextMetadata meta;
  if (options.custom_meta != nullptr) {
    meta = *options.custom_meta;
  } else {
    ABSL_ASSIGN_OR_RETURN(meta, BuildDefaultTestMetadata());
  }
  const Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
  ABSL_ASSIGN_OR_RETURN(
      TestBundleSection tokenizer_section,
      MakeZlibTokenizerSection(lm::schema::AnySectionDataType_HF_Tokenizer_Zlib,
                               kMinimalNemotronTokenizerJson));
  std::string tflite_bytes =
      options.tflite_override_bytes.empty()
          ? BuildTestEncoderDecoderTfliteBuffer(cfg, options.emitted_token_id)
          : options.tflite_override_bytes;

  std::vector<TestBundleSection> sections = {
      TestBundleSection{
          .data_type = lm::schema::AnySectionDataType_Speech2TextMetadataProto,
          .bytes = meta.SerializeAsString(),
      },
      std::move(tokenizer_section),
      MakeTfLiteModelSection(
          lm::TfLiteModelTypeToWireString(
              lm::proto::Speech2TextMetadata::TF_LITE_ENCODER_DECODER),
          std::move(tflite_bytes)),
  };

  const std::filesystem::path out_path =
      std::filesystem::path(::testing::TempDir()) / std::string(filename);
  ABSL_RETURN_IF_ERROR(WriteLitertLmTestBundle(out_path, sections));
  return out_path.string();
}

}  // namespace litert::omni::asr
