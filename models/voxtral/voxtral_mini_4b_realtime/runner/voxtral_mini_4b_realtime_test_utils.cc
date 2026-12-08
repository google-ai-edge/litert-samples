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

#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_test_utils.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime.pb.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "flatbuffers/buffer.h"
#include "flatbuffers/flatbuffer_builder.h"
#include "omni/any2any/any2any_test_utils.h"
#include "omni/base/custom_model_utils.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "tflite/schema/schema_generated.h"

namespace litert::omni::speech2text {
namespace {

// Minimal 32-token WordLevel HuggingFace tokenizer JSON matching the
// deterministic prediction sequence (`1 -> <s>`, `3 -> "Hello"`,
// `7 -> "world"`, `15 -> "realtime"`, `31 -> [STREAMING_PAD]`) of
// `checksum_fake_lm`.
constexpr absl::string_view kTestVoxtralTokenizerJson = R"json({
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false,
     "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<s>", "single_word": false, "lstrip": false,
     "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "</s>", "single_word": false, "lstrip": false,
     "rstrip": false, "normalized": false, "special": true},
    {"id": 31, "content": "[STREAMING_PAD]", "single_word": false,
     "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "Whitespace"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<unk>": 0, "<s>": 1, "</s>": 2, "Hello": 3, "alpha": 4, "beta": 5,
      "gamma": 6, "world": 7, "t8": 8, "t9": 9, "t10": 10, "t11": 11,
      "t12": 12, "t13": 13, "t14": 14, "realtime": 15, "t16": 16, "t17": 17,
      "t18": 18, "t19": 19, "t20": 20, "t21": 21, "t22": 22, "t23": 23,
      "t24": 24, "t25": 25, "t26": 26, "t27": 27, "t28": 28, "t29": 29,
      "t30": 30, "[STREAMING_PAD]": 31
    },
    "unk_token": "<unk>"
  }
})json";

template <typename T>
std::vector<uint8_t> PackLittleEndianBytes(absl::Span<const T> values) {
  static_assert(std::endian::native == std::endian::little);
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  if (!bytes.empty()) {
    std::memcpy(bytes.data(), values.data(), bytes.size());
  }
  return bytes;
}

struct BuiltEncoderSubgraph {
  flatbuffers::Offset<tflite::SubGraph> subgraph;
  flatbuffers::Offset<tflite::SignatureDef> signature_def;
};

// Opcode indices in `BuildSyntheticVoxtralEncoderFlatBuffer`:
// 0: ADD, 1: MEAN, 2: CAST.
BuiltEncoderSubgraph BuildOneEncoderSubgraph(
    flatbuffers::FlatBufferBuilder& builder,
    std::vector<flatbuffers::Offset<tflite::Buffer>>& buffers,
    const VoxtralRealtimeModelConfig& config,
    const SyntheticEncoderFlatBufferOptions& options, int batch_tokens,
    absl::string_view signature_key, uint32_t subgraph_index) {
  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  std::vector<flatbuffers::Offset<tflite::Operator>> ops;

  auto add_dynamic_tensor = [&](absl::string_view name,
                                absl::Span<const int32_t> dims,
                                tflite::TensorType type) -> int32_t {
    const int32_t idx = static_cast<int32_t>(tensors.size());
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(dims.data(), dims.size()), type,
        /*buffer=*/0,
        builder.CreateString(absl::StrCat(signature_key, "_", name))));
    return idx;
  };

  auto add_float_const = [&](absl::string_view name,
                             absl::Span<const int32_t> dims,
                             float fill_value) -> int32_t {
    size_t count = 1;
    for (int32_t d : dims) {
      count *= static_cast<size_t>(d);
    }
    const std::vector<float> vals(count, fill_value);
    const uint32_t buf_idx = static_cast<uint32_t>(buffers.size());
    buffers.push_back(tflite::CreateBuffer(
        builder, builder.CreateVector(PackLittleEndianBytes<float>(vals))));
    const int32_t idx = static_cast<int32_t>(tensors.size());
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(dims.data(), dims.size()),
        tflite::TensorType_FLOAT32, buf_idx,
        builder.CreateString(absl::StrCat(signature_key, "_", name))));
    return idx;
  };

  auto add_int32_const = [&](absl::string_view name,
                             absl::Span<const int32_t> dims,
                             absl::Span<const int32_t> vals) -> int32_t {
    const uint32_t buf_idx = static_cast<uint32_t>(buffers.size());
    buffers.push_back(tflite::CreateBuffer(
        builder, builder.CreateVector(PackLittleEndianBytes<int32_t>(vals))));
    const int32_t idx = static_cast<int32_t>(tensors.size());
    tensors.push_back(tflite::CreateTensor(
        builder, builder.CreateVector(dims.data(), dims.size()),
        tflite::TensorType_INT32, buf_idx,
        builder.CreateString(absl::StrCat(signature_key, "_", name))));
    return idx;
  };

  auto emit_add = [&](int32_t lhs, int32_t rhs, int32_t out) {
    ops.push_back(tflite::CreateOperator(
        builder, /*opcode_index=*/0, builder.CreateVector({lhs, rhs}),
        builder.CreateVector({out}), tflite::BuiltinOptions_AddOptions,
        tflite::CreateAddOptions(builder, tflite::ActivationFunctionType_NONE)
            .Union()));
  };

  auto emit_mean = [&](int32_t input, int32_t axes, int32_t out) {
    ops.push_back(tflite::CreateOperator(
        builder, /*opcode_index=*/1, builder.CreateVector({input, axes}),
        builder.CreateVector({out}), tflite::BuiltinOptions_ReducerOptions,
        tflite::CreateReducerOptions(builder, /*keep_dims=*/false).Union()));
  };

  auto emit_cast_i32_to_f32 = [&](int32_t input, int32_t out) {
    ops.push_back(tflite::CreateOperator(
        builder, /*opcode_index=*/2, builder.CreateVector({input}),
        builder.CreateVector({out}), tflite::BuiltinOptions_CastOptions,
        tflite::CreateCastOptions(builder, tflite::TensorType_INT32,
                                  tflite::TensorType_FLOAT32)
            .Union()));
  };

  const std::vector<int32_t> mel_dims = {
      1, config.n_mels, batch_tokens * config.mel_frames_per_token};
  const std::vector<int32_t> conv1_dims = {1, config.n_mels, 2};
  const std::vector<int32_t> conv2_dims = {1, config.encoder_dim, 1};
  const std::vector<int32_t> kv_dims = {1, config.encoder_kv_heads_total(),
                                        config.encoder_sliding_window,
                                        config.encoder_head_dim};
  const std::vector<int32_t> pos_dims = {1};
  const std::vector<int32_t> embeds_dims = {1, batch_tokens,
                                            config.llm_hidden_size};

  const int32_t mel_in =
      add_dynamic_tensor("mel", mel_dims, tflite::TensorType_FLOAT32);
  const int32_t conv1_in =
      add_dynamic_tensor("conv1_state", conv1_dims, tflite::TensorType_FLOAT32);
  const int32_t conv2_in =
      add_dynamic_tensor("conv2_state", conv2_dims, tflite::TensorType_FLOAT32);
  const int32_t cache_k_in =
      add_dynamic_tensor("cache_k", kv_dims, tflite::TensorType_FLOAT32);
  const int32_t cache_v_in =
      add_dynamic_tensor("cache_v", kv_dims, tflite::TensorType_FLOAT32);
  const int32_t pos_in =
      add_dynamic_tensor("pos", pos_dims, tflite::TensorType_INT32);

  const int32_t embeds_out = add_dynamic_tensor("audio_embeds", embeds_dims,
                                                tflite::TensorType_FLOAT32);
  const int32_t conv1_out = add_dynamic_tensor("conv1_state_out", conv1_dims,
                                               tflite::TensorType_FLOAT32);
  const int32_t conv2_out = add_dynamic_tensor("conv2_state_out", conv2_dims,
                                               tflite::TensorType_FLOAT32);
  const int32_t cache_k_out =
      add_dynamic_tensor("cache_k_out", kv_dims, tflite::TensorType_FLOAT32);
  const int32_t cache_v_out =
      add_dynamic_tensor("cache_v_out", kv_dims, tflite::TensorType_FLOAT32);

  const float scale = static_cast<float>(batch_tokens);
  emit_add(conv1_in,
           add_float_const("c_conv1", {1},
                           options.stateful_arithmetic ? 1.0f * scale : 0.0f),
           conv1_out);
  emit_add(conv2_in,
           add_float_const("c_conv2", {1},
                           options.stateful_arithmetic ? 2.0f * scale : 0.0f),
           conv2_out);
  emit_add(cache_k_in,
           add_float_const("c_k", {1},
                           options.stateful_arithmetic ? 0.5f * scale : 0.0f),
           cache_k_out);
  emit_add(cache_v_in,
           add_float_const("c_v", {1},
                           options.stateful_arithmetic ? 0.25f * scale : 0.0f),
           cache_v_out);

  const int32_t base_embeds =
      add_float_const("base_embeds", embeds_dims, options.base_embed_value);

  if (options.stateful_arithmetic) {
    const int32_t axes_12 = add_int32_const("axes_12", {2}, {1, 2});
    const int32_t axes_123 = add_int32_const("axes_123", {3}, {1, 2, 3});
    std::array<int32_t, 6> terms;
    for (int i = 0; i < 6; ++i) {
      terms[i] = add_dynamic_tensor(absl::StrCat("term_", i), {1},
                                    tflite::TensorType_FLOAT32);
    }
    emit_mean(mel_in, axes_12, terms[0]);
    emit_mean(conv1_in, axes_12, terms[1]);
    emit_mean(conv2_in, axes_12, terms[2]);
    emit_mean(cache_k_in, axes_123, terms[3]);
    emit_mean(cache_v_in, axes_123, terms[4]);
    emit_cast_i32_to_f32(pos_in, terms[5]);

    int32_t accum = terms[0];
    for (int i = 1; i < 6; ++i) {
      const int32_t next = add_dynamic_tensor(absl::StrCat("sum_", i), {1},
                                              tflite::TensorType_FLOAT32);
      emit_add(accum, terms[i], next);
      accum = next;
    }
    emit_add(base_embeds, accum, embeds_out);
  } else {
    emit_add(base_embeds, add_float_const("zero_embeds", embeds_dims, 0.0f),
             embeds_out);
  }

  std::vector<std::pair<absl::string_view, int32_t>> named_inputs = {
      {"mel", mel_in},           {"conv1_state", conv1_in},
      {"conv2_state", conv2_in}, {"cache_k", cache_k_in},
      {"cache_v", cache_v_in},   {"pos", pos_in},
  };
  std::vector<std::pair<absl::string_view, int32_t>> named_outputs = {
      {"audio_embeds", embeds_out},   {"conv1_state_out", conv1_out},
      {"conv2_state_out", conv2_out}, {"cache_k_out", cache_k_out},
      {"cache_v_out", cache_v_out},
  };
  if (options.reverse_signature_map_order) {
    absl::c_reverse(named_inputs);
    absl::c_reverse(named_outputs);
  }

  std::vector<int32_t> sg_inputs;
  std::vector<flatbuffers::Offset<tflite::TensorMap>> inputs_map;
  for (const auto& [name, idx] : named_inputs) {
    sg_inputs.push_back(idx);
    inputs_map.push_back(
        tflite::CreateTensorMap(builder, builder.CreateString(name), idx));
  }

  std::vector<int32_t> sg_outputs;
  std::vector<flatbuffers::Offset<tflite::TensorMap>> outputs_map;
  for (const auto& [name, idx] : named_outputs) {
    sg_outputs.push_back(idx);
    outputs_map.push_back(
        tflite::CreateTensorMap(builder, builder.CreateString(name), idx));
  }

  auto subgraph = tflite::CreateSubGraph(
      builder, builder.CreateVector(tensors), builder.CreateVector(sg_inputs),
      builder.CreateVector(sg_outputs), builder.CreateVector(ops),
      builder.CreateString(signature_key));
  auto sig_def = tflite::CreateSignatureDef(
      builder, builder.CreateVector(inputs_map),
      builder.CreateVector(outputs_map), builder.CreateString(signature_key),
      subgraph_index);
  return BuiltEncoderSubgraph{subgraph, sig_def};
}

}  // namespace

// TODO: Extend `any2any::BuildMinimalTfliteModelBuffer` in mainline
// `litert_lm` to support custom multi-signature stateful graphs when
// graduating out of prototypes.
std::string BuildSyntheticVoxtralEncoderFlatBuffer(
    const VoxtralRealtimeModelConfig& config,
    const SyntheticEncoderFlatBufferOptions& options) {
  flatbuffers::FlatBufferBuilder builder(4096);

  std::vector<flatbuffers::Offset<tflite::OperatorCode>> opcodes = {
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD),
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_MEAN),
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CAST),
  };
  auto opcodes_vec = builder.CreateVector(opcodes);

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(builder));

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> signatures;

  BuiltEncoderSubgraph encode_sg = BuildOneEncoderSubgraph(
      builder, buffers, config, options, /*batch_tokens=*/1, "encode",
      /*subgraph_index=*/0);
  subgraphs.push_back(encode_sg.subgraph);
  signatures.push_back(encode_sg.signature_def);

  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, builder.CreateVector(subgraphs),
      builder.CreateString("voxtral_test_encoder"),
      builder.CreateVector(buffers), /*metadata_buffer=*/0, /*metadata=*/0,
      builder.CreateVector(signatures));
  tflite::FinishModelBuffer(builder, model);
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

std::string BuildSyntheticTextEmbedderFlatBuffer(
    int hidden_size, absl::string_view signature_name,
    absl::string_view input_name, absl::string_view output_name) {
  ABSL_CHECK_GE(hidden_size, 1);
  flatbuffers::FlatBufferBuilder builder(2048);

  std::vector<flatbuffers::Offset<tflite::OperatorCode>> opcodes = {
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_CAST),
      tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_MUL),
  };
  auto opcodes_vec = builder.CreateVector(opcodes);

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(builder));

  std::vector<float> mask_vals(static_cast<size_t>(hidden_size), 0.0f);
  mask_vals[0] = 1.0f;
  const uint32_t mask_buf_idx = static_cast<uint32_t>(buffers.size());
  buffers.push_back(tflite::CreateBuffer(
      builder, builder.CreateVector(PackLittleEndianBytes<float>(mask_vals))));

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {
      tflite::CreateTensor(builder, builder.CreateVector<int32_t>({1, 1}),
                           tflite::TensorType_INT32, /*buffer=*/0,
                           builder.CreateString(input_name)),
      tflite::CreateTensor(builder, builder.CreateVector<int32_t>({1, 1}),
                           tflite::TensorType_FLOAT32, /*buffer=*/0,
                           builder.CreateString("cast_f32")),
      tflite::CreateTensor(builder,
                           builder.CreateVector<int32_t>({1, 1, hidden_size}),
                           tflite::TensorType_FLOAT32, mask_buf_idx,
                           builder.CreateString("ch0_mask")),
      tflite::CreateTensor(builder,
                           builder.CreateVector<int32_t>({1, 1, hidden_size}),
                           tflite::TensorType_FLOAT32, /*buffer=*/0,
                           builder.CreateString(output_name)),
  };

  std::vector<flatbuffers::Offset<tflite::Operator>> ops = {
      tflite::CreateOperator(
          builder, /*opcode_index=*/0, builder.CreateVector<int32_t>({0}),
          builder.CreateVector<int32_t>({1}),
          tflite::BuiltinOptions_CastOptions,
          tflite::CreateCastOptions(builder, tflite::TensorType_INT32,
                                    tflite::TensorType_FLOAT32)
              .Union()),
      tflite::CreateOperator(
          builder, /*opcode_index=*/1, builder.CreateVector<int32_t>({1, 2}),
          builder.CreateVector<int32_t>({3}), tflite::BuiltinOptions_MulOptions,
          tflite::CreateMulOptions(builder, tflite::ActivationFunctionType_NONE)
              .Union()),
  };

  auto subgraph = tflite::CreateSubGraph(
      builder, builder.CreateVector(tensors),
      builder.CreateVector<int32_t>({0}), builder.CreateVector<int32_t>({3}),
      builder.CreateVector(ops), builder.CreateString("main"));
  const auto in_map = tflite::CreateTensorMap(
      builder, builder.CreateString(input_name), /*tensor_index=*/0);
  const auto out_map = tflite::CreateTensorMap(
      builder, builder.CreateString(output_name), /*tensor_index=*/3);
  auto sig_def = tflite::CreateSignatureDef(
      builder, builder.CreateVector({in_map}), builder.CreateVector({out_map}),
      builder.CreateString(signature_name), /*subgraph_index=*/0);
  auto model = tflite::CreateModel(
      builder, /*version=*/3, opcodes_vec, builder.CreateVector({subgraph}),
      builder.CreateString("voxtral_test_embedder"),
      builder.CreateVector(buffers), /*metadata_buffer=*/0, /*metadata=*/0,
      builder.CreateVector({sig_def}));
  tflite::FinishModelBuffer(builder, model);
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

VoxtralRealtimeModelConfig BuildCompactTestConfig() {
  VoxtralRealtimeModelConfig cfg;
  cfg.encoder_dim = 8;
  cfg.encoder_layers = 2;
  cfg.encoder_heads = 2;
  cfg.encoder_head_dim = 4;
  cfg.encoder_sliding_window = 16;
  cfg.llm_hidden_size = 4;
  cfg.llm_vocab_size = 32;
  cfg.delay_tokens = 1;
  cfg.left_pad_tokens = 2;
  cfg.right_pad_extra_tokens = 2;
  cfg.streaming_pad_token_id = 31;
  cfg.num_special_tokens = 3;
  cfg.max_cache_length = 64;
  return cfg;
}

absl::StatusOr<lm::proto::Speech2TextMetadata> BuildDefaultTestMetadata() {
  const VoxtralRealtimeModelConfig cfg = BuildCompactTestConfig();
  lm::proto::Speech2TextMetadata meta;
  meta.set_sample_rate_hz(cfg.sample_rate_hz);
  meta.set_vocab_size(cfg.llm_vocab_size);
  meta.set_decode_stop_token_id(cfg.eos_token_id);

  lm::proto::VoxtralRealtime voxtral;
  voxtral.set_n_fft(cfg.n_fft);
  voxtral.set_hop_length(cfg.hop_length);
  voxtral.set_n_mels(cfg.n_mels);
  voxtral.set_global_log_mel_max(cfg.global_log_mel_max);
  voxtral.set_mel_frames_per_token(cfg.mel_frames_per_token);
  voxtral.set_encoder_dim(cfg.encoder_dim);
  voxtral.set_encoder_layers(cfg.encoder_layers);
  voxtral.set_encoder_heads(cfg.encoder_heads);
  voxtral.set_encoder_head_dim(cfg.encoder_head_dim);
  voxtral.set_encoder_sliding_window(cfg.encoder_sliding_window);
  voxtral.set_encoder_downsample_factor(cfg.encoder_downsample_factor);
  voxtral.set_llm_hidden_size(cfg.llm_hidden_size);
  voxtral.set_delay_tokens(cfg.delay_tokens);
  voxtral.set_left_pad_tokens(cfg.left_pad_tokens);
  voxtral.set_right_pad_extra_tokens(cfg.right_pad_extra_tokens);
  voxtral.set_bos_token_id(cfg.bos_token_id);
  voxtral.set_streaming_pad_token_id(cfg.streaming_pad_token_id);
  voxtral.set_num_special_tokens(cfg.num_special_tokens);
  voxtral.set_max_cache_length(cfg.max_cache_length);

  if (!meta.mutable_asr_model_type()->mutable_custom_model()->PackFrom(
          voxtral)) {
    return absl::InternalError("Failed to pack VoxtralRealtime test metadata.");
  }
  return meta;
}

absl::StatusOr<std::string> WriteVoxtralRealtimeTestBundle(
    absl::string_view filename, const VoxtralTestBundleOptions& options) {
  lm::proto::Speech2TextMetadata s2t_meta;
  if (options.custom_metadata != nullptr) {
    s2t_meta = *options.custom_metadata;
  } else {
    ABSL_ASSIGN_OR_RETURN(s2t_meta, BuildDefaultTestMetadata());
  }

  VoxtralRealtimeModelConfig enc_cfg = BuildCompactTestConfig();
  auto unpacked =
      UnpackCustomModel<lm::proto::VoxtralRealtime>(s2t_meta.asr_model_type());
  if (unpacked.ok() && unpacked->has_value()) {
    const auto& p = **unpacked;
    if (p.has_n_mels()) enc_cfg.n_mels = p.n_mels();
    if (p.has_mel_frames_per_token()) {
      enc_cfg.mel_frames_per_token = p.mel_frames_per_token();
    }
    if (p.has_encoder_dim()) enc_cfg.encoder_dim = p.encoder_dim();
    if (p.has_encoder_layers()) enc_cfg.encoder_layers = p.encoder_layers();
    if (p.has_encoder_heads()) enc_cfg.encoder_heads = p.encoder_heads();
    if (p.has_encoder_head_dim()) {
      enc_cfg.encoder_head_dim = p.encoder_head_dim();
    }
    if (p.has_encoder_sliding_window()) {
      enc_cfg.encoder_sliding_window = p.encoder_sliding_window();
    }
    if (p.has_llm_hidden_size()) enc_cfg.llm_hidden_size = p.llm_hidden_size();
  }

  std::string encoder_bytes =
      BuildSyntheticVoxtralEncoderFlatBuffer(enc_cfg, options.encoder_options);

  std::vector<any2any::BundleSectionPayload> extra_sections = {
      any2any::BundleSectionPayload{
          .data_type = lm::schema::AnySectionDataType_Speech2TextMetadataProto,
          .bytes = s2t_meta.SerializeAsString(),
      },
      any2any::BundleSectionPayload{
          .data_type = lm::schema::AnySectionDataType_TFLiteModel,
          .model_type = "tf_lite_audio_encoder",
          .bytes = std::move(encoder_bytes),
      },
  };
  return any2any::WriteAny2AnyTestBundle(
      filename, any2any::Any2AnyBundleOptions{
                    .metadata = std::nullopt,
                    .tokenizer_json = std::string(kTestVoxtralTokenizerJson),
                    .extra_sections = std::move(extra_sections),
                });
}

}  // namespace litert::omni::speech2text
