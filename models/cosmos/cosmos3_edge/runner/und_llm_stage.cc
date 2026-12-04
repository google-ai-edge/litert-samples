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

#include "models/cosmos/cosmos3_edge/runner/und_llm_stage.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_text_embedder.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_api_types.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/any2any/any2any_sampler.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/utils/tensor_utils.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {
namespace {

absl::Status ResolvePerLayerKvIndices(absl::Span<const std::string> in_names,
                                      absl::Span<const std::string> out_names,
                                      int num_layers,
                                      absl::string_view sig_name,
                                      std::vector<size_t>& kv_k_in,
                                      std::vector<size_t>& kv_v_in,
                                      std::vector<size_t>& kv_k_out,
                                      std::vector<size_t>& kv_v_out) {
  kv_k_in.resize(static_cast<size_t>(num_layers));
  kv_v_in.resize(static_cast<size_t>(num_layers));
  kv_k_out.resize(static_cast<size_t>(num_layers));
  kv_v_out.resize(static_cast<size_t>(num_layers));
  for (int l = 0; l < num_layers; ++l) {
    const std::string k_name = absl::StrCat("kv_cache_k_", l);
    const std::string v_name = absl::StrCat("kv_cache_v_", l);
    ABSL_ASSIGN_OR_RETURN(
        kv_k_in[l],
        ResolveTensorIndex(in_names, {k_name},
                           absl::StrCat(sig_name, " input ", k_name)));
    ABSL_ASSIGN_OR_RETURN(
        kv_v_in[l],
        ResolveTensorIndex(in_names, {v_name},
                           absl::StrCat(sig_name, " input ", v_name)));
    ABSL_ASSIGN_OR_RETURN(
        kv_k_out[l],
        ResolveTensorIndex(out_names, {k_name},
                           absl::StrCat(sig_name, " output ", k_name)));
    ABSL_ASSIGN_OR_RETURN(
        kv_v_out[l],
        ResolveTensorIndex(out_names, {v_name},
                           absl::StrCat(sig_name, " output ", v_name)));
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<Cosmos3EdgeUndLlmStage::VlmSigIndices>
Cosmos3EdgeUndLlmStage::ResolveVlmSigIndices(const CompiledModel& model,
                                             size_t /*sig_idx*/,
                                             absl::string_view sig_name,
                                             int num_layers,
                                             bool require_logits) {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::string> in_names,
      GetSignatureTensorNames(model, sig_name, /*is_input=*/true));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::string> out_names,
      GetSignatureTensorNames(model, sig_name, /*is_input=*/false));
  VlmSigIndices out;
  size_t logits_idx = 0;
  const SignatureTensorBinding in_bindings[] = {
      {"inputs_embeds", {"inputs_embeds"}, &out.inputs_embeds},
      {"position_ids", {"position_ids"}, &out.position_ids},
      {"attention_mask", {"attention_mask"}, &out.attention_mask},
      {"cache_pos", {"cache_pos"}, &out.cache_pos},
  };
  const SignatureTensorBinding out_bindings[] = {
      {"logits", {"logits"}, &logits_idx, /*required=*/require_logits},
  };
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, sig_name, in_bindings,
      require_logits ? absl::MakeConstSpan(out_bindings)
                     : absl::Span<const SignatureTensorBinding>{}));
  if (require_logits) {
    out.logits_out = logits_idx;
  }
  ABSL_RETURN_IF_ERROR(ResolvePerLayerKvIndices(
      in_names, out_names, num_layers, sig_name, out.kv_k_in, out.kv_v_in,
      out.kv_k_out, out.kv_v_out));
  return out;
}

absl::StatusOr<Cosmos3EdgeUndLlmStage::EncodeForGenIndices>
Cosmos3EdgeUndLlmStage::ResolveEncodeForGenIndices(const CompiledModel& model,
                                                   size_t /*sig_idx*/) {
  EncodeForGenIndices enc;
  const SignatureTensorBinding in_bindings[] = {
      {"inputs_embeds", {"inputs_embeds"}, &enc.inputs_embeds},
      {"position_ids", {"position_ids"}, &enc.position_ids},
      {"attention_mask", {"attention_mask"}, &enc.attention_mask},
  };
  const SignatureTensorBinding out_bindings[] = {
      {"k_und_for_gen", {"k_und_for_gen"}, &enc.k_und_for_gen_out},
      {"v_und", {"v_und"}, &enc.v_und_out},
  };
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, cosmos3_edge::kSigEncodeForGen, in_bindings, out_bindings));
  return enc;
}

absl::StatusOr<Cosmos3EdgeUndLlmStage::SignatureIndices>
Cosmos3EdgeUndLlmStage::ResolveSignatureIndices(const CompiledModel& model,
                                                int num_layers,
                                                bool generate_image) {
  if (num_layers <= 0) {
    return absl::InvalidArgumentError(
        "ResolveSignatureIndices: num_layers must be positive.");
  }
  SignatureIndices out;
  if (generate_image) {
    if (!HasSignature(model, cosmos3_edge::kSigEncodeForGen)) {
      return absl::NotFoundError(
          "tf_lite_llm_backbone must expose 'encode_for_gen' signature when "
          "generate_image is true.");
    }
    ABSL_ASSIGN_OR_RETURN(out.encode_for_gen,
                          ResolveEncodeForGenIndices(model, 0));
    return out;
  }

  if (!HasSignature(model, cosmos3_edge::kSigPrefill) ||
      !HasSignature(model, cosmos3_edge::kSigDecode)) {
    return absl::NotFoundError(
        "tf_lite_llm_backbone must expose both 'prefill' and 'decode' "
        "signatures when generate_image is false.");
  }
  ABSL_ASSIGN_OR_RETURN(
      out.prefill,
      ResolveVlmSigIndices(model, 0, cosmos3_edge::kSigPrefill, num_layers,
                           /*require_logits=*/false));
  ABSL_ASSIGN_OR_RETURN(
      out.decode,
      ResolveVlmSigIndices(model, 0, cosmos3_edge::kSigDecode, num_layers,
                           /*require_logits=*/true));
  return out;
}

absl::Status Cosmos3EdgeUndLlmStage::BindSingleVlmSignatureBank(
    const VlmSigIndices& idx, TensorBuffer& embeds, TensorBuffer& pos_ids,
    TensorBuffer& mask, TensorBuffer& cache_pos,
    TensorBuffer* absl_nullable logits, absl::Span<TensorBuffer> in_k,
    absl::Span<TensorBuffer> in_v, absl::Span<TensorBuffer> out_k,
    absl::Span<TensorBuffer> out_v, std::vector<TensorBuffer>& bound_in,
    std::vector<TensorBuffer>& bound_out) {
  const size_t num_layers = in_k.size();
  bound_in.resize(4 + 2 * num_layers);
  bound_out.resize((idx.logits_out.has_value() ? 1 : 0) + 2 * num_layers);
  LITERT_ASSIGN_OR_RETURN(bound_in[idx.inputs_embeds], embeds.Duplicate());
  LITERT_ASSIGN_OR_RETURN(bound_in[idx.position_ids], pos_ids.Duplicate());
  LITERT_ASSIGN_OR_RETURN(bound_in[idx.attention_mask], mask.Duplicate());
  LITERT_ASSIGN_OR_RETURN(bound_in[idx.cache_pos], cache_pos.Duplicate());
  if (idx.logits_out.has_value() && logits != nullptr) {
    LITERT_ASSIGN_OR_RETURN(bound_out[*idx.logits_out], logits->Duplicate());
  }
  for (size_t l = 0; l < num_layers; ++l) {
    LITERT_ASSIGN_OR_RETURN(bound_in[idx.kv_k_in[l]], in_k[l].Duplicate());
    LITERT_ASSIGN_OR_RETURN(bound_in[idx.kv_v_in[l]], in_v[l].Duplicate());
    LITERT_ASSIGN_OR_RETURN(bound_out[idx.kv_k_out[l]], out_k[l].Duplicate());
    LITERT_ASSIGN_OR_RETURN(bound_out[idx.kv_v_out[l]], out_v[l].Duplicate());
  }
  return absl::OkStatus();
}

absl::Status Cosmos3EdgeUndLlmStage::BindPingPongBankBuffers(
    const VlmSigIndices& p_idx, const VlmSigIndices& d_idx, VlmBuffers& bufs) {
  for (int b = 0; b < 2; ++b) {
    const int next_b = 1 - b;
    ABSL_RETURN_IF_ERROR(BindSingleVlmSignatureBank(
        p_idx, bufs.prefill_embeds, bufs.prefill_pos_ids, bufs.prefill_mask,
        bufs.prefill_cache_pos, /*logits=*/nullptr,
        absl::MakeSpan(bufs.kv_k[b]), absl::MakeSpan(bufs.kv_v[b]),
        absl::MakeSpan(bufs.kv_k[next_b]), absl::MakeSpan(bufs.kv_v[next_b]),
        bufs.prefill_inputs[b], bufs.prefill_outputs[b]));
    ABSL_RETURN_IF_ERROR(BindSingleVlmSignatureBank(
        d_idx, bufs.decode_embeds, bufs.decode_pos_ids, bufs.decode_mask,
        bufs.decode_cache_pos, &bufs.decode_logits,
        absl::MakeSpan(bufs.kv_k[b]), absl::MakeSpan(bufs.kv_v[b]),
        absl::MakeSpan(bufs.kv_k[next_b]), absl::MakeSpan(bufs.kv_v[next_b]),
        bufs.decode_inputs[b], bufs.decode_outputs[b]));
  }
  return absl::OkStatus();
}

absl::Status Cosmos3EdgeUndLlmStage::ValidateVlmNonStateBuffers(
    const VlmSigIndices& p_idx, const VlmSigIndices& d_idx,
    const Cosmos3EdgeModelConfig& config,
    const std::vector<TensorBuffer>& raw_p_in,
    const std::vector<TensorBuffer>& raw_d_in,
    const std::vector<TensorBuffer>& raw_d_out_bank0) {
  const int p_chunk = config.prefill_chunk_size;
  ABSL_RETURN_IF_ERROR(
      ValidateTensorBuffer(raw_p_in[p_idx.inputs_embeds], ElementType::Float32,
                           static_cast<size_t>(p_chunk) * config.hidden_size,
                           "prefill inputs_embeds"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      raw_p_in[p_idx.position_ids], ElementType::Int32,
      3 * static_cast<size_t>(p_chunk), "prefill position_ids"));
  ABSL_RETURN_IF_ERROR(
      ValidateTensorBuffer(raw_p_in[p_idx.attention_mask], ElementType::Float32,
                           static_cast<size_t>(p_chunk) * config.cache_length,
                           "prefill attention_mask"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      raw_p_in[p_idx.cache_pos], ElementType::Int32, 1, "prefill cache_pos"));

  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      raw_d_in[d_idx.inputs_embeds], ElementType::Float32,
      static_cast<size_t>(config.hidden_size), "decode inputs_embeds"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(raw_d_in[d_idx.position_ids],
                                            ElementType::Int32, 3,
                                            "decode position_ids"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      raw_d_in[d_idx.attention_mask], ElementType::Float32,
      static_cast<size_t>(config.cache_length), "decode attention_mask"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      raw_d_in[d_idx.cache_pos], ElementType::Int32, 1, "decode cache_pos"));
  return ValidateTensorBuffer(
      raw_d_out_bank0[*d_idx.logits_out], ElementType::Float32,
      static_cast<size_t>(config.vocab_size), "decode logits");
}

absl::StatusOr<Cosmos3EdgeUndLlmStage::VlmBuffers>
Cosmos3EdgeUndLlmStage::AllocateVlmPingPongBuffers(
    LiteRtRunner& llm_runner, const VlmSigIndices& p_idx,
    const VlmSigIndices& d_idx, const Cosmos3EdgeModelConfig& config) {
  const int num_layers = config.num_hidden_layers;
  const size_t kv_elems = static_cast<size_t>(config.num_key_value_heads) *
                          static_cast<size_t>(config.cache_length) *
                          static_cast<size_t>(config.head_dim);

  ABSL_ASSIGN_OR_RETURN(
      std::vector<TensorBuffer> raw_p_in,
      llm_runner.CreateInputBuffers(cosmos3_edge::kSigPrefill));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<TensorBuffer> raw_p_out,
      llm_runner.CreateOutputBuffers(cosmos3_edge::kSigPrefill));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<TensorBuffer> raw_d_in,
      llm_runner.CreateInputBuffers(cosmos3_edge::kSigDecode));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<TensorBuffer> raw_d_out_bank0,
      llm_runner.CreateOutputBuffers(cosmos3_edge::kSigDecode));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<TensorBuffer> raw_d_out_bank1,
      llm_runner.CreateOutputBuffers(cosmos3_edge::kSigDecode));

  const size_t kv_tensors = 2 * static_cast<size_t>(num_layers);
  if (raw_p_in.size() != 4 + kv_tensors || raw_p_out.size() != kv_tensors ||
      raw_d_in.size() != 4 + kv_tensors ||
      raw_d_out_bank0.size() != 1 + kv_tensors ||
      raw_d_out_bank1.size() != 1 + kv_tensors) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeUndLlmStage: prefill/decode buffer counts mismatch.");
  }
  ABSL_RETURN_IF_ERROR(ValidateVlmNonStateBuffers(
      p_idx, d_idx, config, raw_p_in, raw_d_in, raw_d_out_bank0));

  VlmBuffers bufs;
  bufs.prefill_embeds = std::move(raw_p_in[p_idx.inputs_embeds]);
  bufs.prefill_pos_ids = std::move(raw_p_in[p_idx.position_ids]);
  bufs.prefill_mask = std::move(raw_p_in[p_idx.attention_mask]);
  bufs.prefill_cache_pos = std::move(raw_p_in[p_idx.cache_pos]);
  bufs.decode_embeds = std::move(raw_d_in[d_idx.inputs_embeds]);
  bufs.decode_pos_ids = std::move(raw_d_in[d_idx.position_ids]);
  bufs.decode_mask = std::move(raw_d_in[d_idx.attention_mask]);
  bufs.decode_cache_pos = std::move(raw_d_in[d_idx.cache_pos]);
  bufs.decode_logits = std::move(raw_d_out_bank0[*d_idx.logits_out]);

  for (int b = 0; b < 2; ++b) {
    bufs.kv_k[b].resize(static_cast<size_t>(num_layers));
    bufs.kv_v[b].resize(static_cast<size_t>(num_layers));
    auto& src_bank = (b == 0) ? raw_d_out_bank0 : raw_d_out_bank1;
    for (int l = 0; l < num_layers; ++l) {
      ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(src_bank[d_idx.kv_k_out[l]],
                                                ElementType::Float32, kv_elems,
                                                "kv_cache_k"));
      ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(src_bank[d_idx.kv_v_out[l]],
                                                ElementType::Float32, kv_elems,
                                                "kv_cache_v"));
      bufs.kv_k[b][l] = std::move(src_bank[d_idx.kv_k_out[l]]);
      bufs.kv_v[b][l] = std::move(src_bank[d_idx.kv_v_out[l]]);
    }
  }
  ABSL_RETURN_IF_ERROR(BindPingPongBankBuffers(p_idx, d_idx, bufs));
  return bufs;
}

absl::StatusOr<Cosmos3EdgeUndLlmStage::GenEncodeBuffers>
Cosmos3EdgeUndLlmStage::AllocateEncodeForGenBuffers(
    LiteRtRunner& llm_runner, const EncodeForGenIndices& g_idx,
    const Cosmos3EdgeModelConfig& config) {
  GenEncodeBuffers g_bufs;
  ABSL_ASSIGN_OR_RETURN(g_bufs.inputs, llm_runner.CreateInputBuffers(
                                           cosmos3_edge::kSigEncodeForGen));
  ABSL_ASSIGN_OR_RETURN(g_bufs.outputs, llm_runner.CreateOutputBuffers(
                                            cosmos3_edge::kSigEncodeForGen));
  if (g_bufs.inputs.size() < 3 || g_bufs.outputs.size() < 2) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeUndLlmStage: encode_for_gen signature buffer count "
        "mismatch.");
  }
  const size_t seq = static_cast<size_t>(config.gen_seq_len);
  const size_t und_kv_elems = static_cast<size_t>(config.num_hidden_layers) *
                              static_cast<size_t>(config.num_key_value_heads) *
                              seq * static_cast<size_t>(config.head_dim);
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      g_bufs.inputs[g_idx.inputs_embeds], ElementType::Float32,
      seq * static_cast<size_t>(config.hidden_size),
      "encode_for_gen inputs_embeds"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(g_bufs.inputs[g_idx.position_ids],
                                            ElementType::Int32, 3 * seq,
                                            "encode_for_gen position_ids"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(g_bufs.inputs[g_idx.attention_mask],
                                            ElementType::Float32, seq * seq,
                                            "encode_for_gen attention_mask"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      g_bufs.outputs[g_idx.k_und_for_gen_out], ElementType::Float32,
      und_kv_elems, "encode_for_gen k_und_for_gen"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(g_bufs.outputs[g_idx.v_und_out],
                                            ElementType::Float32, und_kv_elems,
                                            "encode_for_gen v_und"));
  return g_bufs;
}

Cosmos3EdgeUndLlmStage::Cosmos3EdgeUndLlmStage(
    Stage<Cosmos3EdgeFrontendChunk>* absl_nonnull frontend,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nullable text_embedder,
    std::shared_ptr<CompiledModel> absl_nonnull owned_llm_model,
    std::unique_ptr<LiteRtRunner> absl_nonnull llm_runner,
    SignatureIndices indices, std::optional<VlmBuffers> vlm_buffers,
    std::optional<GenEncodeBuffers> gen_buffers,
    const Cosmos3EdgeModelConfig& config)
    : frontend_(*frontend),
      config_(config),
      tokenizer_(std::move(tokenizer)),
      text_embedder_(std::move(text_embedder)),
      owned_llm_model_(std::move(owned_llm_model)),
      llm_runner_(std::move(llm_runner)),
      indices_(std::move(indices)),
      vlm_buffers_(std::move(vlm_buffers)),
      gen_buffers_(std::move(gen_buffers)),
      text_sampler_(Any2AnySampler::Options{
          .do_sample = config.do_sample,
          .temperature = config.temperature,
          .top_k = config.top_k,
          .top_p = config.top_p,
          .seed = config.seed,
      }) {}

Cosmos3EdgeUndLlmStage::~Cosmos3EdgeUndLlmStage() = default;

void Cosmos3EdgeUndLlmStage::InitSpecialTokens() {
  stop_token_ids_.insert(cosmos3_edge::ResolveSpecialTokenId(
      *tokenizer_, cosmos3_edge::kImEndToken, cosmos3_edge::kImEndTokenId));
  for (absl::string_view extra_stop : {"<|endoftext|>", "</s>"}) {
    if (auto id = tokenizer_->TokenToId(extra_stop); id.ok()) {
      stop_token_ids_.insert(*id);
    }
  }
  think_end_token_id_ = cosmos3_edge::ResolveSpecialTokenId(
      *tokenizer_, cosmos3_edge::kThinkEndToken,
      cosmos3_edge::kThinkEndTokenId);
}

absl::StatusOr<std::unique_ptr<Cosmos3EdgeUndLlmStage>>
Cosmos3EdgeUndLlmStage::Create(
    Stage<Cosmos3EdgeFrontendChunk>* absl_nonnull frontend,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nullable text_embedder,
    std::shared_ptr<CompiledModel> absl_nonnull llm_backbone_model,
    const Cosmos3EdgeModelConfig& config) {
  if (frontend == nullptr || tokenizer == nullptr ||
      llm_backbone_model == nullptr) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeUndLlmStage: frontend, tokenizer, and llm_backbone_model "
        "must not be null.");
  }
  if (!config.generate_image && text_embedder == nullptr) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeUndLlmStage requires text_embedder in Mode A.");
  }
  ABSL_RETURN_IF_ERROR(ValidateCosmos3EdgeModelConfig(config));
  ABSL_ASSIGN_OR_RETURN(
      SignatureIndices indices,
      ResolveSignatureIndices(*llm_backbone_model, config.num_hidden_layers,
                              config.generate_image));

  auto llm_runner =
      std::make_unique<LiteRtRunnerImpl>(llm_backbone_model.get());
  std::optional<VlmBuffers> vlm_buffers;
  std::optional<GenEncodeBuffers> gen_buffers;
  if (config.generate_image) {
    ABSL_ASSIGN_OR_RETURN(gen_buffers,
                          AllocateEncodeForGenBuffers(
                              *llm_runner, *indices.encode_for_gen, config));
  } else {
    ABSL_ASSIGN_OR_RETURN(
        vlm_buffers, AllocateVlmPingPongBuffers(*llm_runner, *indices.prefill,
                                                *indices.decode, config));
  }

  auto stage = absl::WrapUnique(new Cosmos3EdgeUndLlmStage(
      frontend, std::move(tokenizer), std::move(text_embedder),
      std::move(llm_backbone_model), std::move(llm_runner), std::move(indices),
      std::move(vlm_buffers), std::move(gen_buffers), config));
  stage->InitSpecialTokens();
  if (stage->vlm_buffers_.has_value()) {
    ABSL_RETURN_IF_ERROR(stage->ZeroActiveKvBank());
  }
  return stage;
}

absl::Status Cosmos3EdgeUndLlmStage::ZeroActiveKvBank() {
  if (!vlm_buffers_.has_value()) {
    return absl::OkStatus();
  }
  for (int b = 0; b < 2; ++b) {
    for (int l = 0; l < config_.num_hidden_layers; ++l) {
      LITERT_RETURN_IF_ERROR(vlm_buffers_->kv_k[b][l].Clear());
      LITERT_RETURN_IF_ERROR(vlm_buffers_->kv_v[b][l].Clear());
    }
  }
  kv_bank_ = 0;
  kv_cache_pos_ = 0;
  mrope_pos_offset_ = 0;
  return absl::OkStatus();
}

bool Cosmos3EdgeUndLlmStage::NeedScheduleInternal() const {
  return frontend_.HasOutput();
}

absl::Status Cosmos3EdgeUndLlmStage::RunPrefillChunk(
    absl::Span<const float> chunk_embeds,
    absl::Span<const int32_t> chunk_pos_ids_3_p, int active_chunk_len,
    int32_t start_cache_pos) {
  const int p_chunk = config_.prefill_chunk_size;
  const int cache_len = config_.cache_length;

  LITERT_RETURN_IF_ERROR(
      vlm_buffers_->prefill_embeds.Write<float>(chunk_embeds));
  LITERT_RETURN_IF_ERROR(
      vlm_buffers_->prefill_pos_ids.Write<int32_t>(chunk_pos_ids_3_p));
  LITERT_RETURN_IF_ERROR(vlm_buffers_->prefill_cache_pos.Write<int32_t>(
      absl::MakeConstSpan(&start_cache_pos, 1)));

  std::vector<float> mask(static_cast<size_t>(p_chunk) * cache_len,
                          cosmos3_edge::kMaskedAttentionLogit);
  for (int q = 0; q < p_chunk; ++q) {
    const int max_valid_k =
        (q < active_chunk_len)
            ? (start_cache_pos + q)
            : std::max(0, start_cache_pos + active_chunk_len - 1);
    const size_t row = static_cast<size_t>(q) * cache_len;
    for (int k = 0; k <= max_valid_k && k < cache_len; ++k) {
      mask[row + k] = 0.0f;
    }
  }
  LITERT_RETURN_IF_ERROR(
      vlm_buffers_->prefill_mask.Write<float>(absl::MakeConstSpan(mask)));

  ABSL_RETURN_IF_ERROR(llm_runner_->Run(
      cosmos3_edge::kSigPrefill, vlm_buffers_->prefill_inputs[kv_bank_],
      vlm_buffers_->prefill_outputs[kv_bank_]));
  kv_bank_ ^= 1;
  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> Cosmos3EdgeUndLlmStage::RunDecodeStep(
    absl::Span<const float> token_embed, std::array<int32_t, 3> mrope_pos,
    int32_t cache_pos) {
  const int cache_len = config_.cache_length;
  LITERT_RETURN_IF_ERROR(vlm_buffers_->decode_embeds.Write<float>(token_embed));
  LITERT_RETURN_IF_ERROR(vlm_buffers_->decode_pos_ids.Write<int32_t>(
      absl::MakeConstSpan(mrope_pos)));
  LITERT_RETURN_IF_ERROR(vlm_buffers_->decode_cache_pos.Write<int32_t>(
      absl::MakeConstSpan(&cache_pos, 1)));

  std::vector<float> mask(static_cast<size_t>(cache_len),
                          cosmos3_edge::kMaskedAttentionLogit);
  for (int k = 0; k <= cache_pos && k < cache_len; ++k) {
    mask[k] = 0.0f;
  }
  LITERT_RETURN_IF_ERROR(
      vlm_buffers_->decode_mask.Write<float>(absl::MakeConstSpan(mask)));

  ABSL_RETURN_IF_ERROR(llm_runner_->Run(
      cosmos3_edge::kSigDecode, vlm_buffers_->decode_inputs[kv_bank_],
      vlm_buffers_->decode_outputs[kv_bank_]));
  kv_bank_ ^= 1;

  std::vector<float> logits(static_cast<size_t>(config_.vocab_size));
  LITERT_RETURN_IF_ERROR(
      vlm_buffers_->decode_logits.Read<float>(absl::MakeSpan(logits)));
  return logits;
}

absl::Status Cosmos3EdgeUndLlmStage::PrefillPromptPrefix(
    const Cosmos3EdgeFrontendChunk& prompt) {
  const int prompt_len = prompt.prompt_len;
  const int hidden = config_.hidden_size;
  const int p_chunk = config_.prefill_chunk_size;
  const size_t s = static_cast<size_t>(prompt_len);
  auto shifted_pos = [&](int axis, size_t idx) -> int32_t {
    return prompt.vlm_position_ids[static_cast<size_t>(axis) * s + idx] +
           mrope_pos_offset_;
  };

  int consumed = 0;
  const int prefill_limit = prompt_len - 1;
  while (consumed < prefill_limit &&
         kv_cache_pos_ + p_chunk <= config_.cache_length) {
    const int chunk_len = std::min(p_chunk, prefill_limit - consumed);
    std::vector<float> chunk_embeds(static_cast<size_t>(p_chunk) * hidden,
                                    0.0f);
    absl::c_copy(absl::MakeConstSpan(prompt.vlm_embeddings)
                     .subspan(static_cast<size_t>(consumed) * hidden,
                              static_cast<size_t>(chunk_len) * hidden),
                 chunk_embeds.begin());

    std::vector<int32_t> chunk_pos(3 * static_cast<size_t>(p_chunk), 0);
    for (int i = 0; i < chunk_len; ++i) {
      const size_t src_idx = static_cast<size_t>(consumed + i);
      chunk_pos[i] = shifted_pos(0, src_idx);
      chunk_pos[p_chunk + i] = shifted_pos(1, src_idx);
      chunk_pos[2 * p_chunk + i] = shifted_pos(2, src_idx);
    }

    ABSL_RETURN_IF_ERROR(
        RunPrefillChunk(chunk_embeds, chunk_pos, chunk_len, kv_cache_pos_));
    kv_cache_pos_ += chunk_len;
    consumed += chunk_len;
  }
  while (consumed < prefill_limit) {
    const size_t idx = static_cast<size_t>(consumed);
    const absl::Span<const float> tok_emb =
        absl::MakeConstSpan(prompt.vlm_embeddings)
            .subspan(idx * hidden, hidden);
    const std::array<int32_t, 3> tok_mrope = {
        shifted_pos(0, idx), shifted_pos(1, idx), shifted_pos(2, idx)};
    ABSL_RETURN_IF_ERROR(
        RunDecodeStep(tok_emb, tok_mrope, kv_cache_pos_).status());
    ++kv_cache_pos_;
    ++consumed;
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<int>> Cosmos3EdgeUndLlmStage::DecodeAssistantTokens(
    const Cosmos3EdgeFrontendChunk& prompt, std::vector<float> logits) {
  int32_t next_gen_mrope = prompt.vlm_next_mrope_pos + mrope_pos_offset_;
  int committed_gen_tokens = 0;
  std::vector<int> generated_token_ids;

  const int max_steps = std::max(1, config_.max_new_tokens);
  for (int step = 0; step < max_steps; ++step) {
    const int sampled_id = text_sampler_.Sample(logits);
    if (stop_token_ids_.contains(sampled_id)) {
      break;
    }
    generated_token_ids.push_back(sampled_id);
    const std::array<int32_t, 3> pos_3 =
        cosmos3_edge::BuildDecodeMropePositionIds(next_gen_mrope);
    if (step + 1 >= max_steps || kv_cache_pos_ >= config_.cache_length) {
      ABSL_LOG(WARNING)
          << "Cosmos3EdgeUndLlmStage stopped before EOS (generated_tokens="
          << generated_token_ids.size() << ", max_new_tokens=" << max_steps
          << ", kv_cache_pos=" << kv_cache_pos_
          << ", cache_length=" << config_.cache_length << ").";
      if (kv_cache_pos_ < config_.cache_length) {
        ABSL_ASSIGN_OR_RETURN(std::vector<float> next_emb,
                              text_embedder_->EmbedTokens({sampled_id}));
        ABSL_RETURN_IF_ERROR(
            RunDecodeStep(next_emb, pos_3, kv_cache_pos_).status());
        ++kv_cache_pos_;
        ++next_gen_mrope;
        ++committed_gen_tokens;
      }
      break;
    }

    ABSL_ASSIGN_OR_RETURN(std::vector<float> next_emb,
                          text_embedder_->EmbedTokens({sampled_id}));
    ABSL_ASSIGN_OR_RETURN(logits,
                          RunDecodeStep(next_emb, pos_3, kv_cache_pos_));
    ++kv_cache_pos_;
    ++next_gen_mrope;
    ++committed_gen_tokens;
  }
  mrope_pos_offset_ += committed_gen_tokens;
  return generated_token_ids;
}

absl::StatusOr<std::string> Cosmos3EdgeUndLlmStage::DecodeVisibleAssistantText(
    absl::Span<const int> generated_token_ids) const {
  absl::Span<const int> visible_ids = generated_token_ids;
  if (config_.enable_thinking) {
    for (size_t i = 0; i < generated_token_ids.size(); ++i) {
      if (generated_token_ids[i] == think_end_token_id_) {
        visible_ids = visible_ids.subspan(i + 1);
        break;
      }
    }
  }
  if (visible_ids.empty()) {
    return std::string();
  }
  ABSL_ASSIGN_OR_RETURN(std::string raw_text,
                        tokenizer_->TokenIdsToText(std::vector<int>(
                            visible_ids.begin(), visible_ids.end())));
  return std::string(absl::StripLeadingAsciiWhitespace(raw_text));
}

absl::Status Cosmos3EdgeUndLlmStage::RunModeATurn(
    const Cosmos3EdgeFrontendChunk& prompt) {
  if (!vlm_buffers_.has_value() || text_embedder_ == nullptr) {
    return absl::FailedPreconditionError(
        "Cosmos3EdgeUndLlmStage: Mode A VLM buffers are not initialized.");
  }
  const int prompt_len = prompt.prompt_len;
  const int hidden = config_.hidden_size;
  const size_t s = static_cast<size_t>(prompt_len);
  if (prompt_len <= 0 ||
      prompt.vlm_embeddings.size() != s * static_cast<size_t>(hidden) ||
      prompt.vlm_position_ids.size() != 3 * s) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeUndLlmStage: invalid Mode A prompt embeddings or M-RoPE "
        "position IDs.");
  }
  if (kv_cache_pos_ + prompt_len > config_.cache_length) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Cosmos3EdgeUndLlmStage: prompt_len (", prompt_len,
                     ") + kv_cache_pos (", kv_cache_pos_,
                     ") exceeds cache_length (", config_.cache_length, ")."));
  }

  ABSL_RETURN_IF_ERROR(PrefillPromptPrefix(prompt));

  const size_t last_idx = s - 1;
  const absl::Span<const float> last_prompt_emb =
      absl::MakeConstSpan(prompt.vlm_embeddings)
          .subspan(last_idx * hidden, hidden);
  const std::array<int32_t, 3> last_prompt_mrope = {
      prompt.vlm_position_ids[last_idx] + mrope_pos_offset_,
      prompt.vlm_position_ids[s + last_idx] + mrope_pos_offset_,
      prompt.vlm_position_ids[2 * s + last_idx] + mrope_pos_offset_,
  };
  ABSL_ASSIGN_OR_RETURN(
      std::vector<float> logits,
      RunDecodeStep(last_prompt_emb, last_prompt_mrope, kv_cache_pos_));
  ++kv_cache_pos_;

  ABSL_ASSIGN_OR_RETURN(std::vector<int> generated_ids,
                        DecodeAssistantTokens(prompt, std::move(logits)));
  ABSL_ASSIGN_OR_RETURN(std::string decoded_text,
                        DecodeVisibleAssistantText(generated_ids));

  if (!decoded_text.empty()) {
    PushOutput(TextOutput{.confirmed_text = std::move(decoded_text)});
  }
  PushOutput(EndOfOutputTurn{});
  return absl::OkStatus();
}

absl::StatusOr<std::pair<std::vector<float>, std::vector<float>>>
Cosmos3EdgeUndLlmStage::RunEncodeForGenBranch(
    absl::Span<const float> padded_embeds,
    absl::Span<const int32_t> text_pos_ids, int active_und_len) {
  const auto& g_idx = *indices_.encode_for_gen;
  const int seq = config_.gen_seq_len;

  LITERT_RETURN_IF_ERROR(
      gen_buffers_->inputs[g_idx.inputs_embeds].Write<float>(padded_embeds));
  LITERT_RETURN_IF_ERROR(
      gen_buffers_->inputs[g_idx.position_ids].Write<int32_t>(text_pos_ids));

  std::vector<float> mask(static_cast<size_t>(seq) * seq,
                          cosmos3_edge::kMaskedAttentionLogit);
  const int safe_active = std::clamp(active_und_len, 1, seq);
  for (int q = 0; q < seq; ++q) {
    const int k_end = std::min(q + 1, safe_active);
    const size_t row = static_cast<size_t>(q) * seq;
    for (int k = 0; k < k_end; ++k) {
      mask[row + k] = 0.0f;
    }
  }
  LITERT_RETURN_IF_ERROR(
      gen_buffers_->inputs[g_idx.attention_mask].Write<float>(
          absl::MakeConstSpan(mask)));

  ABSL_RETURN_IF_ERROR(llm_runner_->Run(cosmos3_edge::kSigEncodeForGen,
                                        gen_buffers_->inputs,
                                        gen_buffers_->outputs));

  const size_t und_kv_elems = static_cast<size_t>(config_.num_hidden_layers) *
                              static_cast<size_t>(config_.num_key_value_heads) *
                              static_cast<size_t>(seq) *
                              static_cast<size_t>(config_.head_dim);
  std::vector<float> k_und(und_kv_elems);
  std::vector<float> v_und(und_kv_elems);
  LITERT_RETURN_IF_ERROR(
      gen_buffers_->outputs[g_idx.k_und_for_gen_out].Read<float>(
          absl::MakeSpan(k_und)));
  LITERT_RETURN_IF_ERROR(gen_buffers_->outputs[g_idx.v_und_out].Read<float>(
      absl::MakeSpan(v_und)));
  return std::make_pair(std::move(k_und), std::move(v_und));
}

absl::Status Cosmos3EdgeUndLlmStage::RunModeBTurn(
    const Cosmos3EdgeFrontendChunk& prompt) {
  if (!gen_buffers_.has_value() || !indices_.encode_for_gen.has_value()) {
    return absl::FailedPreconditionError(
        "Cosmos3EdgeUndLlmStage: encode_for_gen signature is not initialized.");
  }
  const size_t seq = static_cast<size_t>(config_.gen_seq_len);
  const size_t expected_emb = seq * static_cast<size_t>(config_.hidden_size);
  if (prompt.cond_embeddings.size() != expected_emb ||
      prompt.cond_text_position_ids.size() != 3 * seq) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeUndLlmStage: Mode B conditional prompt dimensions do not "
        "match gen_seq_len.");
  }

  Cosmos3EdgeGenConditioning cond_out;
  ABSL_ASSIGN_OR_RETURN(auto cond_kv,
                        RunEncodeForGenBranch(prompt.cond_embeddings,
                                              prompt.cond_text_position_ids,
                                              prompt.cond_und_len));
  cond_out.cond_k_und_for_gen = std::move(cond_kv.first);
  cond_out.cond_v_und = std::move(cond_kv.second);

  if (config_.cfg_weight != 1.0f) {
    if (prompt.uncond_embeddings.size() != expected_emb ||
        prompt.uncond_text_position_ids.size() != 3 * seq) {
      return absl::InvalidArgumentError(
          "Cosmos3EdgeUndLlmStage: Mode B unconditional prompt dimensions do "
          "not match gen_seq_len.");
    }
    ABSL_ASSIGN_OR_RETURN(auto uncond_kv,
                          RunEncodeForGenBranch(prompt.uncond_embeddings,
                                                prompt.uncond_text_position_ids,
                                                prompt.uncond_und_len));
    cond_out.uncond_k_und_for_gen = std::move(uncond_kv.first);
    cond_out.uncond_v_und = std::move(uncond_kv.second);
  }

  cond_out.cond_vision_position_ids = prompt.cond_vision_position_ids;
  cond_out.uncond_vision_position_ids = prompt.uncond_vision_position_ids;
  cond_out.cond_und_len = prompt.cond_und_len;
  cond_out.uncond_und_len = prompt.uncond_und_len;
  cond_out.num_inference_steps = prompt.num_inference_steps;
  cond_out.seed = prompt.seed;

  gen_conditioning_queue_.Push(std::move(cond_out));
  return absl::OkStatus();
}

absl::Status Cosmos3EdgeUndLlmStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };
  ABSL_ASSIGN_OR_RETURN(Cosmos3EdgeFrontendChunk prompt, frontend_.GetOutput());
  if (prompt.generate_image) {
    return RunModeBTurn(prompt);
  }
  return RunModeATurn(prompt);
}

void Cosmos3EdgeUndLlmStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  gen_conditioning_queue_.Reset();
  text_sampler_.Reset();
  if (absl::Status status = ZeroActiveKvBank(); !status.ok()) {
    ABSL_LOG(ERROR) << "Failed to reset Cosmos3-Edge KV cache: " << status;
  }
}

}  // namespace litert::omni::any2any
