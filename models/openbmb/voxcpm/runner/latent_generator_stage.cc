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

#include "models/openbmb/voxcpm/runner/latent_generator_stage.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <random>
#include <utility>
#include <vector>

#include "models/openbmb/voxcpm/runner/io_types.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/litert_runner.h"
#include "omni/base/stage.h"
#include "omni/utils/diffusion_utils.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::tts::voxcpm {
namespace {

// 2^53 for mapping 53 random bits into (0, 1) without hitting 0.0.
constexpr double kUniformDivisor = 9007199254740992.0;

absl::StatusOr<size_t> ValidateKvCacheBuffer(const TensorBuffer& buffer,
                                             int max_cache_length,
                                             absl::string_view label) {
  LITERT_ASSIGN_OR_RETURN(const RankedTensorType tensor_type,
                          buffer.TensorType());
  if (tensor_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(
        absl::StrCat(label, " must have Float32 element type."));
  }
  const auto dims = tensor_type.Layout().Dimensions();
  if (dims.size() != 4) {
    return absl::InvalidArgumentError(absl::StrCat(
        label,
        " must be rank 4 [1, num_layers * num_kv_heads, max_cache_length, "
        "head_dim], got rank ",
        dims.size(), "."));
  }
  if (dims[2] != max_cache_length) {
    return absl::InvalidArgumentError(absl::StrCat(
        label, " cache length dimension (", dims[2],
        ") does not match max_cache_length (", max_cache_length, ")."));
  }
  LITERT_ASSIGN_OR_RETURN(const size_t num_elements,
                          tensor_type.Layout().NumElements());
  if (num_elements == 0) {
    return absl::InvalidArgumentError(
        absl::StrCat(label, " must have non-zero element count."));
  }
  return num_elements;
}

struct KvSignatureLayout {
  size_t expected_in = 0;
  size_t expected_out = 0;
  size_t embeds_in = 0;
  size_t pos_in = 0;
  size_t k_in = 0;
  size_t v_in = 0;
  size_t k_out = 0;
  size_t v_out = 0;
};

absl::StatusOr<std::pair<size_t, size_t>> InitDecodeKvSignature(
    LiteRtRunner& runner, absl::string_view signature,
    const KvSignatureLayout& layout, absl::Span<const size_t> in_indices,
    absl::Span<const size_t> out_indices, size_t hidden_size,
    int max_cache_length, absl::string_view label,
    std::vector<TensorBuffer> (&decode_in)[2],
    std::vector<TensorBuffer> (&decode_out)[2]) {
  ABSL_ASSIGN_OR_RETURN(decode_in[0], runner.CreateInputBuffers(signature));
  ABSL_ASSIGN_OR_RETURN(decode_out[0], runner.CreateOutputBuffers(signature));
  if (decode_in[0].size() != layout.expected_in ||
      decode_out[0].size() != layout.expected_out) {
    return absl::InvalidArgumentError(
        absl::StrCat("VoxCPM ", label, " must have ", layout.expected_in,
                     " inputs and ", layout.expected_out, " outputs, got ",
                     decode_in[0].size(), " and ", decode_out[0].size(), "."));
  }
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(in_indices, decode_in[0].size(),
                                               absl::StrCat(label, " input")));
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(
      out_indices, decode_out[0].size(), absl::StrCat(label, " output")));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(decode_in[0][layout.embeds_in],
                                           hidden_size,
                                           absl::StrCat(label, " embeds")));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(decode_in[0][layout.pos_in],
                                            ElementType::Int32, 1,
                                            absl::StrCat(label, " position")));
  ABSL_ASSIGN_OR_RETURN(
      const size_t k_elems,
      ValidateKvCacheBuffer(decode_in[0][layout.k_in], max_cache_length,
                            absl::StrCat(label, " k_cache")));
  ABSL_ASSIGN_OR_RETURN(
      const size_t v_elems,
      ValidateKvCacheBuffer(decode_in[0][layout.v_in], max_cache_length,
                            absl::StrCat(label, " v_cache")));
  ABSL_RETURN_IF_ERROR(ValidateMatchingFloatStatePair(
      decode_in[0][layout.k_in], decode_out[0][layout.k_out], k_elems,
      absl::StrCat(label, " k_cache")));
  ABSL_RETURN_IF_ERROR(ValidateMatchingFloatStatePair(
      decode_in[0][layout.v_in], decode_out[0][layout.v_out], v_elems,
      absl::StrCat(label, " v_cache")));

  const std::array<PingPongStatePair, 2> pairs = {{
      {layout.k_in, layout.k_out},
      {layout.v_in, layout.v_out},
  }};
  ABSL_RETURN_IF_ERROR(WirePingPongBuffers(decode_in[0], decode_out[0], pairs,
                                           decode_in[1], decode_out[1]));
  return std::make_pair(k_elems, v_elems);
}

absl::Status InitPrefillKvSignature(
    LiteRtRunner& runner, absl::string_view signature,
    const KvSignatureLayout& prefill_layout,
    const KvSignatureLayout& decode_layout, absl::Span<const size_t> in_indices,
    absl::Span<const size_t> out_indices, size_t prefill_len,
    size_t hidden_size, size_t k_elems, size_t v_elems, absl::string_view label,
    const std::vector<TensorBuffer> (&decode_in)[2],
    const std::vector<TensorBuffer> (&decode_out)[2],
    std::vector<TensorBuffer> (&prefill_in)[2],
    std::vector<TensorBuffer> (&prefill_out)[2]) {
  ABSL_ASSIGN_OR_RETURN(prefill_in[0], runner.CreateInputBuffers(signature));
  ABSL_ASSIGN_OR_RETURN(prefill_out[0], runner.CreateOutputBuffers(signature));
  if (prefill_in[0].size() != prefill_layout.expected_in ||
      prefill_out[0].size() != prefill_layout.expected_out) {
    return absl::InvalidArgumentError(absl::StrCat(
        "VoxCPM ", label, " must have ", prefill_layout.expected_in,
        " inputs and ", prefill_layout.expected_out, " outputs, got ",
        prefill_in[0].size(), " and ", prefill_out[0].size(), "."));
  }
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(in_indices, prefill_in[0].size(),
                                               absl::StrCat(label, " input")));
  ABSL_RETURN_IF_ERROR(ValidateDistinctIndices(
      out_indices, prefill_out[0].size(), absl::StrCat(label, " output")));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      prefill_in[0][prefill_layout.embeds_in], prefill_len * hidden_size,
      absl::StrCat(label, " inputs_embeds")));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      prefill_in[0][prefill_layout.pos_in], ElementType::Int32, prefill_len,
      absl::StrCat(label, " positions")));
  ABSL_RETURN_IF_ERROR(ValidateMatchingFloatStatePair(
      prefill_in[0][prefill_layout.k_in], prefill_out[0][prefill_layout.k_out],
      k_elems, absl::StrCat(label, " k_cache")));
  ABSL_RETURN_IF_ERROR(ValidateMatchingFloatStatePair(
      prefill_in[0][prefill_layout.v_in], prefill_out[0][prefill_layout.v_out],
      v_elems, absl::StrCat(label, " v_cache")));

  // Share the exact same KV backing buffers between `prefill` and `decode`.
  LITERT_ASSIGN_OR_RETURN(prefill_in[0][prefill_layout.k_in],
                          decode_in[0][decode_layout.k_in].Duplicate());
  LITERT_ASSIGN_OR_RETURN(prefill_in[0][prefill_layout.v_in],
                          decode_in[0][decode_layout.v_in].Duplicate());
  LITERT_ASSIGN_OR_RETURN(prefill_out[0][prefill_layout.k_out],
                          decode_out[0][decode_layout.k_out].Duplicate());
  LITERT_ASSIGN_OR_RETURN(prefill_out[0][prefill_layout.v_out],
                          decode_out[0][decode_layout.v_out].Duplicate());

  const std::array<PingPongStatePair, 2> pairs = {{
      {prefill_layout.k_in, prefill_layout.k_out},
      {prefill_layout.v_in, prefill_layout.v_out},
  }};
  return WirePingPongBuffers(prefill_in[0], prefill_out[0], pairs,
                             prefill_in[1], prefill_out[1]);
}

}  // namespace

LatentGeneratorStage::Signatures::Signatures()
    : tslm_prefill(kSignaturePrefill),
      tslm_decode(kSignatureDecode),
      ralm_prefill(kSignaturePrefill),
      ralm_decode(kSignatureDecode) {}

LatentGeneratorStage::TensorIndices::TensorIndices() = default;

std::vector<float> LatentGeneratorStage::BuildSwayTimeSchedule(
    int num_timesteps, float sway_coef) {
  std::vector<float> schedule;
  if (num_timesteps <= 0) {
    return schedule;
  }
  const size_t steps =
      static_cast<size_t>(std::min(num_timesteps, kMaxCfmNumTimesteps));
  schedule.reserve(steps + 1);
  const double denom = static_cast<double>(steps);
  const double sway = static_cast<double>(sway_coef);
  for (size_t i = 0; i <= steps; ++i) {
    const double t_raw = 1.0 - static_cast<double>(i) / denom;
    const double t_warped =
        t_raw + sway * (std::cos(std::numbers::pi * 0.5 * t_raw) - 1.0 + t_raw);
    schedule.push_back(static_cast<float>(t_warped));
  }
  return schedule;
}

std::vector<float> LatentGeneratorStage::SampleDeterministicGaussian(
    size_t count, std::mt19937_64& rng) {
  std::vector<float> samples(count, 0.0f);
  for (size_t i = 0; i < count; i += 2) {
    const double u1 =
        (static_cast<double>(rng() >> 11) + 0.5) / kUniformDivisor;
    const double u2 =
        (static_cast<double>(rng() >> 11) + 0.5) / kUniformDivisor;
    const double radius = std::sqrt(-2.0 * std::log(u1));
    const double angle = 2.0 * std::numbers::pi * u2;
    samples[i] = static_cast<float>(radius * std::cos(angle));
    if (i + 1 < count) {
      samples[i + 1] = static_cast<float>(radius * std::sin(angle));
    }
  }
  return samples;
}

LatentGeneratorStage::LatentGeneratorStage(
    Stage<TextPrompt>* absl_nonnull text_frontend,
    const VoxCpmModelConfig& config, Runners runners, Signatures signatures,
    TensorIndices indices)
    : text_frontend_(*text_frontend),
      config_(config),
      runners_(std::move(runners)),
      signatures_(std::move(signatures)),
      indices_(indices),
      rng_(config.default_seed),
      lm_hidden_(static_cast<size_t>(config.hidden_size), 0.0f),
      lm_dit_cond_(static_cast<size_t>(config.hidden_size), 0.0f),
      res_dit_cond_(static_cast<size_t>(config.hidden_size), 0.0f),
      prefix_feat_cond_(
          static_cast<size_t>(config.feat_dim) * config.patch_size, 0.0f) {}

absl::StatusOr<std::unique_ptr<LatentGeneratorStage>>
LatentGeneratorStage::Create(Stage<TextPrompt>* absl_nonnull text_frontend,
                             const VoxCpmModelConfig& config, Runners runners,
                             Signatures signatures, TensorIndices indices) {
  if (text_frontend == nullptr) {
    return absl::InvalidArgumentError(
        "LatentGeneratorStage text_frontend must not be null.");
  }
  ABSL_RETURN_IF_ERROR(ValidateVoxCpmModelConfig(config));
  if (runners.tslm == nullptr || runners.ralm == nullptr ||
      runners.loc_enc == nullptr || runners.loc_dit == nullptr) {
    return absl::InvalidArgumentError(
        "LatentGeneratorStage requires non-null tslm, ralm, loc_enc, and "
        "loc_dit runners.");
  }

  auto stage = absl::WrapUnique(
      new LatentGeneratorStage(text_frontend, config, std::move(runners),
                               std::move(signatures), indices));
  ABSL_RETURN_IF_ERROR(stage->InitBuffers());
  ABSL_RETURN_IF_ERROR(stage->ResetKvCaches());
  return stage;
}

absl::Status LatentGeneratorStage::InitBuffers() {
  ABSL_RETURN_IF_ERROR(InitTslmBuffers());
  ABSL_RETURN_IF_ERROR(InitRalmBuffers());
  ABSL_RETURN_IF_ERROR(InitLocEncBuffers());
  return InitLocDitBuffers();
}

absl::Status LatentGeneratorStage::InitTslmBuffers() {
  const size_t hidden_size = static_cast<size_t>(config_.hidden_size);
  const size_t prefill_len = static_cast<size_t>(config_.prefill_chunk_size);
  const auto& d_in = indices_.tslm_decode_in;
  const auto& d_out = indices_.tslm_decode_out;
  const KvSignatureLayout decode_layout{5,
                                        5,
                                        d_in.inputs_embeds,
                                        d_in.position,
                                        d_in.k_cache,
                                        d_in.v_cache,
                                        d_out.k_cache_out,
                                        d_out.v_cache_out};
  ABSL_ASSIGN_OR_RETURN(
      const auto kv_elems,
      InitDecodeKvSignature(
          *runners_.tslm, signatures_.tslm_decode, decode_layout,
          {d_in.inputs_embeds, d_in.position, d_in.apply_fsq, d_in.k_cache,
           d_in.v_cache},
          {d_out.lm_hidden, d_out.dit_cond, d_out.stop_logits,
           d_out.k_cache_out, d_out.v_cache_out},
          hidden_size, config_.max_cache_length, "TSLM decode",
          tslm_bufs_.decode_in, tslm_bufs_.decode_out));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(
      tslm_bufs_.decode_in[0][d_in.apply_fsq], 1, "TSLM decode apply_fsq"));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(tslm_bufs_.decode_out[0][d_out.lm_hidden],
                          hidden_size, "TSLM decode lm_hidden"));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(tslm_bufs_.decode_out[0][d_out.dit_cond], hidden_size,
                          "TSLM decode dit_cond"));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(tslm_bufs_.decode_out[0][d_out.stop_logits], 2,
                          "TSLM decode stop_logits"));
  tslm_bufs_.decode_k_in = d_in.k_cache;
  tslm_bufs_.decode_v_in = d_in.v_cache;
  tslm_bufs_.decode_k_out = d_out.k_cache_out;
  tslm_bufs_.decode_v_out = d_out.v_cache_out;

  if (signatures_.tslm_prefill.empty()) {
    return absl::OkStatus();
  }
  const auto& p_in = indices_.tslm_prefill_in;
  const auto& p_out = indices_.tslm_prefill_out;
  const KvSignatureLayout prefill_layout{5,
                                         5,
                                         p_in.inputs_embeds,
                                         p_in.position,
                                         p_in.k_cache,
                                         p_in.v_cache,
                                         p_out.k_cache_out,
                                         p_out.v_cache_out};
  ABSL_RETURN_IF_ERROR(InitPrefillKvSignature(
      *runners_.tslm, signatures_.tslm_prefill, prefill_layout, decode_layout,
      {p_in.inputs_embeds, p_in.position, p_in.apply_fsq, p_in.k_cache,
       p_in.v_cache},
      {p_out.lm_hidden, p_out.dit_cond, p_out.stop_logits, p_out.k_cache_out,
       p_out.v_cache_out},
      prefill_len, hidden_size, kv_elems.first, kv_elems.second, "TSLM prefill",
      tslm_bufs_.decode_in, tslm_bufs_.decode_out, tslm_bufs_.prefill_in,
      tslm_bufs_.prefill_out));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(tslm_bufs_.prefill_in[0][p_in.apply_fsq], prefill_len,
                          "TSLM prefill apply_fsq"));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(tslm_bufs_.prefill_out[0][p_out.lm_hidden],
                          prefill_len * hidden_size, "TSLM prefill lm_hidden"));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(tslm_bufs_.prefill_out[0][p_out.dit_cond],
                          prefill_len * hidden_size, "TSLM prefill dit_cond"));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(tslm_bufs_.prefill_out[0][p_out.stop_logits],
                          prefill_len * 2, "TSLM prefill stop_logits"));
  tslm_bufs_.has_prefill = true;
  return absl::OkStatus();
}

absl::Status LatentGeneratorStage::InitRalmBuffers() {
  const size_t hidden_size = static_cast<size_t>(config_.hidden_size);
  const size_t prefill_len = static_cast<size_t>(config_.prefill_chunk_size);
  const auto& d_in = indices_.ralm_decode_in;
  const auto& d_out = indices_.ralm_decode_out;
  const KvSignatureLayout decode_layout{4,
                                        3,
                                        d_in.inputs_embeds,
                                        d_in.position,
                                        d_in.k_cache,
                                        d_in.v_cache,
                                        d_out.k_cache_out,
                                        d_out.v_cache_out};
  ABSL_ASSIGN_OR_RETURN(
      const auto kv_elems,
      InitDecodeKvSignature(
          *runners_.ralm, signatures_.ralm_decode, decode_layout,
          {d_in.inputs_embeds, d_in.position, d_in.k_cache, d_in.v_cache},
          {d_out.dit_cond, d_out.k_cache_out, d_out.v_cache_out}, hidden_size,
          config_.max_cache_length, "RALM decode", ralm_bufs_.decode_in,
          ralm_bufs_.decode_out));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(ralm_bufs_.decode_out[0][d_out.dit_cond], hidden_size,
                          "RALM decode dit_cond"));
  ralm_bufs_.decode_k_in = d_in.k_cache;
  ralm_bufs_.decode_v_in = d_in.v_cache;
  ralm_bufs_.decode_k_out = d_out.k_cache_out;
  ralm_bufs_.decode_v_out = d_out.v_cache_out;

  if (signatures_.ralm_prefill.empty()) {
    return absl::OkStatus();
  }
  const auto& p_in = indices_.ralm_prefill_in;
  const auto& p_out = indices_.ralm_prefill_out;
  const KvSignatureLayout prefill_layout{4,
                                         3,
                                         p_in.inputs_embeds,
                                         p_in.position,
                                         p_in.k_cache,
                                         p_in.v_cache,
                                         p_out.k_cache_out,
                                         p_out.v_cache_out};
  ABSL_RETURN_IF_ERROR(InitPrefillKvSignature(
      *runners_.ralm, signatures_.ralm_prefill, prefill_layout, decode_layout,
      {p_in.inputs_embeds, p_in.position, p_in.k_cache, p_in.v_cache},
      {p_out.dit_cond, p_out.k_cache_out, p_out.v_cache_out}, prefill_len,
      hidden_size, kv_elems.first, kv_elems.second, "RALM prefill",
      ralm_bufs_.decode_in, ralm_bufs_.decode_out, ralm_bufs_.prefill_in,
      ralm_bufs_.prefill_out));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(ralm_bufs_.prefill_out[0][p_out.dit_cond],
                          prefill_len * hidden_size, "RALM prefill dit_cond"));
  ralm_bufs_.has_prefill = true;
  return absl::OkStatus();
}

absl::Status LatentGeneratorStage::InitLocEncBuffers() {
  const size_t hidden_size = static_cast<size_t>(config_.hidden_size);
  const size_t patch_elems =
      static_cast<size_t>(config_.feat_dim) * config_.patch_size;
  ABSL_ASSIGN_OR_RETURN(
      loc_enc_in_, runners_.loc_enc->CreateInputBuffers(signatures_.loc_enc));
  ABSL_ASSIGN_OR_RETURN(
      loc_enc_out_, runners_.loc_enc->CreateOutputBuffers(signatures_.loc_enc));
  if (loc_enc_in_.size() != 1 || loc_enc_out_.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("VoxCPM LocEnc must have 1 input and 1 output, got ",
                     loc_enc_in_.size(), " and ", loc_enc_out_.size(), "."));
  }
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(loc_enc_in_[0], patch_elems, "LocEnc feat"));
  return ValidateFloatBuffer(loc_enc_out_[0], hidden_size, "LocEnc curr_embed");
}

absl::Status LatentGeneratorStage::InitLocDitBuffers() {
  const size_t hidden_size = static_cast<size_t>(config_.hidden_size);
  const size_t patch_elems =
      static_cast<size_t>(config_.feat_dim) * config_.patch_size;
  ABSL_ASSIGN_OR_RETURN(
      loc_dit_in_, runners_.loc_dit->CreateInputBuffers(signatures_.loc_dit));
  ABSL_ASSIGN_OR_RETURN(
      loc_dit_out_, runners_.loc_dit->CreateOutputBuffers(signatures_.loc_dit));
  if (loc_dit_in_.size() != 4 || loc_dit_out_.size() != 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("VoxCPM LocDiT must have 4 inputs and 1 output, got ",
                     loc_dit_in_.size(), " and ", loc_dit_out_.size(), "."));
  }
  const auto& dit_in = indices_.loc_dit_in;
  ABSL_RETURN_IF_ERROR(
      ValidateDistinctIndices({dit_in.x, dit_in.mu, dit_in.t, dit_in.cond},
                              loc_dit_in_.size(), "LocDiT input"));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(loc_dit_in_[dit_in.x], 2 * patch_elems, "LocDiT x"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(loc_dit_in_[dit_in.mu],
                                           2 * hidden_size, "LocDiT mu"));
  ABSL_RETURN_IF_ERROR(
      ValidateFloatBuffer(loc_dit_in_[dit_in.t], 2, "LocDiT t"));
  ABSL_RETURN_IF_ERROR(ValidateFloatBuffer(loc_dit_in_[dit_in.cond],
                                           2 * patch_elems, "LocDiT cond"));
  return ValidateFloatBuffer(loc_dit_out_[0], 2 * patch_elems,
                             "LocDiT velocity");
}

absl::Status LatentGeneratorStage::ResetKvCaches() {
  for (DualSignatureKvBuffers* bufs : {&tslm_bufs_, &ralm_bufs_}) {
    bufs->active_set = 0;
    ABSL_RETURN_IF_ERROR(
        ZeroTensorBuffer(bufs->decode_in[0][bufs->decode_k_in]));
    ABSL_RETURN_IF_ERROR(
        ZeroTensorBuffer(bufs->decode_in[0][bufs->decode_v_in]));
    ABSL_RETURN_IF_ERROR(
        ZeroTensorBuffer(bufs->decode_out[0][bufs->decode_k_out]));
    ABSL_RETURN_IF_ERROR(
        ZeroTensorBuffer(bufs->decode_out[0][bufs->decode_v_out]));
  }
  return absl::OkStatus();
}

bool LatentGeneratorStage::NeedScheduleInternal() const {
  return has_active_utterance_ || text_frontend_.HasOutput();
}

void LatentGeneratorStage::ResetInternal() {
  has_active_utterance_ = false;
  current_step_ = 0;
  current_pos_ = 0;
  current_utterance_max_patches_ = 0;
  absl::c_fill(lm_hidden_, 0.0f);
  absl::c_fill(lm_dit_cond_, 0.0f);
  absl::c_fill(res_dit_cond_, 0.0f);
  stop_logits_ = {0.0f, 0.0f};
  absl::c_fill(prefix_feat_cond_, 0.0f);
  rng_.seed(config_.default_seed);
  if (absl::Status status = ResetKvCaches(); !status.ok()) {
    ABSL_LOG(WARNING) << "Failed to zero VoxCPM KV caches during Reset: "
                      << status;
  }
}

absl::Status LatentGeneratorStage::RunTslmDecode(absl::Span<const float> embed,
                                                 int32_t position,
                                                 float apply_fsq) {
  const int set = tslm_bufs_.active_set;
  std::vector<TensorBuffer>& inputs = tslm_bufs_.decode_in[set];
  std::vector<TensorBuffer>& outputs = tslm_bufs_.decode_out[set];
  const auto& in_idx = indices_.tslm_decode_in;
  const auto& out_idx = indices_.tslm_decode_out;

  ABSL_RETURN_IF_ERROR(
      WriteFloatVector(inputs[in_idx.inputs_embeds], embed, "inputs_embeds"));
  ABSL_RETURN_IF_ERROR(WriteIntTensorBuffer(inputs[in_idx.position],
                                            absl::MakeConstSpan(&position, 1)));
  ABSL_RETURN_IF_ERROR(WriteFloatVector(inputs[in_idx.apply_fsq],
                                        absl::MakeConstSpan(&apply_fsq, 1),
                                        "apply_fsq"));

  ABSL_RETURN_IF_ERROR(
      runners_.tslm->Run(signatures_.tslm_decode, inputs, outputs));
  tslm_bufs_.active_set = 1 - set;

  LITERT_RETURN_IF_ERROR(
      outputs[out_idx.lm_hidden].Read<float>(absl::MakeSpan(lm_hidden_)));
  LITERT_RETURN_IF_ERROR(
      outputs[out_idx.dit_cond].Read<float>(absl::MakeSpan(lm_dit_cond_)));
  LITERT_RETURN_IF_ERROR(
      outputs[out_idx.stop_logits].Read<float>(absl::MakeSpan(stop_logits_)));
  return absl::OkStatus();
}

absl::Status LatentGeneratorStage::RunRalmDecode(absl::Span<const float> embed,
                                                 int32_t position) {
  const int set = ralm_bufs_.active_set;
  std::vector<TensorBuffer>& inputs = ralm_bufs_.decode_in[set];
  std::vector<TensorBuffer>& outputs = ralm_bufs_.decode_out[set];
  const auto& in_idx = indices_.ralm_decode_in;
  const auto& out_idx = indices_.ralm_decode_out;

  ABSL_RETURN_IF_ERROR(
      WriteFloatVector(inputs[in_idx.inputs_embeds], embed, "inputs_embeds"));
  ABSL_RETURN_IF_ERROR(WriteIntTensorBuffer(inputs[in_idx.position],
                                            absl::MakeConstSpan(&position, 1)));

  ABSL_RETURN_IF_ERROR(
      runners_.ralm->Run(signatures_.ralm_decode, inputs, outputs));
  ralm_bufs_.active_set = 1 - set;

  LITERT_RETURN_IF_ERROR(
      outputs[out_idx.dit_cond].Read<float>(absl::MakeSpan(res_dit_cond_)));
  return absl::OkStatus();
}

absl::Status LatentGeneratorStage::ValidateTextPrompt(
    const TextPrompt& prompt) const {
  if (prompt.token_ids.empty()) {
    return absl::InvalidArgumentError(
        "VoxCPM TextPrompt token_ids must not be empty.");
  }
  if (prompt.hidden_size != config_.hidden_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        "TextPrompt hidden_size (", prompt.hidden_size,
        ") does not match model hidden_size (", config_.hidden_size, ")."));
  }
  const size_t num_tokens = prompt.token_ids.size();
  const size_t expected_embeds =
      num_tokens * static_cast<size_t>(config_.hidden_size);
  if (prompt.embeddings.size() != expected_embeds) {
    return absl::InvalidArgumentError(
        absl::StrCat("TextPrompt embeddings size (", prompt.embeddings.size(),
                     ") must equal token_ids.size() * hidden_size (",
                     expected_embeds, ")."));
  }
  if (num_tokens > static_cast<size_t>(config_.max_cache_length)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Prompt length (", num_tokens, ") exceeds max_cache_length (",
        config_.max_cache_length, ")."));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> LatentGeneratorStage::PrefillTslm(
    absl::Span<const float> prompt_embeds, size_t num_tokens) {
  const size_t hidden_size = static_cast<size_t>(config_.hidden_size);
  const size_t prefill_chunk = static_cast<size_t>(config_.prefill_chunk_size);
  std::vector<float> all_lm_hidden(num_tokens * hidden_size, 0.0f);
  size_t pos = 0;

  if (tslm_bufs_.has_prefill && num_tokens >= prefill_chunk) {
    const auto& p_in = indices_.tslm_prefill_in;
    const auto& p_out = indices_.tslm_prefill_out;
    std::vector<int32_t> positions(prefill_chunk);
    const std::vector<float> zero_fsq(prefill_chunk, 0.0f);
    std::vector<float> chunk_dit_cond(prefill_chunk * hidden_size);
    std::vector<float> chunk_stop_logits(prefill_chunk * 2);

    while (pos + prefill_chunk <= num_tokens) {
      const int set = tslm_bufs_.active_set;
      std::vector<TensorBuffer>& inputs = tslm_bufs_.prefill_in[set];
      std::vector<TensorBuffer>& outputs = tslm_bufs_.prefill_out[set];

      for (size_t i = 0; i < prefill_chunk; ++i) {
        positions[i] = static_cast<int32_t>(pos + i);
      }
      LITERT_RETURN_IF_ERROR(
          inputs[p_in.inputs_embeds].Write<float>(prompt_embeds.subspan(
              pos * hidden_size, prefill_chunk * hidden_size)));
      ABSL_RETURN_IF_ERROR(
          WriteIntTensorBuffer(inputs[p_in.position], positions));
      LITERT_RETURN_IF_ERROR(inputs[p_in.apply_fsq].Write<float>(zero_fsq));

      ABSL_RETURN_IF_ERROR(
          runners_.tslm->Run(signatures_.tslm_prefill, inputs, outputs));
      tslm_bufs_.active_set = 1 - set;

      LITERT_RETURN_IF_ERROR(outputs[p_out.lm_hidden].Read<float>(
          absl::MakeSpan(all_lm_hidden)
              .subspan(pos * hidden_size, prefill_chunk * hidden_size)));
      if (pos + prefill_chunk == num_tokens) {
        LITERT_RETURN_IF_ERROR(outputs[p_out.dit_cond].Read<float>(
            absl::MakeSpan(chunk_dit_cond)));
        LITERT_RETURN_IF_ERROR(outputs[p_out.stop_logits].Read<float>(
            absl::MakeSpan(chunk_stop_logits)));
        const size_t last_offset = (prefill_chunk - 1) * hidden_size;
        absl::c_copy(absl::MakeConstSpan(all_lm_hidden)
                         .subspan((num_tokens - 1) * hidden_size, hidden_size),
                     lm_hidden_.begin());
        absl::c_copy(absl::MakeConstSpan(chunk_dit_cond)
                         .subspan(last_offset, hidden_size),
                     lm_dit_cond_.begin());
        stop_logits_[0] = chunk_stop_logits[(prefill_chunk - 1) * 2];
        stop_logits_[1] = chunk_stop_logits[(prefill_chunk - 1) * 2 + 1];
      }
      pos += prefill_chunk;
    }
  }

  for (; pos < num_tokens; ++pos) {
    ABSL_RETURN_IF_ERROR(
        RunTslmDecode(prompt_embeds.subspan(pos * hidden_size, hidden_size),
                      static_cast<int32_t>(pos), /*apply_fsq=*/0.0f));
    absl::c_copy(lm_hidden_, all_lm_hidden.begin() + pos * hidden_size);
  }
  return all_lm_hidden;
}

absl::Status LatentGeneratorStage::PrefillRalm(
    absl::Span<const float> all_lm_hidden, size_t num_tokens) {
  const size_t hidden_size = static_cast<size_t>(config_.hidden_size);
  const size_t prefill_chunk = static_cast<size_t>(config_.prefill_chunk_size);
  size_t pos = 0;

  if (ralm_bufs_.has_prefill && num_tokens >= prefill_chunk) {
    const auto& p_in = indices_.ralm_prefill_in;
    const auto& p_out = indices_.ralm_prefill_out;
    std::vector<int32_t> positions(prefill_chunk);
    std::vector<float> chunk_res_dit_cond(prefill_chunk * hidden_size);

    while (pos + prefill_chunk <= num_tokens) {
      const int set = ralm_bufs_.active_set;
      std::vector<TensorBuffer>& inputs = ralm_bufs_.prefill_in[set];
      std::vector<TensorBuffer>& outputs = ralm_bufs_.prefill_out[set];

      for (size_t i = 0; i < prefill_chunk; ++i) {
        positions[i] = static_cast<int32_t>(pos + i);
      }
      LITERT_RETURN_IF_ERROR(
          inputs[p_in.inputs_embeds].Write<float>(all_lm_hidden.subspan(
              pos * hidden_size, prefill_chunk * hidden_size)));
      ABSL_RETURN_IF_ERROR(
          WriteIntTensorBuffer(inputs[p_in.position], positions));

      ABSL_RETURN_IF_ERROR(
          runners_.ralm->Run(signatures_.ralm_prefill, inputs, outputs));
      ralm_bufs_.active_set = 1 - set;

      if (pos + prefill_chunk == num_tokens) {
        LITERT_RETURN_IF_ERROR(outputs[p_out.dit_cond].Read<float>(
            absl::MakeSpan(chunk_res_dit_cond)));
        absl::c_copy(
            absl::MakeConstSpan(chunk_res_dit_cond)
                .subspan((prefill_chunk - 1) * hidden_size, hidden_size),
            res_dit_cond_.begin());
      }
      pos += prefill_chunk;
    }
  }

  for (; pos < num_tokens; ++pos) {
    ABSL_RETURN_IF_ERROR(
        RunRalmDecode(all_lm_hidden.subspan(pos * hidden_size, hidden_size),
                      static_cast<int32_t>(pos)));
  }
  return absl::OkStatus();
}

absl::Status LatentGeneratorStage::PrefillPrompt(const TextPrompt& prompt) {
  ABSL_RETURN_IF_ERROR(ValidateTextPrompt(prompt));
  ABSL_RETURN_IF_ERROR(ResetKvCaches());

  const size_t num_tokens = prompt.token_ids.size();
  ABSL_ASSIGN_OR_RETURN(const std::vector<float> all_lm_hidden,
                        PrefillTslm(prompt.embeddings, num_tokens));
  // In zero-shot text-only mode `feat_mask = 0`, so RALM prefills directly on
  // TSLM `enc_outputs` (`enc_outputs + feat_mask * feat_embed == enc_outputs`).
  ABSL_RETURN_IF_ERROR(PrefillRalm(all_lm_hidden, num_tokens));

  // Upstream `openbmb/VoxCPM` per-utterance runaway cap:
  // `min(int(target_text_len * 6.0 + 10), max_patches)` where
  // `target_text_len` excludes the trailing `<|audio_start|>` token.
  const int64_t target_text_len = static_cast<int64_t>(num_tokens) - 1;
  const int64_t runaway_cap = target_text_len * 6 + 10;
  current_utterance_max_patches_ =
      static_cast<int>(std::min<int64_t>(runaway_cap, config_.max_patches));
  current_pos_ = static_cast<int>(num_tokens);
  current_step_ = 0;
  absl::c_fill(prefix_feat_cond_, 0.0f);
  has_active_utterance_ = true;
  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> LatentGeneratorStage::RunLocEnc(
    absl::Span<const float> feat_dp) {
  const size_t feat_dim = static_cast<size_t>(config_.feat_dim);
  const size_t patch_size = static_cast<size_t>(config_.patch_size);
  // Transpose `[D, P]` -> `[P, D]` to match `VoxCPMLocEnc` input layout.
  std::vector<float> feat_pd(feat_dim * patch_size);
  for (size_t d = 0; d < feat_dim; ++d) {
    for (size_t p = 0; p < patch_size; ++p) {
      feat_pd[p * feat_dim + d] = feat_dp[d * patch_size + p];
    }
  }
  ABSL_RETURN_IF_ERROR(
      WriteFloatVector(loc_enc_in_[0], feat_pd, "LocEnc feat"));
  ABSL_RETURN_IF_ERROR(
      runners_.loc_enc->Run(signatures_.loc_enc, loc_enc_in_, loc_enc_out_));
  return ReadFloatVector(loc_enc_out_[0],
                         static_cast<size_t>(config_.hidden_size),
                         "LocEnc curr_embed");
}

absl::StatusOr<std::vector<float>> LatentGeneratorStage::SolveEuler(
    absl::Span<const float> dit_hidden,
    absl::Span<const float> prefix_feat_cond) {
  const size_t hidden_size = static_cast<size_t>(config_.hidden_size);
  const size_t patch_elems =
      static_cast<size_t>(config_.feat_dim) * config_.patch_size;

  std::vector<float> x = SampleDeterministicGaussian(patch_elems, rng_);
  const std::vector<float> t_span =
      BuildSwayTimeSchedule(config_.cfm_num_timesteps, config_.cfm_sway_coef);
  if (config_.cfm_num_timesteps <= 0 ||
      t_span.size() != static_cast<size_t>(config_.cfm_num_timesteps) + 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid cfm_num_timesteps (", config_.cfm_num_timesteps,
                     ") for sway time schedule."));
  }
  const int zero_init_steps =
      ComputeCfgZeroInitSteps(config_.cfm_num_timesteps);

  // Batch row 0: conditional (`mu = dit_hidden`); row 1: unconditional
  // (`mu = 0`). Both rows share `x`, `t`, and `cond`.
  std::vector<float> mu_batch(2 * hidden_size, 0.0f);
  absl::c_copy(dit_hidden, mu_batch.begin());
  std::vector<float> cond_batch(2 * patch_elems, 0.0f);
  absl::c_copy(prefix_feat_cond, cond_batch.begin());
  absl::c_copy(prefix_feat_cond, cond_batch.begin() + patch_elems);

  std::vector<float> x_batch(2 * patch_elems, 0.0f);
  std::vector<float> velocity_batch(2 * patch_elems, 0.0f);
  std::vector<float> dphi_dt(patch_elems, 0.0f);

  const auto& dit_in = indices_.loc_dit_in;
  LITERT_RETURN_IF_ERROR(loc_dit_in_[dit_in.mu].Write<float>(mu_batch));
  LITERT_RETURN_IF_ERROR(loc_dit_in_[dit_in.cond].Write<float>(cond_batch));

  for (int step = 0; step < config_.cfm_num_timesteps; ++step) {
    const float t = t_span[static_cast<size_t>(step)];
    const float dt = t - t_span[static_cast<size_t>(step) + 1];
    if (config_.use_cfg_zero_star && (step + 1) <= zero_init_steps) {
      continue;
    }

    absl::c_copy(x, x_batch.begin());
    absl::c_copy(x, x_batch.begin() + patch_elems);
    const std::array<float, 2> t_batch = {t, t};
    LITERT_RETURN_IF_ERROR(loc_dit_in_[dit_in.x].Write<float>(x_batch));
    LITERT_RETURN_IF_ERROR(loc_dit_in_[dit_in.t].Write<float>(t_batch));

    ABSL_RETURN_IF_ERROR(
        runners_.loc_dit->Run(signatures_.loc_dit, loc_dit_in_, loc_dit_out_));
    LITERT_RETURN_IF_ERROR(
        loc_dit_out_[0].Read<float>(absl::MakeSpan(velocity_batch)));

    const absl::Span<const float> pos =
        absl::MakeConstSpan(velocity_batch).subspan(0, patch_elems);
    const absl::Span<const float> neg =
        absl::MakeConstSpan(velocity_batch).subspan(patch_elems, patch_elems);
    ABSL_RETURN_IF_ERROR(ApplyCfgZeroStar(pos, neg, config_.cfm_cfg_value,
                                          config_.use_cfg_zero_star,
                                          absl::MakeSpan(dphi_dt)));
    ABSL_RETURN_IF_ERROR(ApplyEulerStep(absl::MakeSpan(x), dphi_dt, -dt));
  }
  return x;
}

LatentGeneratorStage::StopReason LatentGeneratorStage::EvaluateStopReason()
    const {
  if (current_step_ > config_.min_patches &&
      stop_logits_[1] > stop_logits_[0]) {
    return StopReason::kStopHead;
  }
  if (current_step_ + 1 >= current_utterance_max_patches_) {
    return StopReason::kPatchCap;
  }
  if (current_pos_ >= config_.max_cache_length) {
    return StopReason::kKvLimit;
  }
  return StopReason::kContinue;
}

absl::Status LatentGeneratorStage::AdvanceAutoregressiveStep(
    absl::Span<const float> pred_feat_dp) {
  ABSL_ASSIGN_OR_RETURN(const std::vector<float> curr_embed,
                        RunLocEnc(pred_feat_dp));
  ABSL_RETURN_IF_ERROR(RunTslmDecode(
      curr_embed, static_cast<int32_t>(current_pos_), /*apply_fsq=*/1.0f));

  const size_t hidden_size = static_cast<size_t>(config_.hidden_size);
  std::vector<float> ralm_input(hidden_size);
  for (size_t i = 0; i < hidden_size; ++i) {
    ralm_input[i] = lm_hidden_[i] + curr_embed[i];
  }
  ABSL_RETURN_IF_ERROR(
      RunRalmDecode(ralm_input, static_cast<int32_t>(current_pos_)));

  prefix_feat_cond_.assign(pred_feat_dp.begin(), pred_feat_dp.end());
  ++current_pos_;
  ++current_step_;
  return absl::OkStatus();
}

absl::Status LatentGeneratorStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  if (!has_active_utterance_) {
    absl::StatusOr<TextPrompt> prompt = text_frontend_.GetOutput();
    if (absl::IsNotFound(prompt.status())) {
      return absl::OkStatus();
    }
    if (!prompt.ok()) {
      return prompt.status();
    }
    ABSL_RETURN_IF_ERROR(PrefillPrompt(*prompt));
  }

  const size_t hidden_size = static_cast<size_t>(config_.hidden_size);
  std::vector<float> dit_hidden(hidden_size);
  for (size_t i = 0; i < hidden_size; ++i) {
    dit_hidden[i] = lm_dit_cond_[i] + res_dit_cond_[i];
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<float> pred_feat_dp,
                        SolveEuler(dit_hidden, prefix_feat_cond_));
  const StopReason stop_reason = EvaluateStopReason();
  const bool is_last_patch = stop_reason != StopReason::kContinue;
  if (stop_reason == StopReason::kPatchCap) {
    ABSL_LOG(WARNING) << "VoxCPM generation terminated at "
                      << (current_utterance_max_patches_ < config_.max_patches
                              ? "per-utterance runaway cap ("
                              : "max_patches (")
                      << current_utterance_max_patches_
                      << " patches) before stop_head fired.";
  } else if (stop_reason == StopReason::kKvLimit) {
    ABSL_LOG(WARNING)
        << "VoxCPM generation terminated at KV cache limit (max_cache_length="
        << config_.max_cache_length << ") after " << (current_step_ + 1)
        << " patches before stop_head fired.";
  }

  PushOutput(LatentPatch{
      .latents = pred_feat_dp,
      .feat_dim = config_.feat_dim,
      .patch_size = config_.patch_size,
      .is_last_patch = is_last_patch,
  });

  if (is_last_patch) {
    has_active_utterance_ = false;
    return absl::OkStatus();
  }
  return AdvanceAutoregressiveStep(pred_feat_dp);
}

}  // namespace litert::omni::tts::voxcpm
