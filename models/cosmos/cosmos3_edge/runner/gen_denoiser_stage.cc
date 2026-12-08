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

#include "models/cosmos/cosmos3_edge/runner/gen_denoiser_stage.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_macros.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/text2image/text2image_math.h"
#include "omni/utils/diffusion_utils.h"
#include "omni/utils/tensor_utils.h"
#include "omni/utils/unipc_multistep_scheduler.h"

namespace litert::omni::any2any {
namespace {

std::vector<float> BuildJointAttentionMask(int active_und_len, int gen_seq_len,
                                           int num_gen_tokens) {
  const size_t total =
      static_cast<size_t>(gen_seq_len) + static_cast<size_t>(num_gen_tokens);
  std::vector<float> mask(total, cosmos3_edge::kMaskedAttentionLogit);
  const int clamped_und = std::clamp(active_und_len, 0, gen_seq_len);
  for (int i = 0; i < clamped_und; ++i) {
    mask[i] = 0.0f;
  }
  for (int i = 0; i < num_gen_tokens; ++i) {
    mask[static_cast<size_t>(gen_seq_len) + i] = 0.0f;
  }
  return mask;
}

}  // namespace

absl::StatusOr<Cosmos3EdgeGenDenoiserStage::SignatureIndices>
Cosmos3EdgeGenDenoiserStage::ResolveSignatureIndices(
    const CompiledModel& model) {
  SignatureIndices idx;
  const SignatureTensorBinding input_bindings[] = {
      {"packed_latents", {"packed_latents"}, &idx.packed_latents},
      {"timestep", {"timestep"}, &idx.timestep},
      {"position_ids", {"position_ids"}, &idx.position_ids},
      {"attention_mask", {"attention_mask"}, &idx.attention_mask},
      {"k_und_for_gen", {"k_und_for_gen"}, &idx.k_und_for_gen},
      {"v_und", {"v_und"}, &idx.v_und},
  };
  const SignatureTensorBinding output_bindings[] = {
      {"velocity", {"velocity"}, &idx.velocity_out},
  };
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      model, /*signature_key=*/"", input_bindings, output_bindings));
  return idx;
}

absl::StatusOr<Cosmos3EdgeGenDenoiserStage::BranchBuffers>
Cosmos3EdgeGenDenoiserStage::CreateValidatedDitBranchBuffers(
    LiteRtRunner& dit_runner, const SignatureIndices& idx,
    const Cosmos3EdgeModelConfig& config) {
  const size_t num_gen = static_cast<size_t>(config.num_gen_tokens());
  const size_t patch_dim = static_cast<size_t>(config.patch_latent_dim());
  const size_t seq = static_cast<size_t>(config.gen_seq_len);
  const size_t und_kv_elems = static_cast<size_t>(config.num_hidden_layers) *
                              static_cast<size_t>(config.num_key_value_heads) *
                              seq * static_cast<size_t>(config.head_dim);

  BranchBuffers b;
  ABSL_ASSIGN_OR_RETURN(b.inputs,
                        dit_runner.CreateInputBuffers(/*signature_name=*/""));
  ABSL_ASSIGN_OR_RETURN(b.outputs,
                        dit_runner.CreateOutputBuffers(/*signature_name=*/""));
  if (b.inputs.size() < 6 || b.outputs.empty()) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeGenDenoiserStage: cosmos3_gen_dit must expose 6 inputs and "
        "1 output.");
  }
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      b.inputs[idx.packed_latents], ElementType::Float32, num_gen * patch_dim,
      "cosmos3_gen_dit packed_latents"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(b.inputs[idx.timestep],
                                            ElementType::Float32, 1,
                                            "cosmos3_gen_dit timestep"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(b.inputs[idx.position_ids],
                                            ElementType::Int32, 3 * num_gen,
                                            "cosmos3_gen_dit position_ids"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(b.inputs[idx.attention_mask],
                                            ElementType::Float32, seq + num_gen,
                                            "cosmos3_gen_dit attention_mask"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(b.inputs[idx.k_und_for_gen],
                                            ElementType::Float32, und_kv_elems,
                                            "cosmos3_gen_dit k_und_for_gen"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(b.inputs[idx.v_und],
                                            ElementType::Float32, und_kv_elems,
                                            "cosmos3_gen_dit v_und"));
  ABSL_RETURN_IF_ERROR(
      ValidateTensorBuffer(b.outputs[idx.velocity_out], ElementType::Float32,
                           num_gen * patch_dim, "cosmos3_gen_dit velocity"));
  return b;
}

Cosmos3EdgeGenDenoiserStage::Cosmos3EdgeGenDenoiserStage(
    Stage<Cosmos3EdgeGenConditioning>* absl_nonnull und_stage,
    std::shared_ptr<CompiledModel> absl_nonnull owned_dit_model,
    std::unique_ptr<LiteRtRunner> absl_nonnull gen_dit_runner,
    SignatureIndices indices, BranchBuffers cond_buffers,
    std::optional<BranchBuffers> uncond_buffers,
    const Cosmos3EdgeModelConfig& config)
    : und_stage_(*und_stage),
      config_(config),
      owned_dit_model_(std::move(owned_dit_model)),
      gen_dit_runner_(std::move(gen_dit_runner)),
      indices_(indices),
      cond_buffers_(std::move(cond_buffers)),
      uncond_buffers_(std::move(uncond_buffers)) {}

Cosmos3EdgeGenDenoiserStage::~Cosmos3EdgeGenDenoiserStage() = default;

absl::StatusOr<std::unique_ptr<Cosmos3EdgeGenDenoiserStage>>
Cosmos3EdgeGenDenoiserStage::Create(
    Stage<Cosmos3EdgeGenConditioning>* absl_nonnull und_stage,
    std::shared_ptr<CompiledModel> absl_nonnull gen_dit_model,
    const Cosmos3EdgeModelConfig& config) {
  if (und_stage == nullptr || gen_dit_model == nullptr) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeGenDenoiserStage: und_stage and gen_dit_model must not be "
        "null.");
  }
  ABSL_RETURN_IF_ERROR(ValidateCosmos3EdgeModelConfig(config));

  ABSL_ASSIGN_OR_RETURN(SignatureIndices indices,
                        ResolveSignatureIndices(*gen_dit_model));
  auto runner = std::make_unique<LiteRtRunnerImpl>(gen_dit_model.get());
  ABSL_ASSIGN_OR_RETURN(
      BranchBuffers cond_bufs,
      CreateValidatedDitBranchBuffers(*runner, indices, config));
  std::optional<BranchBuffers> uncond_bufs;
  if (config.cfg_weight != 1.0f) {
    ABSL_ASSIGN_OR_RETURN(
        uncond_bufs, CreateValidatedDitBranchBuffers(*runner, indices, config));
  }
  return absl::WrapUnique(new Cosmos3EdgeGenDenoiserStage(
      und_stage, std::move(gen_dit_model), std::move(runner), indices,
      std::move(cond_bufs), std::move(uncond_bufs), config));
}

bool Cosmos3EdgeGenDenoiserStage::NeedScheduleInternal() const {
  return und_stage_.HasOutput();
}

absl::Status Cosmos3EdgeGenDenoiserStage::BindConditioningBranch(
    BranchBuffers& branch, int active_und_len,
    absl::Span<const int32_t> vision_pos_ids,
    absl::Span<const float> k_und_for_gen, absl::Span<const float> v_und) {
  const std::vector<float> joint_mask = BuildJointAttentionMask(
      active_und_len, config_.gen_seq_len, config_.num_gen_tokens());
  LITERT_RETURN_IF_ERROR(
      branch.inputs[indices_.position_ids].Write<int32_t>(vision_pos_ids));
  LITERT_RETURN_IF_ERROR(branch.inputs[indices_.attention_mask].Write<float>(
      absl::MakeConstSpan(joint_mask)));
  LITERT_RETURN_IF_ERROR(
      branch.inputs[indices_.k_und_for_gen].Write<float>(k_und_for_gen));
  LITERT_RETURN_IF_ERROR(branch.inputs[indices_.v_und].Write<float>(v_und));
  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> Cosmos3EdgeGenDenoiserStage::RunDitStep(
    BranchBuffers& branch, absl::Span<const float> packed_latents,
    float model_timestep) {
  LITERT_RETURN_IF_ERROR(
      branch.inputs[indices_.packed_latents].Write<float>(packed_latents));
  LITERT_RETURN_IF_ERROR(branch.inputs[indices_.timestep].Write<float>(
      absl::MakeConstSpan(&model_timestep, 1)));
  ABSL_RETURN_IF_ERROR(gen_dit_runner_->Run(/*signature_name=*/"",
                                            branch.inputs, branch.outputs));
  std::vector<float> velocity(packed_latents.size());
  LITERT_RETURN_IF_ERROR(branch.outputs[indices_.velocity_out].Read<float>(
      absl::MakeSpan(velocity)));
  return velocity;
}

absl::StatusOr<std::vector<float>>
Cosmos3EdgeGenDenoiserStage::ExecuteUniPcCfgLoop(
    std::vector<float> packed_sample, int steps, bool use_cfg) {
  UniPCMultistepScheduler scheduler(UniPCMultistepScheduler::Config{
      .use_karras_sigmas = config_.use_karras_sigmas,
      .flow_shift = config_.flow_shift,
      .sigma_min = config_.sigma_min,
      .sigma_max = config_.sigma_max,
      .num_train_timesteps = config_.num_train_timesteps,
      .timestep_scale = config_.timestep_scale,
  });
  ABSL_RETURN_IF_ERROR(scheduler.SetTimesteps(steps));

  for (int step = 0; step < steps; ++step) {
    ABSL_ASSIGN_OR_RETURN(float model_timestep, scheduler.ModelTimestep(step));
    ABSL_ASSIGN_OR_RETURN(
        std::vector<float> v_cond,
        RunDitStep(cond_buffers_, packed_sample, model_timestep));
    if (use_cfg) {
      ABSL_ASSIGN_OR_RETURN(
          std::vector<float> v_uncond,
          RunDitStep(*uncond_buffers_, packed_sample, model_timestep));
      ABSL_RETURN_IF_ERROR(ApplyClassifierFreeGuidance(
          absl::MakeSpan(v_cond), v_uncond, config_.cfg_weight));
    }
    ABSL_ASSIGN_OR_RETURN(packed_sample, scheduler.Step(v_cond, packed_sample));
  }
  return packed_sample;
}

absl::Status Cosmos3EdgeGenDenoiserStage::RunDenoisingTurn(
    const Cosmos3EdgeGenConditioning& cond) {
  ABSL_RETURN_IF_ERROR(BindConditioningBranch(
      cond_buffers_, cond.cond_und_len, cond.cond_vision_position_ids,
      cond.cond_k_und_for_gen, cond.cond_v_und));

  const bool use_cfg = config_.cfg_weight != 1.0f;
  if (use_cfg) {
    ABSL_RETURN_IF_ERROR(BindConditioningBranch(
        *uncond_buffers_, cond.uncond_und_len, cond.uncond_vision_position_ids,
        cond.uncond_k_und_for_gen, cond.uncond_v_und));
  }

  const int latent_size = config_.gen_latent_size();
  const size_t total_latent_elems =
      static_cast<size_t>(config_.latent_channels) *
      static_cast<size_t>(latent_size) * static_cast<size_t>(latent_size);
  std::vector<float> packed_sample =
      text2image::SampleGaussianLatents(total_latent_elems, cond.seed);

  const int steps = cond.num_inference_steps > 0 ? cond.num_inference_steps
                                                 : config_.default_steps;
  ABSL_ASSIGN_OR_RETURN(
      packed_sample,
      ExecuteUniPcCfgLoop(std::move(packed_sample), steps, use_cfg));

  PushOutput(text2image::BuildDenoisedLatents(
      ImageGenInputMetadata{}, config_.gen_image_size, config_.gen_image_size,
      steps, cond.seed, std::move(packed_sample)));
  return absl::OkStatus();
}

absl::Status Cosmos3EdgeGenDenoiserStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };
  ABSL_ASSIGN_OR_RETURN(Cosmos3EdgeGenConditioning cond,
                        und_stage_.GetOutput());
  return RunDenoisingTurn(cond);
}

}  // namespace litert::omni::any2any
