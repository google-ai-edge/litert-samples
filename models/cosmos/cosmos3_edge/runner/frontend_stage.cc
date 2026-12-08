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

#include "models/cosmos/cosmos3_edge/runner/frontend_stage.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_text_embedder.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "omni/base/fan_in_stage.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {
namespace {

// Truncates `token_ids` to at most `gen_seq_len` while preserving the trailing
// ChatML assistant + `[<|im_end|>, <|vision_start|>]` suffix tokens.
std::vector<int> ClampModeBPromptTokens(std::vector<int> token_ids,
                                        int gen_seq_len,
                                        size_t protected_suffix_len) {
  const size_t cap = static_cast<size_t>(gen_seq_len);
  if (token_ids.size() <= cap) {
    return token_ids;
  }
  ABSL_LOG(WARNING) << "Cosmos3EdgeFrontendStage truncating Mode B prompt from "
                    << token_ids.size() << " to " << cap
                    << " tokens (preserving "
                    << std::min(protected_suffix_len, cap)
                    << " trailing control tokens).";
  const size_t suffix_keep = std::min(protected_suffix_len, cap);
  const size_t prefix_keep = cap - suffix_keep;
  std::vector<int> clamped;
  clamped.reserve(cap);
  clamped.insert(clamped.end(), token_ids.begin(),
                 token_ids.begin() + static_cast<ptrdiff_t>(prefix_keep));
  clamped.insert(clamped.end(),
                 token_ids.end() - static_cast<ptrdiff_t>(suffix_keep),
                 token_ids.end());
  return clamped;
}

absl::StatusOr<Cosmos3EdgeEmbeddingSegment> EmbedControlSnippet(
    support::Tokenizer& tokenizer, Cosmos3EdgeTextEmbedder& embedder,
    absl::string_view text) {
  ABSL_ASSIGN_OR_RETURN(std::vector<int> token_ids,
                        cosmos3_edge::TokenizeControlText(tokenizer, text));
  ABSL_ASSIGN_OR_RETURN(std::vector<float> embeddings,
                        embedder.EmbedTokens(token_ids));
  return Cosmos3EdgeEmbeddingSegment{
      .embeddings = std::move(embeddings),
      .token_ids = std::move(token_ids),
      .raw_text = std::string(text),
  };
}

}  // namespace

Cosmos3EdgeFrontendStage::Cosmos3EdgeFrontendStage(
    SingleThreadedStageWithDeque<
        Sequenced<Cosmos3EdgeEmbeddingSegment>>* absl_nonnull text_stage,
    SingleThreadedStageWithDeque<
        Sequenced<Cosmos3EdgeEmbeddingSegment>>* absl_nullable image_stage,
    PrecomputedTemplates templates,
    std::shared_ptr<support::Tokenizer> absl_nullable mode_b_tokenizer,
    std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nullable mode_b_embedder,
    const Cosmos3EdgeModelConfig& config)
    : config_(config),
      templates_(std::move(templates)),
      mode_b_tokenizer_(std::move(mode_b_tokenizer)),
      mode_b_embedder_(std::move(mode_b_embedder)) {
  fan_in_.AddInputStage(text_stage);
  if (image_stage != nullptr) {
    fan_in_.AddInputStage(image_stage);
  }
}

Cosmos3EdgeFrontendStage::~Cosmos3EdgeFrontendStage() = default;

absl::StatusOr<Cosmos3EdgeFrontendStage::ModeBPromptBranch>
Cosmos3EdgeFrontendStage::BuildModeBBranch(support::Tokenizer& tokenizer,
                                           Cosmos3EdgeTextEmbedder& embedder,
                                           absl::string_view prompt,
                                           bool is_negative,
                                           const Cosmos3EdgeModelConfig& config,
                                           int pad_token_id,
                                           size_t protected_suffix_len) {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<int> raw_ids,
      cosmos3_edge::BuildModeBPromptTokenIds(
          tokenizer, prompt, is_negative, config.gen_image_size,
          config.gen_image_size, config.add_resolution_template,
          config.system_prompt));
  std::vector<int> ids = ClampModeBPromptTokens(
      std::move(raw_ids), config.gen_seq_len, protected_suffix_len);
  const int und_len = static_cast<int>(ids.size());
  ids.resize(static_cast<size_t>(config.gen_seq_len), pad_token_id);

  ModeBPromptBranch branch;
  branch.und_len = und_len;
  ABSL_ASSIGN_OR_RETURN(branch.embeddings, embedder.EmbedTokens(ids));
  ABSL_ASSIGN_OR_RETURN(
      branch.text_position_ids,
      cosmos3_edge::BuildGenTextMropePositionIds(und_len, config.gen_seq_len));
  ABSL_ASSIGN_OR_RETURN(
      branch.vision_position_ids,
      cosmos3_edge::BuildGenVisionMropePositionIds(
          und_len, config.gen_patch_grid_size(), config.gen_patch_grid_size(),
          config.temporal_modality_margin));
  return branch;
}

absl::StatusOr<Cosmos3EdgeFrontendStage::PrecomputedTemplates>
Cosmos3EdgeFrontendStage::BuildModeBPrecomputedTemplates(
    support::Tokenizer& tokenizer, Cosmos3EdgeTextEmbedder& embedder,
    const Cosmos3EdgeModelConfig& config) {
  PrecomputedTemplates templates;
  templates.pad_token_id = cosmos3_edge::ResolveSpecialTokenId(
      tokenizer, cosmos3_edge::kPadToken, cosmos3_edge::kPadTokenId);
  ABSL_ASSIGN_OR_RETURN(std::vector<int> suffix_only,
                        cosmos3_edge::TokenizeControlText(
                            tokenizer, cosmos3_edge::FormatModeATurnSuffix(
                                           /*enable_thinking=*/true)));
  templates.protected_suffix_len = suffix_only.size() + 2;
  ABSL_ASSIGN_OR_RETURN(
      templates.uncond,
      BuildModeBBranch(tokenizer, embedder, config.negative_prompt,
                       /*is_negative=*/true, config, templates.pad_token_id,
                       templates.protected_suffix_len));
  return templates;
}

absl::StatusOr<Cosmos3EdgeFrontendStage::PrecomputedTemplates>
Cosmos3EdgeFrontendStage::BuildModeAPrecomputedTemplates(
    support::Tokenizer& tokenizer, Cosmos3EdgeTextEmbedder& embedder,
    const Cosmos3EdgeModelConfig& config) {
  PrecomputedTemplates templates;
  const size_t hidden = static_cast<size_t>(config.hidden_size);
  ABSL_ASSIGN_OR_RETURN(
      templates.first_turn_prefix,
      EmbedControlSnippet(tokenizer, embedder,
                          cosmos3_edge::FormatModeATurnHeader(
                              config.system_prompt, /*is_first_turn=*/true)));
  ABSL_ASSIGN_OR_RETURN(
      templates.next_turn_prefix,
      EmbedControlSnippet(tokenizer, embedder,
                          cosmos3_edge::FormatModeATurnHeader(
                              config.system_prompt, /*is_first_turn=*/false)));
  ABSL_ASSIGN_OR_RETURN(templates.turn_end_suffix,
                        EmbedControlSnippet(tokenizer, embedder,
                                            cosmos3_edge::FormatModeATurnSuffix(
                                                config.enable_thinking)));

  templates.vision_start_token_id = cosmos3_edge::ResolveSpecialTokenId(
      tokenizer, cosmos3_edge::kVisionStartToken,
      cosmos3_edge::kVisionStartTokenId);
  templates.vision_end_token_id = cosmos3_edge::ResolveSpecialTokenId(
      tokenizer, cosmos3_edge::kVisionEndToken,
      cosmos3_edge::kVisionEndTokenId);
  const std::vector<int> vis_boundary_ids = {templates.vision_start_token_id,
                                             templates.vision_end_token_id};
  ABSL_ASSIGN_OR_RETURN(std::vector<float> vis_boundary_embs,
                        embedder.EmbedTokens(vis_boundary_ids));
  templates.vision_start_embedding.assign(vis_boundary_embs.begin(),
                                          vis_boundary_embs.begin() + hidden);
  templates.vision_end_embedding.assign(vis_boundary_embs.begin() + hidden,
                                        vis_boundary_embs.end());
  return templates;
}

absl::StatusOr<std::unique_ptr<Cosmos3EdgeFrontendStage>>
Cosmos3EdgeFrontendStage::Create(
    SingleThreadedStageWithDeque<
        Sequenced<Cosmos3EdgeEmbeddingSegment>>* absl_nonnull text_stage,
    SingleThreadedStageWithDeque<
        Sequenced<Cosmos3EdgeEmbeddingSegment>>* absl_nullable image_stage,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nonnull text_embedder,
    const Cosmos3EdgeModelConfig& config) {
  if (text_stage == nullptr || tokenizer == nullptr ||
      text_embedder == nullptr) {
    return absl::InvalidArgumentError(
        "Cosmos3EdgeFrontendStage: text_stage, tokenizer, and text_embedder "
        "must not be null.");
  }
  ABSL_RETURN_IF_ERROR(ValidateCosmos3EdgeModelConfig(config));

  if (config.generate_image) {
    ABSL_ASSIGN_OR_RETURN(
        PrecomputedTemplates templates,
        BuildModeBPrecomputedTemplates(*tokenizer, *text_embedder, config));
    return absl::WrapUnique(new Cosmos3EdgeFrontendStage(
        text_stage, image_stage, std::move(templates), std::move(tokenizer),
        std::move(text_embedder), config));
  }

  ABSL_ASSIGN_OR_RETURN(
      PrecomputedTemplates templates,
      BuildModeAPrecomputedTemplates(*tokenizer, *text_embedder, config));
  return absl::WrapUnique(new Cosmos3EdgeFrontendStage(
      text_stage, image_stage, std::move(templates),
      /*mode_b_tokenizer=*/nullptr, /*mode_b_embedder=*/nullptr, config));
}

bool Cosmos3EdgeFrontendStage::NeedScheduleInternal() const {
  return fan_in_.NeedSchedule() || fan_in_.HasOutput();
}

absl::Status Cosmos3EdgeFrontendStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  if (fan_in_.NeedSchedule()) {
    ABSL_RETURN_IF_ERROR(fan_in_.Schedule());
  }

  bool processed_any = false;
  while (fan_in_.HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(const Cosmos3EdgeEmbeddingSegment* segment,
                          fan_in_.PeekOutput());
    ABSL_RETURN_IF_ERROR(ProcessSegment(*segment));
    ABSL_RETURN_IF_ERROR(fan_in_.GetOutput().status());
    processed_any = true;
  }

  if (!processed_any && !this->HasOutput()) {
    return absl::NotFoundError(
        "Cosmos3EdgeFrontendStage has no ready sequence items.");
  }
  return absl::OkStatus();
}

absl::StatusOr<Cosmos3EdgeEmbeddingSegment>
Cosmos3EdgeFrontendStage::FrameImageSegment(
    const Cosmos3EdgeEmbeddingSegment& image) const {
  const size_t num_vis = static_cast<size_t>(config_.num_vision_tokens());
  const size_t hidden = static_cast<size_t>(config_.hidden_size);
  if (image.token_ids.size() != num_vis ||
      image.embeddings.size() != num_vis * hidden) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Cosmos3EdgeFrontendStage: image segment token/embedding size (",
        image.token_ids.size(), " tokens, ", image.embeddings.size(),
        " floats) does not match expected (", num_vis, " tokens, ",
        num_vis * hidden, " floats)."));
  }

  std::vector<float> framed_embs;
  framed_embs.reserve((num_vis + 2) * hidden);
  framed_embs.insert(framed_embs.end(),
                     templates_.vision_start_embedding.begin(),
                     templates_.vision_start_embedding.end());
  framed_embs.insert(framed_embs.end(), image.embeddings.begin(),
                     image.embeddings.end());
  framed_embs.insert(framed_embs.end(), templates_.vision_end_embedding.begin(),
                     templates_.vision_end_embedding.end());

  std::vector<int> framed_ids;
  framed_ids.reserve(num_vis + 2);
  framed_ids.push_back(templates_.vision_start_token_id);
  framed_ids.insert(framed_ids.end(), num_vis,
                    cosmos3_edge::kImageEmbedSentinelTokenId);
  framed_ids.push_back(templates_.vision_end_token_id);

  return Cosmos3EdgeEmbeddingSegment{
      .embeddings = std::move(framed_embs),
      .token_ids = std::move(framed_ids),
      .is_image = true,
  };
}

void Cosmos3EdgeFrontendStage::AppendRawSegment(
    const Cosmos3EdgeEmbeddingSegment& segment) {
  vlm_embeddings_.insert(vlm_embeddings_.end(), segment.embeddings.begin(),
                         segment.embeddings.end());
  vlm_token_ids_.insert(vlm_token_ids_.end(), segment.token_ids.begin(),
                        segment.token_ids.end());
}

absl::Status Cosmos3EdgeFrontendStage::ProcessSegment(
    const Cosmos3EdgeEmbeddingSegment& segment) {
  if (segment.is_gen_metadata) {
    active_steps_override_ = segment.num_inference_steps_override;
    active_seed_override_ = segment.seed_override;
    return absl::OkStatus();
  }

  if (segment.is_turn_end) {
    if (segment.is_explicit_eot && !saw_turn_content_) {
      return absl::InvalidArgumentError(
          "Cosmos3EdgeFrontendStage: empty turn before EndOfInputTurn.");
    }
    if (in_turn_ && saw_turn_content_) {
      ABSL_RETURN_IF_ERROR(FlushTurn());
    }
    return absl::OkStatus();
  }

  if (config_.generate_image) {
    in_turn_ = true;
    saw_turn_content_ = true;
    absl::StrAppend(&gen_user_prompt_, segment.raw_text);
    return absl::OkStatus();
  }

  if (segment.embeddings.empty() && segment.token_ids.empty() &&
      segment.raw_text.empty()) {
    return absl::OkStatus();
  }

  if (!in_turn_) {
    AppendRawSegment(is_first_turn_ ? templates_.first_turn_prefix
                                    : templates_.next_turn_prefix);
    is_first_turn_ = false;
    in_turn_ = true;
  }
  saw_turn_content_ = true;

  if (segment.is_image) {
    ABSL_ASSIGN_OR_RETURN(Cosmos3EdgeEmbeddingSegment framed_image,
                          FrameImageSegment(segment));
    AppendRawSegment(framed_image);
    return absl::OkStatus();
  }

  AppendRawSegment(segment);
  return absl::OkStatus();
}

absl::Status Cosmos3EdgeFrontendStage::FlushTurn() {
  if (config_.generate_image) {
    return FlushModeBTurn();
  }
  return FlushModeATurn();
}

absl::Status Cosmos3EdgeFrontendStage::FlushModeATurn() {
  AppendRawSegment(templates_.turn_end_suffix);
  const int prompt_len = static_cast<int>(vlm_token_ids_.size());
  if (prompt_len <= 0) {
    ResetTurn();
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(
      cosmos3_edge::VlmMropeResult mrope,
      cosmos3_edge::BuildVlmMropePositionIds(
          vlm_token_ids_, config_.vision_llm_grid_size(),
          config_.vision_llm_grid_size(), cumulative_vlm_mrope_pos_));
  cumulative_vlm_mrope_pos_ = mrope.next_pos;

  this->PushOutput(Cosmos3EdgeFrontendChunk{
      .generate_image = false,
      .vlm_embeddings = std::move(vlm_embeddings_),
      .vlm_position_ids = std::move(mrope.position_ids),
      .prompt_len = prompt_len,
      .vlm_next_mrope_pos = mrope.next_pos,
  });
  ResetTurn();
  return absl::OkStatus();
}

absl::Status Cosmos3EdgeFrontendStage::FlushModeBTurn() {
  if (!saw_turn_content_) {
    ResetTurn();
    return absl::OkStatus();
  }
  if (mode_b_tokenizer_ == nullptr || mode_b_embedder_ == nullptr) {
    return absl::InternalError(
        "Cosmos3EdgeFrontendStage: Mode B tokenizer/embedder not initialized.");
  }

  ABSL_ASSIGN_OR_RETURN(
      ModeBPromptBranch cond,
      BuildModeBBranch(*mode_b_tokenizer_, *mode_b_embedder_, gen_user_prompt_,
                       /*is_negative=*/false, config_, templates_.pad_token_id,
                       templates_.protected_suffix_len));
  this->PushOutput(Cosmos3EdgeFrontendChunk{
      .generate_image = true,
      .cond_embeddings = std::move(cond.embeddings),
      .uncond_embeddings = templates_.uncond.embeddings,
      .cond_text_position_ids = std::move(cond.text_position_ids),
      .uncond_text_position_ids = templates_.uncond.text_position_ids,
      .cond_vision_position_ids = std::move(cond.vision_position_ids),
      .uncond_vision_position_ids = templates_.uncond.vision_position_ids,
      .cond_und_len = cond.und_len,
      .uncond_und_len = templates_.uncond.und_len,
      .num_inference_steps =
          active_steps_override_.value_or(config_.default_steps),
      .seed = active_seed_override_.value_or(config_.seed),
  });
  ResetTurn();
  return absl::OkStatus();
}

absl::Status Cosmos3EdgeFrontendStage::FlushInternal() {
  ABSL_RETURN_IF_ERROR(fan_in_.Flush());
  while (fan_in_.HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(const Cosmos3EdgeEmbeddingSegment* segment,
                          fan_in_.PeekOutput());
    ABSL_RETURN_IF_ERROR(ProcessSegment(*segment));
    ABSL_RETURN_IF_ERROR(fan_in_.GetOutput().status());
  }
  if (in_turn_ && saw_turn_content_) {
    ABSL_RETURN_IF_ERROR(FlushTurn());
  }
  ResetTurn();
  return absl::OkStatus();
}

void Cosmos3EdgeFrontendStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  fan_in_.Reset();
  cumulative_vlm_mrope_pos_ = 0;
  is_first_turn_ = true;
  ResetTurn();
}

void Cosmos3EdgeFrontendStage::ResetTurn() {
  vlm_embeddings_.clear();
  vlm_token_ids_.clear();
  gen_user_prompt_.clear();
  active_steps_override_.reset();
  active_seed_override_.reset();
  in_turn_ = false;
  saw_turn_content_ = false;
}

}  // namespace litert::omni::any2any
