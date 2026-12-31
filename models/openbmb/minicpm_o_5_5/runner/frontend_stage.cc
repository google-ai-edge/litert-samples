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

#include "models/openbmb/minicpm_o_5_5/runner/frontend_stage.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "models/openbmb/minicpm_o_5_5/runner/io_types.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "models/openbmb/minicpm_o_5_5/runner/text_stage.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "omni/any2any/io_types.h"
#include "omni/base/fan_in_stage.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"

namespace litert::omni::any2any::minicpm_o_5_5 {
namespace {

bool IsAudioSegment(const MiniCpmO5_5EmbeddingSegment& segment) {
  if (segment.kind == MiniCpmO5_5EmbeddingSegment::Kind::kAudio) {
    return true;
  }
  for (int tok : segment.token_ids) {
    if (tok == kAudioEmbedPlaceholderTokenId) {
      return true;
    }
  }
  return false;
}

bool IsImageSegment(const MiniCpmO5_5EmbeddingSegment& segment) {
  if (segment.kind == MiniCpmO5_5EmbeddingSegment::Kind::kImage) {
    return true;
  }
  for (int tok : segment.token_ids) {
    if (tok == kImageEmbedPlaceholderTokenId) {
      return true;
    }
  }
  return false;
}

void AppendSegment(MiniCpmO5_5EmbeddingSegment& dst,
                   const MiniCpmO5_5EmbeddingSegment& src) {
  dst.embeddings.insert(dst.embeddings.end(), src.embeddings.begin(),
                        src.embeddings.end());
  dst.token_ids.insert(dst.token_ids.end(), src.token_ids.begin(),
                       src.token_ids.end());
  dst.num_tokens = static_cast<int>(dst.token_ids.size());
}

}  // namespace

FrontendStage::FrontendStage(
    TextStage* absl_nonnull text_stage,
    SingleThreadedStageWithDeque<
        Sequenced<MiniCpmO5_5EmbeddingSegment>>* absl_nullable audio_stage,
    SingleThreadedStageWithDeque<
        Sequenced<MiniCpmO5_5EmbeddingSegment>>* absl_nullable vision_stage,
    const MiniCpmO5_5ModelConfig& config)
    : text_stage_(*text_stage),
      config_(config),
      hidden_dim_(config.llm_hidden_size),
      generate_audio_(config.generate_audio) {
  fan_in_.AddInputStage(text_stage);
  if (audio_stage != nullptr) {
    fan_in_.AddInputStage(audio_stage);
  }
  if (vision_stage != nullptr) {
    fan_in_.AddInputStage(vision_stage);
  }
}

FrontendStage::~FrontendStage() = default;

bool FrontendStage::NeedScheduleInternal() const {
  return fan_in_.NeedSchedule() || fan_in_.HasOutput();
}

absl::Status FrontendStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  if (fan_in_.NeedSchedule()) {
    ABSL_RETURN_IF_ERROR(fan_in_.Schedule());
  }

  bool processed_any = false;
  while (fan_in_.HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(const MiniCpmO5_5EmbeddingSegment* segment,
                          fan_in_.PeekOutput());
    ABSL_RETURN_IF_ERROR(ProcessSegment(*segment));
    ABSL_RETURN_IF_ERROR(fan_in_.GetOutput().status());
    processed_any = true;
  }

  if (!processed_any && !this->HasOutput()) {
    return absl::NotFoundError("FrontendStage has no ready sequence items.");
  }
  return absl::OkStatus();
}

absl::StatusOr<MiniCpmO5_5EmbeddingSegment>
FrontendStage::BuildTurnStartPrefix() {
  if (!is_first_turn_ || config_.system_prompt.empty()) {
    return text_stage_.EmbedControlText("<|im_start|>user\n");
  }
  ABSL_ASSIGN_OR_RETURN(MiniCpmO5_5EmbeddingSegment combined,
                        text_stage_.EmbedControlText("<|im_start|>system\n"));
  ABSL_ASSIGN_OR_RETURN(const MiniCpmO5_5EmbeddingSegment system_text,
                        text_stage_.ProcessText(config_.system_prompt));
  ABSL_ASSIGN_OR_RETURN(
      const MiniCpmO5_5EmbeddingSegment user_header,
      text_stage_.EmbedControlText("<|im_end|>\n<|im_start|>user\n"));
  AppendSegment(combined, system_text);
  AppendSegment(combined, user_header);
  return combined;
}

absl::StatusOr<MiniCpmO5_5EmbeddingSegment> FrontendStage::FrameAudioSegment(
    const MiniCpmO5_5EmbeddingSegment& audio) {
  if (hidden_dim_ <= 0) {
    return absl::InvalidArgumentError(
        "FrontendStage llm_hidden_size must be positive.");
  }
  if (audio.embeddings.empty() ||
      audio.embeddings.size() % static_cast<size_t>(hidden_dim_) != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "FrontendStage audio segment embedding size (", audio.embeddings.size(),
        ") must be a positive multiple of llm_hidden_size (", hidden_dim_,
        ")."));
  }
  size_t placeholder_count = 0;
  for (int tok : audio.token_ids) {
    if (tok == kAudioEmbedPlaceholderTokenId) {
      ++placeholder_count;
    } else if (tok != kAudioStartTokenId && tok != kAudioEndTokenId) {
      return absl::InvalidArgumentError(absl::StrCat(
          "FrontendStage audio segment unexpected token ID (", tok, ")."));
    }
  }
  const size_t total_audio_tokens =
      audio.embeddings.size() / static_cast<size_t>(hidden_dim_);
  if (placeholder_count != total_audio_tokens) {
    return absl::InvalidArgumentError(absl::StrCat(
        "FrontendStage audio placeholder count (", placeholder_count,
        ") does not match embedding token count (", total_audio_tokens, ")."));
  }

  ABSL_ASSIGN_OR_RETURN(
      const MiniCpmO5_5EmbeddingSegment boundary,
      text_stage_.EmbedControlText("<|audio_start|><|audio_end|>\n"));
  if (boundary.token_ids.size() < 2 ||
      boundary.embeddings.size() !=
          boundary.token_ids.size() * static_cast<size_t>(hidden_dim_)) {
    return absl::InternalError(
        "FrontendStage audio boundary control embedding has unexpected size.");
  }
  const int audio_start_id = boundary.token_ids[0];
  const int audio_end_id = boundary.token_ids[1];
  const absl::Span<const int> newline_tokens =
      absl::MakeConstSpan(boundary.token_ids).subspan(2);
  const absl::Span<const float> start_emb =
      absl::MakeConstSpan(boundary.embeddings).subspan(0, hidden_dim_);
  const absl::Span<const float> end_emb =
      absl::MakeConstSpan(boundary.embeddings)
          .subspan(hidden_dim_, hidden_dim_);
  const absl::Span<const float> newline_emb =
      absl::MakeConstSpan(boundary.embeddings)
          .subspan(2 * static_cast<size_t>(hidden_dim_));

  std::vector<float> framed_embeddings;
  std::vector<int> framed_token_ids;
  size_t emb_offset = 0;
  for (int tok : audio.token_ids) {
    if (tok == kAudioStartTokenId) {
      framed_embeddings.insert(framed_embeddings.end(), start_emb.begin(),
                               start_emb.end());
      framed_token_ids.push_back(audio_start_id);
    } else if (tok == kAudioEndTokenId) {
      framed_embeddings.insert(framed_embeddings.end(), end_emb.begin(),
                               end_emb.end());
      framed_token_ids.push_back(audio_end_id);
    } else {
      framed_embeddings.insert(
          framed_embeddings.end(), audio.embeddings.begin() + emb_offset,
          audio.embeddings.begin() + emb_offset + hidden_dim_);
      framed_token_ids.push_back(kAudioEmbedPlaceholderTokenId);
      emb_offset += static_cast<size_t>(hidden_dim_);
    }
  }
  framed_embeddings.insert(framed_embeddings.end(), newline_emb.begin(),
                           newline_emb.end());
  framed_token_ids.insert(framed_token_ids.end(), newline_tokens.begin(),
                          newline_tokens.end());

  const int num_tokens = static_cast<int>(framed_token_ids.size());
  return MiniCpmO5_5EmbeddingSegment{
      .embeddings = std::move(framed_embeddings),
      .token_ids = std::move(framed_token_ids),
      .num_tokens = num_tokens,
  };
}

absl::StatusOr<MiniCpmO5_5EmbeddingSegment> FrontendStage::FrameImageSegment(
    const MiniCpmO5_5EmbeddingSegment& image, int image_index) {
  if (hidden_dim_ <= 0) {
    return absl::InvalidArgumentError(
        "FrontendStage llm_hidden_size must be positive.");
  }
  if (image.embeddings.empty() ||
      image.embeddings.size() % static_cast<size_t>(hidden_dim_) != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "FrontendStage image segment embedding size (", image.embeddings.size(),
        ") must be a positive multiple of llm_hidden_size (", hidden_dim_,
        ")."));
  }
  size_t placeholder_count = 0;
  for (int tok : image.token_ids) {
    if (tok == kImageEmbedPlaceholderTokenId) {
      ++placeholder_count;
    } else if (tok != kImageStartTokenId && tok != kImageEndTokenId &&
               tok != kSliceStartTokenId && tok != kSliceEndTokenId &&
               tok != kImageSliceRowBreakTokenId) {
      return absl::InvalidArgumentError(absl::StrCat(
          "FrontendStage image segment unexpected token ID (", tok, ")."));
    }
  }
  const size_t total_image_tokens =
      image.embeddings.size() / static_cast<size_t>(hidden_dim_);
  if (placeholder_count != total_image_tokens) {
    return absl::InvalidArgumentError(absl::StrCat(
        "FrontendStage image placeholder count (", placeholder_count,
        ") does not match embedding token count (", total_image_tokens, ")."));
  }

  ABSL_ASSIGN_OR_RETURN(
      const MiniCpmO5_5EmbeddingSegment boundary,
      text_stage_.EmbedControlText("<image></image><slice></slice>\n"));
  if (boundary.token_ids.size() < 4 ||
      boundary.embeddings.size() !=
          boundary.token_ids.size() * static_cast<size_t>(hidden_dim_)) {
    return absl::InternalError(
        "FrontendStage image boundary control embedding has unexpected size.");
  }
  const int image_start_id = boundary.token_ids[0];
  const int image_end_id = boundary.token_ids[1];
  const int slice_start_id = boundary.token_ids[2];
  const int slice_end_id = boundary.token_ids[3];
  const absl::Span<const int> newline_tokens =
      absl::MakeConstSpan(boundary.token_ids).subspan(4);
  const absl::Span<const float> image_start_emb =
      absl::MakeConstSpan(boundary.embeddings).subspan(0, hidden_dim_);
  const absl::Span<const float> image_end_emb =
      absl::MakeConstSpan(boundary.embeddings)
          .subspan(hidden_dim_, hidden_dim_);
  const absl::Span<const float> slice_start_emb =
      absl::MakeConstSpan(boundary.embeddings)
          .subspan(2 * static_cast<size_t>(hidden_dim_), hidden_dim_);
  const absl::Span<const float> slice_end_emb =
      absl::MakeConstSpan(boundary.embeddings)
          .subspan(3 * static_cast<size_t>(hidden_dim_), hidden_dim_);
  const absl::Span<const float> newline_emb =
      absl::MakeConstSpan(boundary.embeddings)
          .subspan(4 * static_cast<size_t>(hidden_dim_));

  ABSL_ASSIGN_OR_RETURN(MiniCpmO5_5EmbeddingSegment image_id_seg,
                        text_stage_.EmbedControlText(absl::StrCat(
                            "<image_id>", image_index, "</image_id>")));

  std::vector<float> framed_embeddings = std::move(image_id_seg.embeddings);
  std::vector<int> framed_token_ids = std::move(image_id_seg.token_ids);

  size_t emb_offset = 0;
  for (int tok : image.token_ids) {
    if (tok == kImageStartTokenId) {
      framed_embeddings.insert(framed_embeddings.end(), image_start_emb.begin(),
                               image_start_emb.end());
      framed_token_ids.push_back(image_start_id);
    } else if (tok == kImageEndTokenId) {
      framed_embeddings.insert(framed_embeddings.end(), image_end_emb.begin(),
                               image_end_emb.end());
      framed_token_ids.push_back(image_end_id);
    } else if (tok == kSliceStartTokenId) {
      framed_embeddings.insert(framed_embeddings.end(), slice_start_emb.begin(),
                               slice_start_emb.end());
      framed_token_ids.push_back(slice_start_id);
    } else if (tok == kSliceEndTokenId) {
      framed_embeddings.insert(framed_embeddings.end(), slice_end_emb.begin(),
                               slice_end_emb.end());
      framed_token_ids.push_back(slice_end_id);
    } else if (tok == kImageSliceRowBreakTokenId) {
      framed_embeddings.insert(framed_embeddings.end(), newline_emb.begin(),
                               newline_emb.end());
      framed_token_ids.insert(framed_token_ids.end(), newline_tokens.begin(),
                              newline_tokens.end());
    } else {
      framed_embeddings.insert(
          framed_embeddings.end(), image.embeddings.begin() + emb_offset,
          image.embeddings.begin() + emb_offset + hidden_dim_);
      framed_token_ids.push_back(kImageEmbedPlaceholderTokenId);
      emb_offset += static_cast<size_t>(hidden_dim_);
    }
  }
  framed_embeddings.insert(framed_embeddings.end(), newline_emb.begin(),
                           newline_emb.end());
  framed_token_ids.insert(framed_token_ids.end(), newline_tokens.begin(),
                          newline_tokens.end());

  const int num_tokens = static_cast<int>(framed_token_ids.size());
  return MiniCpmO5_5EmbeddingSegment{
      .embeddings = std::move(framed_embeddings),
      .token_ids = std::move(framed_token_ids),
      .num_tokens = num_tokens,
  };
}

absl::Status FrontendStage::ProcessSegment(
    const MiniCpmO5_5EmbeddingSegment& segment) {
  if (segment.is_turn_end) {
    if (!segment.token_ids.empty()) {
      if (!in_turn_) {
        ABSL_ASSIGN_OR_RETURN(MiniCpmO5_5EmbeddingSegment prefix,
                              BuildTurnStartPrefix());
        AppendRawSegment(prefix);
        is_first_turn_ = false;
      }
      AppendRawSegment(segment);
      FlushTurn();
      in_turn_ = false;
    } else if (in_turn_) {
      ABSL_ASSIGN_OR_RETURN(MiniCpmO5_5EmbeddingSegment suffix,
                            text_stage_.ProcessEndOfTurn());
      AppendRawSegment(suffix);
      FlushTurn();
      in_turn_ = false;
    }
    return absl::OkStatus();
  }

  if (segment.embeddings.empty() && segment.token_ids.empty()) {
    return absl::OkStatus();
  }

  if (IsAudioSegment(segment)) {
    ABSL_ASSIGN_OR_RETURN(MiniCpmO5_5EmbeddingSegment framed_audio,
                          FrameAudioSegment(segment));
    if (!in_turn_) {
      ABSL_ASSIGN_OR_RETURN(MiniCpmO5_5EmbeddingSegment prefix,
                            BuildTurnStartPrefix());
      AppendRawSegment(prefix);
      is_first_turn_ = false;
      in_turn_ = true;
    }
    AppendRawSegment(framed_audio);
    return absl::OkStatus();
  }

  if (IsImageSegment(segment)) {
    ABSL_ASSIGN_OR_RETURN(MiniCpmO5_5EmbeddingSegment framed_image,
                          FrameImageSegment(segment, current_image_index_));
    if (!in_turn_) {
      ABSL_ASSIGN_OR_RETURN(MiniCpmO5_5EmbeddingSegment prefix,
                            BuildTurnStartPrefix());
      AppendRawSegment(prefix);
      is_first_turn_ = false;
      in_turn_ = true;
    }
    AppendRawSegment(framed_image);
    ++current_image_index_;
    return absl::OkStatus();
  }

  if (!in_turn_) {
    ABSL_ASSIGN_OR_RETURN(MiniCpmO5_5EmbeddingSegment prefix,
                          BuildTurnStartPrefix());
    AppendRawSegment(prefix);
    is_first_turn_ = false;
    in_turn_ = true;
  }
  AppendRawSegment(segment);
  return absl::OkStatus();
}

void FrontendStage::AppendRawSegment(
    const MiniCpmO5_5EmbeddingSegment& segment) {
  prompt_embeddings_.insert(prompt_embeddings_.end(),
                            segment.embeddings.begin(),
                            segment.embeddings.end());
  token_ids_.insert(token_ids_.end(), segment.token_ids.begin(),
                    segment.token_ids.end());
}

absl::Status FrontendStage::FlushInternal() {
  ABSL_RETURN_IF_ERROR(fan_in_.Flush());
  while (fan_in_.HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(const MiniCpmO5_5EmbeddingSegment* segment,
                          fan_in_.PeekOutput());
    ABSL_RETURN_IF_ERROR(ProcessSegment(*segment));
    ABSL_RETURN_IF_ERROR(fan_in_.GetOutput().status());
  }
  FlushTurn();
  in_turn_ = false;
  return absl::OkStatus();
}

void FrontendStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  fan_in_.Reset();
  is_first_turn_ = true;
  in_turn_ = false;
  current_image_index_ = 0;
  ResetTurn();
}

void FrontendStage::FlushTurn() {
  if (!prompt_embeddings_.empty() || !token_ids_.empty()) {
    const int prompt_len = config_.llm_hidden_size > 0
                               ? static_cast<int>(prompt_embeddings_.size() /
                                                  config_.llm_hidden_size)
                               : static_cast<int>(token_ids_.size());
    this->PushOutput(Any2AnyFrontendOutput{
        .prompt_embeddings = std::move(prompt_embeddings_),
        .prompt_len = prompt_len,
        .token_ids = std::move(token_ids_),
        .generate_audio = generate_audio_,
    });
  }
  ResetTurn();
}

void FrontendStage::ResetTurn() {
  prompt_embeddings_.clear();
  token_ids_.clear();
}

}  // namespace litert::omni::any2any::minicpm_o_5_5
