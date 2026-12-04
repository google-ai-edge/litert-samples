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

#ifndef MODELS_COSMOS_COSMOS3_EDGE_RUNNER_FRONTEND_STAGE_H_
#define MODELS_COSMOS_COSMOS3_EDGE_RUNNER_FRONTEND_STAGE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_text_embedder.h"
#include "models/cosmos/cosmos3_edge/runner/io_types.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "omni/base/fan_in_stage.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any {

// Frontend assembly stage for Cosmos3-Edge:
// - Reorders `Sequenced<Cosmos3EdgeEmbeddingSegment>` items across parallel
//   modality queues (`Cosmos3EdgeTextStage` and optional
//   `Cosmos3EdgeImageStage`) via `FanInStage`.
// - Mode A (`!config.generate_image`): wraps user turns in ChatML, frames
//   vision segments with `<|vision_start|>`/`<|vision_end|>`, and builds 3D
//   M-RoPE position IDs `[3, 1, S]`.
// - Mode B (`config.generate_image`): applies resolution augmentation, builds
//   padded ChatML + `[11, 20]` embeddings, and emits text + generated latent
//   3D M-RoPE position IDs.
class Cosmos3EdgeFrontendStage
    : public SingleThreadedStageWithDeque<Cosmos3EdgeFrontendChunk> {
 public:
  static absl::StatusOr<std::unique_ptr<Cosmos3EdgeFrontendStage>> Create(
      SingleThreadedStageWithDeque<
          Sequenced<Cosmos3EdgeEmbeddingSegment>>* absl_nonnull text_stage,
      SingleThreadedStageWithDeque<
          Sequenced<Cosmos3EdgeEmbeddingSegment>>* absl_nullable image_stage,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nonnull text_embedder,
      const Cosmos3EdgeModelConfig& config = {});

  ~Cosmos3EdgeFrontendStage() override;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;
  void ResetInternal() override;

 private:
  struct ModeBPromptBranch {
    std::vector<float> embeddings;
    std::vector<int32_t> text_position_ids;
    std::vector<int32_t> vision_position_ids;
    int und_len = 0;
  };

  struct PrecomputedTemplates {
    // Mode A static segments.
    Cosmos3EdgeEmbeddingSegment first_turn_prefix;
    Cosmos3EdgeEmbeddingSegment next_turn_prefix;
    Cosmos3EdgeEmbeddingSegment turn_end_suffix;
    int vision_start_token_id = cosmos3_edge::kVisionStartTokenId;
    int vision_end_token_id = cosmos3_edge::kVisionEndTokenId;
    std::vector<float> vision_start_embedding;
    std::vector<float> vision_end_embedding;

    // Mode B static negative prompt & clamping metadata.
    int pad_token_id = cosmos3_edge::kPadTokenId;
    size_t protected_suffix_len = 0;
    ModeBPromptBranch uncond;
  };

  static absl::StatusOr<ModeBPromptBranch> BuildModeBBranch(
      support::Tokenizer& tokenizer, Cosmos3EdgeTextEmbedder& embedder,
      absl::string_view prompt, bool is_negative,
      const Cosmos3EdgeModelConfig& config, int pad_token_id,
      size_t protected_suffix_len);
  static absl::StatusOr<PrecomputedTemplates> BuildModeAPrecomputedTemplates(
      support::Tokenizer& tokenizer, Cosmos3EdgeTextEmbedder& embedder,
      const Cosmos3EdgeModelConfig& config);
  static absl::StatusOr<PrecomputedTemplates> BuildModeBPrecomputedTemplates(
      support::Tokenizer& tokenizer, Cosmos3EdgeTextEmbedder& embedder,
      const Cosmos3EdgeModelConfig& config);

  Cosmos3EdgeFrontendStage(
      SingleThreadedStageWithDeque<
          Sequenced<Cosmos3EdgeEmbeddingSegment>>* absl_nonnull text_stage,
      SingleThreadedStageWithDeque<
          Sequenced<Cosmos3EdgeEmbeddingSegment>>* absl_nullable image_stage,
      PrecomputedTemplates templates,
      std::shared_ptr<support::Tokenizer> absl_nullable mode_b_tokenizer,
      std::shared_ptr<Cosmos3EdgeTextEmbedder> absl_nullable mode_b_embedder,
      const Cosmos3EdgeModelConfig& config);

  absl::Status ProcessSegment(const Cosmos3EdgeEmbeddingSegment& segment);
  absl::StatusOr<Cosmos3EdgeEmbeddingSegment> FrameImageSegment(
      const Cosmos3EdgeEmbeddingSegment& image) const;
  void AppendRawSegment(const Cosmos3EdgeEmbeddingSegment& segment);
  absl::Status FlushTurn();
  absl::Status FlushModeATurn();
  absl::Status FlushModeBTurn();
  void ResetTurn();

  FanInStage<Cosmos3EdgeEmbeddingSegment> fan_in_;
  Cosmos3EdgeModelConfig config_;
  PrecomputedTemplates templates_;

  // Retained only in Mode B (`config_.generate_image == true`).
  std::shared_ptr<support::Tokenizer> mode_b_tokenizer_;
  std::shared_ptr<Cosmos3EdgeTextEmbedder> mode_b_embedder_;

  // Per-turn accumulators.
  std::vector<float> vlm_embeddings_;
  std::vector<int> vlm_token_ids_;
  std::string gen_user_prompt_;
  std::optional<int> active_steps_override_;
  std::optional<uint64_t> active_seed_override_;

  int32_t cumulative_vlm_mrope_pos_ = 0;
  bool is_first_turn_ = true;
  bool in_turn_ = false;
  bool saw_turn_content_ = false;
};

}  // namespace litert::omni::any2any

#endif  // MODELS_COSMOS_COSMOS3_EDGE_RUNNER_FRONTEND_STAGE_H_
