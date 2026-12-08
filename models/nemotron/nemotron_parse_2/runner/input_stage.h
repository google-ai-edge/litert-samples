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

#ifndef MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_INPUT_STAGE_H_
#define MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_INPUT_STAGE_H_

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/io_types.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::nemotron_parse_2 {

// First pipeline stage for Nemotron-Parse-2.0: collects `ImageInput` and
// optional `TextInput` from `OmniSession::InputSource`, decodes and
// preprocesses the document page, tokenizes the task prompt, and emits one
// `ParsedDocumentRequest` per turn.
class NemotronParse2InputStage
    : public SingleThreadedStageWithDeque<ParsedDocumentRequest> {
 public:
  static absl::StatusOr<std::unique_ptr<NemotronParse2InputStage>> Create(
      Stage<OmniSession::Input>* absl_nonnull input_source,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      const NemotronParse2ModelConfig& config,
      std::unique_ptr<lm::ImagePreprocessor> absl_nullable image_preprocessor =
          nullptr);

  ~NemotronParse2InputStage() override = default;

 protected:
  bool NeedScheduleInternal() const override;
  absl::Status ScheduleInternal() override;
  absl::Status FlushInternal() override;
  void ResetInternal() override;

 private:
  friend class NemotronParse2InputStageTest;

  NemotronParse2InputStage(
      Stage<OmniSession::Input>* absl_nonnull input_source,
      std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
      std::unique_ptr<lm::ImagePreprocessor> absl_nonnull image_preprocessor,
      NemotronParse2ModelConfig config);

  // Resizes `decoded` using downscale-only `LongestMaxSizeHW` paired with
  // Pillow's separable fixed-point `BILINEAR` filter (`support = 1.0`).
  static absl::StatusOr<lm::DecodedImage> ResizeLongestMaxSizeHwBilinear(
      const lm::DecodedImage& decoded, int target_height, int target_width);

  // Resizes `decoded`, center-pads onto a `(target_height, target_width, 3)`
  // white (`255`) canvas, and normalizes into NCHW `[1, 3, H, W]` float32
  // using OpenAI CLIP `mean` and `std`.
  static absl::StatusOr<std::vector<float>> PreprocessDocumentImageToNchw(
      const lm::DecodedImage& decoded, int target_height, int target_width);

  // Tokenizes `prompt_text` (or `config.default_prompt` when empty), strips
  // trailing `config.pad_token_id` padding, and prepends `[eos_token_id,
  // bos_token_id]` (`</s><s>`) when omitted.
  static absl::StatusOr<std::vector<int>> TokenizeDocumentPrompt(
      support::Tokenizer& tokenizer, absl::string_view prompt_text,
      const NemotronParse2ModelConfig& config);

  absl::Status ConsumeInputItem(OmniSession::Input input);
  absl::Status EmitPendingTurn();

  Stage<OmniSession::Input>& input_source_;
  std::shared_ptr<support::Tokenizer> tokenizer_;
  std::unique_ptr<lm::ImagePreprocessor> image_preprocessor_;
  NemotronParse2ModelConfig config_;
  std::optional<ImageInput> pending_image_;
  std::string pending_text_;
};

}  // namespace litert::omni::any2any::nemotron_parse_2

#endif  // MODELS_NEMOTRON_NEMOTRON_PARSE_2_RUNNER_INPUT_STAGE_H_
