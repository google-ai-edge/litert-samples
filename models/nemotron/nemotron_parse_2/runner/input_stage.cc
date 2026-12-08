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

#include "models/nemotron/nemotron_parse_2/runner/input_stage.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/io_types.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "omni/base/io_types.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/utils/image_utils.h"
#include "omni/utils/token_embedder_utils.h"
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::omni::any2any::nemotron_parse_2 {
namespace {

constexpr int kRgbChannels = 3;

std::vector<uint8_t> PadImageCenterWhite(const lm::DecodedImage& resized,
                                         int target_height, int target_width) {
  const int pad_top = std::max(0, target_height - resized.height) / 2;
  const int pad_left = std::max(0, target_width - resized.width) / 2;
  const size_t canvas_pixels =
      static_cast<size_t>(target_height) * target_width;
  std::vector<uint8_t> canvas(canvas_pixels * kRgbChannels, kCanvasPadValue);
  const size_t row_bytes = static_cast<size_t>(resized.width) * kRgbChannels;
  for (int y = 0; y < resized.height; ++y) {
    const size_t src_offset = static_cast<size_t>(y) * row_bytes;
    const size_t dst_offset =
        (static_cast<size_t>(y + pad_top) * target_width + pad_left) *
        kRgbChannels;
    absl::c_copy(
        absl::MakeConstSpan(resized.pixels).subspan(src_offset, row_bytes),
        canvas.begin() + static_cast<ptrdiff_t>(dst_offset));
  }
  return canvas;
}

void EnsureDecoderStartPrefix(std::vector<int>& token_ids, int eos_token_id,
                              int bos_token_id) {
  if (token_ids.size() >= 2 && token_ids[0] == eos_token_id &&
      token_ids[1] == bos_token_id) {
    return;
  }
  std::vector<int> prefixed;
  if (!token_ids.empty() && token_ids[0] == bos_token_id) {
    prefixed.reserve(token_ids.size() + 1);
    prefixed.push_back(eos_token_id);
  } else {
    prefixed.reserve(token_ids.size() + 2);
    prefixed.push_back(eos_token_id);
    prefixed.push_back(bos_token_id);
  }
  prefixed.insert(prefixed.end(), token_ids.begin(), token_ids.end());
  token_ids = std::move(prefixed);
}

}  // namespace

absl::StatusOr<lm::DecodedImage>
NemotronParse2InputStage::ResizeLongestMaxSizeHwBilinear(
    const lm::DecodedImage& decoded, int target_height, int target_width) {
  if (target_height <= 0 || target_width <= 0 ||
      target_height > kMaxResampleDimension ||
      target_width > kMaxResampleDimension) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Target dimensions (%dx%d) must be in [1, %d].",
                        target_height, target_width, kMaxResampleDimension));
  }
  if (decoded.width <= 0 || decoded.height <= 0 ||
      decoded.width > kMaxResampleDimension ||
      decoded.height > kMaxResampleDimension) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Invalid DecodedImage dimensions (%dx%d).",
                        decoded.width, decoded.height));
  }
  const uint64_t num_pixels = static_cast<uint64_t>(decoded.width) *
                              static_cast<uint64_t>(decoded.height);
  const uint64_t expected_rgb_bytes = num_pixels * kRgbChannels;
  if (num_pixels > std::numeric_limits<size_t>::max() / 4 ||
      static_cast<uint64_t>(decoded.pixels.size()) != expected_rgb_bytes) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid DecodedImage (%dx%d, %u bytes); expected %u RGB bytes.",
        decoded.width, decoded.height, decoded.pixels.size(),
        expected_rgb_bytes));
  }

  const int src_h = decoded.height;
  const int src_w = decoded.width;
  const double aspect_ratio =
      static_cast<double>(src_w) / static_cast<double>(src_h);
  int new_h = src_h;
  int new_w = src_w;

  // Exact replica of `NemotronParseImageProcessor._resize_with_aspect_ratio`
  // (`LongestMaxSizeHW`): downscales oversized axes while never upscaling.
  if (src_h > target_height) {
    new_h = target_height;
    new_w = static_cast<int>(std::clamp<int64_t>(
        static_cast<int64_t>(new_h * aspect_ratio), 1, src_w));
  }
  if (new_w > target_width) {
    new_w = target_width;
    new_h = static_cast<int>(std::clamp<int64_t>(
        static_cast<int64_t>(new_w / aspect_ratio), 1, src_h));
  }
  if (new_h == src_h && new_w == src_w) {
    return decoded;
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<uint8_t> resized,
      PilResizeBilinearRgb(decoded.pixels, src_w, src_h, new_w, new_h));
  return lm::DecodedImage{
      .pixels = std::move(resized),
      .width = new_w,
      .height = new_h,
  };
}

absl::StatusOr<std::vector<float>>
NemotronParse2InputStage::PreprocessDocumentImageToNchw(
    const lm::DecodedImage& decoded, int target_height, int target_width) {
  ABSL_ASSIGN_OR_RETURN(
      lm::DecodedImage resized,
      ResizeLongestMaxSizeHwBilinear(decoded, target_height, target_width));
  const uint64_t canvas_pixels = static_cast<uint64_t>(target_height) *
                                 static_cast<uint64_t>(target_width);
  if (canvas_pixels >
      std::numeric_limits<size_t>::max() / (kRgbChannels * sizeof(float))) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Target canvas dimensions (%dx%d) exceed addressable memory limit.",
        target_height, target_width));
  }
  const std::vector<uint8_t> canvas =
      PadImageCenterWhite(resized, target_height, target_width);
  static constexpr std::array<float, 3> kClipMean = {kClipMeanR, kClipMeanG,
                                                     kClipMeanB};
  static constexpr std::array<float, 3> kClipStd = {kClipStdR, kClipStdG,
                                                    kClipStdB};
  return NormalizeRgbToNchw(canvas, target_width, target_height, kClipMean,
                            kClipStd);
}

absl::StatusOr<std::vector<int>>
NemotronParse2InputStage::TokenizeDocumentPrompt(
    support::Tokenizer& tokenizer, absl::string_view prompt_text,
    const NemotronParse2ModelConfig& config) {
  const absl::string_view effective_prompt =
      prompt_text.empty() ? absl::string_view(config.default_prompt)
                          : prompt_text;
  if (effective_prompt.empty()) {
    return absl::InvalidArgumentError(
        "Effective document prompt must not be empty.");
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<int> token_ids,
                        tokenizer.TextToTokenIds(effective_prompt));
  // Defensively strip trailing `<pad>` (`pad_token_id = 1`) tokens in case
  // `tokenizer.json` retains `"padding": {"strategy": {"Fixed": 9000}}`.
  while (!token_ids.empty() && token_ids.back() == config.pad_token_id) {
    token_ids.pop_back();
  }
  EnsureDecoderStartPrefix(token_ids, config.eos_token_id, config.bos_token_id);
  ABSL_RETURN_IF_ERROR(ValidateTokenIdsInVocab(token_ids, config.vocab_size,
                                               "NemotronParse2InputStage"));
  return token_ids;
}

absl::StatusOr<std::unique_ptr<NemotronParse2InputStage>>
NemotronParse2InputStage::Create(
    Stage<OmniSession::Input>* absl_nonnull input_source,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    const NemotronParse2ModelConfig& config,
    std::unique_ptr<lm::ImagePreprocessor> absl_nullable image_preprocessor) {
  ABSL_RETURN_IF_ERROR(ValidateNemotronParse2ModelConfig(config));
  if (input_source == nullptr) {
    return absl::InvalidArgumentError(
        "NemotronParse2InputStage input_source must not be null.");
  }
  if (tokenizer == nullptr) {
    return absl::InvalidArgumentError(
        "NemotronParse2InputStage tokenizer must not be null.");
  }
  if (image_preprocessor == nullptr) {
    image_preprocessor = lm::ImagePreprocessor::Create();
  }
  if (image_preprocessor == nullptr) {
    return absl::InternalError("ImagePreprocessor::Create() returned null.");
  }
  return absl::WrapUnique(
      new NemotronParse2InputStage(input_source, std::move(tokenizer),
                                   std::move(image_preprocessor), config));
}

NemotronParse2InputStage::NemotronParse2InputStage(
    Stage<OmniSession::Input>* absl_nonnull input_source,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::unique_ptr<lm::ImagePreprocessor> absl_nonnull image_preprocessor,
    NemotronParse2ModelConfig config)
    : input_source_(*input_source),
      tokenizer_(std::move(tokenizer)),
      image_preprocessor_(std::move(image_preprocessor)),
      config_(std::move(config)) {}

bool NemotronParse2InputStage::NeedScheduleInternal() const {
  return input_source_.HasOutput();
}

absl::Status NemotronParse2InputStage::ConsumeInputItem(
    OmniSession::Input input) {
  if (std::holds_alternative<AudioInput>(input) ||
      std::holds_alternative<AudioInputMetadata>(input)) {
    return absl::UnimplementedError(
        "Audio input is not supported by Nemotron-Parse-2.0.");
  }
  if (std::holds_alternative<ImageGenInputMetadata>(input)) {
    return absl::UnimplementedError(
        "ImageGenInputMetadata is not supported by Nemotron-Parse-2.0.");
  }
  if (auto* image = std::get_if<ImageInput>(&input)) {
    if (pending_image_.has_value()) {
      return absl::InvalidArgumentError(
          "NemotronParse2InputStage received multiple ImageInputs in one turn; "
          "push EndOfInputTurn between pages.");
    }
    if (image->image_bytes.empty()) {
      return absl::InvalidArgumentError(
          "NemotronParse2InputStage received an empty ImageInput.");
    }
    pending_image_ = std::move(*image);
    return absl::OkStatus();
  }
  if (const auto* text = std::get_if<TextInput>(&input)) {
    absl::StrAppend(&pending_text_, text->text);
    return absl::OkStatus();
  }
  if (std::holds_alternative<EndOfInputTurn>(input)) {
    if (!pending_image_.has_value()) {
      return absl::InvalidArgumentError(
          "Nemotron-Parse-2.0 requires an ImageInput before EndOfInputTurn.");
    }
    return EmitPendingTurn();
  }
  if (std::holds_alternative<EndOfInput>(input)) {
    if (pending_image_.has_value()) {
      return EmitPendingTurn();
    }
    if (!pending_text_.empty()) {
      return absl::InvalidArgumentError(
          "Nemotron-Parse-2.0 requires an ImageInput (--image_path) for "
          "document parsing.");
    }
  }
  return absl::OkStatus();
}

absl::Status NemotronParse2InputStage::EmitPendingTurn() {
  if (!pending_image_.has_value()) {
    return absl::InvalidArgumentError(
        "NemotronParse2InputStage has no pending ImageInput to emit.");
  }
  ImageInput image = *std::move(pending_image_);
  pending_image_.reset();
  std::string prompt = std::move(pending_text_);
  pending_text_.clear();

  std::vector<uint8_t> decoded_storage;
  ABSL_ASSIGN_OR_RETURN(
      RgbImageView rgb_view,
      DecodeImageInputToRgb(image.image_bytes, image.width, image.height,
                            image.channels, image_preprocessor_.get(),
                            decoded_storage));
  lm::DecodedImage decoded{
      .pixels = decoded_storage.empty() ? std::move(image.image_bytes)
                                        : std::move(decoded_storage),
      .width = rgb_view.width,
      .height = rgb_view.height,
  };
  ABSL_ASSIGN_OR_RETURN(
      std::vector<float> pixel_values,
      PreprocessDocumentImageToNchw(decoded, config_.image_height,
                                    config_.image_width));
  ABSL_ASSIGN_OR_RETURN(std::vector<int> prompt_token_ids,
                        TokenizeDocumentPrompt(*tokenizer_, prompt, config_));

  PushOutput(ParsedDocumentRequest{
      .pixel_values = std::move(pixel_values),
      .prompt_token_ids = std::move(prompt_token_ids),
  });
  return absl::OkStatus();
}

absl::Status NemotronParse2InputStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  if (!input_source_.HasOutput()) {
    return absl::NotFoundError("NemotronParse2InputStage has no ready input.");
  }
  while (input_source_.HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(OmniSession::Input input, input_source_.GetOutput());
    ABSL_RETURN_IF_ERROR(ConsumeInputItem(std::move(input)));
  }
  return absl::OkStatus();
}

absl::Status NemotronParse2InputStage::FlushInternal() {
  while (input_source_.HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(OmniSession::Input input, input_source_.GetOutput());
    ABSL_RETURN_IF_ERROR(ConsumeInputItem(std::move(input)));
  }
  if (pending_image_.has_value()) {
    return EmitPendingTurn();
  }
  if (!pending_text_.empty()) {
    pending_text_.clear();
    return absl::InvalidArgumentError(
        "Nemotron-Parse-2.0 requires an ImageInput (--image_path) for "
        "document parsing.");
  }
  return absl::OkStatus();
}

void NemotronParse2InputStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  pending_image_.reset();
  pending_text_.clear();
}

}  // namespace litert::omni::any2any::nemotron_parse_2
