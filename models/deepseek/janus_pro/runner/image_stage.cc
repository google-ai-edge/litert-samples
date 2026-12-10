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

#include "models/deepseek/janus_pro/runner/image_stage.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "models/deepseek/janus_pro/runner/io_types.h"
#include "models/deepseek/janus_pro/runner/janus_pro_model_config.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/functional/bind_front.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/any2any/any2any_image_stage.h"
#include "omni/any2any/io_types.h"
#include "omni/base/fan_out_stage.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/sequenced.h"
#include "omni/base/stage.h"
#include "omni/omni_session.h"
#include "omni/utils/image_utils.h"
#include "omni/utils/tensor_utils.h"

namespace litert::omni::any2any {
namespace {

absl::StatusOr<Any2AnyImageEmbeddings> EncodeJanusProImage(
    int image_size, int num_output_tokens,
    const Any2AnyImageStage::RgbImageView& image,
    absl::Span<TensorBuffer> buffers,
    Any2AnyImageStage::RunEncoderFn run_encoder) {
  ABSL_ASSIGN_OR_RETURN(
      const std::vector<uint8_t> square_rgb,
      ResizeAndPadSquareRgb(image.pixels, image.width, image.height, image_size,
                            janus_pro::kPadBackgroundColor,
                            janus_pro::kMinImageSize));
  ABSL_ASSIGN_OR_RETURN(const std::vector<float> nchw_pixels,
                        NormalizeRgbToNchw(square_rgb, image_size, image_size));
  ABSL_RETURN_IF_ERROR(WriteFloatVector(buffers[0], nchw_pixels,
                                        "JanusProImageStage vision input"));
  ABSL_ASSIGN_OR_RETURN(std::vector<float> vision_embeds, run_encoder());
  return Any2AnyImageEmbeddings{
      .embeddings = std::move(vision_embeds),
      .num_tokens = num_output_tokens,
      .tokens_per_slice = num_output_tokens,
  };
}

absl::StatusOr<Any2AnyImageStage::EncodeImageFn> InitJanusProVisionEncoder(
    const JanusProModelConfig& config,
    absl::Span<const TensorBuffer> input_buffers, int /*hidden_dim*/,
    int num_output_tokens) {
  if (num_output_tokens != config.num_image_tokens) {
    return absl::InvalidArgumentError(absl::StrCat(
        "JanusProImageStage vision output token count (", num_output_tokens,
        ") does not match config.num_image_tokens (", config.num_image_tokens,
        ")."));
  }
  ABSL_ASSIGN_OR_RETURN(
      const int64_t expected_input_elements,
      CheckedProductAtMost({3, config.image_size, config.image_size},
                           kMaxFloatBufferElements,
                           "JanusProImageStage vision input"));
  ABSL_RETURN_IF_ERROR(
      ValidateTensorBuffer(input_buffers[0], ElementType::Float32,
                           static_cast<size_t>(expected_input_elements),
                           "JanusProImageStage vision input"));
  return absl::bind_front(EncodeJanusProImage, config.image_size,
                          num_output_tokens);
}

}  // namespace

JanusProImageStage::JanusProImageStage(
    std::unique_ptr<Any2AnyImageStage> absl_nonnull image_stage,
    const JanusProModelConfig& config)
    : image_stage_(std::move(image_stage)), config_(config) {}

JanusProImageStage::~JanusProImageStage() = default;

absl::StatusOr<std::unique_ptr<JanusProImageStage>> JanusProImageStage::Create(
    FanOutOutputQueue<OmniSession::Input, ImageInput>* absl_nonnull image_queue,
    std::unique_ptr<LiteRtRunner> absl_nonnull vision_encoder_runner,
    const JanusProModelConfig& config) {
  if (config.llm_hidden_size <= 0) {
    return absl::InvalidArgumentError(
        "JanusProImageStage config.llm_hidden_size must be positive.");
  }
  if (config.image_size <= 0 || config.num_image_tokens <= 0) {
    return absl::InvalidArgumentError(
        "JanusProImageStage config.image_size and config.num_image_tokens "
        "must be positive.");
  }
  ABSL_RETURN_IF_ERROR(
      CheckedProductAtMost({config.num_image_tokens, config.llm_hidden_size},
                           kMaxFloatBufferElements,
                           "JanusProImageStage vision output")
          .status());

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Any2AnyImageStage> image_stage,
      Any2AnyImageStage::Create(
          image_queue, std::move(vision_encoder_runner),
          Any2AnyImageStage::Options{
              .llm_hidden_size = config.llm_hidden_size,
          },
          absl::bind_front(InitJanusProVisionEncoder, std::cref(config))));

  return absl::WrapUnique(
      new JanusProImageStage(std::move(image_stage), config));
}

bool JanusProImageStage::NeedScheduleInternal() const {
  return image_stage_->NeedSchedule() || image_stage_->HasOutput();
}

absl::Status JanusProImageStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };
  if (!NeedScheduleInternal()) {
    return absl::NotFoundError("JanusProImageStage queue has no output.");
  }
  absl::Status schedule_status = absl::OkStatus();
  if (image_stage_->NeedSchedule()) {
    schedule_status = image_stage_->Schedule();
  }
  while (image_stage_->HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(Sequenced<Any2AnyImageEmbeddings> encoded,
                          image_stage_->GetOutput());
    PushOutput(Sequenced<JanusProEmbeddingSegment>{
        .seqnum = encoded.seqnum,
        .item = BuildImageSegment(std::move(encoded.item)),
    });
  }
  return schedule_status;
}

void JanusProImageStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  image_stage_->Reset();
}

JanusProEmbeddingSegment JanusProImageStage::BuildImageSegment(
    Any2AnyImageEmbeddings encoded) const {
  if (encoded.num_tokens == 0) {
    return JanusProEmbeddingSegment{};
  }
  JanusProEmbeddingSegment segment;
  segment.token_ids.reserve(static_cast<size_t>(encoded.num_tokens) + 2);
  segment.token_ids.push_back(janus_pro::kBeginOfImageTokenId);
  segment.token_ids.insert(segment.token_ids.end(), encoded.num_tokens,
                           janus_pro::kImageEmbedPlaceholderTokenId);
  segment.token_ids.push_back(janus_pro::kEndOfImageTokenId);
  segment.embeddings = std::move(encoded.embeddings);
  segment.num_tokens = encoded.num_tokens;
  return segment;
}

}  // namespace litert::omni::any2any
