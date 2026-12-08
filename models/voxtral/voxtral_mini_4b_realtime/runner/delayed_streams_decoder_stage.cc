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

#include "models/voxtral/voxtral_mini_4b_realtime/runner/delayed_streams_decoder_stage.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/io_types.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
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
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/any2any/any2any_sampler.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_lm_runner.h"
#include "omni/base/litert_runner.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/utils/streaming_word_boundary_emitter.h"
#include "omni/utils/tensor_utils.h"
#include "omni/utils/token_embedder_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "support/tokenizer/buffered_streaming_detokenizer.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/convert_tensor_buffer.h"

namespace litert::omni::speech2text {
namespace {

constexpr absl::string_view kEmbedSignature = "embed";
constexpr absl::string_view kTokenIdsInputName = "token_ids";
constexpr absl::string_view kEmbeddingsOutputName = "embeddings";

}  // namespace

absl::Status DelayedStreamsDecoderStage::ValidateTextEmbedder(
    const VoxtralRealtimeModelConfig& config,
    const CompiledModel& text_embedder) {
  if (!HasSignature(text_embedder, kEmbedSignature)) {
    return absl::InvalidArgumentError(
        "tf_lite_text_embedder must expose required signature 'embed'.");
  }
  size_t token_ids_idx = 0;
  size_t embeddings_idx = 0;
  ABSL_RETURN_IF_ERROR(ResolveSignatureTensorIndices(
      text_embedder, kEmbedSignature,
      {{kTokenIdsInputName, {kTokenIdsInputName}, &token_ids_idx}},
      {{kEmbeddingsOutputName, {kEmbeddingsOutputName}, &embeddings_idx}}));
  LITERT_ASSIGN_OR_RETURN(std::vector<TensorBuffer> inputs,
                          text_embedder.CreateInputBuffers(kEmbedSignature));
  LITERT_ASSIGN_OR_RETURN(std::vector<TensorBuffer> outputs,
                          text_embedder.CreateOutputBuffers(kEmbedSignature));
  if (inputs.size() != 1 || outputs.size() != 1) {
    return absl::InvalidArgumentError(
        "tf_lite_text_embedder signature 'embed' must have 1 input and 1 "
        "output.");
  }
  const std::array<int32_t, 2> expected_in_dims = {1, 1};
  const std::array<int32_t, 3> expected_out_dims = {1, 1,
                                                    config.llm_hidden_size};
  ABSL_RETURN_IF_ERROR(
      ValidateBufferTypeAndShape(inputs[token_ids_idx], kTokenIdsInputName,
                                 ElementType::Int32, expected_in_dims));
  return ValidateBufferTypeAndShape(outputs[embeddings_idx],
                                    kEmbeddingsOutputName, ElementType::Float32,
                                    expected_out_dims);
}

absl::StatusOr<DelayedStreamsDecoderStage::DecoderStepBuffers>
DelayedStreamsDecoderStage::AllocateDecoderStepBuffers(
    const VoxtralRealtimeModelConfig& config) {
  const int prefill_tokens = config.prefill_tokens();
  const int hidden_dim = config.llm_hidden_size;
  if (prefill_tokens <= 0 || hidden_dim <= 0) {
    return absl::InvalidArgumentError(
        "prefill_tokens and llm_hidden_size must be positive.");
  }
  ABSL_ASSIGN_OR_RETURN(
      const int64_t prefill_elems,
      CheckedProductAtMost({prefill_tokens, hidden_dim},
                           kMaxFloatBufferElements,
                           "prefill_tokens * llm_hidden_size"));
  const size_t prefill_bytes =
      static_cast<size_t>(prefill_elems) * sizeof(float);

  LITERT_ASSIGN_OR_RETURN(
      TensorBuffer prefill_embeds,
      TensorBuffer::CreateManagedHostMemory(
          RankedTensorType(ElementType::Float32,
                           Layout(Dimensions({1, prefill_tokens, hidden_dim}))),
          prefill_bytes));
  LITERT_ASSIGN_OR_RETURN(TensorBuffer neg_one_token,
                          support::CreateTensorBuffer<int32_t>({1, 1}));
  const int32_t neg_one = -1;
  ABSL_RETURN_IF_ERROR(
      WriteIntTensorBuffer(neg_one_token, absl::MakeConstSpan(&neg_one, 1)));
  LITERT_ASSIGN_OR_RETURN(
      TensorBuffer step_embed,
      support::CreateTensorBuffer<float>({1, 1, hidden_dim}));

  return DecoderStepBuffers{
      .prefill_embeds = std::move(prefill_embeds),
      .neg_one_token = std::move(neg_one_token),
      .step_embed = std::move(step_embed),
  };
}

absl::StatusOr<std::unique_ptr<DelayedStreamsDecoderStage>>
DelayedStreamsDecoderStage::Create(
    const VoxtralRealtimeModelConfig& config,
    Stage<VoxtralAudioToken>* absl_nonnull upstream,
    CompiledModel* absl_nonnull text_embedder,
    std::shared_ptr<LiteRtLmRunner> absl_nonnull llm_runner,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer) {
  if (upstream == nullptr) {
    return absl::InvalidArgumentError("upstream stage must not be null.");
  }
  if (text_embedder == nullptr) {
    return absl::InvalidArgumentError("text_embedder must not be null.");
  }
  if (llm_runner == nullptr) {
    return absl::InvalidArgumentError("llm_runner must not be null.");
  }
  if (tokenizer == nullptr) {
    return absl::InvalidArgumentError("tokenizer must not be null.");
  }
  ABSL_RETURN_IF_ERROR(ValidateVoxtralRealtimeModelConfig(config));
  ABSL_RETURN_IF_ERROR(ValidateTextEmbedder(config, *text_embedder));
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<LiteRtTokenEmbedder> token_embedder,
                        LiteRtTokenEmbedder::Create(
                            std::make_shared<LiteRtRunnerImpl>(text_embedder),
                            LiteRtTokenEmbedder::Options{
                                .hidden_size = config.llm_hidden_size,
                                .vocab_size = config.llm_vocab_size,
                                .signature_name = kEmbedSignature,
                                .thread_safe = false,
                            }));
  ABSL_ASSIGN_OR_RETURN(DecoderStepBuffers step_buffers,
                        AllocateDecoderStepBuffers(config));

  return absl::WrapUnique(new DelayedStreamsDecoderStage(
      config, upstream, std::move(token_embedder), std::move(step_buffers),
      std::move(llm_runner), std::move(tokenizer)));
}

DelayedStreamsDecoderStage::DelayedStreamsDecoderStage(
    const VoxtralRealtimeModelConfig& config,
    Stage<VoxtralAudioToken>* absl_nonnull upstream,
    std::shared_ptr<LiteRtTokenEmbedder> absl_nonnull token_embedder,
    DecoderStepBuffers step_buffers,
    std::shared_ptr<LiteRtLmRunner> absl_nonnull llm_runner,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer)
    : config_(config),
      upstream_(upstream),
      token_embedder_(std::move(token_embedder)),
      step_buffers_(std::move(step_buffers)),
      llm_runner_(std::move(llm_runner)),
      tokenizer_(std::move(tokenizer)),
      detokenizer_(tokenizer_.get(), /*output_heads=*/1),
      prefill_audio_embeds_(static_cast<size_t>(config.prefill_tokens()) *
                                static_cast<size_t>(config.llm_hidden_size),
                            0.0f),
      prefill_summed_embeds_(static_cast<size_t>(config.prefill_tokens()) *
                                 static_cast<size_t>(config.llm_hidden_size),
                             0.0f),
      tmp_step_summed_(static_cast<size_t>(config.llm_hidden_size), 0.0f),
      prev_token_id_(config.streaming_pad_token_id) {}

void DelayedStreamsDecoderStage::ResetInternal() {
  if (absl::Status s = llm_runner_->Reset(); !s.ok()) {
    ABSL_LOG(ERROR) << "Failed to reset LLM backbone runner: " << s;
  }
  detokenizer_.Reset();
  absl::c_fill(prefill_audio_embeds_, 0.0f);
  buffered_prefill_tokens_ = 0;
  prefill_completed_ = false;
  eos_reached_ = false;
  utterance_flushed_ = false;
  prev_token_id_ = config_.streaming_pad_token_id;
  kv_tokens_used_ = 0;
  word_emitter_.Reset();
}

bool DelayedStreamsDecoderStage::NeedScheduleInternal() const {
  return upstream_->HasOutput();
}

absl::StatusOr<int32_t> DelayedStreamsDecoderStage::ArgmaxFromLogits(
    TensorBuffer& logits_buf) const {
  LITERT_ASSIGN_OR_RETURN(RankedTensorType tensor_type,
                          logits_buf.TensorType());
  if (tensor_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(
        "Expected Float32 logits TensorBuffer from LiteRtLmRunner::Decode.");
  }
  LITERT_ASSIGN_OR_RETURN(size_t num_elems, tensor_type.Layout().NumElements());
  const size_t vocab_size = static_cast<size_t>(config_.llm_vocab_size);
  if (num_elems < vocab_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("Logits buffer has ", num_elems,
                     " elements, fewer than llm_vocab_size=", vocab_size, "."));
  }
  std::vector<float> logits(num_elems);
  LITERT_RETURN_IF_ERROR(logits_buf.Read<float>(absl::MakeSpan(logits)));
  return static_cast<int32_t>(any2any::Any2AnySampler::SelectGreedy(
      absl::MakeConstSpan(logits).first(vocab_size)));
}

void DelayedStreamsDecoderStage::EmitReadyTextChunks(bool flush_remainder) {
  for (std::string& word : word_emitter_.PopReadyWords(flush_remainder)) {
    PushOutput(TextOutput{.confirmed_text = std::move(word)});
  }
}

absl::Status DelayedStreamsDecoderStage::FinishUtterance() {
  if (utterance_flushed_) {
    return absl::OkStatus();
  }
  utterance_flushed_ = true;
  ABSL_ASSIGN_OR_RETURN(std::vector<support::DetokenizedStep> flushed,
                        detokenizer_.Flush());
  if (!flushed.empty() && !flushed[0].text.empty()) {
    word_emitter_.Append(flushed[0].text);
  }
  EmitReadyTextChunks(/*flush_remainder=*/true);
  return absl::OkStatus();
}

absl::Status DelayedStreamsDecoderStage::HandlePredictedToken(
    int32_t token_id, bool stream_finished) {
  if (token_id == config_.eos_token_id) {
    if (!stream_finished) {
      ABSL_LOG(WARNING)
          << "Voxtral-Mini-4B-Realtime emitted early EOS before stream end; "
          << "dropping remaining audio.";
    }
    eos_reached_ = true;
    return FinishUtterance();
  }
  // Filter all Tekken control/special tokens (matching upstream
  // `skip_special_tokens=True` for ids `< num_special_tokens`, including
  // `<s>`, `[STREAMING_PAD]`, and `[STREAMING_WORD]`).
  const bool is_special_or_control =
      token_id < config_.num_special_tokens ||
      token_id == config_.streaming_pad_token_id ||
      token_id == config_.bos_token_id;
  if (!is_special_or_control) {
    ABSL_ASSIGN_OR_RETURN(
        std::vector<support::DetokenizedStep> steps,
        detokenizer_.ProcessStep({{static_cast<int>(token_id)}}));
    if (!steps.empty() && !steps[0].text.empty()) {
      word_emitter_.Append(steps[0].text);
      EmitReadyTextChunks(/*flush_remainder=*/false);
    }
  }
  if (stream_finished) {
    return FinishUtterance();
  }
  return absl::OkStatus();
}

absl::Status DelayedStreamsDecoderStage::RunPrefillAndInitialDecode(
    bool stream_finished) {
  const size_t prefill_tokens = static_cast<size_t>(config_.prefill_tokens());
  const size_t hidden_dim = static_cast<size_t>(config_.llm_hidden_size);

  ABSL_ASSIGN_OR_RETURN(
      const std::vector<float> bos_and_pad,
      token_embedder_->EmbedTokens(
          {config_.bos_token_id, config_.streaming_pad_token_id}));
  const float* bos_row = bos_and_pad.data();
  const float* pad_row = bos_and_pad.data() + hidden_dim;

  for (size_t t = 0; t < prefill_tokens; ++t) {
    const float* audio_row = prefill_audio_embeds_.data() + t * hidden_dim;
    const float* text_row = (t == 0) ? bos_row : pad_row;
    float* dst_row = prefill_summed_embeds_.data() + t * hidden_dim;
    for (size_t d = 0; d < hidden_dim; ++d) {
      dst_row[d] = audio_row[d] + text_row[d];
    }
  }

  ABSL_RETURN_IF_ERROR(WriteFloatVector(
      step_buffers_.prefill_embeds, prefill_summed_embeds_, "prefill_embeds"));
  ABSL_ASSIGN_OR_RETURN(
      lm::ExecutorInputs prefill_inputs,
      CreateExecutorInputsWithAudio(step_buffers_.prefill_embeds));
  ABSL_RETURN_IF_ERROR(llm_runner_->Prefill(prefill_inputs));

  ABSL_ASSIGN_OR_RETURN(
      lm::ExecutorInputs initial_decode_inputs,
      CreateExecutorInputsWithText(step_buffers_.neg_one_token));
  ABSL_ASSIGN_OR_RETURN(TensorBuffer logits_buf,
                        llm_runner_->Decode(initial_decode_inputs));
  ABSL_ASSIGN_OR_RETURN(int32_t token_id, ArgmaxFromLogits(logits_buf));

  prefill_completed_ = true;
  prev_token_id_ = token_id;
  kv_tokens_used_ = config_.prefill_tokens();
  return HandlePredictedToken(token_id, stream_finished);
}

absl::Status DelayedStreamsDecoderStage::RunSingleDecodeStep(
    absl::Span<const float> audio_embedding, bool stream_finished) {
  if (eos_reached_) {
    if (stream_finished) {
      return FinishUtterance();
    }
    return absl::OkStatus();
  }
  if (config_.max_cache_length > 0 &&
      kv_tokens_used_ >= config_.max_cache_length) {
    ABSL_LOG(WARNING) << "Voxtral-Mini-4B-Realtime reached max_cache_length ("
                      << config_.max_cache_length
                      << ") before EOS; truncating utterance.";
    eos_reached_ = true;
    return FinishUtterance();
  }

  const size_t hidden_dim = static_cast<size_t>(config_.llm_hidden_size);
  ABSL_ASSIGN_OR_RETURN(const std::vector<float> text_embed,
                        token_embedder_->EmbedTokens({prev_token_id_}));
  for (size_t d = 0; d < hidden_dim; ++d) {
    tmp_step_summed_[d] = audio_embedding[d] + text_embed[d];
  }

  ABSL_RETURN_IF_ERROR(WriteFloatVector(step_buffers_.step_embed,
                                        tmp_step_summed_, "step_embed"));
  ABSL_ASSIGN_OR_RETURN(
      lm::ExecutorInputs step_inputs,
      CreateExecutorInputsWithAudio(step_buffers_.step_embed));
  ABSL_ASSIGN_OR_RETURN(TensorBuffer logits_buf,
                        llm_runner_->Decode(step_inputs));
  ABSL_ASSIGN_OR_RETURN(int32_t token_id, ArgmaxFromLogits(logits_buf));

  prev_token_id_ = token_id;
  ++kv_tokens_used_;
  return HandlePredictedToken(token_id, stream_finished);
}

absl::Status DelayedStreamsDecoderStage::ConsumeAudioToken(
    const VoxtralAudioToken& audio_token) {
  const size_t hidden_dim = static_cast<size_t>(config_.llm_hidden_size);
  if (audio_token.embedding.size() != hidden_dim) {
    return absl::InvalidArgumentError(absl::StrCat(
        "VoxtralAudioToken has embedding size ", audio_token.embedding.size(),
        ", expected ", hidden_dim, "."));
  }

  if (!prefill_completed_) {
    if (buffered_prefill_tokens_ < 0 ||
        buffered_prefill_tokens_ >= config_.prefill_tokens()) {
      return absl::FailedPreconditionError(
          "Prefill audio buffer is already full while prefill has not "
          "completed; call Reset() before consuming additional audio tokens.");
    }
    const size_t offset =
        static_cast<size_t>(buffered_prefill_tokens_) * hidden_dim;
    if (offset > prefill_audio_embeds_.size() ||
        prefill_audio_embeds_.size() - offset < hidden_dim) {
      return absl::InternalError(
          "Prefill audio buffer capacity exceeded for buffered token index.");
    }
    float* dst = prefill_audio_embeds_.data() + offset;
    absl::c_copy(audio_token.embedding, dst);
    ++buffered_prefill_tokens_;
    if (buffered_prefill_tokens_ == config_.prefill_tokens()) {
      ABSL_RETURN_IF_ERROR(RunPrefillAndInitialDecode(audio_token.is_last));
    }
  } else {
    ABSL_RETURN_IF_ERROR(
        RunSingleDecodeStep(audio_token.embedding, audio_token.is_last));
  }

  if (audio_token.is_last && prefill_completed_) {
    ABSL_RETURN_IF_ERROR(FinishUtterance());
  }
  return absl::OkStatus();
}

absl::Status DelayedStreamsDecoderStage::ScheduleInternal() {
  SetState(State::kRunning);
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };

  if (!upstream_->HasOutput()) {
    return absl::NotFoundError(
        "No audio token ready for delayed-streams decoder.");
  }
  while (upstream_->HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(VoxtralAudioToken audio_token,
                          upstream_->GetOutput());
    ABSL_RETURN_IF_ERROR(ConsumeAudioToken(audio_token));
  }
  return absl::OkStatus();
}

absl::Status DelayedStreamsDecoderStage::FlushInternal() {
  while (upstream_->HasOutput()) {
    ABSL_ASSIGN_OR_RETURN(VoxtralAudioToken audio_token,
                          upstream_->GetOutput());
    ABSL_RETURN_IF_ERROR(ConsumeAudioToken(audio_token));
  }
  if (!prefill_completed_ &&
      buffered_prefill_tokens_ >= config_.prefill_tokens()) {
    return absl::FailedPreconditionError(
        "Prefill did not complete after filling the prefill audio buffer; "
        "call Reset() before flushing.");
  }
  if (prefill_completed_ && !utterance_flushed_) {
    ABSL_RETURN_IF_ERROR(FinishUtterance());
  }
  return absl::OkStatus();
}

}  // namespace litert::omni::speech2text
