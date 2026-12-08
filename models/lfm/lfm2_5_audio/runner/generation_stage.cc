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

#include "models/lfm/lfm2_5_audio/runner/generation_stage.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "models/lfm/lfm2_5_audio/runner/io_types.h"
#include "models/lfm/lfm2_5_audio/runner/lfm2_audio_model_config.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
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
#include "omni/utils/tensor_utils.h"
#include "omni/utils/token_embedder_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/convert_tensor_buffer.h"

namespace litert::omni::any2any {
namespace {

struct DecodeStepOutput {
  std::vector<float> logits;
  std::vector<float> hidden_state;
};

absl::StatusOr<DecodeStepOutput> ExtractDecodeStepOutput(
    TensorBuffer& decode_buf, int vocab_size, int hidden_dim,
    bool require_hidden_state) {
  ABSL_ASSIGN_OR_RETURN(std::vector<float> raw_out,
                        ReadFloatVector(decode_buf, "LiteRtLmRunner::Decode"));
  if (raw_out.empty()) {
    return absl::InternalError("LLM Decode returned an empty TensorBuffer.");
  }
  DecodeStepOutput step_out;
  const int raw_len = static_cast<int>(raw_out.size());
  if (raw_len == vocab_size + hidden_dim) {
    step_out.hidden_state.assign(raw_out.begin() + vocab_size, raw_out.end());
    raw_out.resize(vocab_size);
  } else if (raw_len == vocab_size) {
    if (require_hidden_state) {
      return absl::FailedPreconditionError(
          "LFM2 Decode output contains only vocabulary logits without "
          "last_hidden_state required for Depthformer audio generation.");
    }
    step_out.hidden_state.assign(hidden_dim, 0.0f);
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("LFM2 Decode output size (", raw_len,
                     ") does not match llm_vocab_size (", vocab_size,
                     ") or llm_vocab_size + llm_hidden_size (",
                     vocab_size + hidden_dim, ")."));
  }
  step_out.logits = std::move(raw_out);
  return step_out;
}

absl::Status ValidateTtsProjectorRunner(LiteRtRunner* absl_nullable runner,
                                        const Lfm2AudioModelConfig& config,
                                        std::vector<TensorBuffer>& inputs,
                                        std::vector<TensorBuffer>& outputs) {
  if (runner == nullptr) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(inputs,
                        runner->CreateInputBuffers(/*signature_name=*/""));
  ABSL_ASSIGN_OR_RETURN(outputs,
                        runner->CreateOutputBuffers(/*signature_name=*/""));
  if (inputs.size() != 2 || outputs.size() != 2) {
    return absl::InvalidArgumentError(
        "Lfm2AudioGenerationStage tts_projector_runner must have 2 input "
        "buffers (llm_hidden, audio_codes) and 2 output buffers "
        "(depthformer_in, audio_emb).");
  }
  ABSL_ASSIGN_OR_RETURN(
      const int64_t df_in_elements,
      CheckedProductAtMost({config.tts_num_codebooks, config.tts_hidden_size},
                           kMaxFloatBufferElements,
                           "Lfm2AudioGenerationStage depthformer_in"));
  ABSL_RETURN_IF_ERROR(
      ValidateTensorBuffer(inputs[0], ElementType::Float32,
                           static_cast<size_t>(config.llm_hidden_size),
                           "tts_projector input[0] (llm_hidden)"));
  ABSL_RETURN_IF_ERROR(
      ValidateTensorBuffer(inputs[1], ElementType::Int32,
                           static_cast<size_t>(config.tts_num_codebooks),
                           "tts_projector input[1] (audio_codes)"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      outputs[0], ElementType::Float32, static_cast<size_t>(df_in_elements),
      "tts_projector output[0] (depthformer_in)"));
  return ValidateTensorBuffer(outputs[1], ElementType::Float32,
                              static_cast<size_t>(config.llm_hidden_size),
                              "tts_projector output[1] (audio_emb)");
}

absl::Status ValidateTtsDecoderRunner(LiteRtRunner* absl_nullable runner,
                                      const Lfm2AudioModelConfig& config,
                                      std::vector<TensorBuffer>& inputs,
                                      std::vector<TensorBuffer>& outputs) {
  if (runner == nullptr) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(inputs,
                        runner->CreateInputBuffers(/*signature_name=*/""));
  ABSL_ASSIGN_OR_RETURN(outputs,
                        runner->CreateOutputBuffers(/*signature_name=*/""));
  if (inputs.size() != 4 || outputs.size() != 2) {
    return absl::InvalidArgumentError(
        "Lfm2AudioGenerationStage tts_decoder_runner must have 4 input "
        "buffers (cond_emb, prev_audio_code, step_idx, kv_cache) and 2 "
        "output buffers (logits, new_kv_cache).");
  }
  ABSL_RETURN_IF_ERROR(
      ValidateTensorBuffer(inputs[0], ElementType::Float32,
                           static_cast<size_t>(config.tts_hidden_size),
                           "tts_decoder input[0] (cond_emb)"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(
      inputs[1], ElementType::Int32, /*expected_elements=*/1,
      "tts_decoder input[1] (prev_audio_code)"));
  ABSL_RETURN_IF_ERROR(ValidateTensorBuffer(inputs[2], ElementType::Int32,
                                            /*expected_elements=*/1,
                                            "tts_decoder input[2] (step_idx)"));
  ABSL_RETURN_IF_ERROR(
      ValidateTensorBuffer(outputs[0], ElementType::Float32,
                           static_cast<size_t>(config.tts_vocab_size),
                           "tts_decoder output[0] (logits)"));
  LITERT_ASSIGN_OR_RETURN(RankedTensorType kv_in_type, inputs[3].TensorType());
  LITERT_ASSIGN_OR_RETURN(size_t kv_in_elements,
                          kv_in_type.Layout().NumElements());
  if (kv_in_elements == 0) {
    return absl::InvalidArgumentError(
        "Lfm2AudioGenerationStage tts_decoder_runner kv_cache must be "
        "non-empty.");
  }
  ABSL_RETURN_IF_ERROR(ValidateMatchingFloatStatePair(
      inputs[3], outputs[1], kv_in_elements,
      "Lfm2AudioGenerationStage tts_decoder kv_cache"));
  if (kv_in_type.Layout().Rank() == 4) {
    const auto& kv_dims = kv_in_type.Layout().Dimensions();
    if (kv_dims[0] != 1 || kv_dims[2] < config.tts_num_codebooks) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Lfm2AudioGenerationStage tts_decoder_runner 4D kv_cache shape [",
          kv_dims[0], ", ", kv_dims[1], ", ", kv_dims[2], ", ", kv_dims[3],
          "] must have batch=1 and cache_len >= tts_num_codebooks (",
          config.tts_num_codebooks, ")."));
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateAudioVocoderRunner(LiteRtRunner* absl_nullable runner,
                                        const Lfm2AudioModelConfig& config,
                                        std::vector<TensorBuffer>& inputs,
                                        std::vector<TensorBuffer>& outputs,
                                        int& voc_chunk_frames,
                                        int& voc_codebooks_dim_index) {
  if (runner == nullptr) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(inputs,
                        runner->CreateInputBuffers(/*signature_name=*/""));
  ABSL_ASSIGN_OR_RETURN(outputs,
                        runner->CreateOutputBuffers(/*signature_name=*/""));
  if (inputs.empty() || outputs.empty()) {
    return absl::InvalidArgumentError(
        "Lfm2AudioGenerationStage audio_vocoder_runner must have at least 1 "
        "input and 1 output buffer.");
  }
  LITERT_ASSIGN_OR_RETURN(RankedTensorType voc_in_type, inputs[0].TensorType());
  if (voc_in_type.ElementType() != ElementType::Int32) {
    return absl::InvalidArgumentError(
        "Lfm2AudioGenerationStage audio_vocoder_runner input[0] must be "
        "Int32.");
  }
  const auto& dims = voc_in_type.Layout().Dimensions();
  if (dims.size() == 3) {
    if (dims[0] != 1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "audio_vocoder_runner 3D input batch dimension must be 1, got ",
          dims[0], "."));
    }
    if (dims[1] == config.tts_num_codebooks) {
      voc_codebooks_dim_index = 1;
      voc_chunk_frames = dims[2];
    } else if (dims[2] == config.tts_num_codebooks) {
      voc_codebooks_dim_index = 2;
      voc_chunk_frames = dims[1];
    } else {
      return absl::InvalidArgumentError(absl::StrCat(
          "audio_vocoder_runner 3D input shape [", dims[0], ", ", dims[1], ", ",
          dims[2], "] does not match tts_num_codebooks (",
          config.tts_num_codebooks, ")."));
    }
  } else if (dims.size() == 2) {
    voc_codebooks_dim_index = 0;
    voc_chunk_frames = dims[1];
  } else {
    return absl::InvalidArgumentError(
        "audio_vocoder_runner input must have rank 2 or 3.");
  }
  if (voc_chunk_frames <= 0) {
    return absl::InvalidArgumentError(
        "audio_vocoder_runner chunk_frames dimension must be positive.");
  }
  LITERT_ASSIGN_OR_RETURN(RankedTensorType voc_out_type,
                          outputs[0].TensorType());
  if (voc_out_type.ElementType() != ElementType::Float32) {
    return absl::InvalidArgumentError(
        "Lfm2AudioGenerationStage audio_vocoder_runner output[0] must be "
        "Float32.");
  }
  LITERT_ASSIGN_OR_RETURN(size_t voc_out_elements,
                          voc_out_type.Layout().NumElements());
  if (voc_out_elements == 0 ||
      voc_out_elements % static_cast<size_t>(voc_chunk_frames) != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "audio_vocoder_runner output element count (", voc_out_elements,
        ") must be a positive multiple of voc_chunk_frames (", voc_chunk_frames,
        ")."));
  }
  return absl::OkStatus();
}

Lfm2AudioGenerationMode ResolveEffectiveMode(
    const Lfm2AudioModelConfig& config, Lfm2AudioGenerationMode prompt_mode) {
  if (config.generation_mode != Lfm2AudioGenerationMode::kAuto) {
    return config.generation_mode;
  }
  if (prompt_mode != Lfm2AudioGenerationMode::kAuto) {
    return prompt_mode;
  }
  return absl::StrContainsIgnoreCase(config.system_prompt, "interleaved")
             ? Lfm2AudioGenerationMode::kInterleaved
             : Lfm2AudioGenerationMode::kSequential;
}

int ComputeMaxDecodeSteps(const Lfm2AudioModelConfig& config,
                          int kv_tokens_used, int turn_end_len) {
  int max_steps = std::max(1, config.max_new_tokens);
  if (config.max_kv_len <= 0) {
    return max_steps;
  }
  const int available_decode_steps =
      std::max(1, config.max_kv_len - kv_tokens_used - 1 - turn_end_len);
  if (available_decode_steps < max_steps) {
    ABSL_LOG(WARNING) << "Lfm2AudioGenerationStage capping max_new_tokens from "
                      << max_steps << " to " << available_decode_steps
                      << " to stay within max_kv_len (" << config.max_kv_len
                      << ").";
    max_steps = available_decode_steps;
  }
  return max_steps;
}

bool ShouldAppendGeneratedTextToken(int token_id, bool text_done,
                                    const Lfm2AudioModelConfig& config) {
  return !text_done && token_id != config.text_end_token_id &&
         token_id != config.pad_token_id && token_id != config.bos_token_id &&
         token_id != config.im_start_token_id &&
         token_id != config.audio_start_token_id;
}

struct GenerationLoopState {
  enum class Modality { kText, kAudioOut };
  Modality modality = Modality::kText;
  int modality_left = 1;
  bool text_done = false;
  bool audio_done = false;
  int32_t current_token = -1;
  bool has_pending_audio_emb = false;
  bool stopped_on_eos = false;
  std::vector<float> pending_audio_emb;
  std::vector<int> generated_text_token_ids;
  std::vector<std::vector<int32_t>> generated_audio_frames;
};

absl::Status PrefillPrompt(LiteRtLmRunner& llm_runner,
                           const Lfm2AudioFrontendOutput& prompt,
                           int hidden_dim, int turn_end_len, int max_kv_len,
                           int& kv_tokens_used) {
  if (prompt.prompt_len <= 0 || prompt.prompt_embeddings.empty() ||
      prompt.prompt_embeddings.size() !=
          static_cast<size_t>(prompt.prompt_len) * hidden_dim) {
    return absl::InvalidArgumentError(
        "Lfm2AudioFrontendOutput has empty or mismatched prompt_embeddings.");
  }
  if (max_kv_len > 0 &&
      kv_tokens_used + prompt.prompt_len + 1 + turn_end_len > max_kv_len) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Prompt length (", prompt.prompt_len,
                     ") plus existing session context (", kv_tokens_used,
                     ") and turn suffix (", turn_end_len,
                     ") exceeds configured max_kv_len (", max_kv_len, ")."));
  }
  LITERT_ASSIGN_OR_RETURN(
      TensorBuffer prefill_buf,
      support::CreateTensorBuffer<float>({1, prompt.prompt_len, hidden_dim}));
  ABSL_RETURN_IF_ERROR(
      WriteFloatVector(prefill_buf, prompt.prompt_embeddings,
                       "Lfm2AudioGenerationStage prefill_buf"));
  ABSL_ASSIGN_OR_RETURN(lm::ExecutorInputs prefill_inputs,
                        CreateExecutorInputsWithAudio(prefill_buf));
  ABSL_RETURN_IF_ERROR(llm_runner.Prefill(prefill_inputs));
  kv_tokens_used += prompt.prompt_len;
  return absl::OkStatus();
}

// Returns true if the decode loop should stop after this text step.
bool StepTextModality(absl::Span<const float> logits,
                      const Lfm2AudioModelConfig& config,
                      bool can_generate_audio, bool interleaved_mode,
                      Any2AnySampler& text_sampler,
                      GenerationLoopState& state) {
  const int token_id = text_sampler.Sample(logits);
  if (token_id == config.im_end_token_id ||
      (!can_generate_audio && (token_id == config.text_end_token_id ||
                               token_id == config.audio_start_token_id)) ||
      (state.text_done && state.audio_done)) {
    state.stopped_on_eos = (token_id == config.im_end_token_id);
    state.has_pending_audio_emb = false;
    state.current_token = token_id;
    return true;
  }
  if (token_id == config.text_end_token_id) {
    state.text_done = true;
  }
  if (ShouldAppendGeneratedTextToken(token_id, state.text_done, config)) {
    state.generated_text_token_ids.push_back(token_id);
  }
  state.current_token = token_id;
  state.has_pending_audio_emb = false;
  if (can_generate_audio && !state.audio_done &&
      (token_id == config.audio_start_token_id ||
       (interleaved_mode && (state.modality_left <= 0 || state.text_done)))) {
    state.modality = GenerationLoopState::Modality::kAudioOut;
    state.modality_left = std::max(1, config.interleaved_n_audio);
  }
  return false;
}

absl::StatusOr<lm::ExecutorInputs> BuildDecodeInputs(
    bool has_pending_audio_emb, absl::Span<const float> pending_audio_emb,
    int32_t current_token, TensorBuffer& audio_emb_buf,
    TensorBuffer& token_buf) {
  if (has_pending_audio_emb) {
    ABSL_RETURN_IF_ERROR(
        WriteFloatVector(audio_emb_buf, pending_audio_emb,
                         "Lfm2AudioGenerationStage decode audio_emb_buf"));
    return CreateExecutorInputsWithAudio(audio_emb_buf);
  }
  ABSL_RETURN_IF_ERROR(
      WriteIntTensorBuffer(token_buf, absl::MakeConstSpan(&current_token, 1)));
  return CreateExecutorInputsWithText(token_buf);
}

absl::Status CommitTurnEndToKvCache(
    LiteRtLmRunner& llm_runner, bool stopped_on_eos, bool has_pending_audio_emb,
    int32_t current_token, absl::Span<const float> pending_audio_emb,
    absl::Span<const int> turn_end_token_ids, TensorBuffer& token_buf,
    TensorBuffer& audio_emb_buf, int& kv_tokens_used) {
  if (!stopped_on_eos) {
    if (has_pending_audio_emb) {
      ABSL_RETURN_IF_ERROR(
          WriteFloatVector(audio_emb_buf, pending_audio_emb,
                           "Lfm2AudioGenerationStage commit audio_emb_buf"));
      ABSL_ASSIGN_OR_RETURN(lm::ExecutorInputs dec_in,
                            CreateExecutorInputsWithAudio(audio_emb_buf));
      ABSL_RETURN_IF_ERROR(llm_runner.Decode(dec_in).status());
      ++kv_tokens_used;
    } else if (current_token >= 0) {
      ABSL_RETURN_IF_ERROR(WriteIntTensorBuffer(
          token_buf, absl::MakeConstSpan(&current_token, 1)));
      ABSL_ASSIGN_OR_RETURN(lm::ExecutorInputs dec_in,
                            CreateExecutorInputsWithText(token_buf));
      ABSL_RETURN_IF_ERROR(llm_runner.Decode(dec_in).status());
      ++kv_tokens_used;
    }
  }
  for (int tok : turn_end_token_ids) {
    const int32_t tok32 = static_cast<int32_t>(tok);
    ABSL_RETURN_IF_ERROR(
        WriteIntTensorBuffer(token_buf, absl::MakeConstSpan(&tok32, 1)));
    ABSL_ASSIGN_OR_RETURN(lm::ExecutorInputs dec_in,
                          CreateExecutorInputsWithText(token_buf));
    ABSL_RETURN_IF_ERROR(llm_runner.Decode(dec_in).status());
    ++kv_tokens_used;
  }
  return absl::OkStatus();
}

absl::Status RunDepthformerCodebooks(LiteRtRunner& tts_decoder_runner,
                                     Any2AnySampler& tts_sampler,
                                     std::vector<TensorBuffer>& dec_inputs,
                                     std::vector<TensorBuffer>& dec_outputs,
                                     absl::Span<const float> depthformer_in,
                                     int codebooks, int df_dim, int df_vocab,
                                     std::vector<int32_t>& codes_out,
                                     bool& is_eo_audio) {
  const int eo_audio_code = df_vocab - 1;
  LITERT_ASSIGN_OR_RETURN(RankedTensorType kv_type, dec_inputs[3].TensorType());
  LITERT_ASSIGN_OR_RETURN(size_t kv_elements, kv_type.Layout().NumElements());
  std::vector<float> kv_cache(kv_elements, 0.0f);
  std::vector<float> logits(df_vocab, 0.0f);

  int32_t prev_code = 0;
  for (int k = 0; k < codebooks; ++k) {
    absl::Span<const float> cond_k(
        depthformer_in.data() + static_cast<size_t>(k) * df_dim, df_dim);
    const int32_t step_idx = static_cast<int32_t>(k);

    LITERT_RETURN_IF_ERROR(dec_inputs[0].Write<float>(cond_k));
    LITERT_RETURN_IF_ERROR(
        dec_inputs[1].Write<int32_t>(absl::MakeConstSpan(&prev_code, 1)));
    LITERT_RETURN_IF_ERROR(
        dec_inputs[2].Write<int32_t>(absl::MakeConstSpan(&step_idx, 1)));
    LITERT_RETURN_IF_ERROR(
        dec_inputs[3].Write<float>(absl::MakeConstSpan(kv_cache)));

    ABSL_RETURN_IF_ERROR(
        tts_decoder_runner.Run(/*signature_name=*/"", dec_inputs, dec_outputs));
    LITERT_RETURN_IF_ERROR(dec_outputs[0].Read<float>(absl::MakeSpan(logits)));
    LITERT_RETURN_IF_ERROR(
        dec_outputs[1].Read<float>(absl::MakeSpan(kv_cache)));

    if (k > 0 && eo_audio_code >= 0 &&
        static_cast<size_t>(eo_audio_code) < logits.size()) {
      // Runtime safeguard: only codebook 0 may emit `EOAudio`, because
      // `LFM2AudioDetokenizer` only embeds codec tokens in `[0, detok_vocab)`.
      logits[eo_audio_code] = -std::numeric_limits<float>::infinity();
    }

    const int sampled_code = tts_sampler.Sample(logits);
    if (k == 0 && sampled_code == eo_audio_code) {
      codes_out.assign(codebooks, eo_audio_code);
      is_eo_audio = true;
      return absl::OkStatus();
    }
    codes_out[k] = static_cast<int32_t>(sampled_code);
    prev_code = static_cast<int32_t>(sampled_code);
  }
  return absl::OkStatus();
}

absl::Status ValidateVocoderAudioFrames(
    const std::vector<std::vector<int32_t>>& audio_frames, int codebooks,
    int detok_vocab) {
  for (size_t f = 0; f < audio_frames.size(); ++f) {
    if (static_cast<int>(audio_frames[f].size()) != codebooks) {
      return absl::InvalidArgumentError(
          "Audio frame codebook count mismatch in SynthesizeWaveform.");
    }
    for (int k = 0; k < codebooks; ++k) {
      const int32_t code = audio_frames[f][k];
      if (code < 0 || code >= detok_vocab) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Audio code (", code, ") at frame ", f, ", codebook ", k,
            " is out of detokenizer vocabulary range [0, ", detok_vocab, ")."));
      }
    }
  }
  return absl::OkStatus();
}

void FillVocoderChunkInput(
    const std::vector<std::vector<int32_t>>& audio_frames, int win_start,
    int valid, int chunk_frames, int codebooks, int codebooks_dim_index,
    std::vector<int32_t>& chunk_in) {
  // Fill with `-1` so `Lfm2AudioDetokenizerModule` masks out any right-padded
  // slots `t >= valid` in `ISTFT`.
  absl::c_fill(chunk_in, -1);
  if (codebooks_dim_index == 1) {
    for (int t = 0; t < valid; ++t) {
      for (int k = 0; k < codebooks; ++k) {
        chunk_in[static_cast<size_t>(k) * chunk_frames + t] =
            audio_frames[win_start + t][k];
      }
    }
  } else if (codebooks_dim_index == 2) {
    for (int t = 0; t < valid; ++t) {
      for (int k = 0; k < codebooks; ++k) {
        chunk_in[static_cast<size_t>(t) * codebooks + k] =
            audio_frames[win_start + t][k];
      }
    }
  } else {
    for (int t = 0; t < valid; ++t) {
      chunk_in[t] = audio_frames[win_start + t][0];
    }
  }
}

template <typename RunWindowFn>
absl::Status SynthesizeChunkedWaveform(RunWindowFn& run_vocoder_window,
                                       int total_frames, int chunk_frames,
                                       size_t out_elements,
                                       size_t samples_per_frame,
                                       const std::vector<float>& chunk_out,
                                       std::vector<float>& waveform) {
  const int min_full_ctx_chunk_frames =
      lfm2_audio::kDetokenizerLeftContextFrames +
      lfm2_audio::kDetokenizerRightContextFrames + 1;
  const int left_ctx = (chunk_frames >= min_full_ctx_chunk_frames)
                           ? lfm2_audio::kDetokenizerLeftContextFrames
                           : ((chunk_frames >= 6) ? (chunk_frames / 2 - 1) : 0);
  const int right_ctx =
      (left_ctx > 0) ? lfm2_audio::kDetokenizerRightContextFrames : 0;
  if (chunk_frames < min_full_ctx_chunk_frames) {
    ABSL_LOG(WARNING) << "Lfm2AudioGenerationStage vocoder chunk_frames ("
                      << chunk_frames
                      << ") is smaller than the full causal receptive field ("
                      << min_full_ctx_chunk_frames
                      << " frames); falling back to left_ctx=" << left_ctx
                      << ", right_ctx=" << right_ctx
                      << ", which may introduce chunk-boundary artifacts.";
  }

  auto append_sample_slice = [&](int start_frame, int end_frame) {
    const size_t start_sample = std::min(
        out_elements, static_cast<size_t>(start_frame) * samples_per_frame);
    const size_t end_sample = std::min(
        out_elements, static_cast<size_t>(end_frame) * samples_per_frame);
    waveform.insert(waveform.end(), chunk_out.begin() + start_sample,
                    chunk_out.begin() + end_sample);
  };

  if (left_ctx == 0) {
    for (int start = 0; start < total_frames; start += chunk_frames) {
      const int valid = std::min(chunk_frames, total_frames - start);
      ABSL_RETURN_IF_ERROR(run_vocoder_window(start, valid));
      append_sample_slice(0, valid);
    }
    return absl::OkStatus();
  }

  ABSL_RETURN_IF_ERROR(run_vocoder_window(/*win_start=*/0, chunk_frames));
  int emit_cursor = chunk_frames - right_ctx;
  append_sample_slice(0, emit_cursor);

  while (emit_cursor < total_frames) {
    const int remaining = total_frames - emit_cursor;
    if (remaining <= chunk_frames - left_ctx) {
      const int win_start = total_frames - chunk_frames;
      const int left_discard = emit_cursor - win_start;
      ABSL_RETURN_IF_ERROR(run_vocoder_window(win_start, chunk_frames));
      append_sample_slice(left_discard, chunk_frames);
      emit_cursor = total_frames;
    } else {
      const int win_start = emit_cursor - left_ctx;
      ABSL_RETURN_IF_ERROR(run_vocoder_window(win_start, chunk_frames));
      append_sample_slice(left_ctx, chunk_frames - right_ctx);
      emit_cursor += chunk_frames - left_ctx - right_ctx;
    }
  }
  return absl::OkStatus();
}

}  // namespace

Lfm2AudioGenerationStage::Lfm2AudioGenerationStage(
    Stage<Lfm2AudioFrontendOutput>* absl_nonnull frontend,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<LiteRtLmRunner> absl_nonnull llm_runner,
    std::unique_ptr<LiteRtRunner> absl_nullable tts_projector_runner,
    std::vector<TensorBuffer> proj_input_buffers,
    std::vector<TensorBuffer> proj_output_buffers,
    std::unique_ptr<LiteRtRunner> absl_nullable tts_decoder_runner,
    std::vector<TensorBuffer> dec_input_buffers,
    std::vector<TensorBuffer> dec_output_buffers,
    std::unique_ptr<LiteRtRunner> absl_nullable audio_vocoder_runner,
    std::vector<TensorBuffer> voc_input_buffers,
    std::vector<TensorBuffer> voc_output_buffers, int voc_chunk_frames,
    int voc_codebooks_dim_index, const Lfm2AudioModelConfig& config)
    : frontend_(*frontend),
      config_(config),
      hidden_dim_(config_.llm_hidden_size),
      tokenizer_(std::move(tokenizer)),
      llm_runner_(std::move(llm_runner)),
      tts_projector_runner_(std::move(tts_projector_runner)),
      proj_input_buffers_(std::move(proj_input_buffers)),
      proj_output_buffers_(std::move(proj_output_buffers)),
      tts_decoder_runner_(std::move(tts_decoder_runner)),
      dec_input_buffers_(std::move(dec_input_buffers)),
      dec_output_buffers_(std::move(dec_output_buffers)),
      audio_vocoder_runner_(std::move(audio_vocoder_runner)),
      voc_input_buffers_(std::move(voc_input_buffers)),
      voc_output_buffers_(std::move(voc_output_buffers)),
      voc_chunk_frames_(voc_chunk_frames),
      voc_codebooks_dim_index_(voc_codebooks_dim_index),
      text_sampler_(Any2AnySampler::Options{
          .do_sample = config_.do_sample,
          .temperature = config_.temperature,
          .top_k = config_.top_k,
          .top_p = config_.top_p,
          .seed = config_.seed,
      }),
      tts_sampler_(Any2AnySampler::Options{
          .do_sample = config_.tts_temperature > 0.0f,
          .temperature = config_.tts_temperature,
          .top_k = config_.tts_top_k,
          .top_p = config_.tts_top_p,
          .seed = config_.seed,
      }) {}

Lfm2AudioGenerationStage::~Lfm2AudioGenerationStage() = default;

absl::StatusOr<std::unique_ptr<Lfm2AudioGenerationStage>>
Lfm2AudioGenerationStage::Create(
    Stage<Lfm2AudioFrontendOutput>* absl_nonnull frontend,
    std::shared_ptr<support::Tokenizer> absl_nonnull tokenizer,
    std::shared_ptr<LiteRtLmRunner> absl_nonnull llm_runner,
    std::unique_ptr<LiteRtRunner> absl_nullable tts_projector_runner,
    std::unique_ptr<LiteRtRunner> absl_nullable tts_decoder_runner,
    std::unique_ptr<LiteRtRunner> absl_nullable audio_vocoder_runner,
    const Lfm2AudioModelConfig& config) {
  if (config.llm_hidden_size <= 0 || config.llm_vocab_size <= 0 ||
      config.tts_hidden_size <= 0 || config.tts_vocab_size <= 1 ||
      config.tts_num_codebooks <= 0) {
    return absl::InvalidArgumentError(
        "Lfm2AudioGenerationStage config dimensions must be positive (and "
        "tts_vocab_size >= 2).");
  }

  std::vector<TensorBuffer> proj_inputs;
  std::vector<TensorBuffer> proj_outputs;
  ABSL_RETURN_IF_ERROR(ValidateTtsProjectorRunner(
      tts_projector_runner.get(), config, proj_inputs, proj_outputs));

  std::vector<TensorBuffer> dec_inputs;
  std::vector<TensorBuffer> dec_outputs;
  ABSL_RETURN_IF_ERROR(ValidateTtsDecoderRunner(
      tts_decoder_runner.get(), config, dec_inputs, dec_outputs));

  std::vector<TensorBuffer> voc_inputs;
  std::vector<TensorBuffer> voc_outputs;
  int voc_chunk_frames = std::max(1, config.vocoder_chunk_frames);
  int voc_codebooks_dim_index = 1;
  ABSL_RETURN_IF_ERROR(ValidateAudioVocoderRunner(
      audio_vocoder_runner.get(), config, voc_inputs, voc_outputs,
      voc_chunk_frames, voc_codebooks_dim_index));

  auto stage = absl::WrapUnique(new Lfm2AudioGenerationStage(
      frontend, std::move(tokenizer), std::move(llm_runner),
      std::move(tts_projector_runner), std::move(proj_inputs),
      std::move(proj_outputs), std::move(tts_decoder_runner),
      std::move(dec_inputs), std::move(dec_outputs),
      std::move(audio_vocoder_runner), std::move(voc_inputs),
      std::move(voc_outputs), voc_chunk_frames, voc_codebooks_dim_index,
      config));

  stage->turn_end_token_ids_.push_back(ResolveSpecialTokenId(
      *stage->tokenizer_, lfm2_audio::kImEndToken, config.im_end_token_id));
  if (auto nl_ids = stage->tokenizer_->TextToTokenIds("\n");
      nl_ids.ok() && !nl_ids->empty()) {
    stage->turn_end_token_ids_.insert(stage->turn_end_token_ids_.end(),
                                      nl_ids->begin(), nl_ids->end());
  }
  return stage;
}

bool Lfm2AudioGenerationStage::NeedScheduleInternal() const {
  return frontend_.HasOutput();
}

absl::Status Lfm2AudioGenerationStage::ScheduleInternal() {
  absl::Cleanup cleanup = [this] { SetState(State::kIdle); };
  ABSL_ASSIGN_OR_RETURN(Lfm2AudioFrontendOutput prompt, frontend_.GetOutput());

  const int turn_end_len = static_cast<int>(turn_end_token_ids_.size());
  ABSL_RETURN_IF_ERROR(PrefillPrompt(*llm_runner_, prompt, hidden_dim_,
                                     turn_end_len, config_.max_kv_len,
                                     kv_tokens_used_));

  const bool can_generate_audio = prompt.generate_audio &&
                                  tts_projector_runner_ != nullptr &&
                                  tts_decoder_runner_ != nullptr;
  resolved_session_mode_ =
      ResolveEffectiveMode(config_, prompt.generation_mode);
  const bool interleaved_mode =
      can_generate_audio &&
      (resolved_session_mode_ == Lfm2AudioGenerationMode::kInterleaved) &&
      config_.interleaved_n_text > 0 && config_.interleaved_n_audio > 0;

  GenerationLoopState state;
  state.modality_left = std::max(1, config_.interleaved_n_text);
  state.pending_audio_emb.assign(hidden_dim_, 0.0f);

  LITERT_ASSIGN_OR_RETURN(TensorBuffer token_buf,
                          support::CreateTensorBuffer<int32_t>({1, 1}));
  LITERT_ASSIGN_OR_RETURN(
      TensorBuffer audio_emb_buf,
      support::CreateTensorBuffer<float>({1, 1, hidden_dim_}));

  const int max_steps =
      ComputeMaxDecodeSteps(config_, kv_tokens_used_, turn_end_len);
  const int max_audio_frames = std::max(1, config_.max_tts_tokens);

  for (int step = 0; step < max_steps; ++step) {
    --state.modality_left;
    ABSL_ASSIGN_OR_RETURN(
        lm::ExecutorInputs decode_inputs,
        BuildDecodeInputs(state.has_pending_audio_emb, state.pending_audio_emb,
                          state.current_token, audio_emb_buf, token_buf));
    ABSL_ASSIGN_OR_RETURN(TensorBuffer decode_buf,
                          llm_runner_->Decode(decode_inputs));
    ++kv_tokens_used_;
    ABSL_ASSIGN_OR_RETURN(
        DecodeStepOutput step_out,
        ExtractDecodeStepOutput(decode_buf, config_.llm_vocab_size, hidden_dim_,
                                /*require_hidden_state=*/can_generate_audio));

    if (state.modality == GenerationLoopState::Modality::kText) {
      if (StepTextModality(step_out.logits, config_, can_generate_audio,
                           interleaved_mode, text_sampler_, state)) {
        break;
      }
      continue;
    }

    const bool force_eo_audio =
        static_cast<int>(state.generated_audio_frames.size()) >=
        max_audio_frames;
    if (force_eo_audio) {
      ABSL_LOG(WARNING) << "Lfm2AudioGenerationStage reached max_tts_tokens ("
                        << max_audio_frames
                        << " audio frames); forcing EOAudio.";
    }
    ABSL_ASSIGN_OR_RETURN(
        AudioFrameResult frame_res,
        GenerateAudioFrame(step_out.hidden_state, force_eo_audio));
    if (frame_res.is_eo_audio) {
      state.modality = GenerationLoopState::Modality::kText;
      state.modality_left = std::max(1, config_.interleaved_n_text);
      if (state.text_done || !interleaved_mode) state.audio_done = true;
    } else {
      state.generated_audio_frames.push_back(std::move(frame_res.codes));
      if (interleaved_mode && state.modality_left <= 0 && !state.text_done) {
        state.modality = GenerationLoopState::Modality::kText;
        state.modality_left = std::max(1, config_.interleaved_n_text);
      }
    }
    state.pending_audio_emb = std::move(frame_res.audio_embedding);
    state.has_pending_audio_emb = true;
  }

  ABSL_RETURN_IF_ERROR(CommitTurnEndToKvCache(
      *llm_runner_, state.stopped_on_eos, state.has_pending_audio_emb,
      state.current_token, state.pending_audio_emb, turn_end_token_ids_,
      token_buf, audio_emb_buf, kv_tokens_used_));

  if (!state.generated_text_token_ids.empty()) {
    ABSL_ASSIGN_OR_RETURN(
        std::string text,
        tokenizer_->TokenIdsToText(state.generated_text_token_ids));
    if (!text.empty()) {
      PushOutput(Output(TextOutput{.confirmed_text = std::move(text)}));
    }
  }
  if (!state.generated_audio_frames.empty() &&
      audio_vocoder_runner_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(std::vector<float> waveform,
                          SynthesizeWaveform(state.generated_audio_frames));
    if (!waveform.empty()) {
      PushOutput(Output(AudioOutput{
          .pcm_samples = std::move(waveform),
          .sample_rate_hz = config_.audio_output_sample_rate_hz,
      }));
    }
  }
  PushOutput(Output(EndOfOutputTurn()));
  return absl::OkStatus();
}

void Lfm2AudioGenerationStage::ResetInternal() {
  SingleThreadedStageWithDeque::ResetInternal();
  resolved_session_mode_ = Lfm2AudioGenerationMode::kAuto;
  kv_tokens_used_ = 0;
  text_sampler_.Reset();
  tts_sampler_.Reset();
  (void)llm_runner_->Reset();
}

absl::StatusOr<Lfm2AudioGenerationStage::AudioFrameResult>
Lfm2AudioGenerationStage::GenerateAudioFrame(
    absl::Span<const float> llm_hidden_state, bool force_eo_audio) {
  const int codebooks = config_.tts_num_codebooks;
  const int df_dim = config_.tts_hidden_size;
  const int df_vocab = config_.tts_vocab_size;
  const int eo_audio_code = df_vocab - 1;

  // 1. Run `tts_projector_runner_` (`depth_linear`) on `llm_hidden_state` to
  // get `depthformer_in` of shape `[1, codebooks, df_dim]`.
  std::vector<int32_t> frame_codes(codebooks, 0);
  ABSL_RETURN_IF_ERROR(
      WriteFloatVector(proj_input_buffers_[0], llm_hidden_state,
                       "Lfm2AudioGenerationStage tts_projector llm_hidden"));
  ABSL_RETURN_IF_ERROR(WriteIntTensorBuffer(proj_input_buffers_[1],
                                            absl::MakeConstSpan(frame_codes)));
  ABSL_RETURN_IF_ERROR(tts_projector_runner_->Run(
      /*signature_name=*/"", proj_input_buffers_, proj_output_buffers_));

  ABSL_ASSIGN_OR_RETURN(
      std::vector<float> depthformer_in,
      ReadFloatVector(proj_output_buffers_[0],
                      static_cast<size_t>(codebooks) * df_dim,
                      "Lfm2AudioGenerationStage tts_projector depthformer_in"));

  // 2. Run 8-codebook RQ-Transformer Depthformer (`tts_decoder_runner_`).
  AudioFrameResult result;
  result.codes.assign(codebooks, 0);
  if (force_eo_audio) {
    result.codes.assign(codebooks, eo_audio_code);
    result.is_eo_audio = true;
  } else {
    ABSL_RETURN_IF_ERROR(RunDepthformerCodebooks(
        *tts_decoder_runner_, tts_sampler_, dec_input_buffers_,
        dec_output_buffers_, depthformer_in, codebooks, df_dim, df_vocab,
        result.codes, result.is_eo_audio));
  }

  // 3. Embed `result.codes` via `tts_projector_runner_` to feed back into LFM2.
  ABSL_RETURN_IF_ERROR(
      WriteFloatVector(proj_input_buffers_[0], llm_hidden_state,
                       "Lfm2AudioGenerationStage tts_projector llm_hidden"));
  ABSL_RETURN_IF_ERROR(WriteIntTensorBuffer(proj_input_buffers_[1],
                                            absl::MakeConstSpan(result.codes)));
  ABSL_RETURN_IF_ERROR(tts_projector_runner_->Run(
      /*signature_name=*/"", proj_input_buffers_, proj_output_buffers_));

  ABSL_ASSIGN_OR_RETURN(
      result.audio_embedding,
      ReadFloatVector(proj_output_buffers_[1], hidden_dim_,
                      "Lfm2AudioGenerationStage tts_projector audio_emb"));
  return result;
}

absl::StatusOr<std::vector<float>> Lfm2AudioGenerationStage::SynthesizeWaveform(
    const std::vector<std::vector<int32_t>>& audio_frames) {
  if (audio_frames.empty() || audio_vocoder_runner_ == nullptr) {
    return std::vector<float>();
  }
  const int codebooks = config_.tts_num_codebooks;
  ABSL_RETURN_IF_ERROR(ValidateVocoderAudioFrames(audio_frames, codebooks,
                                                  config_.tts_vocab_size - 1));

  LITERT_ASSIGN_OR_RETURN(RankedTensorType voc_in_type,
                          voc_input_buffers_[0].TensorType());
  LITERT_ASSIGN_OR_RETURN(size_t in_elements,
                          voc_in_type.Layout().NumElements());
  LITERT_ASSIGN_OR_RETURN(RankedTensorType voc_out_type,
                          voc_output_buffers_[0].TensorType());
  LITERT_ASSIGN_OR_RETURN(size_t out_elements,
                          voc_out_type.Layout().NumElements());

  const int chunk_frames = std::max(1, voc_chunk_frames_);
  const size_t samples_per_frame =
      (out_elements % static_cast<size_t>(chunk_frames) == 0)
          ? (out_elements / static_cast<size_t>(chunk_frames))
          : static_cast<size_t>(config_.detokenizer_upsample_samples);

  std::vector<int32_t> chunk_in(in_elements, -1);
  std::vector<float> chunk_out(out_elements, 0.0f);
  std::vector<float> waveform;
  waveform.reserve(audio_frames.size() * samples_per_frame);

  auto run_vocoder_window = [&](int win_start, int valid) -> absl::Status {
    FillVocoderChunkInput(audio_frames, win_start, valid, chunk_frames,
                          codebooks, voc_codebooks_dim_index_, chunk_in);
    ABSL_RETURN_IF_ERROR(WriteIntTensorBuffer(voc_input_buffers_[0],
                                              absl::MakeConstSpan(chunk_in)));
    ABSL_RETURN_IF_ERROR(audio_vocoder_runner_->Run(
        /*signature_name=*/"", voc_input_buffers_, voc_output_buffers_));
    LITERT_RETURN_IF_ERROR(
        voc_output_buffers_[0].Read<float>(absl::MakeSpan(chunk_out)));
    return absl::OkStatus();
  };

  const int total_frames = static_cast<int>(audio_frames.size());
  if (total_frames <= chunk_frames) {
    ABSL_RETURN_IF_ERROR(run_vocoder_window(/*win_start=*/0, total_frames));
    const size_t valid_samples = std::min(
        out_elements, static_cast<size_t>(total_frames) * samples_per_frame);
    waveform.insert(waveform.end(), chunk_out.begin(),
                    chunk_out.begin() + valid_samples);
    return waveform;
  }

  ABSL_RETURN_IF_ERROR(SynthesizeChunkedWaveform(
      run_vocoder_window, total_frames, chunk_frames, out_elements,
      samples_per_frame, chunk_out, waveform));
  return waveform;
}

}  // namespace litert::omni::any2any
