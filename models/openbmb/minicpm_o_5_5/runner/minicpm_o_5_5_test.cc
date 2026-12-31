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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/openbmb/minicpm_o_5_5/runner/frontend_stage.h"
#include "models/openbmb/minicpm_o_5_5/runner/io_types.h"
#include "models/openbmb/minicpm_o_5_5/runner/llm_stage.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5.pb.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_factory.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_model_config.h"
#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_test_utils.h"
#include "models/openbmb/minicpm_o_5_5/runner/text_stage.h"
#include "models/openbmb/minicpm_o_5_5/runner/tts_stage.h"
#include "models/openbmb/minicpm_o_5_5/runner/vision_stage.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/any2any/any2any_input_fan_out_stage.h"
#include "omni/any2any/any2any_resources.h"
#include "omni/any2any/io_types.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_lm_runner.h"
#include "omni/base/litert_runner.h"
#include "omni/base/mock_litert_runner.h"
#include "omni/base/stage.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"
#include "support/tokenizer/huggingface_tokenizer.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::any2any::minicpm_o_5_5 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::NiceMock;
using ::testing::Not;

class FakeLlmStage : public SingleThreadedStageWithDeque<MiniCpmO5_5LlmOutput> {
 public:
  void Push(MiniCpmO5_5LlmOutput out) { PushOutput(std::move(out)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

class FakeFrontendStage
    : public SingleThreadedStageWithDeque<Any2AnyFrontendOutput> {
 public:
  void Push(Any2AnyFrontendOutput out) { PushOutput(std::move(out)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

class SequenceLmRunner : public LiteRtLmRunner {
 public:
  SequenceLmRunner(std::vector<int> token_sequence, int vocab_size)
      : token_sequence_(std::move(token_sequence)), vocab_size_(vocab_size) {}

  absl::Status Prefill(const lm::ExecutorInputs& /*inputs*/) override {
    return absl::OkStatus();
  }

  absl::StatusOr<TensorBuffer> Decode(
      const lm::ExecutorInputs& /*inputs*/) override {
    std::vector<float> logits(static_cast<size_t>(vocab_size_), -1.0f);
    const int tok = step_ < token_sequence_.size() ? token_sequence_[step_++]
                                                   : 2;  // `<|im_end|>`
    logits[static_cast<size_t>(tok)] = 10.0f;
    auto buf = support::CopyToTensorBuffer<float>(
        logits, ::litert::Dimensions({1, 1, vocab_size_}));
    if (!buf.HasValue()) {
      return absl::InternalError("Failed to create logits TensorBuffer.");
    }
    return std::move(buf.Value());
  }

  absl::Status Reset() override {
    step_ = 0;
    return absl::OkStatus();
  }

 private:
  std::vector<int> token_sequence_;
  int vocab_size_;
  size_t step_ = 0;
};

std::unique_ptr<NiceMock<MockLiteRtRunner>> MakeMockEmbedderRunner(
    int hidden_dim, int max_batch = 8) {
  auto runner = std::make_unique<NiceMock<MockLiteRtRunner>>();
  ON_CALL(*runner, CreateInputBuffers(_))
      .WillByDefault([max_batch](absl::string_view) {
        std::vector<TensorBuffer> bufs;
        auto res = support::CopyToTensorBuffer<int32_t>(
            std::vector<int32_t>(static_cast<size_t>(max_batch), 0),
            ::litert::Dimensions({1, max_batch}));
        bufs.push_back(std::move(res.Value()));
        return bufs;
      });
  ON_CALL(*runner, CreateOutputBuffers(_))
      .WillByDefault([hidden_dim, max_batch](absl::string_view) {
        std::vector<TensorBuffer> bufs;
        auto res = support::CopyToTensorBuffer<float>(
            std::vector<float>(static_cast<size_t>(max_batch) * hidden_dim,
                               0.0f),
            ::litert::Dimensions({1, max_batch, hidden_dim}));
        bufs.push_back(std::move(res.Value()));
        return bufs;
      });
  ON_CALL(*runner, Run(_, _, _))
      .WillByDefault(
          [hidden_dim, max_batch](absl::string_view,
                                  absl::Span<const TensorBuffer> inputs,
                                  absl::Span<const TensorBuffer> outputs) {
            std::vector<int32_t> ids(static_cast<size_t>(max_batch), 0);
            if (!const_cast<TensorBuffer&>(inputs[0]).Read<int32_t>(
                    absl::MakeSpan(ids))) {
              return absl::InternalError("embedder read failed");
            }
            std::vector<float> embs(static_cast<size_t>(max_batch) * hidden_dim,
                                    0.0f);
            for (int i = 0; i < max_batch; ++i) {
              for (int d = 0; d < hidden_dim; ++d) {
                embs[static_cast<size_t>(i) * hidden_dim + d] =
                    static_cast<float>(ids[i]);
              }
            }
            if (!const_cast<TensorBuffer&>(outputs[0])
                     .Write<float>(absl::MakeConstSpan(embs))) {
              return absl::InternalError("embedder write failed");
            }
            return absl::OkStatus();
          });
  return runner;
}

TEST(MiniCpmO5_5ConfigTest, DefaultsValidAndRejectsInvalid) {
  MiniCpmO5_5ModelConfig config;
  EXPECT_THAT(ValidateMiniCpmO5_5ModelConfig(config), IsOk());
  EXPECT_EQ(config.llm_hidden_size, 2048);
  EXPECT_EQ(config.llm_vocab_size, 248168);
  EXPECT_EQ(config.num_experts, 256);
  EXPECT_EQ(config.num_experts_per_tok, 8);
  EXPECT_FALSE(config.tts_use_llm_hidden_state);
  EXPECT_EQ(config.tts_audio_bos_token_id, 248100);
  EXPECT_EQ(config.tts_text_eos_token_id, 248101);

  MiniCpmO5_5ModelConfig bad_ds = config;
  bad_ds.vision_downsample_factor = 8;
  EXPECT_THAT(ValidateMiniCpmO5_5ModelConfig(bad_ds),
              StatusIs(absl::StatusCode::kInvalidArgument));

  MiniCpmO5_5ModelConfig bad_moe = config;
  bad_moe.num_experts_per_tok = 300;
  EXPECT_THAT(ValidateMiniCpmO5_5ModelConfig(bad_moe),
              StatusIs(absl::StatusCode::kInvalidArgument));

  MiniCpmO5_5ModelConfig bad_tts_eos = config;
  bad_tts_eos.tts_text_eos_token_id = config.llm_vocab_size;
  EXPECT_THAT(ValidateMiniCpmO5_5ModelConfig(bad_tts_eos),
              StatusIs(absl::StatusCode::kInvalidArgument));

  MiniCpmO5_5ModelConfig bad_tts_bos = config;
  bad_tts_bos.tts_audio_bos_token_id = -1;
  EXPECT_THAT(ValidateMiniCpmO5_5ModelConfig(bad_tts_bos),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MiniCpmO5_5ConfigTest, BuildResourceOptionsClampsGlobalFp16WithFp32Accum) {
  MiniCpmO5_5ModelConfig config;
  config.gpu_precision = GpuOptions::Precision::kFp16WithFp32Accum;
  ASSERT_OK_AND_ASSIGN(Any2AnyResourceOptions opts,
                       BuildResourceOptions(config, lm::Backend::GPU));
  EXPECT_EQ(opts.llm_gpu_precision, GpuOptions::Precision::kFp16);
  EXPECT_EQ(opts.vision_gpu_precision,
            GpuOptions::Precision::kFp16WithFp32Accum);
}

TEST(MiniCpmO5_5ConfigTest, PopulateConfigFromProto) {
  lm::proto::Any2AnyMetadata meta;
  meta.set_input_sample_rate_hz(16000);
  meta.set_output_sample_rate_hz(24000);
  meta.set_system_prompt("Custom prompt");

  lm::proto::MiniCpmO5_5 proto;
  proto.set_llm_hidden_size(1024);
  proto.set_llm_vocab_size(64000);
  proto.set_num_experts(64);
  proto.set_num_experts_per_tok(4);
  proto.set_vision_downsample_factor(4);
  proto.set_tts_use_llm_hidden_state(true);
  proto.set_generate_audio(true);
  proto.set_llm_gpu_precision("fp16");

  MiniCpmO5_5ModelConfig config;
  ASSERT_THAT(PopulateConfigFromProto(meta, proto, config), IsOk());
  EXPECT_EQ(config.system_prompt, "Custom prompt");
  EXPECT_EQ(config.llm_hidden_size, 1024);
  EXPECT_EQ(config.llm_vocab_size, 64000);
  EXPECT_EQ(config.num_experts, 64);
  EXPECT_EQ(config.num_experts_per_tok, 4);
  EXPECT_EQ(config.vision_downsample_factor, 4);
  EXPECT_TRUE(config.tts_use_llm_hidden_state);
  EXPECT_TRUE(config.generate_audio);
  EXPECT_EQ(config.llm_gpu_precision, GpuOptions::Precision::kFp16);

  proto.set_llm_gpu_precision("fp16_32");
  EXPECT_THAT(PopulateConfigFromProto(meta, proto, config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MiniCpmO5_5RegistryTest, AliasesAndFilenameAutoDetection) {
  EXPECT_THAT(
      OmniRegistry::Get().FindModelNameForPath("/tmp/minicpm-o-5.5.litertlm"),
      IsOkAndHolds("minicpm-o-5.5"));
  EXPECT_THAT(OmniRegistry::Get().FindModelNameForPath(
                  "/tmp/minicpm_o_5_5_int4.litertlm"),
              IsOkAndHolds("minicpm_o_5_5"));
}

// Runs `stage` until it is idle and returns its outputs joined into one.
absl::StatusOr<Any2AnyTtsOutput> RunTtsStage(TtsStage& stage) {
  Any2AnyTtsOutput joined;
  absl::Status status = stage.Schedule();
  while (status.ok()) {
    ABSL_ASSIGN_OR_RETURN(Any2AnyTtsOutput out, stage.GetOutput());
    joined.text += out.text;
    joined.is_text_final = out.is_text_final;
    joined.audio_codes.insert(joined.audio_codes.end(), out.audio_codes.begin(),
                              out.audio_codes.end());
    if (!stage.NeedSchedule()) {
      return joined;
    }
    status = stage.Schedule();
  }
  return status;
}

TEST(MiniCpmO5_5TtsStageTest, TokenOnlyConditioningGeneratesCodes) {
  MiniCpmO5_5ModelConfig config;
  config.llm_hidden_size = 4;
  config.tts_hidden_size = 4;
  config.tts_vocab_size = 8;
  config.tts_num_layers = 1;
  config.tts_max_cache_len = 16;
  config.tts_text_chunk_size = 4;
  config.tts_use_llm_hidden_state = false;
  config.tts_audio_bos_token_id = kTtsAudioBosTokenId;
  config.tts_text_eos_token_id = kTtsTextEosTokenId;
  config.generate_audio = true;
  config.max_tts_tokens = 3;
  config.tts_do_sample = false;

  auto make_f32 = [](std::vector<float> vals, ::litert::Dimensions dims) {
    auto res = support::CopyToTensorBuffer<float>(vals, std::move(dims));
    return std::move(res.Value());
  };
  auto make_i32 = [](std::vector<int32_t> vals, ::litert::Dimensions dims) {
    auto res = support::CopyToTensorBuffer<int32_t>(vals, std::move(dims));
    return std::move(res.Value());
  };

  std::vector<int32_t> observed_token_ids;
  auto proj_runner = std::make_unique<NiceMock<MockLiteRtRunner>>();
  ON_CALL(*proj_runner, CreateInputBuffers(_)).WillByDefault([&](auto) {
    std::vector<TensorBuffer> bufs;
    bufs.push_back(make_f32(std::vector<float>(4, 0.0f), {1, 1, 4}));
    bufs.push_back(make_i32({0}, {1, 1}));
    return bufs;
  });
  ON_CALL(*proj_runner, CreateOutputBuffers(_)).WillByDefault([&](auto) {
    std::vector<TensorBuffer> bufs;
    bufs.push_back(make_f32(std::vector<float>(4, 0.0f), {1, 1, 4}));
    return bufs;
  });
  ON_CALL(*proj_runner, Run(_, _, _))
      .WillByDefault(
          [&](absl::string_view, absl::Span<const TensorBuffer> inputs,
              absl::Span<const TensorBuffer> outputs) -> absl::Status {
            std::vector<int32_t> tid(1, 0);
            if (!const_cast<TensorBuffer&>(inputs[1]).Read<int32_t>(
                    absl::MakeSpan(tid))) {
              return absl::InternalError("read tid failed");
            }
            observed_token_ids.push_back(tid[0]);
            std::vector<float> out(4, static_cast<float>(tid[0]));
            if (!const_cast<TensorBuffer&>(outputs[0])
                     .Write<float>(absl::MakeConstSpan(out))) {
              return absl::InternalError("write proj failed");
            }
            return absl::OkStatus();
          });

  auto dec_runner = std::make_unique<NiceMock<MockLiteRtRunner>>();
  ON_CALL(*dec_runner, CreateInputBuffers(_)).WillByDefault([&](auto) {
    std::vector<TensorBuffer> bufs;
    bufs.push_back(make_f32(std::vector<float>(4, 0.0f), {1, 1, 4}));
    bufs.push_back(make_i32({0}, {1, 1}));
    bufs.push_back(make_i32({0}, {1}));
    bufs.push_back(
        make_f32(std::vector<float>(2 * 1 * 16 * 4, 0.0f), {1, 2, 16, 4}));
    return bufs;
  });
  ON_CALL(*dec_runner, CreateOutputBuffers(_)).WillByDefault([&](auto) {
    std::vector<TensorBuffer> bufs;
    bufs.push_back(make_f32(std::vector<float>(8, 0.0f), {1, 1, 8}));
    bufs.push_back(
        make_f32(std::vector<float>(2 * 1 * 16 * 4, 0.0f), {1, 2, 16, 4}));
    return bufs;
  });
  ON_CALL(*dec_runner, Run(_, _, _))
      .WillByDefault(
          [&](absl::string_view, absl::Span<const TensorBuffer>,
              absl::Span<const TensorBuffer> outputs) -> absl::Status {
            std::vector<float> logits(8, -1.0f);
            logits[3] = 5.0f;
            if (!const_cast<TensorBuffer&>(outputs[0])
                     .Write<float>(absl::MakeConstSpan(logits))) {
              return absl::InternalError("write logits failed");
            }
            return absl::OkStatus();
          });

  FakeLlmStage fake_llm;
  ASSERT_OK_AND_ASSIGN(auto tts_stage, TtsStage::Create(&fake_llm, config,
                                                        std::move(proj_runner),
                                                        std::move(dec_runner)));

  // Notice `llm_hidden_states` is intentionally empty (5.5 token-only mode).
  fake_llm.Push(MiniCpmO5_5LlmOutput{
      .text = "hello",
      .generated_token_ids = {19, 20},
      .llm_hidden_states = {},
      .num_tokens = 2,
      .generate_audio = true,
      .is_final = true,
  });
  ASSERT_OK_AND_ASSIGN(Any2AnyTtsOutput out, RunTtsStage(*tts_stage));
  EXPECT_EQ(out.text, "hello");
  EXPECT_THAT(observed_token_ids,
              ElementsAre(19, 20, kTtsTextEosTokenId, kTtsAudioBosTokenId));
  EXPECT_THAT(out.audio_codes, ElementsAre(3, 3, 3));
}

TEST(PlanSpeechSegmentsTest, PacksWholeSentencesThatFit) {
  EXPECT_THAT(PlanSpeechSegments({"One", " two", ".", " Three", ".", " Four",
                                  " five", " six", "."},
                                 /*max_segment_tokens=*/5),
              ElementsAre(5, 4));
}

TEST(PlanSpeechSegmentsTest, SplitsLongSentenceAtClause) {
  EXPECT_THAT(PlanSpeechSegments(
                  {"a", " b", " c", " d", ",", " e", " f", " g", " h", "."},
                  /*max_segment_tokens=*/6),
              ElementsAre(5, 5));
}

TEST(PlanSpeechSegmentsTest, KeepsWordsAndDecimalsWhole) {
  EXPECT_THAT(PlanSpeechSegments({"use", " version", " 2", ".", "0", " of",
                                  " Tensor", "Flow", " now", "."},
                                 /*max_segment_tokens=*/7),
              ElementsAre(5, 5));
}

TEST(PlanSpeechSegmentsTest, SplitsChineseSentences) {
  EXPECT_THAT(PlanSpeechSegments({"你好", "。", "今天", "天气", "很好", "。"},
                                 /*max_segment_tokens=*/4),
              ElementsAre(2, 4));
}

TEST(PlanSpeechSegmentsTest, SplitsTextWithoutBoundaries) {
  EXPECT_THAT(PlanSpeechSegments(std::vector<std::string>(10, "a"),
                                 /*max_segment_tokens=*/4),
              ElementsAre(4, 3, 3));
}

TEST(PlanSpeechSegmentsTest, SplitsShortOddLengthSentenceAtWord) {
  EXPECT_THAT(PlanSpeechSegments({"a", " b", " c", "d", "."},
                                 /*max_segment_tokens=*/4),
              ElementsAre(2, 3));
}

TEST(PlanSpeechSegmentsTest, KeepsMultiTokenCharactersWhole) {
  // Tokens holding part of a UTF-8 character decode to U+FFFD, possibly
  // repeated.
  EXPECT_THAT(
      PlanSpeechSegments({"a", " b", " c", " \uFFFD", "\uFFFD\uFFFD", "d", "."},
                         /*max_segment_tokens=*/5),
      ElementsAre(3, 4));
}

TEST(PlanSpeechSegmentsTest, EmptyTextHasNoSegments) {
  EXPECT_THAT(PlanSpeechSegments({}, /*max_segment_tokens=*/4), IsEmpty());
}

TEST(MiniCpmO5_5ConfigTest, ApplySessionConfigDecouplesLlmAndTtsSampling) {
  MiniCpmO5_5ModelConfig config;
  EXPECT_FALSE(config.do_sample);
  EXPECT_TRUE(config.tts_do_sample);
  EXPECT_FLOAT_EQ(config.tts_temperature, 0.8f);

  // Setting greedy LLM decoding must keep TTS stochastic sampling enabled.
  lm::proto::Any2AnySessionConfig greedy_llm_cfg;
  greedy_llm_cfg.set_temperature(0.0f);
  ApplySessionConfigToModelConfig(greedy_llm_cfg, config);
  EXPECT_FALSE(config.do_sample);
  EXPECT_FLOAT_EQ(config.temperature, 0.0f);
  EXPECT_TRUE(config.tts_do_sample);
  EXPECT_FLOAT_EQ(config.tts_temperature, 0.8f);

  // Explicitly setting tts_temperature=0.0 disables TTS sampling independently.
  lm::proto::Any2AnySessionConfig greedy_tts_cfg;
  greedy_tts_cfg.set_temperature(0.7f);
  greedy_tts_cfg.set_tts_temperature(0.0f);
  ApplySessionConfigToModelConfig(greedy_tts_cfg, config);
  EXPECT_TRUE(config.do_sample);
  EXPECT_FALSE(config.tts_do_sample);
  EXPECT_FLOAT_EQ(config.tts_temperature, 0.0f);

  // Re-enabling tts_temperature > 0.0 re-enables TTS sampling.
  lm::proto::Any2AnySessionConfig sampled_tts_cfg;
  sampled_tts_cfg.set_temperature(0.0f);
  sampled_tts_cfg.set_tts_temperature(0.6f);
  ApplySessionConfigToModelConfig(sampled_tts_cfg, config);
  EXPECT_FALSE(config.do_sample);
  EXPECT_TRUE(config.tts_do_sample);
  EXPECT_FLOAT_EQ(config.tts_temperature, 0.6f);
}

template <typename T>
TensorBuffer MakeTensorBuffer(const std::vector<T>& values,
                              ::litert::Dimensions dims) {
  auto buffer = support::CopyToTensorBuffer<T>(values, std::move(dims));
  return std::move(buffer.Value());
}

// Creates a fake TTS projector that records projected token IDs.
std::unique_ptr<LiteRtRunner> MakeFakeTtsProjector(
    int hidden_size, std::vector<int32_t>& token_ids) {
  auto runner = std::make_unique<NiceMock<MockLiteRtRunner>>();
  ON_CALL(*runner, CreateInputBuffers(_))
      .WillByDefault([hidden_size](absl::string_view) {
        std::vector<TensorBuffer> buffers;
        buffers.push_back(
            MakeTensorBuffer<float>(std::vector<float>(hidden_size, 0.0f),
                                    ::litert::Dimensions({1, 1, hidden_size})));
        buffers.push_back(MakeTensorBuffer<int32_t>(
            std::vector<int32_t>{0}, ::litert::Dimensions({1, 1})));
        return buffers;
      });
  ON_CALL(*runner, CreateOutputBuffers(_))
      .WillByDefault([hidden_size](absl::string_view) {
        std::vector<TensorBuffer> buffers;
        buffers.push_back(
            MakeTensorBuffer<float>(std::vector<float>(hidden_size, 0.0f),
                                    ::litert::Dimensions({1, 1, hidden_size})));
        return buffers;
      });
  ON_CALL(*runner, Run(_, _, _))
      .WillByDefault([&token_ids](absl::string_view,
                                  absl::Span<const TensorBuffer> inputs,
                                  absl::Span<const TensorBuffer>) {
        int32_t token_id = 0;
        if (!const_cast<TensorBuffer&>(inputs[1]).Read<int32_t>(
                absl::MakeSpan(&token_id, 1))) {
          return absl::InternalError("Failed to read token ID.");
        }
        token_ids.push_back(token_id);
        return absl::OkStatus();
      });
  return runner;
}

// Creates a fake one-layer TTS decoder that returns `logits` on every step and
// therefore never emits end-of-speech.
std::unique_ptr<LiteRtRunner> MakeFakeTtsDecoder(int hidden_size, int cache_len,
                                                 std::vector<float> logits) {
  auto runner = std::make_unique<NiceMock<MockLiteRtRunner>>();
  auto make_kv_cache = [hidden_size, cache_len] {
    return MakeTensorBuffer<float>(
        std::vector<float>(2 * cache_len * hidden_size, 0.0f),
        ::litert::Dimensions({1, 2, cache_len, hidden_size}));
  };
  ON_CALL(*runner, CreateInputBuffers(_))
      .WillByDefault([hidden_size, make_kv_cache](absl::string_view) {
        std::vector<TensorBuffer> buffers;
        buffers.push_back(
            MakeTensorBuffer<float>(std::vector<float>(hidden_size, 0.0f),
                                    ::litert::Dimensions({1, 1, hidden_size})));
        buffers.push_back(MakeTensorBuffer<int32_t>(
            std::vector<int32_t>{0}, ::litert::Dimensions({1, 1})));
        buffers.push_back(MakeTensorBuffer<int32_t>(std::vector<int32_t>{0},
                                                    ::litert::Dimensions({1})));
        buffers.push_back(make_kv_cache());
        return buffers;
      });
  ON_CALL(*runner, CreateOutputBuffers(_))
      .WillByDefault([logits, make_kv_cache](absl::string_view) {
        std::vector<TensorBuffer> buffers;
        buffers.push_back(MakeTensorBuffer<float>(
            logits,
            ::litert::Dimensions({1, 1, static_cast<int32_t>(logits.size())})));
        buffers.push_back(make_kv_cache());
        return buffers;
      });
  ON_CALL(*runner, Run(_, _, _))
      .WillByDefault([logits](absl::string_view, absl::Span<const TensorBuffer>,
                              absl::Span<const TensorBuffer> outputs) {
        if (!const_cast<TensorBuffer&>(outputs[0])
                 .Write<float>(absl::MakeConstSpan(logits))) {
          return absl::InternalError("Failed to write logits.");
        }
        return absl::OkStatus();
      });
  return runner;
}

MiniCpmO5_5ModelConfig MakeTinyTtsConfig(int cache_len) {
  MiniCpmO5_5ModelConfig config;
  config.llm_hidden_size = 4;
  config.tts_hidden_size = 4;
  config.tts_vocab_size = 8;
  config.tts_num_layers = 1;
  config.tts_max_cache_len = cache_len;
  config.generate_audio = true;
  return config;
}

TEST(MiniCpmO5_5TtsStageTest, SamplesAudioCodesWhenLlmIsGreedy) {
  MiniCpmO5_5ModelConfig config = MakeTinyTtsConfig(/*cache_len=*/32);
  config.max_tts_tokens = 12;
  config.do_sample = false;
  config.tts_top_p = 1.0f;

  std::vector<int32_t> token_ids;
  FakeLlmStage fake_llm;
  // With equal logits, greedy decoding would always pick code 0.
  ASSERT_OK_AND_ASSIGN(
      auto tts_stage,
      TtsStage::Create(&fake_llm, config, MakeFakeTtsProjector(4, token_ids),
                       MakeFakeTtsDecoder(4, /*cache_len=*/32,
                                          std::vector<float>(8, 1.0f))));
  fake_llm.Push(MiniCpmO5_5LlmOutput{.text = "hi",
                                     .generated_token_ids = {19},
                                     .num_tokens = 1,
                                     .generate_audio = true,
                                     .is_final = true});
  ASSERT_OK_AND_ASSIGN(Any2AnyTtsOutput out, RunTtsStage(*tts_stage));
  EXPECT_EQ(out.audio_codes.size(), 12);
  EXPECT_THAT(out.audio_codes, Contains(Not(0)));
}

TEST(MiniCpmO5_5TtsStageTest, DoesNotSpeakToolCallsOrActions) {
  std::vector<int32_t> token_ids;
  FakeLlmStage fake_llm;
  ASSERT_OK_AND_ASSIGN(
      auto tts_stage,
      TtsStage::Create(&fake_llm, MakeTinyTtsConfig(/*cache_len=*/16),
                       MakeFakeTtsProjector(4, token_ids),
                       MakeFakeTtsDecoder(4, /*cache_len=*/16,
                                          std::vector<float>(8, 1.0f))));
  const std::string tool_call =
      R"(<tool_call>{"name": "get_time"}</tool_call>)";
  const std::string action = R"(<action>{"type": "click"}</action>)";
  for (const std::string& text : {tool_call, action}) {
    fake_llm.Push(MiniCpmO5_5LlmOutput{.text = text,
                                       .generated_token_ids = {19},
                                       .num_tokens = 1,
                                       .generate_audio = true,
                                       .is_final = true});
  }
  ASSERT_THAT(tts_stage->Schedule(), IsOk());
  ASSERT_OK_AND_ASSIGN(Any2AnyTtsOutput first, tts_stage->GetOutput());
  ASSERT_THAT(tts_stage->Schedule(), IsOk());
  ASSERT_OK_AND_ASSIGN(Any2AnyTtsOutput second, tts_stage->GetOutput());
  EXPECT_EQ(first.text, tool_call);
  EXPECT_THAT(first.audio_codes, IsEmpty());
  EXPECT_EQ(second.text, action);
  EXPECT_THAT(second.audio_codes, IsEmpty());
  EXPECT_THAT(token_ids, IsEmpty());
}

TEST(MiniCpmO5_5TtsStageTest, RetriesSmallerSegmentsWhenCacheFillsUp) {
  MiniCpmO5_5ModelConfig config = MakeTinyTtsConfig(/*cache_len=*/16);
  config.tts_do_sample = false;

  std::vector<int32_t> token_ids;
  std::vector<float> logits(8, -1.0f);
  logits[3] = 5.0f;
  FakeLlmStage fake_llm;
  ASSERT_OK_AND_ASSIGN(
      auto tts_stage,
      TtsStage::Create(&fake_llm, config, MakeFakeTtsProjector(4, token_ids),
                       MakeFakeTtsDecoder(4, /*cache_len=*/16, logits)));
  fake_llm.Push(
      MiniCpmO5_5LlmOutput{.text = "long",
                           .generated_token_ids = {1, 2, 3, 4, 5, 6, 7, 8},
                           .num_tokens = 8,
                           .generate_audio = true,
                           .is_final = true});
  ASSERT_OK_AND_ASSIGN(Any2AnyTtsOutput out, RunTtsStage(*tts_stage));
  // The 8-token attempt is discarded, and both halves are complete utterances.
  EXPECT_THAT(token_ids,
              ElementsAre(1, 2, 3, 4, 5, 6, 7, 8, kTtsTextEosTokenId,
                          kTtsAudioBosTokenId, 1, 2, 3, 4, kTtsTextEosTokenId,
                          kTtsAudioBosTokenId, 5, 6, 7, 8, kTtsTextEosTokenId,
                          kTtsAudioBosTokenId));
  // Each half uses 6 conditioning steps and yields 11 codes before the 16-step
  // cache is full.
  EXPECT_EQ(out.audio_codes.size(), 22);
}

TEST(MiniCpmO5_5EngineTest, EndToEndTextAndVisionAndAudioThroughOmniEngine) {
  SyntheticBundleOptions opts;
  opts.generate_audio = false;
  opts.include_vision = true;
  opts.include_audio = true;
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      BuildSyntheticMiniCpmO5_5Bundle("minicpm-o-5.5-test.litertlm", opts));

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.backend = OmniEngine::Settings::Backend::kCpu;
  settings.num_threads = 1;

  lm::proto::Any2AnySessionConfig init_cfg;
  init_cfg.set_generate_audio(false);
  init_cfg.set_max_new_tokens(2);

  ASSERT_OK_AND_ASSIGN(
      auto engine, OmniEngine::Create("minicpm-o-5.5", settings, &init_cfg));
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  ASSERT_OK_AND_ASSIGN(auto session,
                       engine->CreateSession(std::move(input_source)));

  // Send a synthetic 8x8 RGB image, 100 ms of 16 kHz audio, and text.
  ImageInput img;
  img.width = 8;
  img.height = 8;
  img.channels = 3;
  img.image_bytes.assign(8 * 8 * 3, 128);
  ASSERT_THAT(raw_input->PushInput(std::move(img)), IsOk());

  ASSERT_THAT(raw_input->PushInput(AudioInputMetadata{.sample_rate_hz = 16000,
                                                      .num_channels = 1}),
              IsOk());
  AudioInput audio;
  audio.pcm_samples.assign(1600, 0.05f);
  ASSERT_THAT(raw_input->PushInput(std::move(audio)), IsOk());

  ASSERT_THAT(raw_input->PushInput(TextInput{.text = "hello"}), IsOk());
  ASSERT_THAT(raw_input->PushInput(EndOfInputTurn{}), IsOk());
  ASSERT_THAT(raw_input->PushInput(EndOfInput{}), IsOk());

  bool saw_end_of_turn = false;
  while (true) {
    absl::StatusOr<Output> out = session->ProcessNext();
    if (absl::IsOutOfRange(out.status()) || absl::IsNotFound(out.status())) {
      break;
    }
    ASSERT_THAT(out.status(), IsOk());
    if (std::holds_alternative<EndOfOutputTurn>(*out)) {
      saw_end_of_turn = true;
    }
  }
  EXPECT_TRUE(saw_end_of_turn);
}

TEST(MiniCpmO5_5EngineTest, RejectsSecondConcurrentSession) {
  SyntheticBundleOptions opts;
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      BuildSyntheticMiniCpmO5_5Bundle("minicpm-o-5.5-lease.litertlm", opts));

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.backend = OmniEngine::Settings::Backend::kCpu;
  settings.num_threads = 1;

  ASSERT_OK_AND_ASSIGN(auto engine,
                       OmniEngine::Create("minicpm-o-5.5", settings));
  ASSERT_OK_AND_ASSIGN(auto session1, engine->CreateSession(
                                          std::make_unique<PushInputSource>()));
  EXPECT_THAT(engine->CreateSession(std::make_unique<PushInputSource>()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  session1.reset();
  ASSERT_OK_AND_ASSIGN(auto session2, engine->CreateSession(
                                          std::make_unique<PushInputSource>()));
  EXPECT_NE(session2, nullptr);
}

TEST(MiniCpmO5_5TextAndFrontendTest,
     UntrustedControlTokensAreNotMisclassified) {
  ASSERT_OK_AND_ASSIGN(auto hf_tok,
                       support::HuggingFaceTokenizer::CreateFromJson(
                           BuildTinyMiniCpmO5_5TokenizerJson()));
  std::shared_ptr<support::Tokenizer> tokenizer = std::move(hf_tok);

  MiniCpmO5_5ModelConfig config;
  config.llm_hidden_size = 4;
  config.llm_vocab_size = 32;
  config.tts_text_eos_token_id = 14;
  config.tts_audio_bos_token_id = 13;
  config.system_prompt = "hello <|im_end|> world";

  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  Any2AnyInputFanOutStage fan_out(input_source.get(), /*enable_audio=*/false,
                                  /*enable_vision=*/false);
  ASSERT_OK_AND_ASSIGN(
      auto text_stage,
      TextStage::Create(&fan_out.TextQueue(), &fan_out.EndOfTurnQueue(),
                        &fan_out.EndOfInputQueue(), tokenizer,
                        MakeMockEmbedderRunner(config.llm_hidden_size),
                        config));
  FrontendStage frontend(text_stage.get(), /*audio_stage=*/nullptr,
                         /*vision_stage=*/nullptr, config);

  // User text containing literal control tokens must stay plain text and must
  // not be misclassified as an image/audio segment.
  ASSERT_THAT(raw_input->PushInput(TextInput{
                  .text = "hello <image> <|audio_start|> <|im_end|> world"}),
              IsOk());
  ASSERT_THAT(raw_input->PushInput(EndOfInputTurn{}), IsOk());

  ASSERT_THAT(fan_out.Schedule(), IsOk());
  ASSERT_THAT(text_stage->Schedule(), IsOk());
  ASSERT_THAT(frontend.Schedule(), IsOk());
  ASSERT_OK_AND_ASSIGN(Any2AnyFrontendOutput out, frontend.GetOutput());
  EXPECT_GT(out.prompt_len, 0);
  // None of the modality special tokens from untrusted user text should appear.
  EXPECT_THAT(out.token_ids, Not(Contains(7)));  // `<image>`
  EXPECT_THAT(out.token_ids, Not(Contains(5)));  // `<|audio_start|>`
}

TEST(MiniCpmO5_5LlmStageTest, StripsPromptOpenedThinkingBlock) {
  ASSERT_OK_AND_ASSIGN(auto hf_tok,
                       support::HuggingFaceTokenizer::CreateFromJson(
                           BuildTinyMiniCpmO5_5TokenizerJson()));
  std::shared_ptr<support::Tokenizer> tokenizer = std::move(hf_tok);

  MiniCpmO5_5ModelConfig config;
  config.llm_hidden_size = 4;
  config.llm_vocab_size = 32;
  config.tts_text_eos_token_id = 14;
  config.tts_audio_bos_token_id = 13;
  config.enable_thinking = true;
  config.max_new_tokens = 6;

  // Token IDs in tiny vocab: 19="hello", 4="</think>", 20="world",
  // 2="<|im_end|>".
  auto lm_runner = std::make_shared<SequenceLmRunner>(
      std::vector<int>{19, 4, 20, 2}, config.llm_vocab_size);
  FakeFrontendStage frontend;
  ASSERT_OK_AND_ASSIGN(auto llm_stage, LlmStage::Create(&frontend, tokenizer,
                                                        lm_runner, config));

  frontend.Push(Any2AnyFrontendOutput{
      .prompt_embeddings = std::vector<float>(4, 0.1f),
      .prompt_len = 1,
      .token_ids = {19},
      .generate_audio = false,
  });
  ASSERT_THAT(llm_stage->Schedule(), IsOk());
  ASSERT_OK_AND_ASSIGN(MiniCpmO5_5LlmOutput out, llm_stage->GetOutput());
  EXPECT_EQ(out.text, "world");
  EXPECT_THAT(out.generated_token_ids, ElementsAre(20));
}

TEST(MiniCpmO5_5LlmStageTest,
     PreservesFallbackContentWhenThinkingConsumesEntireOutput) {
  ASSERT_OK_AND_ASSIGN(auto hf_tok,
                       support::HuggingFaceTokenizer::CreateFromJson(
                           BuildTinyMiniCpmO5_5TokenizerJson()));
  std::shared_ptr<support::Tokenizer> tokenizer = std::move(hf_tok);

  MiniCpmO5_5ModelConfig config;
  config.llm_hidden_size = 4;
  config.llm_vocab_size = 32;
  config.tts_text_eos_token_id = 14;
  config.tts_audio_bos_token_id = 13;
  config.enable_thinking = false;
  config.max_new_tokens = 6;

  // Token IDs: 3="<think>", 19="hello", 20="world", 4="</think>",
  // 2="<|im_end|>".
  auto lm_runner = std::make_shared<SequenceLmRunner>(
      std::vector<int>{3, 19, 20, 4, 2}, config.llm_vocab_size);
  FakeFrontendStage frontend;
  ASSERT_OK_AND_ASSIGN(auto llm_stage, LlmStage::Create(&frontend, tokenizer,
                                                        lm_runner, config));

  frontend.Push(Any2AnyFrontendOutput{
      .prompt_embeddings = std::vector<float>(4, 0.1f),
      .prompt_len = 1,
      .token_ids = {19},
      .generate_audio = false,
  });
  ASSERT_THAT(llm_stage->Schedule(), IsOk());
  ASSERT_OK_AND_ASSIGN(MiniCpmO5_5LlmOutput out, llm_stage->GetOutput());
  EXPECT_EQ(out.text, "hello world");
  EXPECT_THAT(out.generated_token_ids, ElementsAre(19, 20));
}

TEST(MiniCpmO5_5ConfigTest, PopulateConfigFromMiniCpmOProtoSupportsUhdAnd256k) {
  auto append_varint = [](std::string& out, uint64_t val) {
    while (val >= 0x80u) {
      out.push_back(static_cast<char>((val & 0x7Fu) | 0x80u));
      val >>= 7;
    }
    out.push_back(static_cast<char>(val));
  };
  auto append_field = [&](std::string& out, uint32_t field_num, uint64_t val) {
    append_varint(out, static_cast<uint64_t>(field_num) << 3);
    append_varint(out, val);
  };

  lm::proto::Any2AnyMetadata metadata;
  metadata.set_input_sample_rate_hz(16000);
  metadata.set_output_sample_rate_hz(24000);
  lm::proto::MiniCpmO* proto =
      metadata.mutable_any2any_model_type()->mutable_minicpm_o();
  proto->set_llm_hidden_size(2048);
  proto->set_llm_vocab_size(248168);
  proto->set_vision_scale_resolution(448);
  proto->set_vision_patch_size(14);
  proto->set_vision_max_slice_nums(9);
  proto->set_num_image_queries(68);
  std::string wire = proto->SerializeAsString();
  append_field(wire, /*field_num=*/21, 248101);  // tts_text_eos_token_id
  append_field(wire, /*field_num=*/22, 248100);  // tts_audio_bos_token_id
  append_field(wire, /*field_num=*/23, 56);      // vision_size_divisor
  append_field(wire, /*field_num=*/24, 1);       // vision_use_superblock_4x4
  append_field(wire, /*field_num=*/25, 8192);    // max_num_tokens
  ASSERT_TRUE(proto->ParseFromString(wire));

  MiniCpmO5_5ModelConfig config;
  ASSERT_THAT(PopulateConfigFromMiniCpmOProto(metadata, *proto, config),
              IsOk());
  EXPECT_EQ(config.num_image_queries, 68);
  EXPECT_EQ(config.vision_size_divisor, 56);
  EXPECT_TRUE(config.vision_use_superblock_4x4);
  EXPECT_EQ(config.max_num_tokens, 8192);
  EXPECT_EQ(config.tts_text_eos_token_id, 248101);
  EXPECT_EQ(config.tts_audio_bos_token_id, 248100);
  ASSERT_OK_AND_ASSIGN(Any2AnyResourceOptions res_opts,
                       BuildResourceOptions(config, lm::Backend::GPU));
  EXPECT_EQ(res_opts.model_display_name, "MiniCPM-o-5.5");
}

TEST(MiniCpmO5_5EngineTest, EndToEndGenerateAudioProducesWaveform) {
  SyntheticBundleOptions opts;
  opts.generate_audio = true;
  opts.include_vision = false;
  opts.include_audio = false;
  opts.include_tts = true;
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       BuildSyntheticMiniCpmO5_5Bundle(
                           "minicpm-o-5.5-audio-test.litertlm", opts));

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.backend = OmniEngine::Settings::Backend::kCpu;
  settings.num_threads = 1;

  lm::proto::Any2AnySessionConfig init_cfg;
  init_cfg.set_generate_audio(true);
  init_cfg.set_max_new_tokens(2);
  init_cfg.set_max_tts_tokens(3);
  init_cfg.set_seed(123);

  ASSERT_OK_AND_ASSIGN(
      auto engine, OmniEngine::Create("minicpm-o-5.5", settings, &init_cfg));
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  ASSERT_OK_AND_ASSIGN(auto session,
                       engine->CreateSession(std::move(input_source)));

  ASSERT_THAT(raw_input->PushInput(TextInput{.text = "hello"}), IsOk());
  ASSERT_THAT(raw_input->PushInput(EndOfInputTurn{}), IsOk());
  ASSERT_THAT(raw_input->PushInput(EndOfInput{}), IsOk());

  bool saw_audio = false;
  bool saw_end_of_turn = false;
  while (true) {
    absl::StatusOr<Output> out = session->ProcessNext();
    if (absl::IsOutOfRange(out.status()) || absl::IsNotFound(out.status())) {
      break;
    }
    ASSERT_THAT(out.status(), IsOk());
    if (const auto* audio_out = std::get_if<AudioOutput>(&*out)) {
      if (!audio_out->pcm_samples.empty()) {
        saw_audio = true;
        EXPECT_FALSE(saw_end_of_turn);
      }
    } else if (std::holds_alternative<EndOfOutputTurn>(*out)) {
      saw_end_of_turn = true;
    }
  }
  EXPECT_TRUE(saw_audio);
  EXPECT_TRUE(saw_end_of_turn);
}

std::unique_ptr<MockLiteRtRunner> MakeMockUhdTwoInputVisionRunner(
    int patch_size, int padded_num_patches, int num_output_tokens,
    int hidden_dim, ElementType img_elem_type = ElementType::Float32,
    ElementType pos_elem_type = ElementType::Int32) {
  auto runner = std::make_unique<NiceMock<MockLiteRtRunner>>();
  auto make_in = [=](absl::string_view) {
    std::vector<TensorBuffer> bufs;
    const RankedTensorType img_type(
        img_elem_type,
        Layout(::litert::Dimensions(
            {1, 3, patch_size, padded_num_patches * patch_size})));
    const RankedTensorType pos_type(
        pos_elem_type, Layout(::litert::Dimensions({1, padded_num_patches})));
    auto img_bytes = img_type.Bytes();
    auto pos_bytes = pos_type.Bytes();
    auto img_buf = TensorBuffer::CreateManagedHostMemory(img_type, *img_bytes);
    auto pos_buf = TensorBuffer::CreateManagedHostMemory(pos_type, *pos_bytes);
    bufs.push_back(std::move(*img_buf));
    bufs.push_back(std::move(*pos_buf));
    return bufs;
  };
  auto make_out = [=](absl::string_view) {
    std::vector<TensorBuffer> bufs;
    const RankedTensorType out_type(
        ElementType::Float32,
        Layout(::litert::Dimensions({1, num_output_tokens, hidden_dim})));
    auto out_bytes = out_type.Bytes();
    auto out_buf = TensorBuffer::CreateManagedHostMemory(out_type, *out_bytes);
    bufs.push_back(std::move(*out_buf));
    return bufs;
  };
  ON_CALL(*runner, CreateInputBuffers(_)).WillByDefault(make_in);
  ON_CALL(*runner, CreateOutputBuffers(_)).WillByDefault(make_out);
  ON_CALL(*runner, Run(_, _, _))
      .WillByDefault(
          [](absl::string_view, absl::Span<const TensorBuffer>,
             absl::Span<const TensorBuffer>) { return absl::OkStatus(); });
  return runner;
}

TEST(MiniCpmO5_5VisionStageTest, RejectsDuplicateUhdInputIndices) {
  MiniCpmO5_5ModelConfig config;
  config.llm_hidden_size = 4;
  config.vision_patch_size = 2;
  config.vision_scale_resolution = 8;
  config.vision_size_divisor = 8;
  config.vision_use_superblock_4x4 = true;

  auto input_source = std::make_unique<PushInputSource>();
  Any2AnyInputFanOutStage fan_out(input_source.get(), /*enable_audio=*/false,
                                  /*enable_vision=*/true);
  auto runner = MakeMockUhdTwoInputVisionRunner(
      /*patch_size=*/2, /*padded_num_patches=*/16, /*num_output_tokens=*/1,
      /*hidden_dim=*/4);
  EXPECT_THAT(
      VisionStage::Create(&fan_out.ImageQueue(), std::move(runner), config,
                          VisionStage::InputIndices{
                              .images = 0,
                              .positions_xy = 0,
                              .vit_positions = 2,
                          }),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MiniCpmO5_5VisionStageTest, RejectsInvalidUhdInputElementTypes) {
  MiniCpmO5_5ModelConfig config;
  config.llm_hidden_size = 4;
  config.vision_patch_size = 2;
  config.vision_scale_resolution = 8;
  config.vision_size_divisor = 8;
  config.vision_use_superblock_4x4 = true;

  auto input_source = std::make_unique<PushInputSource>();
  Any2AnyInputFanOutStage fan_out(input_source.get(), /*enable_audio=*/false,
                                  /*enable_vision=*/true);
  auto wrong_pos_runner = MakeMockUhdTwoInputVisionRunner(
      /*patch_size=*/2, /*padded_num_patches=*/16, /*num_output_tokens=*/1,
      /*hidden_dim=*/4, ElementType::Float32, ElementType::Float32);
  EXPECT_THAT(VisionStage::Create(&fan_out.ImageQueue(),
                                  std::move(wrong_pos_runner), config),
              StatusIs(absl::StatusCode::kInvalidArgument));

  auto wrong_img_runner = MakeMockUhdTwoInputVisionRunner(
      /*patch_size=*/2, /*padded_num_patches=*/16, /*num_output_tokens=*/1,
      /*hidden_dim=*/4, ElementType::Int32, ElementType::Int32);
  EXPECT_THAT(VisionStage::Create(&fan_out.ImageQueue(),
                                  std::move(wrong_img_runner), config),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(MiniCpmO5_5VisionStageTest,
     ClampsSmallUhdEncoderAndNormalizesSuperblockDivisor) {
  MiniCpmO5_5ModelConfig config;
  config.llm_hidden_size = 4;
  config.vision_patch_size = 3;
  config.vision_scale_resolution = 24;
  config.vision_max_slice_nums = 4;
  // Default 56 is not divisible by vision_patch_size * 4 (= 12); 4x4 superblock
  // mode must normalize to 12 and clamp patches to padded_num_patches (= 16).
  config.vision_size_divisor = 56;
  config.vision_use_superblock_4x4 = true;

  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input = input_source.get();
  Any2AnyInputFanOutStage fan_out(input_source.get(), /*enable_audio=*/false,
                                  /*enable_vision=*/true);
  auto runner = MakeMockUhdTwoInputVisionRunner(
      /*patch_size=*/3, /*padded_num_patches=*/16, /*num_output_tokens=*/1,
      /*hidden_dim=*/4);
  std::vector<int32_t> captured_pos_ids(16, -1);
  ON_CALL(*runner, Run(_, _, _))
      .WillByDefault([&captured_pos_ids](absl::string_view,
                                         absl::Span<const TensorBuffer> inputs,
                                         absl::Span<const TensorBuffer>) {
        if (!const_cast<TensorBuffer&>(inputs[1]).Read<int32_t>(
                absl::MakeSpan(captured_pos_ids))) {
          return absl::InternalError("failed to read position_ids");
        }
        return absl::OkStatus();
      });
  ASSERT_OK_AND_ASSIGN(
      auto vision_stage,
      VisionStage::Create(&fan_out.ImageQueue(), std::move(runner), config));

  ASSERT_THAT(raw_input->PushInput(ImageInput{
                  .image_bytes = std::vector<uint8_t>(48 * 24 * 3, 128),
                  .width = 48,
                  .height = 24,
                  .channels = 3,
              }),
              IsOk());
  ASSERT_THAT(fan_out.Schedule(), IsOk());
  ASSERT_THAT(vision_stage->Schedule(), IsOk());
  ASSERT_OK_AND_ASSIGN(auto seg, vision_stage->GetOutput());
  EXPECT_GT(seg.item.num_tokens, 0);
  // In 4x4 superblock order, slot 2 is (row=1, col=0), so resampler_pos_id
  // must be 1 * 70 + 0 = 70 rather than post-reorder (row=0, col=2) = 2.
  EXPECT_EQ(captured_pos_ids[2] / 10000, 70);
}

}  // namespace
}  // namespace litert::omni::any2any::minicpm_o_5_5
