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

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/io_types.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/io_types.h"
#include "omni/base/mock_litert_lm_runner.h"
#include "omni/base/stage.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/executor/llm_executor_io_types.h"
#include "support/tokenizer/tokenizer.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::speech2text {
namespace {

using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::DoDefault;
using ::testing::ElementsAre;
using ::testing::FloatNear;
using ::testing::NiceMock;

class FakeAudioTokenStage
    : public SingleThreadedStageWithDeque<VoxtralAudioToken> {
 public:
  void Push(VoxtralAudioToken token) { PushOutput(std::move(token)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

struct RunnerCapture {
  int prefill_calls = 0;
  int decode_calls = 0;
  int reset_calls = 0;
  std::vector<float> last_prefill_embeddings;
  std::vector<bool> decode_had_audio;
  std::vector<std::vector<float>> decode_audio_embeddings;
  std::vector<std::vector<int32_t>> decode_text_tokens;
};

// Configures shared `MockLiteRtLmRunner` with scripted one-hot greedy logits.
std::shared_ptr<NiceMock<MockLiteRtLmRunner>> MakeScriptedMockRunner(
    int vocab_size, std::deque<int32_t> scripted_tokens,
    RunnerCapture* capture) {
  auto runner = std::make_shared<NiceMock<MockLiteRtLmRunner>>();
  auto queue =
      std::make_shared<std::deque<int32_t>>(std::move(scripted_tokens));

  ON_CALL(*runner, Reset()).WillByDefault([capture]() {
    ++capture->reset_calls;
    return absl::OkStatus();
  });

  ON_CALL(*runner, Prefill(_))
      .WillByDefault(
          [capture](const lm::ExecutorInputs& inputs) -> absl::Status {
            ++capture->prefill_calls;
            ABSL_ASSIGN_OR_RETURN(const lm::ExecutorAudioData* audio_data,
                                  inputs.GetAudioDataPtr());
            ABSL_ASSIGN_OR_RETURN(const TensorBuffer* audio_buf,
                                  audio_data->GetProjectedAudioEmbeddingsPtr());
            LITERT_ASSIGN_OR_RETURN(
                capture->last_prefill_embeddings,
                support::CopyFromTensorBuffer<float>(*audio_buf));
            return absl::OkStatus();
          });

  ON_CALL(*runner, Decode(_))
      .WillByDefault([vocab_size, queue,
                      capture](const lm::ExecutorInputs& inputs)
                         -> absl::StatusOr<TensorBuffer> {
        ++capture->decode_calls;
        if (inputs.GetAudioDataPtr().ok()) {
          ABSL_ASSIGN_OR_RETURN(const lm::ExecutorAudioData* audio_data,
                                inputs.GetAudioDataPtr());
          ABSL_ASSIGN_OR_RETURN(const TensorBuffer* audio_buf,
                                audio_data->GetProjectedAudioEmbeddingsPtr());
          LITERT_ASSIGN_OR_RETURN(
              std::vector<float> flat,
              support::CopyFromTensorBuffer<float>(*audio_buf));
          capture->decode_audio_embeddings.push_back(std::move(flat));
          capture->decode_had_audio.push_back(true);
        } else {
          ABSL_ASSIGN_OR_RETURN(const TensorBuffer* tok_buf,
                                inputs.GetTextTokenIdsPtr());
          LITERT_ASSIGN_OR_RETURN(
              std::vector<int32_t> toks,
              support::CopyFromTensorBuffer<int32_t>(*tok_buf));
          capture->decode_text_tokens.push_back(std::move(toks));
          capture->decode_had_audio.push_back(false);
        }

        int32_t next_id = 0;
        if (!queue->empty()) {
          next_id = queue->front();
          queue->pop_front();
        }
        std::vector<float> logits(static_cast<size_t>(vocab_size), -10.0f);
        if (next_id >= 0 && next_id < vocab_size) {
          logits[static_cast<size_t>(next_id)] = 10.0f;
        }
        LITERT_ASSIGN_OR_RETURN(
            TensorBuffer out,
            support::CreateTensorBuffer<float>({1, 1, vocab_size}));
        LITERT_RETURN_IF_ERROR(out.Write<float>(absl::MakeConstSpan(logits)));
        return out;
      });
  return runner;
}

class MapTokenizer : public support::Tokenizer {
 public:
  explicit MapTokenizer(std::vector<std::string> id_to_piece)
      : id_to_piece_(std::move(id_to_piece)) {}

  support::TokenizerType GetTokenizerType() const override {
    return support::TokenizerType::kHuggingFace;
  }

  absl::StatusOr<std::vector<int>> TextToTokenIds(
      absl::string_view /*text*/) override {
    return absl::UnimplementedError("Not needed in decoder tests.");
  }

  absl::StatusOr<int> TokenToId(absl::string_view /*token*/) override {
    return absl::UnimplementedError("Not needed in decoder tests.");
  }

  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> token_ids, bool /*skip_special_tokens*/) override {
    std::string raw;
    for (int id : token_ids) {
      if (id >= 0 && static_cast<size_t>(id) < id_to_piece_.size()) {
        raw.append(id_to_piece_[static_cast<size_t>(id)]);
      }
    }
    if (!raw.empty()) {
      const uint8_t last = static_cast<uint8_t>(raw.back());
      if ((last & 0xE0u) == 0xC0u) {
        raw.pop_back();
        raw.append("\xef\xbf\xbd");
      }
    }
    return raw;
  }

  std::vector<std::string> GetTokens() const override { return id_to_piece_; }

  int GetVocabSize() const override {
    return static_cast<int>(id_to_piece_.size());
  }

 private:
  std::vector<std::string> id_to_piece_;
};

std::vector<std::string> DrainTextChunks(DelayedStreamsDecoderStage& stage) {
  std::vector<std::string> chunks;
  while (stage.HasOutput()) {
    auto out = stage.GetOutput();
    if (out.ok() && std::holds_alternative<TextOutput>(*out)) {
      chunks.push_back(std::get<TextOutput>(*out).confirmed_text);
    }
  }
  return chunks;
}

TEST(DelayedStreamsDecoderStageTest,
     Buffers39TokensFiltersAllControlTokensAndStopsAtEos) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  Environment env = std::move(env_or.Value());

  VoxtralRealtimeModelConfig cfg;
  cfg.llm_hidden_size = 4;
  cfg.llm_vocab_size = 1024;
  ASSERT_EQ(cfg.prefill_tokens(), 39);
  ASSERT_EQ(cfg.num_special_tokens, 1000);

  const std::string embed_fb = BuildSyntheticTextEmbedderFlatBuffer(4);
  ASSERT_OK_AND_ASSIGN(CompiledModel embedder,
                       CompileTestCpuModel(env, embed_fb));

  std::vector<std::string> vocab(1024, "");
  // Give control tokens visible strings to prove they are filtered before
  // detokenization (matching upstream `skip_special_tokens=True`).
  vocab[32] = "[STREAMING_PAD]";
  vocab[33] = "[STREAMING_WORD]";
  vocab[500] = "[SPECIAL_500]";
  vocab[1010] = " Hello";
  vocab[1011] = ",";
  vocab[1012] = " world";
  vocab[1013] = "!";
  vocab[1014] = " ignored_after_eos";
  auto tokenizer = std::make_shared<MapTokenizer>(vocab);

  RunnerCapture cap;
  auto runner = MakeScriptedMockRunner(
      /*vocab_size=*/1024,
      std::deque<int32_t>{32, 33, 1010, 1011, 500, 1012, 1013, 2, 1014}, &cap);

  FakeAudioTokenStage audio_stage;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<DelayedStreamsDecoderStage> stage,
                       DelayedStreamsDecoderStage::Create(
                           cfg, &audio_stage, &embedder, runner, tokenizer));

  for (int t = 0; t < 38; ++t) {
    audio_stage.Push(VoxtralAudioToken{
        .embedding = {100.0f + static_cast<float>(t), 1.0f, 2.0f, 3.0f},
        .token_index = t,
        .is_last = false,
    });
    ASSERT_OK(stage->Schedule());
    EXPECT_EQ(cap.prefill_calls, 0);
    EXPECT_EQ(cap.decode_calls, 0);
  }

  audio_stage.Push(VoxtralAudioToken{
      .embedding = {138.0f, 1.0f, 2.0f, 3.0f},
      .token_index = 38,
      .is_last = false,
  });
  ASSERT_OK(stage->Schedule());
  EXPECT_EQ(cap.prefill_calls, 1);
  EXPECT_EQ(cap.decode_calls, 1);
  ASSERT_EQ(cap.last_prefill_embeddings.size(), 39u * 4u);

  EXPECT_THAT(cap.last_prefill_embeddings[0], FloatNear(101.0f, 1e-5f));
  EXPECT_THAT(cap.last_prefill_embeddings[1], FloatNear(1.0f, 1e-5f));
  for (int t = 1; t < 39; ++t) {
    EXPECT_THAT(cap.last_prefill_embeddings[static_cast<size_t>(t) * 4],
                FloatNear(132.0f + static_cast<float>(t), 1e-5f));
  }
  ASSERT_EQ(cap.decode_had_audio.size(), 1u);
  EXPECT_FALSE(cap.decode_had_audio[0]);
  EXPECT_THAT(cap.decode_text_tokens[0], ElementsAre(-1));

  for (int t = 39; t <= 47; ++t) {
    audio_stage.Push(VoxtralAudioToken{
        .embedding = {200.0f + static_cast<float>(t), 0.5f, 0.5f, 0.5f},
        .token_index = t,
        .is_last = (t == 47),
    });
    ASSERT_OK(stage->Schedule());
  }

  // Initial decode (32) + 7 steps (33, 1010, 1011, 500, 1012, 1013, 2) = 8;
  // step t=46/47 must not decode past EOS.
  EXPECT_EQ(cap.decode_calls, 8);
  ASSERT_GE(cap.decode_audio_embeddings.size(), 2u);
  // Step t=39 sums audio[39]=239 + embed(prev=32)=32 => 271.
  EXPECT_THAT(cap.decode_audio_embeddings[0][0], FloatNear(271.0f, 1e-5f));
  // Step t=40 sums audio[40]=240 + embed(prev=33)=33 => 273.
  EXPECT_THAT(cap.decode_audio_embeddings[1][0], FloatNear(273.0f, 1e-5f));
  EXPECT_THAT(DrainTextChunks(*stage), ElementsAre("Hello,", "world!"));
}

TEST(DelayedStreamsDecoderStageTest,
     KeepsCjkContiguousUntilPunctuationAndHandlesPartialUtf8BpeBytes) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  Environment env = std::move(env_or.Value());

  VoxtralRealtimeModelConfig cfg = BuildCompactTestConfig();
  cfg.left_pad_tokens = 1;
  cfg.delay_tokens = 1;

  const std::string embed_fb = BuildSyntheticTextEmbedderFlatBuffer(4);
  ASSERT_OK_AND_ASSIGN(CompiledModel embedder,
                       CompileTestCpuModel(env, embed_fb));

  std::vector<std::string> vocab(32, "");
  vocab[4] = "\xe4\xbd\xa0";
  vocab[5] = "\xe5\xa5\xbd";
  vocab[6] = "\xe4\xb8\x96";
  vocab[7] = "\xe7\x95\x8c";
  vocab[8] = "\xe3\x80\x82";
  vocab[9] = "caf";
  vocab[10] = "\xc3";
  vocab[11] = "\xa9";
  vocab[12] = " latte";
  auto tokenizer = std::make_shared<MapTokenizer>(vocab);

  RunnerCapture cap;
  auto runner = MakeScriptedMockRunner(
      /*vocab_size=*/32, std::deque<int32_t>{4, 5, 6, 7, 8, 9, 10, 11, 12, 2},
      &cap);

  FakeAudioTokenStage audio_stage;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<DelayedStreamsDecoderStage> stage,
                       DelayedStreamsDecoderStage::Create(
                           cfg, &audio_stage, &embedder, runner, tokenizer));

  for (int t = 0; t < 12; ++t) {
    audio_stage.Push(VoxtralAudioToken{
        .embedding = {0.0f, 0.0f, 0.0f, 0.0f},
        .token_index = t,
        .is_last = (t == 11),
    });
    ASSERT_OK(stage->Schedule());
  }

  EXPECT_THAT(DrainTextChunks(*stage),
              ElementsAre("你好世界。", "café", "latte"));
}

TEST(DelayedStreamsDecoderStageTest,
     RejectsMisnamedTextEmbedderTensorsAndHandlesCacheSaturationAndReset) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  Environment env = std::move(env_or.Value());

  VoxtralRealtimeModelConfig cfg = BuildCompactTestConfig();
  cfg.left_pad_tokens = 1;
  cfg.delay_tokens = 1;
  cfg.max_cache_length = 4;

  auto tokenizer =
      std::make_shared<MapTokenizer>(std::vector<std::string>(32, " word"));
  RunnerCapture cap;
  auto runner = MakeScriptedMockRunner(
      /*vocab_size=*/32, std::deque<int32_t>{3, 3, 3, 3, 3}, &cap);
  FakeAudioTokenStage audio_stage;

  {
    const std::string bad_sig_fb = BuildSyntheticTextEmbedderFlatBuffer(
        /*hidden_size=*/4, "serving_default", "token_ids", "embeddings");
    ASSERT_OK_AND_ASSIGN(CompiledModel bad_sig,
                         CompileTestCpuModel(env, bad_sig_fb));
    EXPECT_THAT(DelayedStreamsDecoderStage::Create(cfg, &audio_stage, &bad_sig,
                                                   runner, tokenizer),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    const std::string bad_in_fb = BuildSyntheticTextEmbedderFlatBuffer(
        /*hidden_size=*/4, "embed", "tokens", "embeddings");
    ASSERT_OK_AND_ASSIGN(CompiledModel bad_in,
                         CompileTestCpuModel(env, bad_in_fb));
    EXPECT_THAT(DelayedStreamsDecoderStage::Create(cfg, &audio_stage, &bad_in,
                                                   runner, tokenizer),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    const std::string bad_out_fb = BuildSyntheticTextEmbedderFlatBuffer(
        /*hidden_size=*/4, "embed", "token_ids", "wrong_output_name");
    ASSERT_OK_AND_ASSIGN(CompiledModel bad_out,
                         CompileTestCpuModel(env, bad_out_fb));
    EXPECT_THAT(DelayedStreamsDecoderStage::Create(cfg, &audio_stage, &bad_out,
                                                   runner, tokenizer),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  const std::string ok_embed_fb = BuildSyntheticTextEmbedderFlatBuffer(
      /*hidden_size=*/4, "embed", "token_ids", "embeddings");
  ASSERT_OK_AND_ASSIGN(CompiledModel ok_embedder,
                       CompileTestCpuModel(env, ok_embed_fb));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<DelayedStreamsDecoderStage> stage,
                       DelayedStreamsDecoderStage::Create(
                           cfg, &audio_stage, &ok_embedder, runner, tokenizer));

  for (int t = 0; t < 6; ++t) {
    audio_stage.Push(VoxtralAudioToken{
        .embedding = {0.0f, 0.0f, 0.0f, 0.0f},
        .token_index = t,
        .is_last = (t == 5),
    });
    ASSERT_OK(stage->Schedule());
  }
  EXPECT_EQ(cap.decode_calls, 2);
  EXPECT_THAT(DrainTextChunks(*stage), ElementsAre("word", "word"));

  const int resets_before = cap.reset_calls;
  stage->Reset();
  EXPECT_GT(cap.reset_calls, resets_before);
}

TEST(DelayedStreamsDecoderStageTest,
     GuardsPrefillBufferAfterPrefillFailureAndRecoversOnReset) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  Environment env = std::move(env_or.Value());

  VoxtralRealtimeModelConfig cfg = BuildCompactTestConfig();
  cfg.left_pad_tokens = 1;
  cfg.delay_tokens = 1;
  ASSERT_EQ(cfg.prefill_tokens(), 3);

  const std::string embed_fb = BuildSyntheticTextEmbedderFlatBuffer(4);
  ASSERT_OK_AND_ASSIGN(CompiledModel embedder,
                       CompileTestCpuModel(env, embed_fb));

  std::vector<std::string> vocab(32, "");
  vocab[4] = " Hello";
  vocab[5] = " world";
  auto tokenizer = std::make_shared<MapTokenizer>(vocab);

  RunnerCapture cap;
  auto runner = MakeScriptedMockRunner(
      /*vocab_size=*/32, std::deque<int32_t>{4, 5, 2}, &cap);

  EXPECT_CALL(*runner, Prefill(_))
      .WillOnce([&cap](const lm::ExecutorInputs&) -> absl::Status {
        ++cap.prefill_calls;
        return absl::UnavailableError("simulated prefill failure");
      })
      .WillRepeatedly(DoDefault());

  FakeAudioTokenStage audio_stage;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<DelayedStreamsDecoderStage> stage,
                       DelayedStreamsDecoderStage::Create(
                           cfg, &audio_stage, &embedder, runner, tokenizer));

  // Fill the prefill buffer up to `prefill_tokens() - 1` tokens.
  for (int t = 0; t < 2; ++t) {
    audio_stage.Push(VoxtralAudioToken{
        .embedding = {10.0f + static_cast<float>(t), 1.0f, 2.0f, 3.0f},
        .token_index = t,
        .is_last = false,
    });
    ASSERT_OK(stage->Schedule());
  }
  EXPECT_EQ(cap.prefill_calls, 0);
  // Flushing while fewer than `prefill_tokens()` have been buffered is valid
  // for short utterances and must not be rejected as a failed prefill.
  EXPECT_OK(stage->Flush());

  // Final prefill token triggers `RunPrefillAndInitialDecode`, which fails
  // leaving `buffered_prefill_tokens_ == config_.prefill_tokens()` and
  // `prefill_completed_ == false`.
  audio_stage.Push(VoxtralAudioToken{
      .embedding = {12.0f, 1.0f, 2.0f, 3.0f},
      .token_index = 2,
      .is_last = false,
  });
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_EQ(cap.prefill_calls, 1);
  EXPECT_EQ(cap.decode_calls, 0);

  // Retrying `Flush()` (empty upstream) or consuming more tokens without
  // `Reset()` must fail with `FAILED_PRECONDITION` instead of writing past
  // `prefill_audio_embeds_`.
  EXPECT_THAT(stage->Flush(), StatusIs(absl::StatusCode::kFailedPrecondition));

  audio_stage.Push(VoxtralAudioToken{
      .embedding = {13.0f, 1.0f, 2.0f, 3.0f},
      .token_index = 3,
      .is_last = false,
  });
  EXPECT_THAT(stage->Schedule(),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  audio_stage.Push(VoxtralAudioToken{
      .embedding = {14.0f, 1.0f, 2.0f, 3.0f},
      .token_index = 4,
      .is_last = true,
  });
  EXPECT_THAT(stage->Flush(), StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(cap.prefill_calls, 1);
  EXPECT_EQ(cap.decode_calls, 0);

  // Calling `Reset()` clears the failed prefill state and allows subsequent
  // utterances to decode normally.
  audio_stage.Reset();
  stage->Reset();
  for (int t = 0; t < 4; ++t) {
    audio_stage.Push(VoxtralAudioToken{
        .embedding = {20.0f + static_cast<float>(t), 0.5f, 0.5f, 0.5f},
        .token_index = t,
        .is_last = (t == 3),
    });
    ASSERT_OK(stage->Schedule());
  }
  ASSERT_OK(stage->Flush());
  EXPECT_EQ(cap.prefill_calls, 2);
  EXPECT_EQ(cap.decode_calls, 2);
  EXPECT_THAT(DrainTextChunks(*stage), ElementsAre("Hello", "world"));
}

TEST(DelayedStreamsDecoderStageTest,
     GuardsPrefillBufferAfterInitialDecodeFailureAndRecoversOnReset) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  Environment env = std::move(env_or.Value());

  VoxtralRealtimeModelConfig cfg = BuildCompactTestConfig();
  cfg.left_pad_tokens = 1;
  cfg.delay_tokens = 1;
  ASSERT_EQ(cfg.prefill_tokens(), 3);

  const std::string embed_fb = BuildSyntheticTextEmbedderFlatBuffer(4);
  ASSERT_OK_AND_ASSIGN(CompiledModel embedder,
                       CompileTestCpuModel(env, embed_fb));

  std::vector<std::string> vocab(32, "");
  vocab[4] = " Recovered";
  auto tokenizer = std::make_shared<MapTokenizer>(vocab);

  RunnerCapture cap;
  auto runner = MakeScriptedMockRunner(
      /*vocab_size=*/32, std::deque<int32_t>{4, 2}, &cap);

  EXPECT_CALL(*runner, Decode(_))
      .WillOnce(
          [&cap](const lm::ExecutorInputs&) -> absl::StatusOr<TensorBuffer> {
            ++cap.decode_calls;
            return absl::InternalError("simulated initial decode failure");
          })
      .WillRepeatedly(DoDefault());

  FakeAudioTokenStage audio_stage;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<DelayedStreamsDecoderStage> stage,
                       DelayedStreamsDecoderStage::Create(
                           cfg, &audio_stage, &embedder, runner, tokenizer));

  for (int t = 0; t < 2; ++t) {
    audio_stage.Push(VoxtralAudioToken{
        .embedding = {1.0f, 2.0f, 3.0f, 4.0f},
        .token_index = t,
        .is_last = false,
    });
    ASSERT_OK(stage->Schedule());
  }

  // Prefill succeeds, but initial `Decode` inside `RunPrefillAndInitialDecode`
  // fails, leaving `prefill_completed_ == false` with a full prefill buffer.
  audio_stage.Push(VoxtralAudioToken{
      .embedding = {1.0f, 2.0f, 3.0f, 4.0f},
      .token_index = 2,
      .is_last = false,
  });
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInternal));
  EXPECT_EQ(cap.prefill_calls, 1);
  EXPECT_EQ(cap.decode_calls, 1);

  audio_stage.Push(VoxtralAudioToken{
      .embedding = {1.0f, 2.0f, 3.0f, 4.0f},
      .token_index = 3,
      .is_last = false,
  });
  EXPECT_THAT(stage->Schedule(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(stage->Flush(), StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_EQ(cap.prefill_calls, 1);
  EXPECT_EQ(cap.decode_calls, 1);

  audio_stage.Reset();
  stage->Reset();
  for (int t = 0; t < 4; ++t) {
    audio_stage.Push(VoxtralAudioToken{
        .embedding = {1.0f, 2.0f, 3.0f, 4.0f},
        .token_index = t,
        .is_last = (t == 3),
    });
    ASSERT_OK(stage->Schedule());
  }
  ASSERT_OK(stage->Flush());
  EXPECT_EQ(cap.prefill_calls, 2);
  EXPECT_EQ(cap.decode_calls, 3);
  EXPECT_THAT(DrainTextChunks(*stage), ElementsAre("Recovered"));
}

}  // namespace
}  // namespace litert::omni::speech2text
