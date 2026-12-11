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

#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime.pb.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_factory.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/base/io_types.h"
#include "omni/base/model_utils.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "runtime/proto/speech2text_session_config.pb.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::speech2text {
namespace {

using ::absl_testing::StatusIs;

absl::StatusOr<std::string> RunSyncUtterance(OmniSession& session,
                                             PushInputSource& input_source,
                                             const std::vector<float>& pcm) {
  ABSL_RETURN_IF_ERROR(input_source.PushInput(AudioInput{.pcm_samples = pcm}));
  input_source.Finish();

  std::vector<std::string> words;
  while (true) {
    absl::StatusOr<OmniSession::Output> out = session.ProcessNext();
    if (out.ok()) {
      if (const auto* text = std::get_if<TextOutput>(&*out)) {
        if (!text->confirmed_text.empty()) {
          words.push_back(text->confirmed_text);
        }
      }
      continue;
    }
    if (absl::IsOutOfRange(out.status()) || absl::IsNotFound(out.status())) {
      break;
    }
    return out.status();
  }
  ABSL_ASSIGN_OR_RETURN(OmniSession::Output flushed, session.Flush());
  if (const auto* text = std::get_if<TextOutput>(&flushed)) {
    if (!text->confirmed_text.empty()) {
      words.push_back(text->confirmed_text);
    }
  }
  return absl::StrJoin(words, " ");
}

TEST(VoxtralRealtimeTest, DefaultModelConfigAndProtoValidation) {
  VoxtralRealtimeModelConfig defaults;
  ASSERT_OK(ValidateVoxtralRealtimeModelConfig(defaults));
  EXPECT_EQ(defaults.sample_rate_hz, 16000);
  EXPECT_EQ(defaults.n_fft, 400);
  EXPECT_EQ(defaults.hop_length, 160);
  EXPECT_EQ(defaults.n_mels, 128);
  EXPECT_FLOAT_EQ(defaults.global_log_mel_max, 1.5f);
  EXPECT_EQ(defaults.mel_frames_per_token, 8);
  EXPECT_EQ(defaults.encoder_dim, 1280);
  EXPECT_EQ(defaults.encoder_layers, 32);
  EXPECT_EQ(defaults.encoder_heads, 32);
  EXPECT_EQ(defaults.encoder_head_dim, 64);
  EXPECT_EQ(defaults.encoder_sliding_window, 750);
  EXPECT_EQ(defaults.llm_hidden_size, 3072);
  EXPECT_EQ(defaults.llm_vocab_size, 131072);
  EXPECT_EQ(defaults.delay_tokens, 6);
  EXPECT_EQ(defaults.left_pad_tokens, 32);
  EXPECT_EQ(defaults.right_pad_extra_tokens, 10);
  EXPECT_EQ(defaults.bos_token_id, 1);
  EXPECT_EQ(defaults.eos_token_id, 2);
  EXPECT_EQ(defaults.streaming_pad_token_id, 32);
  EXPECT_EQ(defaults.num_special_tokens, 1000);
  EXPECT_EQ(defaults.max_cache_length, 2048);
  EXPECT_EQ(defaults.token_pcm_samples(), 1280);
  EXPECT_EQ(defaults.prefill_tokens(), 39);
  EXPECT_EQ(defaults.right_pad_tokens(), 17);
  EXPECT_EQ(defaults.encoder_kv_heads_total(), 1024);

  VoxtralRealtimeModelConfig bad_token_cfg = defaults;
  bad_token_cfg.streaming_pad_token_id = bad_token_cfg.eos_token_id;
  EXPECT_THAT(ValidateVoxtralRealtimeModelConfig(bad_token_cfg),
              StatusIs(absl::StatusCode::kInvalidArgument));

  VoxtralRealtimeModelConfig bad_left_pad = defaults;
  bad_left_pad.left_pad_tokens = 0;
  EXPECT_THAT(ValidateVoxtralRealtimeModelConfig(bad_left_pad),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_OK(ValidateVoxtralRealtimeLanguage("auto"));
  EXPECT_OK(ValidateVoxtralRealtimeLanguage("en-US"));
  EXPECT_OK(ValidateVoxtralRealtimeLanguage("zh-CN"));
  EXPECT_OK(ValidateVoxtralRealtimeLanguage("ja"));
  EXPECT_OK(ValidateVoxtralRealtimeLanguage("ko-KR"));
  EXPECT_THAT(ValidateVoxtralRealtimeLanguage("klingon"),
              StatusIs(absl::StatusCode::kInvalidArgument));

  lm::proto::VoxtralRealtime proto_override;
  proto_override.set_delay_tokens(4);
  proto_override.set_left_pad_tokens(16);
  proto_override.set_num_special_tokens(512);
  proto_override.set_max_cache_length(1024);
  lm::proto::Speech2TextMetadata s2t_meta;
  ASSERT_TRUE(
      s2t_meta.mutable_asr_model_type()->mutable_custom_model()->PackFrom(
          proto_override));
  VoxtralRealtimeModelConfig populated;
  ASSERT_OK(PopulateVoxtralRealtimeConfigFromProto(s2t_meta, populated));
  EXPECT_EQ(populated.delay_tokens, 4);
  EXPECT_EQ(populated.left_pad_tokens, 16);
  EXPECT_EQ(populated.num_special_tokens, 512);
  EXPECT_EQ(populated.max_cache_length, 1024);
  EXPECT_EQ(populated.prefill_tokens(), 21);

  // Rejects int32 arithmetic overflows in sums, products, and tensor sizes
  // populated from untrusted `.litertlm` protobuf metadata.
  constexpr int kMaxInt = std::numeric_limits<int>::max();
  {
    VoxtralRealtimeModelConfig overflow = BuildCompactTestConfig();
    overflow.mel_frames_per_token = kMaxInt;
    overflow.hop_length = 2;
    EXPECT_THAT(ValidateVoxtralRealtimeModelConfig(overflow),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    VoxtralRealtimeModelConfig overflow = BuildCompactTestConfig();
    overflow.encoder_layers = 65536;
    overflow.encoder_heads = 65536;
    EXPECT_THAT(ValidateVoxtralRealtimeModelConfig(overflow),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    VoxtralRealtimeModelConfig overflow = BuildCompactTestConfig();
    overflow.left_pad_tokens = kMaxInt;
    overflow.delay_tokens = 1;
    EXPECT_THAT(ValidateVoxtralRealtimeModelConfig(overflow),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    VoxtralRealtimeModelConfig overflow = BuildCompactTestConfig();
    overflow.delay_tokens = kMaxInt;
    overflow.right_pad_extra_tokens = 1;
    EXPECT_THAT(ValidateVoxtralRealtimeModelConfig(overflow),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    VoxtralRealtimeModelConfig overflow = BuildCompactTestConfig();
    overflow.left_pad_tokens = 2000000;
    overflow.max_cache_length = kMaxInt;
    EXPECT_THAT(ValidateVoxtralRealtimeModelConfig(overflow),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    VoxtralRealtimeModelConfig overflow = BuildCompactTestConfig();
    overflow.left_pad_tokens = 100000;
    overflow.delay_tokens = 0;
    overflow.max_cache_length = 200000;
    overflow.llm_hidden_size = 10000;
    EXPECT_THAT(ValidateVoxtralRealtimeModelConfig(overflow),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    VoxtralRealtimeModelConfig overflow = BuildCompactTestConfig();
    overflow.encoder_layers = 1024;
    overflow.encoder_heads = 1024;
    overflow.encoder_sliding_window = 1024;
    overflow.encoder_head_dim = 64;
    EXPECT_THAT(ValidateVoxtralRealtimeModelConfig(overflow),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    VoxtralRealtimeModelConfig overflow = BuildCompactTestConfig();
    overflow.n_mels = 100000000;
    overflow.mel_frames_per_token = 8;
    EXPECT_THAT(ValidateVoxtralRealtimeModelConfig(overflow),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(VoxtralRealtimeTest, RegistersAllFourModelNamesAndRejectsInvalidConfigs) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteVoxtralRealtimeTestBundle("voxtral_mini_4b_realtime_reg.litertlm"));

  constexpr absl::string_view kExpectedAliases[] = {
      "voxtral-mini-4b-realtime-2602",
      "voxtral_mini_4b_realtime",
      "voxtral-realtime",
      "mistralai/Voxtral-Mini-4B-Realtime-2602",
  };
  for (absl::string_view alias : kExpectedAliases) {
    EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered(alias)) << alias;
  }

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.num_threads = 1;

  for (absl::string_view alias : kExpectedAliases) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniEngine> engine,
                         OmniEngine::Create(alias, settings));
    EXPECT_EQ(engine->model_name(), alias);
  }

  // Rejects unsupported language in `Speech2TextSessionConfig`.
  lm::proto::Speech2TextSessionConfig bad_lang_cfg;
  bad_lang_cfg.set_language("klingon");
  EXPECT_THAT(OmniEngine::Create("voxtral-mini-4b-realtime-2602", settings,
                                 &bad_lang_cfg),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Rejects mismatched `asr_model_type` (`whisper` instead of `custom_model`).
  lm::proto::Speech2TextMetadata whisper_meta;
  whisper_meta.mutable_asr_model_type()->mutable_whisper();
  EXPECT_THAT(OmniEngine::Create("voxtral-mini-4b-realtime-2602", settings,
                                 /*session_config=*/nullptr, &whisper_meta),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(VoxtralRealtimeTest,
     EnforcesSingleActiveSessionLeaseAndTranscribesSyncResetAndAsync) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteVoxtralRealtimeTestBundle("voxtral_e2e_session.litertlm"));

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.num_threads = 1;

  lm::proto::Speech2TextSessionConfig session_cfg;
  session_cfg.set_language("en-US");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniEngine> engine,
                       OmniEngine::Create("voxtral-mini-4b-realtime-2602",
                                          settings, &session_cfg));

  auto input1 = std::make_unique<PushInputSource>();
  PushInputSource* raw_input1 = input1.get();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSession> session1,
                       engine->CreateSession(std::move(input1)));

  // Concurrent second session must fail with `FailedPreconditionError` while
  // `session1` holds the lease.
  EXPECT_THAT(engine->CreateSession(std::make_unique<PushInputSource>()),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  const std::vector<float> pcm = MakeTestSinePcm(2560);
  ASSERT_OK_AND_ASSIGN(std::string transcript1,
                       RunSyncUtterance(*session1, *raw_input1, pcm));
  EXPECT_EQ(transcript1, "Hello world realtime");

  // `Reset()` on the same session cleanly transcribes a second utterance!
  session1->Reset();
  ASSERT_OK_AND_ASSIGN(std::string transcript2,
                       RunSyncUtterance(*session1, *raw_input1, pcm));
  EXPECT_EQ(transcript2, "Hello world realtime");

  // Destroying `session1` tears down all stages BEFORE releasing the CAS lease,
  // allowing a new session (`ProcessAsync`) to be created cleanly.
  session1.reset();

  auto async_input = std::make_unique<PushInputSource>();
  PushInputSource* raw_async = async_input.get();
  ASSERT_OK(raw_async->PushInput(AudioInput{.pcm_samples = pcm}));
  raw_async->Finish();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSession> session2,
                       engine->CreateSession(std::move(async_input)));

  std::vector<std::string> async_words;
  absl::Status terminal_status = absl::OkStatus();
  absl::Notification done;
  ASSERT_OK(session2->ProcessAsync(
      [&](absl::StatusOr<OmniSession::Output> item) -> absl::Status {
        if (!item.ok()) {
          terminal_status = item.status();
          done.Notify();
          return absl::OkStatus();
        }
        if (const auto* text = std::get_if<TextOutput>(&*item)) {
          if (!text->confirmed_text.empty()) {
            async_words.push_back(text->confirmed_text);
          }
        }
        return absl::OkStatus();
      }));
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_TRUE(absl::IsOutOfRange(terminal_status)) << terminal_status;
  EXPECT_EQ(absl::StrJoin(async_words, " "), "Hello world realtime");
}

TEST(VoxtralRealtimeModelConfigTest, DefaultsAndParsesGpuPrecision) {
  VoxtralRealtimeModelConfig config;
  EXPECT_FALSE(config.force_fp32_on_gpu);
  EXPECT_EQ(config.gpu_precision, std::nullopt);
  EXPECT_EQ(config.audio_encoder_gpu_precision, std::nullopt);
  EXPECT_EQ(config.llm_gpu_precision, std::nullopt);

  ASSERT_OK_AND_ASSIGN(const VoxtralRealtimeResolvedGpuPrecisions defaults,
                       ResolveVoxtralRealtimeGpuPrecisionsForTesting(config));
  EXPECT_EQ(defaults.audio_encoder, GpuOptions::Precision::kFp32);
  EXPECT_EQ(defaults.llm, GpuOptions::Precision::kFp16);

  config.force_fp32_on_gpu = true;
  ASSERT_OK_AND_ASSIGN(const VoxtralRealtimeResolvedGpuPrecisions forced_fp32,
                       ResolveVoxtralRealtimeGpuPrecisionsForTesting(config));
  EXPECT_EQ(forced_fp32.audio_encoder, GpuOptions::Precision::kFp32);
  EXPECT_EQ(forced_fp32.llm, GpuOptions::Precision::kFp32);

  config.gpu_precision = GpuOptions::Precision::kFp16;
  config.audio_encoder_gpu_precision =
      GpuOptions::Precision::kFp16WithFp32Accum;
  ASSERT_OK_AND_ASSIGN(const VoxtralRealtimeResolvedGpuPrecisions overridden,
                       ResolveVoxtralRealtimeGpuPrecisionsForTesting(config));
  EXPECT_EQ(overridden.audio_encoder,
            GpuOptions::Precision::kFp16WithFp32Accum);
  EXPECT_EQ(overridden.llm, GpuOptions::Precision::kFp16);

  // Model-wide fp16_32 resolves cleanly on audio_encoder and warns + falls back
  // to fp16 on llm_backbone (LlmExecutor only supports fp16 and fp32).
  VoxtralRealtimeModelConfig inherited_accum_cfg;
  inherited_accum_cfg.gpu_precision = GpuOptions::Precision::kFp16WithFp32Accum;
  ASSERT_OK_AND_ASSIGN(
      const VoxtralRealtimeResolvedGpuPrecisions inherited_accum,
      ResolveVoxtralRealtimeGpuPrecisionsForTesting(inherited_accum_cfg));
  EXPECT_EQ(inherited_accum.audio_encoder,
            GpuOptions::Precision::kFp16WithFp32Accum);
  EXPECT_EQ(inherited_accum.llm, GpuOptions::Precision::kFp16);

  // Explicit llm_gpu_precision=fp16_32 is rejected.
  VoxtralRealtimeModelConfig invalid_llm_cfg;
  invalid_llm_cfg.llm_gpu_precision = GpuOptions::Precision::kFp16WithFp32Accum;
  EXPECT_THAT(ResolveVoxtralRealtimeGpuPrecisionsForTesting(invalid_llm_cfg),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_OK_AND_ASSIGN(auto empty_prec, ParseGpuPrecision(""));
  EXPECT_EQ(empty_prec, std::nullopt);
  ASSERT_OK_AND_ASSIGN(auto fp16_prec, ParseGpuPrecision("fp16"));
  EXPECT_EQ(fp16_prec, GpuOptions::Precision::kFp16);
  ASSERT_OK_AND_ASSIGN(auto accum_prec, ParseGpuPrecision("fp16_32"));
  EXPECT_EQ(accum_prec, GpuOptions::Precision::kFp16WithFp32Accum);
  ASSERT_OK_AND_ASSIGN(auto fp32_prec, ParseGpuPrecision("fp32"));
  EXPECT_EQ(fp32_prec, GpuOptions::Precision::kFp32);
  EXPECT_THAT(ParseGpuPrecision("invalid"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::speech2text
