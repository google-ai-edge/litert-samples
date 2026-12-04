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
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming.pb.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "omni/base/io_types.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "runtime/proto/speech2text_session_config.pb.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK
#include "tflite/schema/schema_generated.h"

namespace litert::omni::asr {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

OmniEngine::Settings MakeCpuSettings(absl::string_view bundle_path) {
  OmniEngine::Settings settings;
  settings.model_path = std::string(bundle_path);
  settings.cache_dir = ":nocache";
  settings.num_threads = 2;
  settings.backend = OmniEngine::Settings::Backend::kCpu;
  return settings;
}

TEST(Nemotron35AsrStreamingTest,
     RegistersCanonicalAndAliasNamesAndInfersFromLitertLmFilename) {
  for (absl::string_view name :
       {"nemotron-3.5-asr-streaming-0.6b",
        "nvidia/nemotron-3.5-asr-streaming-0.6b", "nemotron_3_5_asr_streaming",
        "nemotron-asr-streaming"}) {
    ASSERT_OK_AND_ASSIGN(const auto reg,
                         OmniRegistry::Get().GetRegisteredModel(name));
    EXPECT_EQ(reg.canonical_model_name, "nemotron-3.5-asr-streaming-0.6b");
    EXPECT_EQ(reg.session_config_proto_type_id,
              "litert.lm.proto.Speech2TextSessionConfig");
    EXPECT_EQ(reg.metadata_proto_type_id,
              "litert.lm.proto.Speech2TextMetadata");
  }

  ASSERT_OK_AND_ASSIGN(std::string inferred_canonical,
                       OmniRegistry::Get().FindModelNameForPath(
                           "/tmp/nemotron-3.5-asr-streaming-0.6b-i8.litertlm"));
  EXPECT_EQ(inferred_canonical, "nemotron-3.5-asr-streaming-0.6b");

  ASSERT_OK_AND_ASSIGN(
      std::string inferred_snake,
      OmniRegistry::Get().FindModelNameForPath(
          "/tmp/nemotron_3_5_asr_streaming_dynamic_i8.litertlm"));
  EXPECT_EQ(inferred_snake, "nemotron_3_5_asr_streaming");

  ASSERT_OK_AND_ASSIGN(std::string inferred_short,
                       OmniRegistry::Get().FindModelNameForPath(
                           "/tmp/nemotron-asr-streaming.litertlm"));
  EXPECT_EQ(inferred_short, "nemotron-asr-streaming");
}

TEST(Nemotron35AsrStreamingTest,
     ResolvesDefaultPromptDictionaryEntriesAndRejectsUnknownLanguages) {
  const Nemotron35AsrStreamingModelConfig default_cfg;
  EXPECT_EQ(default_cfg.prompt_dictionary.size(), 121u);

  EXPECT_THAT(default_cfg.ResolvePromptId(""),
              ::absl_testing::IsOkAndHolds(101));
  EXPECT_THAT(default_cfg.ResolvePromptId("auto"),
              ::absl_testing::IsOkAndHolds(101));
  EXPECT_THAT(default_cfg.ResolvePromptId("en-US"),
              ::absl_testing::IsOkAndHolds(0));
  EXPECT_THAT(default_cfg.ResolvePromptId("en"),
              ::absl_testing::IsOkAndHolds(0));
  EXPECT_THAT(default_cfg.ResolvePromptId("zh-CN"),
              ::absl_testing::IsOkAndHolds(4));
  EXPECT_THAT(default_cfg.ResolvePromptId("ko-KR"),
              ::absl_testing::IsOkAndHolds(14));
  EXPECT_THAT(default_cfg.ResolvePromptId("ja-JP"),
              ::absl_testing::IsOkAndHolds(10));
  EXPECT_THAT(default_cfg.ResolvePromptId("nb-NO"),
              ::absl_testing::IsOkAndHolds(103));
  EXPECT_THAT(default_cfg.ResolvePromptId("mt-MT"),
              ::absl_testing::IsOkAndHolds(102));
  // Case-insensitive / underscore normalization fallback.
  EXPECT_THAT(default_cfg.ResolvePromptId("zh_cn"),
              ::absl_testing::IsOkAndHolds(4));

  EXPECT_THAT(default_cfg.ResolvePromptId("xx-UNKNOWN"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Nemotron35AsrStreamingTest, RejectsOverflowingDerivedConfigDimensions) {
  constexpr int kMaxInt = std::numeric_limits<int>::max();

  {
    Nemotron35AsrStreamingModelConfig cfg;
    cfg.num_lookahead_tokens = kMaxInt;
    EXPECT_THAT(cfg.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    Nemotron35AsrStreamingModelConfig cfg;
    cfg.subsampling_factor = 65536;
    cfg.num_lookahead_tokens = 65536;
    EXPECT_THAT(cfg.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    Nemotron35AsrStreamingModelConfig cfg;
    cfg.subsampling_factor = 1000000000;
    cfg.num_lookahead_tokens = 1;
    EXPECT_THAT(cfg.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    Nemotron35AsrStreamingModelConfig cfg;
    cfg.left_context_frames = kMaxInt - 2;
    cfg.num_lookahead_tokens = 3;
    EXPECT_THAT(cfg.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    Nemotron35AsrStreamingModelConfig cfg;
    cfg.subsampling_factor = 8;
    cfg.num_lookahead_tokens = 10000;
    cfg.num_mel_bins = 10000;
    EXPECT_THAT(cfg.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    Nemotron35AsrStreamingModelConfig cfg;
    cfg.num_lookahead_tokens = 100000;
    cfg.decoder_hidden_size = 10000;
    EXPECT_THAT(cfg.Validate(), StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(Nemotron35AsrStreamingTest,
     RunsEndToEndStreamingSyncAndAsyncViaOmniEngineAndSupportsSessionReset) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteNemotronTestBundle("nemotron_3_5_asr_streaming_e2e.litertlm"));

  lm::proto::Speech2TextSessionConfig session_cfg;
  session_cfg.set_language("en-US");
  ASSERT_OK_AND_ASSIGN(
      auto engine,
      OmniEngine::Create("nemotron-3.5-asr-streaming-0.6b",
                         MakeCpuSettings(bundle_path), &session_cfg));

  // 1. Synchronous streaming (`ProcessNext()` + `Flush()`).
  auto sync_src = std::make_unique<PushInputSource>();
  PushInputSource* raw_sync = sync_src.get();
  ASSERT_OK_AND_ASSIGN(auto session,
                       engine->CreateSession(std::move(sync_src)));

  // Push two chunks totaling 4800 samples (~0.3s @ 16 kHz -> 30 mel frames ->
  // Chunk 0 (9 real mel frames for r=1) + Chunk 1 (16) + tail Chunk 2 (5)).
  const std::vector<float> audio = MakeTestSinePcm(4800);
  ASSERT_OK(raw_sync->PushInput(AudioInput{
      .pcm_samples = std::vector<float>(audio.begin(), audio.begin() + 2000)}));
  ASSERT_OK(raw_sync->PushInput(AudioInput{
      .pcm_samples = std::vector<float>(audio.begin() + 2000, audio.end())}));
  raw_sync->Finish();

  std::vector<std::string> sync_texts;
  while (true) {
    auto next = session->ProcessNext();
    if (!next.ok()) {
      ASSERT_TRUE(absl::IsOutOfRange(next.status()) ||
                  absl::IsNotFound(next.status()))
          << next.status();
      break;
    }
    if (const auto* txt = std::get_if<TextOutput>(&*next)) {
      if (!txt->confirmed_text.empty()) {
        sync_texts.push_back(txt->confirmed_text);
      }
    }
  }
  ASSERT_OK_AND_ASSIGN(Output flushed, session->Flush());
  if (const auto* txt = std::get_if<TextOutput>(&flushed)) {
    if (!txt->confirmed_text.empty()) {
      sync_texts.push_back(txt->confirmed_text);
    }
  }
  const std::string sync_transcript = absl::StrJoin(sync_texts, " ");
  EXPECT_THAT(sync_transcript, HasSubstr("Hello"));

  // 2. Session `Reset()` followed by `ProcessAsync()`.
  session->Reset();
  ASSERT_OK(raw_sync->PushInput(AudioInput{.pcm_samples = audio}));
  raw_sync->Finish();

  std::vector<std::string> async_texts;
  absl::Status terminal_status = absl::OkStatus();
  absl::Notification done;
  ASSERT_OK(
      session->ProcessAsync([&](absl::StatusOr<Output> result) -> absl::Status {
        if (!result.ok()) {
          terminal_status = result.status();
          done.Notify();
          return absl::OkStatus();
        }
        if (const auto* txt = std::get_if<TextOutput>(&*result)) {
          if (!txt->confirmed_text.empty()) {
            async_texts.push_back(txt->confirmed_text);
          }
        }
        return absl::OkStatus();
      }));
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_THAT(terminal_status, StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_EQ(absl::StrJoin(async_texts, " "), sync_transcript);
}

TEST(Nemotron35AsrStreamingTest,
     EnforcesSingleActiveSessionLeaseAndReleasesAfterSessionDestruction) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteNemotronTestBundle("nemotron_asr_streaming_lease.litertlm"));
  ASSERT_OK_AND_ASSIGN(auto engine,
                       OmniEngine::Create("nemotron-3.5-asr-streaming-0.6b",
                                          MakeCpuSettings(bundle_path)));

  ASSERT_OK_AND_ASSIGN(auto session1, engine->CreateSession(
                                          std::make_unique<PushInputSource>()));

  // Concurrent second session on the same engine must fail with
  // FailedPreconditionError.
  EXPECT_THAT(engine->CreateSession(std::make_unique<PushInputSource>()),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Destroying `session1` tears down stages first and releases the CAS lease,
  // allowing a fresh session to be created and run cleanly.
  session1.reset();

  auto src2 = std::make_unique<PushInputSource>();
  PushInputSource* raw2 = src2.get();
  ASSERT_OK_AND_ASSIGN(auto session2, engine->CreateSession(std::move(src2)));
  ASSERT_OK(raw2->PushInput(AudioInput{.pcm_samples = MakeTestSinePcm(3200)}));
  raw2->Finish();
  ASSERT_OK_AND_ASSIGN(Output out2, session2->Flush());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(out2));
  EXPECT_THAT(std::get<TextOutput>(out2).confirmed_text, Not(IsEmpty()));
}

TEST(Nemotron35AsrStreamingTest,
     SessionOutlivesOmniEngineForSyncAsyncResetAndDestruction) {
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteNemotronTestBundle(
                           "nemotron_asr_streaming_outlives_engine.litertlm"));
  ASSERT_OK_AND_ASSIGN(auto engine,
                       OmniEngine::Create("nemotron-3.5-asr-streaming-0.6b",
                                          MakeCpuSettings(bundle_path)));

  auto src = std::make_unique<PushInputSource>();
  PushInputSource* raw_src = src.get();
  ASSERT_OK_AND_ASSIGN(auto session, engine->CreateSession(std::move(src)));

  // Destroy OmniEngine (and its Nemotron35AsrStreamingSessionFactory) while
  // the session is still active. The session must keep ModelResources,
  // Tokenizer, and ThreadPool alive until after MultiStagedSession stops
  // AsyncStageScheduler and destroys all stages.
  engine.reset();

  const std::vector<float> audio = MakeTestSinePcm(4800);
  ASSERT_OK(raw_src->PushInput(AudioInput{.pcm_samples = audio}));
  raw_src->Finish();

  std::vector<std::string> sync_texts;
  while (true) {
    auto next = session->ProcessNext();
    if (!next.ok()) {
      ASSERT_TRUE(absl::IsOutOfRange(next.status()) ||
                  absl::IsNotFound(next.status()))
          << next.status();
      break;
    }
    if (const auto* txt = std::get_if<TextOutput>(&*next)) {
      if (!txt->confirmed_text.empty()) {
        sync_texts.push_back(txt->confirmed_text);
      }
    }
  }
  ASSERT_OK_AND_ASSIGN(Output flushed, session->Flush());
  if (const auto* txt = std::get_if<TextOutput>(&flushed)) {
    if (!txt->confirmed_text.empty()) {
      sync_texts.push_back(txt->confirmed_text);
    }
  }
  EXPECT_THAT(absl::StrJoin(sync_texts, " "), HasSubstr("Hello"));

  // Exercise Reset() and ProcessAsync() on the co-owned ThreadPool & Tokenizer
  // after OmniEngine has already been destroyed.
  session->Reset();
  ASSERT_OK(raw_src->PushInput(AudioInput{.pcm_samples = audio}));
  raw_src->Finish();

  std::vector<std::string> async_texts;
  absl::Status terminal_status = absl::OkStatus();
  absl::Notification done;
  ASSERT_OK(
      session->ProcessAsync([&](absl::StatusOr<Output> result) -> absl::Status {
        if (!result.ok()) {
          terminal_status = result.status();
          done.Notify();
          return absl::OkStatus();
        }
        if (const auto* txt = std::get_if<TextOutput>(&*result)) {
          if (!txt->confirmed_text.empty()) {
            async_texts.push_back(txt->confirmed_text);
          }
        }
        return absl::OkStatus();
      }));
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_THAT(terminal_status, StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_THAT(absl::StrJoin(async_texts, " "), HasSubstr("Hello"));

  // Explicitly destroy session to verify teardown order under ASan.
  session.reset();
}

TEST(Nemotron35AsrStreamingTest, AppliesCallerCustomModelMetadataOverrides) {
  // Emit `<en-US>` (token 1) from `joint` and override `skip_special_tokens`
  // plus `prompt_dictionary` via caller-supplied `Speech2TextMetadata`.
  NemotronTestBundleOptions bundle_opts{.emitted_token_id = 1};
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteNemotronTestBundle(
                           "nemotron_custom_override.litertlm", bundle_opts));

  ASSERT_OK_AND_ASSIGN(lm::proto::Speech2TextMetadata override_meta,
                       BuildDefaultTestMetadata());
  lm::proto::Nemotron35AsrStreaming custom_proto;
  ASSERT_TRUE(
      override_meta.asr_model_type().custom_model().UnpackTo(&custom_proto));
  custom_proto.set_skip_special_tokens(false);
  (*custom_proto.mutable_prompt_dictionary())["custom-LOCALE"] = 7;
  ASSERT_TRUE(
      override_meta.mutable_asr_model_type()->mutable_custom_model()->PackFrom(
          custom_proto));

  lm::proto::Speech2TextSessionConfig session_cfg;
  session_cfg.set_language("custom-LOCALE");
  ASSERT_OK_AND_ASSIGN(auto engine,
                       OmniEngine::Create("nemotron-3.5-asr-streaming-0.6b",
                                          MakeCpuSettings(bundle_path),
                                          &session_cfg, &override_meta));
  auto src = std::make_unique<PushInputSource>();
  PushInputSource* raw = src.get();
  ASSERT_OK_AND_ASSIGN(auto session, engine->CreateSession(std::move(src)));
  ASSERT_OK(raw->PushInput(AudioInput{.pcm_samples = MakeTestSinePcm(3200)}));
  raw->Finish();
  ASSERT_OK_AND_ASSIGN(Output out, session->Flush());
  ASSERT_TRUE(std::holds_alternative<TextOutput>(out));
  EXPECT_THAT(std::get<TextOutput>(out).confirmed_text, HasSubstr("<en-US>"));
}

TEST(Nemotron35AsrStreamingTest,
     RejectsWrongCustomModelProtoUnknownLanguageAndMalformedSignatures) {
  // 1. Built-in `parakeet` oneof arm rejected by `UnpackCustomModel`.
  {
    lm::proto::Speech2TextMetadata bad_meta;
    bad_meta.mutable_asr_model_type()->mutable_parakeet();
    NemotronTestBundleOptions opts{.custom_meta = &bad_meta};
    ASSERT_OK_AND_ASSIGN(
        std::string bundle_path,
        WriteNemotronTestBundle("nemotron_wrong_oneof.litertlm", opts));
    EXPECT_THAT(OmniEngine::Create("nemotron-3.5-asr-streaming-0.6b",
                                   MakeCpuSettings(bundle_path)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 2. Wrong protobuf message (`LlmMetadata`) packed into `custom_model`.
  {
    lm::proto::Speech2TextMetadata bad_any_meta;
    lm::proto::LlmMetadata wrong_proto;
    wrong_proto.set_max_num_tokens(128);
    ASSERT_TRUE(
        bad_any_meta.mutable_asr_model_type()->mutable_custom_model()->PackFrom(
            wrong_proto));
    NemotronTestBundleOptions opts{.custom_meta = &bad_any_meta};
    ASSERT_OK_AND_ASSIGN(
        std::string bundle_path,
        WriteNemotronTestBundle("nemotron_wrong_any.litertlm", opts));
    EXPECT_THAT(OmniEngine::Create("nemotron-3.5-asr-streaming-0.6b",
                                   MakeCpuSettings(bundle_path)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 3. Unknown `Speech2TextSessionConfig.language` rejected upfront.
  {
    ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                         WriteNemotronTestBundle("nemotron_bad_lang.litertlm"));
    lm::proto::Speech2TextSessionConfig bad_session_cfg;
    bad_session_cfg.set_language("tlh-KLINGON");
    EXPECT_THAT(
        OmniEngine::Create("nemotron-3.5-asr-streaming-0.6b",
                           MakeCpuSettings(bundle_path), &bad_session_cfg),
        StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // 4. TFLite model missing `joint` signature rejected at engine creation.
  {
    const Nemotron35AsrStreamingModelConfig cfg = BuildTinyTestModelConfig();
    TestSignatureSpec only_encode{
        .key = std::string(kSigEncode),
        .inputs = {{std::string(kEncodeInMelChunk),
                    {1, cfg.mel_frames_per_chunk(), cfg.num_mel_bins},
                    tflite::TensorType_FLOAT32}},
        .outputs = {{std::string(kEncodeOutEncOut),
                     {1, cfg.encoder_chunk_frames(), cfg.decoder_hidden_size},
                     tflite::TensorType_FLOAT32}},
    };
    NemotronTestBundleOptions opts{
        .tflite_override_bytes =
            BuildMultiSignatureTfliteModelBuffer({only_encode}),
    };
    ASSERT_OK_AND_ASSIGN(
        std::string bundle_path,
        WriteNemotronTestBundle("nemotron_missing_joint.litertlm", opts));
    EXPECT_THAT(OmniEngine::Create("nemotron-3.5-asr-streaming-0.6b",
                                   MakeCpuSettings(bundle_path)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

}  // namespace
}  // namespace litert::omni::asr
