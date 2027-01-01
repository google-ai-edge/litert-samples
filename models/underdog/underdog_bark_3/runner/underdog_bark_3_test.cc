// Copyright 2027 The ODML Authors.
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
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_model_config.h"
#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_test_utils.h"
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
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::asr::bark {
namespace {

using ::absl_testing::StatusIs;

constexpr absl::string_view kModelName = "underdog-bark-3.0";

OmniEngine::Settings MakeCpuSettings(absl::string_view bundle_path) {
  OmniEngine::Settings settings;
  settings.model_path = std::string(bundle_path);
  settings.cache_dir = ":nocache";
  settings.num_threads = 2;
  settings.backend = OmniEngine::Settings::Backend::kCpu;
  return settings;
}

void AppendText(const Output& output, std::vector<std::string>& texts) {
  if (const auto* text = std::get_if<TextOutput>(&output)) {
    if (!text->confirmed_text.empty()) {
      texts.push_back(text->confirmed_text);
    }
  }
}

// Drains a session whose input has finished and returns the joined transcript.
absl::StatusOr<std::string> TranscribeSync(OmniSession& session) {
  std::vector<std::string> texts;
  while (true) {
    absl::StatusOr<Output> next = session.ProcessNext();
    if (!next.ok()) {
      if (!absl::IsOutOfRange(next.status()) &&
          !absl::IsNotFound(next.status())) {
        return next.status();
      }
      break;
    }
    AppendText(*next, texts);
  }
  absl::StatusOr<Output> flushed = session.Flush();
  if (!flushed.ok()) {
    return flushed.status();
  }
  AppendText(*flushed, texts);
  return absl::StrJoin(texts, " ");
}

TEST(UnderdogBark3Test, RegistersNamesAndInfersThemFromFilenames) {
  for (absl::string_view name :
       {"underdog-bark-3.0", "LoyalAI/Underdog-Bark-3.0", "underdog_bark_3",
        "underdog-bark"}) {
    ASSERT_OK_AND_ASSIGN(const auto model,
                         OmniRegistry::Get().GetRegisteredModel(name));
    EXPECT_EQ(model.canonical_model_name, kModelName);
    EXPECT_EQ(model.session_config_proto_type_id,
              "litert.lm.proto.Speech2TextSessionConfig");
    EXPECT_EQ(model.metadata_proto_type_id,
              "litert.lm.proto.Speech2TextMetadata");
  }
  ASSERT_OK_AND_ASSIGN(std::string inferred,
                       OmniRegistry::Get().FindModelNameForPath(
                           "/tmp/underdog-bark-3.0-i8.litertlm"));
  EXPECT_EQ(inferred, kModelName);
}

TEST(UnderdogBark3Test, TranscribesSyncAndAsyncAcrossResetAndEngineTeardown) {
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteTestBundle("bark_e2e.litertlm"));
  ASSERT_OK_AND_ASSIGN(
      auto engine,
      OmniEngine::Create(kModelName, MakeCpuSettings(bundle_path)));
  auto source = std::make_unique<PushInputSource>();
  PushInputSource* raw_source = source.get();
  ASSERT_OK_AND_ASSIGN(auto session, engine->CreateSession(std::move(source)));
  // The session keeps the compiled models and tokenizer alive on its own.
  engine.reset();

  // One 4960-sample window (4 encoder frames) plus 1280 samples (1 frame). The
  // test joint emits "Hello" on every encoder frame.
  const std::vector<float> audio = MakeTestSinePcm(4960 + 1280);
  ASSERT_OK(raw_source->PushInput(AudioInput{.pcm_samples = audio}));
  raw_source->Finish();
  ASSERT_OK_AND_ASSIGN(const std::string transcript, TranscribeSync(*session));
  EXPECT_EQ(transcript, "Hello Hello Hello Hello Hello");

  session->Reset();
  ASSERT_OK(raw_source->PushInput(AudioInput{.pcm_samples = audio}));
  raw_source->Finish();
  std::vector<std::string> texts;
  absl::Status terminal_status;
  absl::Notification done;
  ASSERT_OK(
      session->ProcessAsync([&](absl::StatusOr<Output> result) -> absl::Status {
        if (!result.ok()) {
          terminal_status = result.status();
          done.Notify();
          return absl::OkStatus();
        }
        AppendText(*result, texts);
        return absl::OkStatus();
      }));
  ASSERT_TRUE(done.WaitForNotificationWithTimeout(absl::Seconds(10)));
  EXPECT_THAT(terminal_status, StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_EQ(absl::StrJoin(texts, " "), transcript);
}

TEST(UnderdogBark3Test, AllowsOneActiveSessionAtATime) {
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteTestBundle("bark_lease.litertlm"));
  ASSERT_OK_AND_ASSIGN(
      auto engine,
      OmniEngine::Create(kModelName, MakeCpuSettings(bundle_path)));
  ASSERT_OK_AND_ASSIGN(
      auto session, engine->CreateSession(std::make_unique<PushInputSource>()));
  EXPECT_THAT(engine->CreateSession(std::make_unique<PushInputSource>()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  session.reset();
  ASSERT_OK(
      engine->CreateSession(std::make_unique<PushInputSource>()).status());
}

TEST(UnderdogBark3Test, RejectsForeignMetadata) {
  lm::proto::Speech2TextMetadata builtin_type;
  builtin_type.mutable_asr_model_type()->mutable_parakeet();

  lm::proto::LlmMetadata wrong_message;
  wrong_message.set_max_num_tokens(128);
  lm::proto::Speech2TextMetadata wrong_custom_type;
  ASSERT_TRUE(wrong_custom_type.mutable_asr_model_type()
                  ->mutable_custom_model()
                  ->PackFrom(wrong_message));

  UnderdogBark3ModelConfig bad_config = BuildTinyTestModelConfig();
  bad_config.window_mel_frames = {12};
  ASSERT_OK_AND_ASSIGN(lm::proto::Speech2TextMetadata bad_values,
                       BuildTestMetadata(bad_config));

  for (const lm::proto::Speech2TextMetadata* metadata :
       {&builtin_type, &wrong_custom_type, &bad_values}) {
    TestBundleOptions options;
    options.metadata = metadata;
    ASSERT_OK_AND_ASSIGN(
        std::string bundle_path,
        WriteTestBundle("bark_bad_metadata.litertlm", options));
    EXPECT_THAT(OmniEngine::Create(kModelName, MakeCpuSettings(bundle_path)),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(UnderdogBark3Test, RejectsBundlesWithMissingOrRenamedTensors) {
  const std::vector<TestSignatureSpec> valid =
      BuildTestSignatures(BuildTinyTestModelConfig());

  // Every signature is required.
  for (size_t i = 0; i < valid.size(); ++i) {
    TestBundleOptions options;
    options.signatures = valid;
    options.signatures.erase(options.signatures.begin() +
                             static_cast<ptrdiff_t>(i));
    ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                         WriteTestBundle("bark_missing.litertlm", options));
    EXPECT_FALSE(
        OmniEngine::Create(kModelName, MakeCpuSettings(bundle_path)).ok())
        << valid[i].key;
  }

  // Tensors are never matched by position.
  TestBundleOptions options;
  options.signatures = valid;
  options.signatures.back().outputs[0].name = "args_0";
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteTestBundle("bark_renamed.litertlm", options));
  EXPECT_FALSE(
      OmniEngine::Create(kModelName, MakeCpuSettings(bundle_path)).ok());
}

}  // namespace
}  // namespace litert::omni::asr::bark
