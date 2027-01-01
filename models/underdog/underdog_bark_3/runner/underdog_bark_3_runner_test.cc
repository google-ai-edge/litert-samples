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

#include <filesystem>  // NOLINT: Required for path manipulation.
#include <sstream>
#include <string>
#include <vector>

#include "models/underdog/underdog_bark_3/runner/underdog_bark_3_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "omni/base/model_utils.h"
#include "omni/omni_runner_lib.h"
#include "omni/testing/subprocess_test_utils.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::asr::bark {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

std::filesystem::path TempPath(const std::string& name) {
  return std::filesystem::path(::testing::TempDir()) / name;
}

TEST(UnderdogBark3RunnerTest, TranscribesWavInProcessAndWritesTranscript) {
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteTestBundle("runner_bark.litertlm"));
  const std::filesystem::path wav_path = TempPath("runner_bark_16k.wav");
  const std::filesystem::path transcript_path =
      TempPath("runner_bark_transcript.txt");
  // 1.5 s spans several windows and several 1 s pushes of the runner.
  ASSERT_OK(WriteTestWavFile(wav_path, MakeTestSinePcm(24000), 16000));

  OmniRunnerOptions options;
  options.model_name = "underdog-bark-3.0";
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.audio_path = wav_path.string();
  options.output_path = transcript_path.string();
  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  const std::string printed(absl::StripAsciiWhitespace(out.str()));
  EXPECT_THAT(printed, HasSubstr("Hello Hello"));
  ASSERT_OK_AND_ASSIGN(std::string written, LoadFile(transcript_path.string()));
  EXPECT_EQ(absl::StripAsciiWhitespace(written), printed);

  // Speech-to-text models take no text input.
  options.text = "unsupported text input";
  std::ostringstream ignored;
  EXPECT_THAT(RunOmniRunner(options, ignored),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(UnderdogBark3RunnerTest, RunsBinaryWithExplicitAndInferredModelName) {
  ASSERT_OK_AND_ASSIGN(
      const std::filesystem::path binary_path,
      ResolveRunfilesBinaryPath("models/underdog/underdog_bark_3/runner/"
                                "underdog_bark_3_runner"));
  const std::filesystem::path wav_path = TempPath("cli_bark_16k.wav");
  ASSERT_OK(WriteTestWavFile(wav_path, MakeTestSinePcm(16000), 16000));

  for (const bool explicit_name : {true, false}) {
    ASSERT_OK_AND_ASSIGN(
        std::string bundle_path,
        WriteTestBundle(explicit_name ? "cli_model.litertlm"
                                      : "underdog-bark-3.0-cli.litertlm"));
    const std::filesystem::path out_path = TempPath("cli_bark_out.txt");
    std::vector<std::string> args = {
        absl::StrCat("--model_path=", bundle_path),
        absl::StrCat("--audio_path=", wav_path.string()),
        absl::StrCat("--output_path=", out_path.string()),
        "--backend=cpu",
        "--num_threads=1",
        "--cache_dir=:nocache",
    };
    if (explicit_name) {
      args.push_back("--model_name=underdog-bark-3.0");
    }
    ASSERT_OK_AND_ASSIGN(
        SubprocessResult result,
        RunSubprocess(binary_path, args, TempPath("cli_bark.log")));
    ASSERT_EQ(result.exit_code, 0) << result.combined_output;
    ASSERT_OK_AND_ASSIGN(std::string text, LoadFile(out_path.string()));
    EXPECT_THAT(text, HasSubstr("Hello"));
  }
}

}  // namespace
}  // namespace litert::omni::asr::bark
