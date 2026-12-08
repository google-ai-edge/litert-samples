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
#include <filesystem>  // NOLINT: Required for test file paths.
#include <sstream>
#include <string>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_test_utils.h"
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
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::speech2text {
namespace {

using ::absl_testing::StatusIs;

std::filesystem::path WriteTestSineWav(const std::string& filename,
                                       size_t num_samples) {
  const std::vector<float> pcm = MakeTestSinePcm(num_samples);
  const std::filesystem::path wav_path =
      std::filesystem::path(::testing::TempDir()) / filename;
  EXPECT_OK(WriteTestWavFile(wav_path, pcm, /*sample_rate_hz=*/16000));
  return wav_path;
}

TEST(VoxtralRealtimeRunnerTest, StreamsMultiSecondWavAndWritesTranscriptFile) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteVoxtralRealtimeTestBundle("voxtral_runner_inproc.litertlm"));
  // 20,000 samples (1.25 s at 16 kHz) exercises `omni_runner_lib`'s 1-second
  // streaming chunk loop plus remainder chunk!
  const std::filesystem::path wav_path =
      WriteTestSineWav("voxtral_runner_inproc.wav", 20000);
  const std::filesystem::path out_txt =
      std::filesystem::path(::testing::TempDir()) / "voxtral_inproc_out.txt";

  OmniRunnerOptions options;
  options.model_name = "voxtral-mini-4b-realtime-2602";
  options.model_path = bundle_path;
  options.audio_path = wav_path.string();
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.output_path = out_txt.string();

  std::ostringstream stdout_stream;
  ASSERT_OK(RunOmniRunner(options, stdout_stream));
  EXPECT_EQ(absl::StripAsciiWhitespace(stdout_stream.str()),
            "Hello world realtime");

  ASSERT_OK_AND_ASSIGN(std::string file_text, LoadFile(out_txt.string()));
  EXPECT_EQ(absl::StripAsciiWhitespace(file_text), "Hello world realtime");
}

TEST(VoxtralRealtimeRunnerTest,
     InfersModelNameFromFilenameAndRejectsUnsupportedTextFlag) {
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteVoxtralRealtimeTestBundle(
                           "voxtral_mini_4b_realtime_auto_infer.litertlm"));
  const std::filesystem::path wav_path =
      WriteTestSineWav("voxtral_runner_infer.wav", 3200);

  OmniRunnerOptions options;
  options.model_path = bundle_path;
  options.audio_path = wav_path.string();
  options.cache_dir = ":nocache";
  options.num_threads = 1;

  std::ostringstream stdout_stream;
  ASSERT_OK(RunOmniRunner(options, stdout_stream));
  EXPECT_EQ(absl::StripAsciiWhitespace(stdout_stream.str()),
            "Hello world realtime");

  // Speech2Text models reject `--text` in `RunOmniRunner`.
  options.text = "unexpected text prompt";
  std::ostringstream err_stream;
  EXPECT_THAT(RunOmniRunner(options, err_stream),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(VoxtralRealtimeRunnerTest, ExecutesStandaloneRunnerBinaryEndToEnd) {
  ASSERT_OK_AND_ASSIGN(
      const std::filesystem::path binary_path,
      ResolveRunfilesBinaryPath(
          "models/voxtral/voxtral_mini_4b_realtime/"
          "runner/voxtral_mini_4b_realtime_runner"));

  const std::filesystem::path wav_path =
      WriteTestSineWav("voxtral_cli_input.wav", 3200);

  // 1. Explicit `--model_name=voxtral-mini-4b-realtime-2602`.
  ASSERT_OK_AND_ASSIGN(
      std::string explicit_bundle,
      WriteVoxtralRealtimeTestBundle("cli_explicit_voxtral.litertlm"));
  const std::filesystem::path explicit_out =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit_out.txt";
  const std::filesystem::path explicit_log =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult explicit_res,
      RunSubprocess(binary_path,
                    {
                        "--model_name=voxtral-mini-4b-realtime-2602",
                        absl::StrCat("--model_path=", explicit_bundle),
                        absl::StrCat("--audio_path=", wav_path.string()),
                        "--backend=cpu",
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", explicit_out.string()),
                    },
                    explicit_log));
  ASSERT_EQ(explicit_res.exit_code, 0) << explicit_res.combined_output;
  ASSERT_OK_AND_ASSIGN(std::string explicit_text,
                       LoadFile(explicit_out.string()));
  EXPECT_EQ(absl::StripAsciiWhitespace(explicit_text), "Hello world realtime");

  // 2. Filename-inferred model name without `--model_name`.
  ASSERT_OK_AND_ASSIGN(
      std::string inferred_bundle,
      WriteVoxtralRealtimeTestBundle("voxtral_realtime_cli_inferred.litertlm"));
  const std::filesystem::path inferred_out =
      std::filesystem::path(::testing::TempDir()) / "cli_inferred_out.txt";
  const std::filesystem::path inferred_log =
      std::filesystem::path(::testing::TempDir()) / "cli_inferred.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult inferred_res,
      RunSubprocess(binary_path,
                    {
                        absl::StrCat("--model_path=", inferred_bundle),
                        absl::StrCat("--audio_path=", wav_path.string()),
                        "--backend=cpu",
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", inferred_out.string()),
                    },
                    inferred_log));
  ASSERT_EQ(inferred_res.exit_code, 0) << inferred_res.combined_output;
  ASSERT_OK_AND_ASSIGN(std::string inferred_text,
                       LoadFile(inferred_out.string()));
  EXPECT_EQ(absl::StripAsciiWhitespace(inferred_text), "Hello world realtime");
}

}  // namespace
}  // namespace litert::omni::speech2text
