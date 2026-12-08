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

#include <filesystem>  // NOLINT: Required for path manipulation.
#include <sstream>
#include <string>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_test_utils.h"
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

namespace litert::omni::asr {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

TEST(Nemotron35AsrStreamingRunnerTest,
     TranscribesStreamedWavFileInProcessAndWritesTranscriptOutput) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteNemotronTestBundle("runner_in_process_model.litertlm"));
  const std::filesystem::path wav_path =
      std::filesystem::path(::testing::TempDir()) / "runner_in_16k.wav";
  const std::filesystem::path transcript_path =
      std::filesystem::path(::testing::TempDir()) / "runner_in_transcript.txt";

  // 1.5s @ 16 kHz -> exercises `omni_runner_lib`'s 1-second streaming PCM push
  // loop across chunk boundaries.
  ASSERT_OK(WriteTestWavFile(wav_path, MakeTestSinePcm(24000), 16000));

  OmniRunnerOptions options;
  options.model_name = "nemotron-3.5-asr-streaming-0.6b";
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.audio_path = wav_path.string();
  options.output_path = transcript_path.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  const std::string trimmed_stdout(absl::StripAsciiWhitespace(out.str()));
  EXPECT_THAT(trimmed_stdout, HasSubstr("Hello"));

  ASSERT_OK_AND_ASSIGN(std::string file_text,
                       LoadFile(transcript_path.string()));
  EXPECT_EQ(absl::StripAsciiWhitespace(file_text), trimmed_stdout);
}

TEST(Nemotron35AsrStreamingRunnerTest,
     InfersModelNameFromFilenameAndRejectsUnsupportedTextFlag) {
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteNemotronTestBundle(
                           "nemotron_3_5_asr_streaming_auto_detect.litertlm"));
  const std::filesystem::path wav_path =
      std::filesystem::path(::testing::TempDir()) / "runner_auto_16k.wav";
  ASSERT_OK(WriteTestWavFile(wav_path, MakeTestSinePcm(8000), 16000));

  OmniRunnerOptions options;
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.audio_path = wav_path.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(absl::StripAsciiWhitespace(out.str()), Not(IsEmpty()));

  // ASR models reject `--text` in `BuildSpeech2TextSessionConfig`.
  options.text = "unsupported text input";
  std::ostringstream err_out;
  EXPECT_THAT(RunOmniRunner(options, err_out),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Nemotron35AsrStreamingRunnerTest,
     ExecutesNemotronRunnerBinaryEndToEndViaPosixSpawn) {
  ASSERT_OK_AND_ASSIGN(
      const std::filesystem::path binary_path,
      ResolveRunfilesBinaryPath("models/nemotron/"
                                "nemotron_3_5_asr_streaming/runner/"
                                "nemotron_3_5_asr_streaming_runner"));

  const std::filesystem::path wav_path =
      std::filesystem::path(::testing::TempDir()) / "cli_audio_16k.wav";
  ASSERT_OK(WriteTestWavFile(wav_path, MakeTestSinePcm(16000), 16000));

  // 1. Explicit `--model_name=nemotron-3.5-asr-streaming-0.6b`.
  ASSERT_OK_AND_ASSIGN(std::string explicit_bundle,
                       WriteNemotronTestBundle("cli_explicit_bundle.litertlm"));
  const std::filesystem::path explicit_out =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit_out.txt";
  const std::filesystem::path explicit_log =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult explicit_res,
      RunSubprocess(binary_path,
                    {
                        "--model_name=nemotron-3.5-asr-streaming-0.6b",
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
  EXPECT_THAT(absl::StripAsciiWhitespace(explicit_text), HasSubstr("Hello"));

  // 2. Filename-inferred model name without `--model_name`.
  ASSERT_OK_AND_ASSIGN(
      std::string inferred_bundle,
      WriteNemotronTestBundle(
          "nemotron-3.5-asr-streaming-0.6b-inferred.litertlm"));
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
  EXPECT_THAT(absl::StripAsciiWhitespace(inferred_text), HasSubstr("Hello"));
}

}  // namespace
}  // namespace litert::omni::asr
