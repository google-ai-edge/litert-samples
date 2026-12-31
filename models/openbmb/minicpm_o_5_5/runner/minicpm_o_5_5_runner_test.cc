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

#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <sstream>
#include <string>
#include <vector>

#include "models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "omni/omni_runner_lib.h"
#include "omni/testing/subprocess_test_utils.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::any2any::minicpm_o_5_5 {
namespace {

using ::testing::IsEmpty;
using ::testing::Not;

TEST(MiniCpmO5_5RunnerTest, RunsTextOnlyPromptAndWritesTranscriptFile) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      BuildSyntheticMiniCpmO5_5Bundle("minicpm_o_5_5_runner_text.litertlm"));
  const std::filesystem::path transcript_path =
      std::filesystem::path(::testing::TempDir()) / "runner_text_only.txt";

  OmniRunnerOptions options;
  options.model_name = "minicpm-o-5.5";
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.text = "Hello";
  options.generate_audio = false;
  options.max_new_tokens = 2;
  options.temperature = 0.0f;
  options.output_path = transcript_path.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  const std::string trimmed_out(absl::StripAsciiWhitespace(out.str()));
  EXPECT_THAT(trimmed_out, Not(IsEmpty()));

  ASSERT_OK_AND_ASSIGN(std::string file_contents,
                       ReadTestFileBytes(transcript_path));
  EXPECT_EQ(absl::StripAsciiWhitespace(file_contents), trimmed_out);
}

TEST(MiniCpmO5_5RunnerTest, RunsImageAudioTextPromptWithRealFiles) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      BuildSyntheticMiniCpmO5_5Bundle("minicpm_o_5_5_runner_omni.litertlm"));
  const std::filesystem::path wav_path =
      std::filesystem::path(::testing::TempDir()) / "runner_input_16k.wav";
  const std::filesystem::path png_path =
      std::filesystem::path(::testing::TempDir()) / "runner_input.png";
  const std::filesystem::path transcript_path =
      std::filesystem::path(::testing::TempDir()) / "runner_omni.txt";

  const std::vector<float> pcm =
      MakeTestSinePcm(/*num_samples=*/1600, /*freq_hz=*/440.0f,
                      /*sample_rate_hz=*/16000);
  ASSERT_OK(WriteTestWavFile(wav_path, pcm, /*sample_rate_hz=*/16000));
  std::vector<uint8_t> pixels(8 * 8 * 3, 128);
  ASSERT_OK(WriteTestPngFile(png_path, pixels, /*width=*/8, /*height=*/8,
                             /*channels=*/3));

  OmniRunnerOptions options;
  options.model_name = "minicpm-o-5.5";
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.audio_path = wav_path.string();
  options.image_path = png_path.string();
  options.text = "Hello";
  options.generate_audio = false;
  options.max_new_tokens = 2;
  options.temperature = 0.0f;
  options.output_path = transcript_path.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(absl::StripAsciiWhitespace(out.str()), Not(IsEmpty()));
}

TEST(MiniCpmO5_5RunnerTest, InfersModelNameFromLitertLmFilename) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      BuildSyntheticMiniCpmO5_5Bundle("minicpm_o_5_5_auto_infer.litertlm"));

  OmniRunnerOptions options;
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.text = "Hello";
  options.generate_audio = false;
  options.max_new_tokens = 2;
  options.temperature = 0.0f;

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(absl::StripAsciiWhitespace(out.str()), Not(IsEmpty()));
}

TEST(MiniCpmO5_5RunnerTest, ExecutesMiniCpmO5_5RunnerBinaryEndToEnd) {
  ASSERT_OK_AND_ASSIGN(
      const std::filesystem::path binary_path,
      ResolveRunfilesBinaryPath(
          "models/openbmb/minicpm_o_5_5/runner/"
          "minicpm_o_5_5_runner"));

  // 1. Explicit `--model_name=minicpm-o-5.5`.
  ASSERT_OK_AND_ASSIGN(
      std::string explicit_bundle,
      BuildSyntheticMiniCpmO5_5Bundle("runner_cli_explicit_model.litertlm"));
  const std::filesystem::path explicit_out =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit_out.txt";
  const std::filesystem::path explicit_log =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult explicit_res,
      RunSubprocess(binary_path,
                    {
                        "--model_name=minicpm-o-5.5",
                        absl::StrCat("--model_path=", explicit_bundle),
                        "--text=Hello",
                        "--generate_audio=false",
                        "--max_new_tokens=2",
                        "--temperature=0.0",
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", explicit_out.string()),
                    },
                    explicit_log));
  ASSERT_EQ(explicit_res.exit_code, 0) << explicit_res.combined_output;
  ASSERT_OK_AND_ASSIGN(std::string explicit_text,
                       ReadTestFileBytes(explicit_out));
  EXPECT_THAT(absl::StripAsciiWhitespace(explicit_text), Not(IsEmpty()));

  // 2. Filename-inferred model name without `--model_name`.
  ASSERT_OK_AND_ASSIGN(
      std::string inferred_bundle,
      BuildSyntheticMiniCpmO5_5Bundle("minicpm-o-5.5-inferred.litertlm"));
  const std::filesystem::path inferred_out =
      std::filesystem::path(::testing::TempDir()) / "cli_inferred_out.txt";
  const std::filesystem::path inferred_log =
      std::filesystem::path(::testing::TempDir()) / "cli_inferred.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult inferred_res,
      RunSubprocess(binary_path,
                    {
                        absl::StrCat("--model_path=", inferred_bundle),
                        "--text=Hello",
                        "--generate_audio=false",
                        "--max_new_tokens=2",
                        "--temperature=0.0",
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", inferred_out.string()),
                    },
                    inferred_log));
  ASSERT_EQ(inferred_res.exit_code, 0) << inferred_res.combined_output;
  ASSERT_OK_AND_ASSIGN(std::string inferred_text,
                       ReadTestFileBytes(inferred_out));
  EXPECT_THAT(absl::StripAsciiWhitespace(inferred_text), Not(IsEmpty()));
}

TEST(MiniCpmO5_5RunnerTest, RunsMainlineMiniCpmOMetadataWithUhdTwoInputVision) {
  SyntheticBundleOptions bundle_opts;
  bundle_opts.use_mainline_minicpm_o_metadata = true;
  bundle_opts.use_uhd_two_input_vision = true;
  bundle_opts.vision_side_px = 8;
  bundle_opts.vision_patch_size = 2;
  bundle_opts.vision_size_divisor = 8;
  bundle_opts.vision_use_superblock_4x4 = true;
  bundle_opts.vision_output_tokens = 1;
  bundle_opts.max_num_tokens = 64;
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      BuildSyntheticMiniCpmO5_5Bundle("minicpm_o_5_5_uhd2_mainline.litertlm",
                                      bundle_opts));
  const std::filesystem::path wav_path =
      std::filesystem::path(::testing::TempDir()) / "runner_uhd2_16k.wav";
  const std::filesystem::path png_path =
      std::filesystem::path(::testing::TempDir()) / "runner_uhd2_input.png";
  const std::vector<float> pcm =
      MakeTestSinePcm(/*num_samples=*/1600, /*freq_hz=*/440.0f,
                      /*sample_rate_hz=*/16000);
  ASSERT_OK(WriteTestWavFile(wav_path, pcm, /*sample_rate_hz=*/16000));
  std::vector<uint8_t> pixels(8 * 8 * 3, 128);
  ASSERT_OK(WriteTestPngFile(png_path, pixels, /*width=*/8, /*height=*/8,
                             /*channels=*/3));

  OmniRunnerOptions options;
  options.model_name = "minicpm_o_5_5";
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.audio_path = wav_path.string();
  options.image_path = png_path.string();
  options.text = "Hello";
  options.generate_audio = false;
  options.max_new_tokens = 2;
  options.temperature = 0.0f;

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(absl::StripAsciiWhitespace(out.str()), Not(IsEmpty()));
}

TEST(MiniCpmO5_5RunnerTest,
     RunsMainlineMiniCpmOMetadataWithUhdThreeInputVision) {
  SyntheticBundleOptions bundle_opts;
  bundle_opts.use_mainline_minicpm_o_metadata = true;
  bundle_opts.use_uhd_three_input_vision = true;
  bundle_opts.vision_side_px = 8;
  bundle_opts.vision_patch_size = 2;
  bundle_opts.vision_size_divisor = 8;
  bundle_opts.vision_use_superblock_4x4 = true;
  bundle_opts.vision_output_tokens = 1;
  bundle_opts.max_num_tokens = 64;
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      BuildSyntheticMiniCpmO5_5Bundle("minicpm_o_5_5_uhd3_mainline.litertlm",
                                      bundle_opts));
  const std::filesystem::path wav_path =
      std::filesystem::path(::testing::TempDir()) / "runner_uhd3_16k.wav";
  const std::filesystem::path png_path =
      std::filesystem::path(::testing::TempDir()) / "runner_uhd3_input.png";
  const std::vector<float> pcm =
      MakeTestSinePcm(/*num_samples=*/1600, /*freq_hz=*/440.0f,
                      /*sample_rate_hz=*/16000);
  ASSERT_OK(WriteTestWavFile(wav_path, pcm, /*sample_rate_hz=*/16000));
  std::vector<uint8_t> pixels(8 * 8 * 3, 128);
  ASSERT_OK(WriteTestPngFile(png_path, pixels, /*width=*/8, /*height=*/8,
                             /*channels=*/3));

  OmniRunnerOptions options;
  options.model_name = "minicpm_o_5_5";
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.audio_path = wav_path.string();
  options.image_path = png_path.string();
  options.text = "Hello";
  options.generate_audio = false;
  options.max_new_tokens = 2;
  options.temperature = 0.0f;

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(absl::StripAsciiWhitespace(out.str()), Not(IsEmpty()));
}

}  // namespace
}  // namespace litert::omni::any2any::minicpm_o_5_5
