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

#include <cmath>
#include <cstdint>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <sstream>
#include <string>

#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "models/openbmb/voxcpm/runner/voxcpm_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "omni/omni_runner_lib.h"
#include "omni/testing/subprocess_test_utils.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::tts::voxcpm {
namespace {

using ::testing::HasSubstr;

TEST(VoxCpmRunnerTest, GeneratesValid44100HzWavWithExplicitModelName) {
  VoxCpmTestBundleOptions bundle_opts;
  bundle_opts.vae_output_value = 0.25f;
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteVoxCpmBundle("runner_explicit_model.litertlm", bundle_opts));
  const std::filesystem::path out_wav_path =
      std::filesystem::path(::testing::TempDir()) / "voxcpm_explicit.wav";

  OmniRunnerOptions options;
  options.model_name = "voxcpm-1.5";
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.language = "en-US";
  options.text = "Hello world";
  options.output_path = out_wav_path.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(out.str(), HasSubstr("@ 44100 Hz"));
  EXPECT_THAT(out.str(), HasSubstr(out_wav_path.string()));

  ASSERT_OK_AND_ASSIGN(ParsedPcmWav wav, ParsePcmWavFile(out_wav_path));
  EXPECT_EQ(wav.audio_format, 1);
  EXPECT_EQ(wav.num_channels, 1);
  EXPECT_EQ(wav.sample_rate_hz, static_cast<uint32_t>(kDefaultSampleRateHz));
  EXPECT_EQ(wav.bits_per_sample, 16);
  // 4 patches * 2 frames * 8 samples = 64 samples.
  ASSERT_EQ(wav.samples.size(), 64u);
  const int16_t expected_pcm = static_cast<int16_t>(std::lround(0.25f * 32767));
  for (int16_t sample : wav.samples) {
    EXPECT_NEAR(sample, expected_pcm, 2);
  }
}

TEST(VoxCpmRunnerTest, InfersModelNameFromFilenameAndHandlesChineseText) {
  VoxCpmTestBundleOptions bundle_opts;
  bundle_opts.vae_output_value = 0.5f;
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteVoxCpmBundle("voxcpm-1.5_auto_infer.litertlm", bundle_opts));
  const std::filesystem::path out_wav_path =
      std::filesystem::path(::testing::TempDir()) / "voxcpm_inferred_zh.wav";

  OmniRunnerOptions options;
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.language = "zh-CN";
  options.text = "你好 ▁世界";
  options.output_path = out_wav_path.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(out.str(), HasSubstr("@ 44100 Hz"));

  ASSERT_OK_AND_ASSIGN(ParsedPcmWav wav, ParsePcmWavFile(out_wav_path));
  EXPECT_EQ(wav.audio_format, 1);
  EXPECT_EQ(wav.num_channels, 1);
  EXPECT_EQ(wav.sample_rate_hz, static_cast<uint32_t>(kDefaultSampleRateHz));
  EXPECT_EQ(wav.bits_per_sample, 16);
  EXPECT_EQ(wav.samples.size(), 64u);
}

TEST(VoxCpmRunnerTest, ExecutesVoxCpmRunnerBinaryEndToEnd) {
  ASSERT_OK_AND_ASSIGN(
      std::filesystem::path binary_path,
      ResolveRunfilesBinaryPath(
          "models/openbmb/voxcpm/runner/"
          "voxcpm_runner"));

  // 1. Explicit `--model_name=voxcpm-1.5`.
  ASSERT_OK_AND_ASSIGN(std::string explicit_bundle,
                       WriteVoxCpmBundle("cli_explicit_model.litertlm"));
  const std::filesystem::path explicit_wav =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit.wav";
  const std::filesystem::path explicit_log =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult explicit_res,
      RunSubprocess(binary_path,
                    {
                        "--model_name=voxcpm-1.5",
                        absl::StrCat("--model_path=", explicit_bundle),
                        "--text=Hello world",
                        "--language=en-US",
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", explicit_wav.string()),
                    },
                    explicit_log));
  ASSERT_EQ(explicit_res.exit_code, 0) << explicit_res.combined_output;
  ASSERT_OK_AND_ASSIGN(ParsedPcmWav explicit_parsed,
                       ParsePcmWavFile(explicit_wav));
  EXPECT_EQ(explicit_parsed.audio_format, 1);
  EXPECT_EQ(explicit_parsed.num_channels, 1);
  EXPECT_EQ(explicit_parsed.sample_rate_hz,
            static_cast<uint32_t>(kDefaultSampleRateHz));
  EXPECT_EQ(explicit_parsed.bits_per_sample, 16);
  EXPECT_FALSE(explicit_parsed.samples.empty());

  // 2. Filename-inferred auto-detection without `--model_name`.
  ASSERT_OK_AND_ASSIGN(std::string inferred_bundle,
                       WriteVoxCpmBundle("voxcpm_cli_inferred.litertlm"));
  const std::filesystem::path inferred_wav =
      std::filesystem::path(::testing::TempDir()) / "cli_inferred.wav";
  const std::filesystem::path inferred_log =
      std::filesystem::path(::testing::TempDir()) / "cli_inferred.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult inferred_res,
      RunSubprocess(binary_path,
                    {
                        absl::StrCat("--model_path=", inferred_bundle),
                        "--text=Hello world",
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", inferred_wav.string()),
                    },
                    inferred_log));
  ASSERT_EQ(inferred_res.exit_code, 0) << inferred_res.combined_output;
  ASSERT_OK_AND_ASSIGN(ParsedPcmWav inferred_parsed,
                       ParsePcmWavFile(inferred_wav));
  EXPECT_EQ(inferred_parsed.audio_format, 1);
  EXPECT_EQ(inferred_parsed.num_channels, 1);
  EXPECT_EQ(inferred_parsed.sample_rate_hz,
            static_cast<uint32_t>(kDefaultSampleRateHz));
  EXPECT_EQ(inferred_parsed.bits_per_sample, 16);
  EXPECT_FALSE(inferred_parsed.samples.empty());
}

}  // namespace
}  // namespace litert::omni::tts::voxcpm
