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

#include "models/tongyi/z_image_turbo/runner/z_image_turbo_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"
#include "omni/omni_runner_lib.h"
#include "omni/testing/subprocess_test_utils.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::text2image {
namespace {

using ::testing::HasSubstr;

TEST(ZImageTurboRunnerTest, GeneratesValidPngWithExplicitModelName) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteZImageTurboBundle("runner_explicit_model.litertlm"));
  const std::filesystem::path out_png =
      std::filesystem::path(::testing::TempDir()) / "runner_explicit_out.png";

  OmniRunnerOptions options;
  options.model_name = "z-image-turbo";
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.text = "a red fox in snow";
  options.steps = 2;
  options.seed = 42;
  options.output_path = out_png.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(out.str(), HasSubstr("Saved 16x16 image to"));
  EXPECT_THAT(out.str(), HasSubstr(out_png.string()));

  ASSERT_OK_AND_ASSIGN(ParsedPngHeader png, ParsePngHeader(out_png));
  EXPECT_EQ(png.width, 16u);
  EXPECT_EQ(png.height, 16u);
  EXPECT_EQ(png.bit_depth, 8u);
  EXPECT_EQ(png.color_type, 2u);  // RGB888.
}

TEST(ZImageTurboRunnerTest, InfersModelNameFromLitertLmFilename) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteZImageTurboBundle("z_image_turbo_auto_infer.litertlm"));
  const std::filesystem::path out_png =
      std::filesystem::path(::testing::TempDir()) / "runner_inferred_out.png";

  OmniRunnerOptions options;
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.text = "sunset";
  options.steps = 2;
  options.output_path = out_png.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(out.str(), HasSubstr("Saved 16x16 image to"));

  ASSERT_OK_AND_ASSIGN(ParsedPngHeader png, ParsePngHeader(out_png));
  EXPECT_EQ(png.width, 16u);
  EXPECT_EQ(png.height, 16u);
}

TEST(ZImageTurboRunnerTest, ExecutesZImageTurboRunnerBinaryEndToEnd) {
  ASSERT_OK_AND_ASSIGN(
      const std::filesystem::path binary_path,
      ResolveRunfilesBinaryPath("models/tongyi/"
                                "z_image_turbo/runner/z_image_turbo_runner"));

  // 1. Explicit `--model_name=z-image-turbo`.
  ASSERT_OK_AND_ASSIGN(std::string explicit_bundle,
                       WriteZImageTurboBundle("cli_explicit_model.litertlm"));
  const std::filesystem::path explicit_out =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit_out.png";
  const std::filesystem::path explicit_log =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult explicit_res,
      RunSubprocess(binary_path,
                    {
                        "--model_name=z-image-turbo",
                        absl::StrCat("--model_path=", explicit_bundle),
                        "--text=a red fox",
                        "--steps=2",
                        "--seed=42",
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", explicit_out.string()),
                    },
                    explicit_log));
  ASSERT_EQ(explicit_res.exit_code, 0) << explicit_res.combined_output;
  ASSERT_OK_AND_ASSIGN(ParsedPngHeader explicit_png,
                       ParsePngHeader(explicit_out));
  EXPECT_EQ(explicit_png.width, 16u);
  EXPECT_EQ(explicit_png.height, 16u);

  // 2. Filename-inferred model name without `--model_name`.
  ASSERT_OK_AND_ASSIGN(
      std::string inferred_bundle,
      WriteZImageTurboBundle("z_image_turbo_cli_inferred.litertlm"));
  const std::filesystem::path inferred_out =
      std::filesystem::path(::testing::TempDir()) / "cli_inferred_out.png";
  const std::filesystem::path inferred_log =
      std::filesystem::path(::testing::TempDir()) / "cli_inferred.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult inferred_res,
      RunSubprocess(binary_path,
                    {
                        absl::StrCat("--model_path=", inferred_bundle),
                        "--text=cat",
                        "--steps=2",
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", inferred_out.string()),
                    },
                    inferred_log));
  ASSERT_EQ(inferred_res.exit_code, 0) << inferred_res.combined_output;
  ASSERT_OK_AND_ASSIGN(ParsedPngHeader inferred_png,
                       ParsePngHeader(inferred_out));
  EXPECT_EQ(inferred_png.width, 16u);
  EXPECT_EQ(inferred_png.height, 16u);
}

}  // namespace
}  // namespace litert::omni::text2image
