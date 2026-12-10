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
#include <filesystem>  // NOLINT: Required for test path manipulation.
#include <sstream>
#include <string>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "omni/omni_runner_lib.h"
#include "omni/testing/subprocess_test_utils.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::any2any::nemotron_parse_2 {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;

TEST(NemotronParse2RunnerTest,
     RunsImageOnlyDefaultPromptCustomTaskPromptAndRejectsTextOnly) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteNemotronParse2Bundle("runner_inproc_model.litertlm"));
  const std::filesystem::path png_path =
      std::filesystem::path(::testing::TempDir()) / "runner_page.png";
  const std::filesystem::path out_txt_path =
      std::filesystem::path(::testing::TempDir()) / "runner_parsed.md";
  ASSERT_OK(WriteTestPngFile(png_path, std::vector<uint8_t>(12 * 16 * 3, 255),
                             /*width=*/16, /*height=*/12, /*channels=*/3));

  OmniRunnerOptions img_only_opts;
  img_only_opts.model_name = "nemotron-parse-2.0";
  img_only_opts.model_path = bundle_path;
  img_only_opts.cache_dir = ":nocache";
  img_only_opts.num_threads = 1;
  img_only_opts.image_path = png_path.string();
  img_only_opts.output_path = out_txt_path.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(img_only_opts, out));
  const std::string trimmed_stdout(absl::StripAsciiWhitespace(out.str()));
  EXPECT_THAT(trimmed_stdout,
              AllOf(HasSubstr("Invoice"), HasSubstr("<x_0.10>")));
  ASSERT_OK_AND_ASSIGN(std::string file_text, ReadTestFileBytes(out_txt_path));
  EXPECT_EQ(absl::StripAsciiWhitespace(file_text), trimmed_stdout);

  ASSERT_OK_AND_ASSIGN(
      std::string named_bundle,
      WriteNemotronParse2Bundle("nemotron-parse-2.0-auto.litertlm"));
  OmniRunnerOptions custom_prompt_opts;
  custom_prompt_opts.model_path = named_bundle;
  custom_prompt_opts.cache_dir = ":nocache";
  custom_prompt_opts.num_threads = 1;
  custom_prompt_opts.image_path = png_path.string();
  custom_prompt_opts.text = "</s><s><output_plain>";

  std::ostringstream custom_out;
  ASSERT_OK(RunOmniRunner(custom_prompt_opts, custom_out));
  EXPECT_THAT(custom_out.str(), HasSubstr("Invoice"));

  OmniRunnerOptions missing_img_opts;
  missing_img_opts.model_name = "nemotron-parse-2.0";
  missing_img_opts.model_path = bundle_path;
  missing_img_opts.cache_dir = ":nocache";
  missing_img_opts.num_threads = 1;
  missing_img_opts.text = "<output_plain>";

  std::ostringstream err_out;
  EXPECT_THAT(RunOmniRunner(missing_img_opts, err_out),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires an ImageInput")));
}

TEST(NemotronParse2RunnerTest, ExecutesNemotronParse2RunnerBinaryEndToEnd) {
  ASSERT_OK_AND_ASSIGN(
      const std::filesystem::path binary_path,
      ResolveRunfilesBinaryPath(
          "models/nemotron/nemotron_parse_2/runner/"
          "nemotron_parse_2_runner"));

  const std::filesystem::path png_path =
      std::filesystem::path(::testing::TempDir()) / "cli_page.png";
  ASSERT_OK(WriteTestPngFile(png_path, std::vector<uint8_t>(8 * 8 * 3, 250),
                             /*width=*/8, /*height=*/8, /*channels=*/3));

  ASSERT_OK_AND_ASSIGN(
      std::string explicit_bundle,
      WriteNemotronParse2Bundle("cli_explicit_model.litertlm"));
  const std::filesystem::path explicit_out =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit_out.md";
  const std::filesystem::path explicit_log =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult explicit_res,
      RunSubprocess(binary_path,
                    {
                        "--model_name=nemotron-parse-2.0",
                        absl::StrCat("--model_path=", explicit_bundle),
                        absl::StrCat("--image_path=", png_path.string()),
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", explicit_out.string()),
                    },
                    explicit_log));
  ASSERT_EQ(explicit_res.exit_code, 0) << explicit_res.combined_output;
  ASSERT_OK_AND_ASSIGN(std::string explicit_text,
                       ReadTestFileBytes(explicit_out));
  EXPECT_THAT(explicit_text,
              AllOf(HasSubstr("Invoice"), HasSubstr("<x_0.10>")));

  ASSERT_OK_AND_ASSIGN(
      std::string inferred_bundle,
      WriteNemotronParse2Bundle("nemotron_parse_2_cli.litertlm"));
  const std::filesystem::path inferred_out =
      std::filesystem::path(::testing::TempDir()) / "cli_inferred_out.md";
  const std::filesystem::path inferred_log =
      std::filesystem::path(::testing::TempDir()) / "cli_inferred.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult inferred_res,
      RunSubprocess(binary_path,
                    {
                        absl::StrCat("--model_path=", inferred_bundle),
                        absl::StrCat("--image_path=", png_path.string()),
                        "--text=</s><s><predict_bbox><output_markdown>",
                        "--max_new_tokens=4",
                        "--temperature=0.0",
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", inferred_out.string()),
                    },
                    inferred_log));
  ASSERT_EQ(inferred_res.exit_code, 0) << inferred_res.combined_output;
  ASSERT_OK_AND_ASSIGN(std::string inferred_text,
                       ReadTestFileBytes(inferred_out));
  EXPECT_THAT(inferred_text,
              AllOf(HasSubstr("Invoice"), HasSubstr("<x_0.10>")));
}

}  // namespace
}  // namespace litert::omni::any2any::nemotron_parse_2
