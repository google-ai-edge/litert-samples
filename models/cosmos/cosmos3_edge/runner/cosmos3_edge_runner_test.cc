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
#include <cstring>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "omni/base/model_utils.h"
#include "omni/omni_runner_lib.h"
#include "omni/testing/subprocess_test_utils.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/components/preprocessor/image_preprocessor.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::any2any {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

constexpr unsigned char kPngSignature[8] = {0x89, 'P',  'N',  'G',
                                            '\r', '\n', 0x1A, '\n'};

absl::StatusOr<lm::DecodedImage> VerifyAndDecodePngFile(
    const std::filesystem::path& path) {
  ABSL_ASSIGN_OR_RETURN(std::string bytes, LoadFile(path.string()));
  if (bytes.size() < 24 ||
      std::memcmp(bytes.data(), kPngSignature, sizeof(kPngSignature)) != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("File is not a valid PNG file: ", path.string()));
  }
  std::unique_ptr<lm::ImagePreprocessor> preprocessor =
      lm::ImagePreprocessor::Create();
  if (preprocessor == nullptr) {
    return absl::InternalError("ImagePreprocessor::Create returned null.");
  }
  return preprocessor->Decode(bytes);
}

TEST(Cosmos3EdgeRunnerTest, RunsModeATextAndImagePromptsAndInfersModelName) {
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteCosmos3EdgeBundle("cosmos3_edge_auto_infer.litertlm"));
  const std::filesystem::path png_path =
      std::filesystem::path(::testing::TempDir()) / "cosmos_runner_in.png";
  const std::filesystem::path transcript_path =
      std::filesystem::path(::testing::TempDir()) / "cosmos_runner_out.txt";

  std::vector<uint8_t> pixels(8 * 8 * 3, 180);
  ASSERT_OK(WriteTestPngFile(png_path, pixels, /*width=*/8, /*height=*/8,
                             /*channels=*/3));

  OmniRunnerOptions options;
  options.model_path = bundle_path;  // Auto-inferred from filename!
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.image_path = png_path.string();
  options.text = "Describe image";
  options.generate_image = false;
  options.max_new_tokens = 2;
  options.temperature = 0.0f;
  options.output_path = transcript_path.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  const std::string trimmed(absl::StripAsciiWhitespace(out.str()));
  EXPECT_EQ(trimmed, "Hello Hello");

  ASSERT_OK_AND_ASSIGN(std::string file_contents,
                       LoadFile(transcript_path.string()));
  EXPECT_EQ(absl::StripAsciiWhitespace(file_contents), trimmed);

  // Rejects `image_path` + `generate_image = true` (`InvalidArgumentError`).
  options.generate_image = true;
  std::ostringstream err_out;
  EXPECT_THAT(RunOmniRunner(options, err_out),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Cosmos3EdgeRunnerTest, RunsModeBT2iAndWritesValidPngFile) {
  Cosmos3EdgeTestBundleOptions bundle_opts;
  bundle_opts.generate_image = true;
  bundle_opts.vae_r = 1.0f;
  bundle_opts.vae_g = 0.0f;
  bundle_opts.vae_b = -1.0f;
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteCosmos3EdgeBundle("cosmos3_runner_t2i.litertlm", bundle_opts));
  const std::filesystem::path out_png_path =
      std::filesystem::path(::testing::TempDir()) / "cosmos3_t2i_out.png";

  OmniRunnerOptions options;
  options.model_name = "cosmos3-edge";
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.text = "red fox";
  options.generate_image = true;
  options.cfg_weight = 2.0f;
  options.seed = 42;
  options.output_path = out_png_path.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(out.str(), HasSubstr("Saved 32x32 image to"));
  EXPECT_THAT(out.str(), HasSubstr(out_png_path.string()));

  ASSERT_OK_AND_ASSIGN(lm::DecodedImage decoded,
                       VerifyAndDecodePngFile(out_png_path));
  EXPECT_EQ(decoded.width, 32);
  EXPECT_EQ(decoded.height, 32);
  ASSERT_EQ(decoded.pixels.size(), 32u * 32u * 3u);
  EXPECT_EQ(decoded.pixels[0], 255);
  EXPECT_EQ(decoded.pixels[1], 128);
  EXPECT_EQ(decoded.pixels[2], 0);
}

TEST(Cosmos3EdgeRunnerTest,
     ExecutesCosmos3EdgeRunnerBinaryEndToEndInModeAAndModeB) {
  ASSERT_OK_AND_ASSIGN(
      const std::filesystem::path binary_path,
      ResolveRunfilesBinaryPath(
          "models/cosmos/cosmos3_edge/runner/"
          "cosmos3_edge_runner"));

  // 1. Mode A VLM subprocess (with filename auto-inference).
  ASSERT_OK_AND_ASSIGN(std::string vlm_bundle,
                       WriteCosmos3EdgeBundle("cosmos3_edge_cli_vlm.litertlm"));
  const std::filesystem::path vlm_out =
      std::filesystem::path(::testing::TempDir()) / "cli_vlm_out.txt";
  const std::filesystem::path vlm_log =
      std::filesystem::path(::testing::TempDir()) / "cli_vlm.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult vlm_res,
      RunSubprocess(binary_path,
                    {
                        absl::StrCat("--model_path=", vlm_bundle),
                        "--text=Hello",
                        "--generate_image=false",
                        "--max_new_tokens=2",
                        "--temperature=0.0",
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", vlm_out.string()),
                    },
                    vlm_log));
  ASSERT_EQ(vlm_res.exit_code, 0) << vlm_res.combined_output;
  ASSERT_OK_AND_ASSIGN(std::string vlm_text, LoadFile(vlm_out.string()));
  EXPECT_THAT(absl::StripAsciiWhitespace(vlm_text), Not(IsEmpty()));

  // 2. Mode B T2I subprocess writing a valid PNG file.
  Cosmos3EdgeTestBundleOptions gen_opts;
  gen_opts.generate_image = true;
  gen_opts.vae_r = 1.0f;
  gen_opts.vae_g = 0.0f;
  gen_opts.vae_b = -1.0f;
  ASSERT_OK_AND_ASSIGN(
      std::string gen_bundle,
      WriteCosmos3EdgeBundle("cosmos3_edge_cli_gen.litertlm", gen_opts));
  const std::filesystem::path gen_png_out =
      std::filesystem::path(::testing::TempDir()) / "cli_gen_out.png";
  const std::filesystem::path gen_log =
      std::filesystem::path(::testing::TempDir()) / "cli_gen.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult gen_res,
      RunSubprocess(binary_path,
                    {
                        "--model_name=cosmos3-edge",
                        absl::StrCat("--model_path=", gen_bundle),
                        "--text=fox",
                        "--generate_image=true",
                        "--cfg_weight=2.0",
                        "--seed=42",
                        "--num_threads=1",
                        "--cache_dir=:nocache",
                        absl::StrCat("--output_path=", gen_png_out.string()),
                    },
                    gen_log));
  ASSERT_EQ(gen_res.exit_code, 0) << gen_res.combined_output;
  ASSERT_OK_AND_ASSIGN(lm::DecodedImage decoded,
                       VerifyAndDecodePngFile(gen_png_out));
  EXPECT_EQ(decoded.width, 32);
  EXPECT_EQ(decoded.height, 32);
  EXPECT_EQ(decoded.pixels[0], 255);
  EXPECT_EQ(decoded.pixels[1], 128);
  EXPECT_EQ(decoded.pixels[2], 0);
}

}  // namespace
}  // namespace litert::omni::any2any
