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
#include <vector>

#include "models/lfm/lfm2_5_audio/runner/lfm2_audio.pb.h"
#include "models/lfm/lfm2_5_audio/runner/lfm2_audio_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "omni/omni_runner_lib.h"
#include "omni/testing/subprocess_test_utils.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::any2any {
namespace {

using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

TEST(Lfm2AudioRunnerTest, RunsTextOnlyPromptAndWritesTranscriptFile) {
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteLfm2AudioBundle("lfm2_runner_text_only.litertlm"));
  const std::filesystem::path transcript_path =
      std::filesystem::path(::testing::TempDir()) / "runner_text_only.txt";

  OmniRunnerOptions options;
  options.model_name = "lfm2.5-audio-1.5b";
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

TEST(Lfm2AudioRunnerTest, RunsAudioAndTextPromptWithRealWavFile) {
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteLfm2AudioBundle("lfm2_runner_audio_text.litertlm"));
  const std::filesystem::path wav_path =
      std::filesystem::path(::testing::TempDir()) / "runner_input_16k.wav";
  const std::filesystem::path transcript_path =
      std::filesystem::path(::testing::TempDir()) / "runner_audio_text.txt";

  const std::vector<float> pcm =
      MakeTestSinePcm(/*num_samples=*/1600, /*freq_hz=*/440.0f,
                      /*sample_rate_hz=*/16000);
  ASSERT_OK(WriteTestWavFile(wav_path, pcm, /*sample_rate_hz=*/16000));

  OmniRunnerOptions options;
  options.model_name = "lfm2.5-audio-1.5b";
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.audio_path = wav_path.string();
  options.text = "Hello";
  options.generate_audio = false;
  options.max_new_tokens = 2;
  options.temperature = 0.0f;
  options.output_path = transcript_path.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(absl::StripAsciiWhitespace(out.str()), Not(IsEmpty()));

  ASSERT_OK_AND_ASSIGN(std::string file_contents,
                       ReadTestFileBytes(transcript_path));
  EXPECT_THAT(absl::StripAsciiWhitespace(file_contents), Not(IsEmpty()));
}

TEST(Lfm2AudioRunnerTest, InfersModelNameFromLitertLmFilename) {
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteLfm2AudioBundle("lfm2_audio_auto_infer.litertlm"));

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

TEST(Lfm2AudioRunnerTest, GeneratesSpeechAndWritesValid24kHzMonoPcmWav) {
  ASSERT_OK_AND_ASSIGN(lm::proto::Any2AnyMetadata meta,
                       BuildDefaultTestMetadata());
  lm::proto::Lfm2Audio lfm2;
  ASSERT_TRUE(meta.any2any_model_type().custom_model().UnpackTo(&lfm2));
  // Split the 32-element output of `checksum_fake_lm_embedding_input.tflite`
  // into 28 vocab logits + 4 hidden-state dimensions so speech generation can
  // extract `llm_hidden` without mocks.
  lfm2.set_llm_vocab_size(28);
  lfm2.set_llm_hidden_size(4);
  lfm2.set_tts_hidden_size(4);
  lfm2.set_tts_vocab_size(8);
  lfm2.set_tts_num_codebooks(8);
  lfm2.set_generate_audio(true);
  lfm2.set_max_new_tokens(8);
  lfm2.set_max_tts_tokens(4);
  ASSERT_TRUE(
      meta.mutable_any2any_model_type()->mutable_custom_model()->PackFrom(
          lfm2));

  Lfm2AudioTestBundleOptions bundle_options;
  bundle_options.custom_meta = &meta;
  bundle_options.include_tts_models = true;
  bundle_options.llm_hidden_size = 4;
  bundle_options.tts_hidden_size = 4;
  bundle_options.tts_vocab_size = 8;
  bundle_options.tts_num_codebooks = 8;
  bundle_options.vocoder_chunk_frames = 2;
  bundle_options.vocoder_samples_per_frame = 8;
  bundle_options.vocoder_output_amplitude = 0.25f;

  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteLfm2AudioBundle("lfm2_runner_speech.litertlm", bundle_options));
  const std::filesystem::path out_wav_path =
      std::filesystem::path(::testing::TempDir()) / "runner_speech_out.wav";

  OmniRunnerOptions options;
  options.model_name = "lfm2.5-audio-1.5b";
  options.model_path = bundle_path;
  options.cache_dir = ":nocache";
  options.num_threads = 1;
  options.text = "Hello";
  options.generate_audio = true;
  options.max_new_tokens = 8;
  options.temperature = 0.0f;
  options.output_path = out_wav_path.string();

  std::ostringstream out;
  ASSERT_OK(RunOmniRunner(options, out));
  EXPECT_THAT(out.str(), HasSubstr("@ 24000 Hz"));
  EXPECT_THAT(out.str(), HasSubstr(out_wav_path.string()));

  ASSERT_OK_AND_ASSIGN(ParsedPcmWav wav, ParsePcmWavFile(out_wav_path));
  EXPECT_EQ(wav.audio_format, 1);
  EXPECT_EQ(wav.num_channels, 1);
  EXPECT_EQ(wav.sample_rate_hz, 24000);
  EXPECT_EQ(wav.bits_per_sample, 16);
  // Interleaved mode switches to audio after 6 text steps, generating 2 audio
  // frames * 8 samples/frame = 16 PCM samples.
  ASSERT_EQ(wav.samples.size(), 16u);
  const int16_t expected_pcm = static_cast<int16_t>(std::lround(0.25f * 32767));
  for (int16_t sample : wav.samples) {
    EXPECT_NEAR(sample, expected_pcm, 2);
  }
}

TEST(Lfm2AudioRunnerTest, ExecutesLfm2AudioRunnerBinaryEndToEnd) {
  ASSERT_OK_AND_ASSIGN(
      const std::filesystem::path binary_path,
      ResolveRunfilesBinaryPath(
          "models/lfm/lfm2_5_audio/runner/"
          "lfm2_audio_runner"));

  // 1. Explicit `--model_name=lfm2.5-audio-1.5b`.
  ASSERT_OK_AND_ASSIGN(
      std::string explicit_bundle,
      WriteLfm2AudioBundle("runner_cli_explicit_model.litertlm"));
  const std::filesystem::path explicit_out =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit_out.txt";
  const std::filesystem::path explicit_log =
      std::filesystem::path(::testing::TempDir()) / "cli_explicit.log";

  ASSERT_OK_AND_ASSIGN(
      SubprocessResult explicit_res,
      RunSubprocess(binary_path,
                    {
                        "--model_name=lfm2.5-audio-1.5b",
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
      WriteLfm2AudioBundle("lfm2_audio_cli_inferred.litertlm"));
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

}  // namespace
}  // namespace litert::omni::any2any
