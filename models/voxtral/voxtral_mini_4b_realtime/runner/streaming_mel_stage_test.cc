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

#include "models/voxtral/voxtral_mini_4b_realtime/runner/streaming_mel_stage.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <utility>
#include <vector>

#include "models/voxtral/voxtral_mini_4b_realtime/runner/io_types.h"
#include "models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime_model_config.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "omni/base/io_types.h"
#include "omni/omni_session.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::speech2text {
namespace {

using ::absl_testing::StatusIs;
using ::testing::FloatNear;

absl::StatusOr<std::vector<VoxtralMelChunk>> CollectAllChunks(
    StreamingMelStage& stage) {
  std::vector<VoxtralMelChunk> chunks;
  while (true) {
    while (stage.HasOutput()) {
      auto out = stage.GetOutput();
      if (!out.ok()) {
        return out.status();
      }
      chunks.push_back(*std::move(out));
    }
    absl::Status status = stage.Schedule();
    if (absl::IsOutOfRange(status)) {
      while (stage.HasOutput()) {
        auto out = stage.GetOutput();
        if (!out.ok()) {
          return out.status();
        }
        chunks.push_back(*std::move(out));
      }
      break;
    }
    if (!status.ok() && !absl::IsNotFound(status)) {
      return status;
    }
    if (absl::IsNotFound(status) && !stage.HasOutput()) {
      break;
    }
  }
  return chunks;
}

TEST(StreamingMelStageTest, SilenceNormalizationAndDefaultPaddingTokenCounts) {
  VoxtralRealtimeModelConfig config;
  auto source = std::make_unique<PushInputSource>();
  PushInputSource* raw_source = source.get();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<StreamingMelStage> stage,
                       StreamingMelStage::Create(config, std::move(source)));

  // Push 2,000 zero samples (aligns to 2 * 1280 = 2,560 samples = 2 real
  // tokens). Total expected tokens: 32 (left) + 2 (aligned real) + 17 (right)
  // = 51 tokens of shape [1, 128, 8].
  ASSERT_OK(raw_source->PushInput(
      AudioInput{.pcm_samples = std::vector<float>(2000, 0.0f)}));
  raw_source->Finish();

  ASSERT_OK_AND_ASSIGN(std::vector<VoxtralMelChunk> chunks,
                       CollectAllChunks(*stage));
  ASSERT_EQ(chunks.size(), 51u);

  // Silence floor: log10(1e-10) = -10.0, clamped to global_log_mel_max - 8.0 =
  // 1.5 - 8.0 = -6.5, then (-6.5 + 4.0) / 4.0 = -0.625.
  for (size_t t = 0; t < chunks.size(); ++t) {
    EXPECT_EQ(chunks[t].token_index, static_cast<int64_t>(t));
    EXPECT_EQ(chunks[t].is_last, (t + 1 == chunks.size()));
    ASSERT_EQ(chunks[t].mel_features.size(), 128u * 8u);
    for (float v : chunks[t].mel_features) {
      EXPECT_THAT(v, FloatNear(-0.625f, 1e-5f));
    }
  }
}

TEST(StreamingMelStageTest, PureToneMatchesExpectedSlaneyMelRowLayoutAndValue) {
  VoxtralRealtimeModelConfig config;
  config.left_pad_tokens = 2;
  config.delay_tokens = 1;
  config.right_pad_extra_tokens = 1;

  auto source = std::make_unique<PushInputSource>();
  PushInputSource* raw_source = source.get();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<StreamingMelStage> stage,
                       StreamingMelStage::Create(config, std::move(source)));

  // 3 full audio tokens (3 * 1280 = 3,840 samples) of a 1000 Hz unit-amplitude
  // sine wave (exact 400-pt DFT bin k = 25). Token index 3 (`left_pad_tokens +
  // 1`) sits strictly in the steady-state interior of the tone.
  std::vector<float> sine_1khz(3840);
  for (size_t i = 0; i < sine_1khz.size(); ++i) {
    sine_1khz[i] = std::sin(2.0f * std::numbers::pi_v<float> * 1000.0f *
                            static_cast<float>(i) / 16000.0f);
  }
  ASSERT_OK(raw_source->PushInput(AudioInput{.pcm_samples = sine_1khz}));
  raw_source->Finish();

  ASSERT_OK_AND_ASSIGN(std::vector<VoxtralMelChunk> chunks,
                       CollectAllChunks(*stage));
  ASSERT_EQ(chunks.size(), 8u);  // 2 left + 3 real + 3 right.

  const std::vector<float>& mid = chunks[3].mel_features;
  ASSERT_EQ(mid.size(), 128u * 8u);
  // Verify mel-major `[1, 128, 8]` layout: across every frame `f in 0..7`, the
  // peak sits at Slaney mel row 42 (center 1005.65 Hz) with analytical
  // normalized value `1.624961`, while distant bins stay at silence floor.
  constexpr size_t kExpectedPeakMelRow = 42;
  constexpr float kExpectedPeakNormVal = 1.624961f;
  for (size_t f = 0; f < 8; ++f) {
    size_t best_m = 0;
    float best_v = mid[f];
    for (size_t m = 1; m < 128; ++m) {
      const float v = mid[m * 8 + f];
      if (v > best_v) {
        best_v = v;
        best_m = m;
      }
    }
    EXPECT_EQ(best_m, kExpectedPeakMelRow) << "Frame " << f;
    EXPECT_THAT(best_v, FloatNear(kExpectedPeakNormVal, 5e-3f))
        << "Frame " << f;
    EXPECT_THAT(mid[0 * 8 + f], FloatNear(-0.625f, 1e-4f)) << "Frame " << f;
    EXPECT_THAT(mid[100 * 8 + f], FloatNear(-0.625f, 1e-4f)) << "Frame " << f;
  }
}

TEST(StreamingMelStageTest, StreamingChunkInvarianceAcrossArbitraryChunkSizes) {
  VoxtralRealtimeModelConfig config;
  config.left_pad_tokens = 4;
  config.delay_tokens = 2;
  config.right_pad_extra_tokens = 2;

  // Build a non-stationary 4,100-sample waveform combining two sinusoids and an
  // amplitude ramp so reflect padding and STFT overlap are exercised.
  std::vector<float> waveform(4100);
  for (size_t i = 0; i < waveform.size(); ++i) {
    const float t = static_cast<float>(i) / 16000.0f;
    const float env = 0.15f + 0.7f * (static_cast<float>(i) / waveform.size());
    waveform[i] =
        env * (0.6f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f * t) +
               0.4f * std::cos(2.0f * std::numbers::pi_v<float> * 1760.0f * t));
  }

  // Reference: single-shot full utterance.
  auto full_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_full = full_source.get();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<StreamingMelStage> full_stage,
      StreamingMelStage::Create(config, std::move(full_source)));
  ASSERT_OK(raw_full->PushInput(AudioInput{.pcm_samples = waveform}));
  raw_full->Finish();
  ASSERT_OK_AND_ASSIGN(std::vector<VoxtralMelChunk> full_chunks,
                       CollectAllChunks(*full_stage));

  // Streaming: prime-sized 37-sample micro-chunks scheduled incrementally!
  auto stream_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_stream = stream_source.get();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<StreamingMelStage> stream_stage,
      StreamingMelStage::Create(config, std::move(stream_source)));

  std::vector<VoxtralMelChunk> streamed_chunks;
  for (size_t offset = 0; offset < waveform.size(); offset += 37) {
    const size_t len = std::min<size_t>(37, waveform.size() - offset);
    ASSERT_OK(raw_stream->PushInput(AudioInput{
        .pcm_samples = std::vector<float>(waveform.begin() + offset,
                                          waveform.begin() + offset + len)}));
    absl::Status s = stream_stage->Schedule();
    ASSERT_TRUE(s.ok() || absl::IsNotFound(s)) << s;
    while (stream_stage->HasOutput()) {
      ASSERT_OK_AND_ASSIGN(VoxtralMelChunk c, stream_stage->GetOutput());
      streamed_chunks.push_back(std::move(c));
    }
  }
  raw_stream->Finish();
  ASSERT_OK_AND_ASSIGN(std::vector<VoxtralMelChunk> tail_chunks,
                       CollectAllChunks(*stream_stage));
  streamed_chunks.insert(streamed_chunks.end(), tail_chunks.begin(),
                         tail_chunks.end());

  ASSERT_EQ(streamed_chunks.size(), full_chunks.size());
  for (size_t t = 0; t < full_chunks.size(); ++t) {
    EXPECT_EQ(streamed_chunks[t].token_index, full_chunks[t].token_index);
    EXPECT_EQ(streamed_chunks[t].is_last, full_chunks[t].is_last);
    ASSERT_EQ(streamed_chunks[t].mel_features.size(),
              full_chunks[t].mel_features.size());
    for (size_t i = 0; i < full_chunks[t].mel_features.size(); ++i) {
      EXPECT_THAT(streamed_chunks[t].mel_features[i],
                  FloatNear(full_chunks[t].mel_features[i], 1e-6f))
          << "Mismatch at token " << t << ", index " << i;
    }
  }
}

TEST(StreamingMelStageTest, Resamples48kHzInputAndSupportsReset) {
  VoxtralRealtimeModelConfig config;
  config.left_pad_tokens = 2;
  config.delay_tokens = 1;
  config.right_pad_extra_tokens = 1;

  auto source = std::make_unique<PushInputSource>();
  PushInputSource* raw_source = source.get();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<StreamingMelStage> stage,
                       StreamingMelStage::Create(config, std::move(source)));

  // 4,800 samples at 48 kHz ~= 1,600 samples at 16 kHz -> aligns to 2 tokens
  // (2,560 samples) + 2 left + 3 right = 7 tokens.
  ASSERT_OK(raw_source->PushInput(
      AudioInputMetadata{.sample_rate_hz = 48000, .num_channels = 1}));
  std::vector<float> pcm_48k(4800, 0.0f);
  for (size_t i = 0; i < pcm_48k.size(); ++i) {
    pcm_48k[i] = 0.4f * std::sin(2.0f * std::numbers::pi_v<float> * 800.0f *
                                 static_cast<float>(i) / 48000.0f);
  }
  ASSERT_OK(raw_source->PushInput(AudioInput{.pcm_samples = pcm_48k}));
  raw_source->Finish();

  ASSERT_OK_AND_ASSIGN(std::vector<VoxtralMelChunk> first_run,
                       CollectAllChunks(*stage));
  EXPECT_GE(first_run.size(), 6u);
  EXPECT_TRUE(first_run.back().is_last);

  // Reset and verify a fresh 16 kHz utterance starts cleanly at token_index 0.
  stage->Reset();
  ASSERT_OK(raw_source->PushInput(
      AudioInput{.pcm_samples = std::vector<float>(1280, 0.0f)}));
  raw_source->Finish();
  ASSERT_OK_AND_ASSIGN(std::vector<VoxtralMelChunk> second_run,
                       CollectAllChunks(*stage));
  // 2 (left) + 1 (exact 1280) + 3 (right) = 6 tokens.
  ASSERT_EQ(second_run.size(), 6u);
  EXPECT_EQ(second_run.front().token_index, 0);
  EXPECT_TRUE(second_run.back().is_last);
}

TEST(StreamingMelStageTest, RejectsInvalidMetadataAndNonAudioInputs) {
  VoxtralRealtimeModelConfig config;

  const auto kInvalidArg = absl::StatusCode::kInvalidArgument;

  // Stereo rejection.
  {
    auto source = std::make_unique<PushInputSource>();
    PushInputSource* raw = source.get();
    ASSERT_OK_AND_ASSIGN(auto stage,
                         StreamingMelStage::Create(config, std::move(source)));
    ASSERT_OK(raw->PushInput(
        AudioInputMetadata{.sample_rate_hz = 16000, .num_channels = 2}));
    EXPECT_THAT(stage->Schedule(), StatusIs(kInvalidArg));
  }

  // Non-audio TextInput rejection.
  {
    auto source = std::make_unique<PushInputSource>();
    PushInputSource* raw = source.get();
    ASSERT_OK_AND_ASSIGN(auto stage,
                         StreamingMelStage::Create(config, std::move(source)));
    ASSERT_OK(raw->PushInput(TextInput{.text = "hello"}));
    EXPECT_THAT(stage->Schedule(), StatusIs(kInvalidArg));
  }

  // NaN PCM sample rejection.
  {
    auto source = std::make_unique<PushInputSource>();
    PushInputSource* raw = source.get();
    ASSERT_OK_AND_ASSIGN(auto stage,
                         StreamingMelStage::Create(config, std::move(source)));
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    ASSERT_OK(raw->PushInput(AudioInput{.pcm_samples = {0.0f, nan_val}}));
    EXPECT_THAT(stage->Schedule(), StatusIs(kInvalidArg));
  }
}

}  // namespace
}  // namespace litert::omni::speech2text
