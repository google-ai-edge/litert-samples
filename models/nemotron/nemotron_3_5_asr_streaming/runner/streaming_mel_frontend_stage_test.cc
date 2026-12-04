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

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/streaming_mel_frontend_stage.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "models/nemotron/nemotron_3_5_asr_streaming/runner/io_types.h"
#include "models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming_model_config.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "omni/base/io_types.h"
#include "omni/omni_session.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK

namespace litert::omni::asr {
namespace {

using ::absl_testing::StatusIs;

class CountingPushInputSource : public PushInputSource {
 public:
  absl::StatusOr<OmniSession::Input> GetOutput() override {
    auto res = PushInputSource::GetOutput();
    if (res.ok()) {
      ++pop_count_;
    }
    return res;
  }

  size_t pop_count() const { return pop_count_; }

 private:
  size_t pop_count_ = 0;
};

TEST(StreamingMelFrontendStageTest,
     PrependsSevenZeroFramesOnFirstChunkAtExactSampleThreshold) {
  Nemotron35AsrStreamingModelConfig config;
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_source = input_source.get();
  ASSERT_OK_AND_ASSIGN(auto stage, StreamingMelFrontendStage::Create(
                                       config, std::move(input_source)));

  // For default r=3, S=8: T_first = 1 + 8*3 = 25 real mel frames, requiring
  // `(25 - 1) * 160 + 200 = 4040` samples before Chunk 0 is ready live.
  std::vector<float> samples = MakeTestSinePcm(4040);
  ASSERT_OK(raw_source->PushInput(
      AudioInput{.pcm_samples = std::vector<float>(samples.begin(),
                                                   samples.begin() + 4039)}));
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kNotFound));
  EXPECT_FALSE(stage->HasOutput());

  // Pushing the 4040th sample unlocks Chunk 0 without EndOfInput.
  ASSERT_OK(raw_source->PushInput(AudioInput{.pcm_samples = {samples[4039]}}));
  EXPECT_TRUE(stage->NeedSchedule());
  ASSERT_OK(stage->Schedule());
  ASSERT_TRUE(stage->HasOutput());
  ASSERT_OK_AND_ASSIGN(MelChunk chunk0, stage->GetOutput());

  EXPECT_TRUE(chunk0.is_first_chunk);
  EXPECT_EQ(chunk0.valid_enc_frames, 4);
  ASSERT_EQ(chunk0.mel_features.size(), 32u * 128u);

  // Leading 7 frames (`[0..6]`) must be exact zeros.
  for (size_t i = 0; i < 7u * 128u; ++i) {
    EXPECT_FLOAT_EQ(chunk0.mel_features[i], 0.0f);
  }
  // Real mel frames (`[7..31]`) are unnormalized log-mel (`log(mel + 2^-24)`),
  // which has non-zero energy and is strictly >= log(2^-24) (~ -16.63553).
  const float log_floor = std::log(config.log_zero_guard);
  for (size_t i = 7u * 128u; i < 32u * 128u; ++i) {
    EXPECT_GE(chunk0.mel_features[i], log_floor - 1e-4f);
  }
  // Golden log-mel reference values matching HuggingFace
  // `NemotronAsrStreamingFeatureExtractor` (continuous 0.97 preemphasis,
  // 200-zero center left-pad, symmetric Hann win_length=400 in n_fft=512,
  // 128 Slaney power-spectrum mel bins, log(mel + 2^-24), zero normalization)
  // on `MakeTestSinePcm(4040)` (440 Hz + 1175 Hz tones).
  auto mel_at = [&](size_t real_frame, size_t mel_bin) -> float {
    return chunk0.mel_features[(7u + real_frame) * 128u + mel_bin];
  };
  // Frame 0 (exercises 200-zero left-pad and `y[0] = x[0]`):
  EXPECT_NEAR(mel_at(0, 0), -7.844093f, 1e-3f);
  EXPECT_NEAR(mel_at(0, 18), -0.226905f, 1e-3f);
  EXPECT_NEAR(mel_at(0, 19), -0.114563f, 1e-3f);
  EXPECT_NEAR(mel_at(0, 49), -0.570048f, 1e-3f);
  // Steady-state frames 10 and 24 (peaks at bin 18 for 440 Hz and bin 49 for
  // 1175 Hz; bin 127 sits at the `log(2^-24)` float32 FFT noise floor):
  EXPECT_NEAR(mel_at(10, 18), 1.171078f, 1e-3f);
  EXPECT_NEAR(mel_at(10, 49), 0.805119f, 1e-3f);
  EXPECT_NEAR(mel_at(10, 127), -16.635532f, 5e-2f);
  EXPECT_NEAR(mel_at(24, 18), 1.171123f, 1e-3f);
  EXPECT_NEAR(mel_at(24, 49), 0.805171f, 1e-3f);
  EXPECT_NEAR(mel_at(24, 127), -16.635532f, 5e-2f);
}

TEST(StreamingMelFrontendStageTest,
     ChunkedStreamingMatchesSinglePassAcrossArbitraryBoundaries) {
  Nemotron35AsrStreamingModelConfig config;
  // 11500 samples -> floor(11500 / 160) = 71 valid mel frames:
  // Chunk 0: 25 real mel frames (valid_enc_frames = 4)
  // Chunk 1: 32 real mel frames (valid_enc_frames = 4)
  // Chunk 2 (tail): 14 real mel frames -> ceil(14 / 8) = 2 valid_enc_frames.
  const std::vector<float> full_pcm = MakeTestSinePcm(11500);

  // Run 1: single full-utterance buffer + Finish().
  auto single_src = std::make_unique<PushInputSource>();
  PushInputSource* single_raw = single_src.get();
  ASSERT_OK_AND_ASSIGN(auto single_stage, StreamingMelFrontendStage::Create(
                                              config, std::move(single_src)));
  ASSERT_OK(single_raw->PushInput(AudioInput{.pcm_samples = full_pcm}));
  single_raw->Finish();

  std::vector<MelChunk> single_chunks;
  while (true) {
    absl::Status s = single_stage->Schedule();
    if (absl::IsOutOfRange(s)) {
      break;
    }
    ASSERT_OK(s);
    ASSERT_OK_AND_ASSIGN(MelChunk c, single_stage->GetOutput());
    single_chunks.push_back(std::move(c));
  }

  // Run 2: prime-sized small streaming chunks (including 1-sample boundaries)
  // testing 1-sample preemphasis state continuity and 96-sample post-preemph
  // tail padding on flush.
  auto stream_src = std::make_unique<PushInputSource>();
  PushInputSource* stream_raw = stream_src.get();
  ASSERT_OK_AND_ASSIGN(auto stream_stage, StreamingMelFrontendStage::Create(
                                              config, std::move(stream_src)));

  std::vector<MelChunk> stream_chunks;
  size_t cursor = 0;
  const size_t step_sizes[] = {1, 37, 257, 509, 1021};
  size_t step_idx = 0;
  while (cursor < full_pcm.size()) {
    const size_t n =
        std::min(step_sizes[step_idx % 5], full_pcm.size() - cursor);
    ++step_idx;
    ASSERT_OK(stream_raw->PushInput(AudioInput{
        .pcm_samples = std::vector<float>(full_pcm.begin() + cursor,
                                          full_pcm.begin() + cursor + n)}));
    cursor += n;
    while (stream_stage->NeedSchedule()) {
      absl::Status s = stream_stage->Schedule();
      if (absl::IsNotFound(s)) {
        break;
      }
      ASSERT_OK(s);
      while (stream_stage->HasOutput()) {
        ASSERT_OK_AND_ASSIGN(MelChunk c, stream_stage->GetOutput());
        stream_chunks.push_back(std::move(c));
      }
    }
  }
  stream_raw->Finish();
  while (true) {
    absl::Status s = stream_stage->Schedule();
    if (absl::IsOutOfRange(s)) {
      break;
    }
    ASSERT_OK(s);
    ASSERT_OK_AND_ASSIGN(MelChunk c, stream_stage->GetOutput());
    stream_chunks.push_back(std::move(c));
  }
  EXPECT_FALSE(stream_stage->NeedSchedule());

  ASSERT_EQ(single_chunks.size(), 3u);
  ASSERT_EQ(stream_chunks.size(), 3u);
  EXPECT_TRUE(stream_chunks[0].is_first_chunk);
  EXPECT_FALSE(stream_chunks[1].is_first_chunk);
  EXPECT_FALSE(stream_chunks[2].is_first_chunk);
  EXPECT_EQ(stream_chunks[0].valid_enc_frames, 4);
  EXPECT_EQ(stream_chunks[1].valid_enc_frames, 4);
  EXPECT_EQ(stream_chunks[2].valid_enc_frames, 2);

  for (size_t c = 0; c < single_chunks.size(); ++c) {
    EXPECT_EQ(stream_chunks[c].is_first_chunk, single_chunks[c].is_first_chunk);
    EXPECT_EQ(stream_chunks[c].valid_enc_frames,
              single_chunks[c].valid_enc_frames);
    ASSERT_EQ(stream_chunks[c].mel_features.size(),
              single_chunks[c].mel_features.size());
    for (size_t i = 0; i < single_chunks[c].mel_features.size(); ++i) {
      EXPECT_NEAR(stream_chunks[c].mel_features[i],
                  single_chunks[c].mel_features[i], 1e-6f)
          << "Mismatch at chunk " << c << " index " << i;
    }
  }

  // Tail-padded frames [14..31] on Chunk 2 must be masked to exact 0.0f.
  for (size_t i = 14u * 128u; i < 32u * 128u; ++i) {
    EXPECT_FLOAT_EQ(stream_chunks[2].mel_features[i], 0.0f);
  }
}

TEST(StreamingMelFrontendStageTest,
     TailFlushPadsPostPreemphasisZerosWithoutDcDiscontinuitySpike) {
  Nemotron35AsrStreamingModelConfig config;
  // Constant DC signal `x[t] = 1.0f` of length 4800 (`30` valid mel frames).
  // After continuous preemphasis (`0.97`): `y[0] = 1.0`, `y[t] = 0.03` for
  // `1 <= t < 4800`, and post-preemphasis tail padding sets `y[t] = 0.0` for
  // `t >= 4800` (rather than `-0.97`, which pre-preemphasis zero-padding would
  // cause!). Compare against a longer constant signal whose tail samples have
  // `y[t] = 0.0` explicitly.
  std::vector<float> dc_pcm(4800, 1.0f);

  auto src = std::make_unique<PushInputSource>();
  PushInputSource* raw = src.get();
  ASSERT_OK_AND_ASSIGN(
      auto stage, StreamingMelFrontendStage::Create(config, std::move(src)));
  ASSERT_OK(raw->PushInput(AudioInput{.pcm_samples = dc_pcm}));
  ASSERT_OK(stage->Flush());

  std::vector<MelChunk> chunks;
  while (stage->HasOutput()) {
    ASSERT_OK_AND_ASSIGN(MelChunk c, stage->GetOutput());
    chunks.push_back(std::move(c));
  }
  ASSERT_EQ(chunks.size(), 2u);
  // 30 valid mel frames -> Chunk 0 has 25 (`valid_enc_frames=4`), Chunk 1 has
  // 5 (`ceil(5/8) = 1`). If a `-0.97` spike occurred at sample 4800, high-freq
  // mel bins on frame 29 (reaching up to sample 4839) would jump above +2.0;
  // with post-preemphasis zero-padding on a `0.03` signal, high-freq bins stay
  // strictly negative.
  EXPECT_EQ(chunks[1].valid_enc_frames, 1);
  const float* last_real_frame = chunks[1].mel_features.data() + 4u * 128u;
  for (size_t bin = 64; bin < 128; ++bin) {
    EXPECT_LT(last_real_frame[bin], 0.0f) << "High-freq spike at bin " << bin;
  }
}

TEST(StreamingMelFrontendStageTest,
     ComputesShortFirstChunkValidEncFramesAndSupportsResetAndResampling) {
  Nemotron35AsrStreamingModelConfig config;
  auto src = std::make_unique<PushInputSource>();
  PushInputSource* raw = src.get();
  ASSERT_OK_AND_ASSIGN(
      auto stage, StreamingMelFrontendStage::Create(config, std::move(src)));

  // 1600 samples at 16 kHz -> M = 10 real mel frames on Chunk 0 ->
  // valid_enc_frames = 1 + floor((10 + 8 - 2) / 8) = 3.
  ASSERT_OK(raw->PushInput(AudioInput{.pcm_samples = MakeTestSinePcm(1600)}));
  ASSERT_OK(stage->Flush());
  ASSERT_TRUE(stage->HasOutput());
  ASSERT_OK_AND_ASSIGN(MelChunk short_chunk, stage->GetOutput());
  EXPECT_TRUE(short_chunk.is_first_chunk);
  EXPECT_EQ(short_chunk.valid_enc_frames, 3);

  // Reset restores `is_first_chunk = true` and accepts 32 kHz resampled audio.
  stage->Reset();
  ASSERT_OK(raw->PushInput(
      AudioInputMetadata{.sample_rate_hz = 32000, .num_channels = 1}));
  ASSERT_OK(raw->PushInput(
      AudioInput{.pcm_samples = MakeTestSinePcm(8400, 440.0f, 32000)}));
  raw->Finish();

  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(MelChunk resampled_chunk0, stage->GetOutput());
  EXPECT_TRUE(resampled_chunk0.is_first_chunk);
  EXPECT_EQ(resampled_chunk0.valid_enc_frames, 4);
}

TEST(StreamingMelFrontendStageTest, RejectsInvalidMetadataAndNonAudioInputs) {
  Nemotron35AsrStreamingModelConfig config;
  {
    auto src = std::make_unique<PushInputSource>();
    PushInputSource* raw = src.get();
    ASSERT_OK_AND_ASSIGN(
        auto stage, StreamingMelFrontendStage::Create(config, std::move(src)));
    ASSERT_OK(raw->PushInput(
        AudioInputMetadata{.sample_rate_hz = 16000, .num_channels = 2}));
    EXPECT_THAT(stage->Schedule(),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto src = std::make_unique<PushInputSource>();
    PushInputSource* raw = src.get();
    ASSERT_OK_AND_ASSIGN(
        auto stage, StreamingMelFrontendStage::Create(config, std::move(src)));
    ASSERT_OK(raw->PushInput(TextInput{.text = "not audio"}));
    EXPECT_THAT(stage->Schedule(),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  {
    auto src = std::make_unique<PushInputSource>();
    PushInputSource* raw = src.get();
    ASSERT_OK_AND_ASSIGN(
        auto stage, StreamingMelFrontendStage::Create(config, std::move(src)));
    ASSERT_OK(raw->PushInput(AudioInput{
        .pcm_samples = {0.0f, std::numeric_limits<float>::quiet_NaN()}}));
    EXPECT_THAT(stage->Schedule(),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(StreamingMelFrontendStageTest,
     DrainsPreQueuedInputsIncrementallyOnScheduleAndDrainsRemainderOnFlush) {
  Nemotron35AsrStreamingModelConfig config;

  // 1. Pre-queue 4 chunks of 5000 samples (20000 total -> 125 valid mel frames)
  // plus EndOfInput. Schedule() should stop draining once HasReadyChunk() turns
  // true after each chunk, while Flush() should drain all remaining inputs.
  {
    auto src = std::make_unique<CountingPushInputSource>();
    CountingPushInputSource* raw = src.get();
    ASSERT_OK_AND_ASSIGN(
        auto stage, StreamingMelFrontendStage::Create(config, std::move(src)));

    const std::vector<float> full_pcm = MakeTestSinePcm(20000);
    for (size_t i = 0; i < 4; ++i) {
      ASSERT_OK(raw->PushInput(AudioInput{
          .pcm_samples = std::vector<float>(
              full_pcm.begin() + static_cast<ptrdiff_t>(i * 5000),
              full_pcm.begin() + static_cast<ptrdiff_t>((i + 1) * 5000))}));
    }
    raw->Finish();

    // First Schedule() needs 4040 samples -> pulls only the 1st 5000-sample
    // input.
    ASSERT_OK(stage->Schedule());
    EXPECT_EQ(raw->pop_count(), 1u);
    EXPECT_TRUE(raw->HasOutput());
    ASSERT_OK_AND_ASSIGN(MelChunk chunk0, stage->GetOutput());
    EXPECT_TRUE(chunk0.is_first_chunk);
    EXPECT_EQ(chunk0.valid_enc_frames, 4);

    // Second Schedule() needs 9160 samples -> pulls only the 2nd 5000-sample
    // input.
    ASSERT_OK(stage->Schedule());
    EXPECT_EQ(raw->pop_count(), 2u);
    EXPECT_TRUE(raw->HasOutput());
    ASSERT_OK_AND_ASSIGN(MelChunk chunk1, stage->GetOutput());
    EXPECT_FALSE(chunk1.is_first_chunk);
    EXPECT_EQ(chunk1.valid_enc_frames, 4);

    // Flush() drains the remaining 2 audio inputs + EndOfInput and emits the
    // remaining 68 mel frames (32 + 32 + 4 -> 3 chunks).
    ASSERT_OK(stage->Flush());
    EXPECT_EQ(raw->pop_count(), 5u);
    EXPECT_FALSE(raw->HasOutput());
    std::vector<int> flushed_valid_frames;
    while (stage->HasOutput()) {
      ASSERT_OK_AND_ASSIGN(MelChunk c, stage->GetOutput());
      flushed_valid_frames.push_back(c.valid_enc_frames);
    }
    EXPECT_THAT(flushed_valid_frames, ::testing::ElementsAre(4, 4, 1));
  }

  // 2. When a single pre-queued 1-second (16000-sample) input already supplies
  // multiple chunks (25 + 32 + 32 = 89 frames -> 14280 samples <= 16000),
  // subsequent Schedule() calls must break before pulling the next input.
  {
    auto src = std::make_unique<CountingPushInputSource>();
    CountingPushInputSource* raw = src.get();
    ASSERT_OK_AND_ASSIGN(
        auto stage, StreamingMelFrontendStage::Create(config, std::move(src)));

    ASSERT_OK(
        raw->PushInput(AudioInput{.pcm_samples = MakeTestSinePcm(16000)}));
    ASSERT_OK(
        raw->PushInput(AudioInput{.pcm_samples = MakeTestSinePcm(16000)}));
    raw->Finish();

    ASSERT_OK(stage->Schedule());
    EXPECT_EQ(raw->pop_count(), 1u);
    ASSERT_OK(stage->GetOutput().status());

    ASSERT_OK(stage->Schedule());
    EXPECT_EQ(raw->pop_count(), 1u);
    ASSERT_OK(stage->GetOutput().status());

    ASSERT_OK(stage->Schedule());
    EXPECT_EQ(raw->pop_count(), 1u);
    ASSERT_OK(stage->GetOutput().status());

    // Chunk 3 needs 19400 samples > 16000 -> now pulls the 2nd input.
    ASSERT_OK(stage->Schedule());
    EXPECT_EQ(raw->pop_count(), 2u);
    ASSERT_OK(stage->GetOutput().status());
  }
}

}  // namespace
}  // namespace litert::omni::asr
