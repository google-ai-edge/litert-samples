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

#include "models/openbmb/voxcpm/runner/audio_vae_decoder_stage.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/openbmb/voxcpm/runner/io_types.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "models/openbmb/voxcpm/runner/voxcpm_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "omni/base/io_types.h"
#include "omni/base/litert_runner.h"
#include "omni/base/mock_litert_runner.h"
#include "omni/base/stage.h"
#include "omni/testing/test_bundle_utils.h"
#include "support/util/convert_tensor_buffer.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK
#include "tflite/schema/schema_generated.h"

namespace litert::omni::tts::voxcpm {
namespace {

using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::NiceMock;

class StubLatentSource : public SingleThreadedStageWithDeque<LatentPatch> {
 public:
  void Push(LatentPatch patch) { PushOutput(std::move(patch)); }

 protected:
  bool NeedScheduleInternal() const override { return false; }
  absl::Status ScheduleInternal() override { return absl::OkStatus(); }
};

struct RecordedVaeCall {
  std::string signature;
  // Channel-0 values for every frame in the window (`[sig_frames]`).
  std::vector<float> ch0_frames;
};

// Creates a mock AudioVAE runner where each output sample for frame `t` equals
// `100.0f * ch0[t] + sample_in_frame`, allowing exact verification of causal
// context frames and output slicing.
std::unique_ptr<NiceMock<MockLiteRtRunner>> MakeMockVaeRunner(
    const VoxCpmModelConfig& cfg, bool with_short,
    std::vector<RecordedVaeCall>& calls) {
  auto runner = std::make_unique<NiceMock<MockLiteRtRunner>>();
  auto bind_sig = [&](absl::string_view sig, int num_frames) {
    ON_CALL(*runner, CreateInputBuffers(sig))
        .WillByDefault([d = cfg.feat_dim, num_frames](absl::string_view)
                           -> absl::StatusOr<std::vector<TensorBuffer>> {
          LITERT_ASSIGN_OR_RETURN(
              TensorBuffer buf,
              support::CreateTensorBuffer<float>({1, d, num_frames}));
          std::vector<TensorBuffer> bufs;
          bufs.push_back(std::move(buf));
          return bufs;
        });
    ON_CALL(*runner, CreateOutputBuffers(sig))
        .WillByDefault([hop = cfg.vae_hop_length, num_frames](absl::string_view)
                           -> absl::StatusOr<std::vector<TensorBuffer>> {
          LITERT_ASSIGN_OR_RETURN(
              TensorBuffer buf,
              support::CreateTensorBuffer<float>({1, 1, num_frames * hop}));
          std::vector<TensorBuffer> bufs;
          bufs.push_back(std::move(buf));
          return bufs;
        });
    ON_CALL(*runner, Run(sig, _, _))
        .WillByDefault(
            [&calls, sig_str = std::string(sig), num_frames,
             hop = cfg.vae_hop_length](
                absl::string_view, absl::Span<const TensorBuffer> inputs,
                absl::Span<const TensorBuffer> outputs) -> absl::Status {
              LITERT_ASSIGN_OR_RETURN(
                  std::vector<float> in,
                  support::CopyFromTensorBuffer<float>(inputs[0]));
              std::vector<float> ch0(in.begin(), in.begin() + num_frames);
              calls.push_back({sig_str, ch0});
              std::vector<float> pcm(static_cast<size_t>(num_frames) * hop,
                                     0.0f);
              for (int t = 0; t < num_frames; ++t) {
                for (int s = 0; s < hop; ++s) {
                  pcm[static_cast<size_t>(t) * hop + s] =
                      ch0[static_cast<size_t>(t)] * 100.0f +
                      static_cast<float>(s);
                }
              }
              LITERT_RETURN_IF_ERROR(
                  const_cast<TensorBuffer&>(outputs[0]).Write<float>(pcm));
              return absl::OkStatus();
            });
  };
  bind_sig(kSignatureVaeChunk, cfg.vae_chunk_frames);
  if (with_short) {
    bind_sig(kSignatureVaeShort, cfg.vae_short_chunk_frames);
  }
  return runner;
}

// Builds a `LatentPatch` whose channel-0 frame values are `frame_ids`.
LatentPatch MakeTaggedPatch(int feat_dim, absl::Span<const float> frame_ids,
                            bool is_last) {
  const int patch_size = static_cast<int>(frame_ids.size());
  std::vector<float> latents(static_cast<size_t>(feat_dim) * patch_size, 0.0f);
  for (int p = 0; p < patch_size; ++p) {
    latents[static_cast<size_t>(p)] = frame_ids[static_cast<size_t>(p)];
  }
  return LatentPatch{
      .latents = std::move(latents),
      .feat_dim = feat_dim,
      .patch_size = patch_size,
      .is_last_patch = is_last,
  };
}

TEST(AudioVaeDecoderStageTest,
     StreamsWithCausalOverlapShortChunkAndUtteranceHistoryReset) {
  // chunk=8, overlap=4 => step=4 frames (2 patches of 2). short=4. hop=2.
  VoxCpmModelConfig model_cfg = MakeSmallVoxCpmModelConfig();
  model_cfg.feat_dim = 2;
  model_cfg.patch_size = 2;
  model_cfg.vae_chunk_frames = 8;
  model_cfg.vae_overlap_frames = 4;
  model_cfg.vae_short_chunk_frames = 4;
  model_cfg.vae_hop_length = 2;
  model_cfg.sample_rate_hz = 44100;

  std::vector<RecordedVaeCall> calls;
  StubLatentSource source;
  AudioVaeDecoderStage::Config stage_cfg{
      .model_config = model_cfg,
      .chunk_signature = std::string(kSignatureVaeChunk),
      .short_signature = std::string(kSignatureVaeShort),
  };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioVaeDecoderStage> stage,
      AudioVaeDecoderStage::Create(
          &source, stage_cfg,
          MakeMockVaeRunner(model_cfg, /*with_short=*/true, calls)));

  // Utterance 1: 5 patches = 10 frames (1..10), last patch marks end.
  // - Patch 0 (frames 1,2): buffered (pending=2 < step=4) -> no call yet.
  source.Push(MakeTaggedPatch(2, {1.0f, 2.0f}, /*is_last=*/false));
  ASSERT_OK(stage->Schedule());
  EXPECT_TRUE(calls.empty());
  EXPECT_FALSE(stage->HasOutput());

  // - Patch 1 (frames 3,4): pending=4 == step=4, context=0 -> total=4 <= short
  //   -> calls `decode_short` on [1,2,3,4], emits 4*2 = 8 samples!
  source.Push(MakeTaggedPatch(2, {3.0f, 4.0f}, /*is_last=*/false));
  ASSERT_OK(stage->Schedule());
  ASSERT_EQ(calls.size(), 1u);
  EXPECT_EQ(calls[0].signature, kSignatureVaeShort);
  EXPECT_THAT(calls[0].ch0_frames, ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
  ASSERT_OK_AND_ASSIGN(Output out0, stage->GetOutput());
  ASSERT_TRUE(std::holds_alternative<AudioOutput>(out0));
  const AudioOutput& audio0 = std::get<AudioOutput>(out0);
  EXPECT_EQ(audio0.sample_rate_hz, 44100);
  EXPECT_THAT(audio0.pcm_samples, ElementsAre(100.0f, 101.0f, 200.0f, 201.0f,
                                              300.0f, 301.0f, 400.0f, 401.0f));

  // - Patches 2 & 3 (frames 5,6 and 7,8): context=4, new=4 => total=8 ->
  //   calls `decode_chunk` on [1,2,3,4 | 5,6,7,8], slices ONLY [5,6,7,8]!
  source.Push(MakeTaggedPatch(2, {5.0f, 6.0f}, /*is_last=*/false));
  ASSERT_OK(stage->Schedule());
  source.Push(MakeTaggedPatch(2, {7.0f, 8.0f}, /*is_last=*/false));
  ASSERT_OK(stage->Schedule());
  ASSERT_EQ(calls.size(), 2u);
  EXPECT_EQ(calls[1].signature, kSignatureVaeChunk);
  EXPECT_THAT(calls[1].ch0_frames,
              ElementsAre(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f));
  ASSERT_OK_AND_ASSIGN(Output out1, stage->GetOutput());
  EXPECT_THAT(std::get<AudioOutput>(out1).pcm_samples,
              ElementsAre(500.0f, 501.0f, 600.0f, 601.0f, 700.0f, 701.0f,
                          800.0f, 801.0f));

  // - Patch 4 (frames 9,10, is_last=true): context=4 [5,6,7,8], new=2 [9,10]
  //   => total=6 > short(4) -> calls `decode_chunk` on [5,6,7,8, 9,10, 0,0],
  //   slices ONLY [9,10], and clears history for the next utterance!
  source.Push(MakeTaggedPatch(2, {9.0f, 10.0f}, /*is_last=*/true));
  ASSERT_OK(stage->Schedule());
  ASSERT_EQ(calls.size(), 3u);
  EXPECT_EQ(calls[2].signature, kSignatureVaeChunk);
  EXPECT_THAT(calls[2].ch0_frames,
              ElementsAre(5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 0.0f, 0.0f));
  ASSERT_OK_AND_ASSIGN(Output out2, stage->GetOutput());
  EXPECT_THAT(std::get<AudioOutput>(out2).pcm_samples,
              ElementsAre(900.0f, 901.0f, 1000.0f, 1001.0f));

  // Utterance 2: single short patch (frames 21, 22, is_last=true). History must
  // be empty (no bleed from utterance 1!), so total=2 <= short(4) uses
  // `decode_short` on [21, 22, 0, 0]!
  source.Push(MakeTaggedPatch(2, {21.0f, 22.0f}, /*is_last=*/true));
  ASSERT_OK(stage->Schedule());
  ASSERT_EQ(calls.size(), 4u);
  EXPECT_EQ(calls[3].signature, kSignatureVaeShort);
  EXPECT_THAT(calls[3].ch0_frames, ElementsAre(21.0f, 22.0f, 0.0f, 0.0f));
  ASSERT_OK_AND_ASSIGN(Output out3, stage->GetOutput());
  EXPECT_THAT(std::get<AudioOutput>(out3).pcm_samples,
              ElementsAre(2100.0f, 2101.0f, 2200.0f, 2201.0f));
}

TEST(AudioVaeDecoderStageTest, FallsBackToChunkSignatureWhenShortAbsent) {
  VoxCpmModelConfig model_cfg = MakeSmallVoxCpmModelConfig();
  model_cfg.feat_dim = 2;
  model_cfg.patch_size = 2;
  model_cfg.vae_chunk_frames = 8;
  model_cfg.vae_overlap_frames = 4;
  model_cfg.vae_short_chunk_frames = 4;
  model_cfg.vae_hop_length = 2;

  std::vector<RecordedVaeCall> calls;
  StubLatentSource source;
  AudioVaeDecoderStage::Config stage_cfg{
      .model_config = model_cfg,
      .chunk_signature = std::string(kSignatureVaeChunk),
      .short_signature = std::nullopt,
  };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioVaeDecoderStage> stage,
      AudioVaeDecoderStage::Create(
          &source, stage_cfg,
          MakeMockVaeRunner(model_cfg, /*with_short=*/false, calls)));

  source.Push(MakeTaggedPatch(2, {3.0f, 4.0f}, /*is_last=*/false));
  ASSERT_OK(stage->Schedule());
  EXPECT_TRUE(calls.empty());
  // Flush without `is_last_patch` must still emit exact 2*2=4 samples via
  // `decode_chunk`.
  ASSERT_OK(stage->Flush());
  ASSERT_EQ(calls.size(), 1u);
  EXPECT_EQ(calls[0].signature, kSignatureVaeChunk);
  ASSERT_OK_AND_ASSIGN(Output out, stage->GetOutput());
  EXPECT_THAT(std::get<AudioOutput>(out).pcm_samples,
              ElementsAre(300.0f, 301.0f, 400.0f, 401.0f));
}

TEST(AudioVaeDecoderStageTest, RunsWithRealTwoSignatureCompiledModel) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  Environment env = std::move(*env_or);

  const VoxCpmModelConfig model_cfg = MakeSmallVoxCpmModelConfig();
  const int chunk_samples =
      model_cfg.vae_chunk_frames * model_cfg.vae_hop_length;
  const int short_samples =
      model_cfg.vae_short_chunk_frames * model_cfg.vae_hop_length;

  const std::string tflite_buf = BuildMultiSignatureTfliteModelBuffer({
      TestSignatureSpec{
          .key = std::string(kSignatureVaeChunk),
          .inputs = {{"latents",
                      {1, model_cfg.feat_dim, model_cfg.vae_chunk_frames},
                      tflite::TensorType_FLOAT32}},
          .outputs = {{"waveform",
                       {1, 1, chunk_samples},
                       tflite::TensorType_FLOAT32,
                       std::vector<float>(static_cast<size_t>(chunk_samples),
                                          0.5f)}},
      },
      TestSignatureSpec{
          .key = std::string(kSignatureVaeShort),
          .inputs = {{"latents",
                      {1, model_cfg.feat_dim, model_cfg.vae_short_chunk_frames},
                      tflite::TensorType_FLOAT32}},
          .outputs = {{"waveform",
                       {1, 1, short_samples},
                       tflite::TensorType_FLOAT32,
                       std::vector<float>(static_cast<size_t>(short_samples),
                                          0.25f)}},
      },
  });
  ASSERT_OK_AND_ASSIGN(CompiledModel compiled,
                       CompileTestCpuModel(env, tflite_buf));

  StubLatentSource source;
  AudioVaeDecoderStage::Config stage_cfg{
      .model_config = model_cfg,
      .chunk_signature = std::string(kSignatureVaeChunk),
      .short_signature = std::string(kSignatureVaeShort),
  };
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioVaeDecoderStage> stage,
      AudioVaeDecoderStage::Create(
          &source, stage_cfg, std::make_unique<LiteRtRunnerImpl>(&compiled)));

  // 1 patch = 2 frames <= short (4) -> hits `decode_short` (0.25f).
  source.Push(MakeTaggedPatch(model_cfg.feat_dim, {1.0f, 2.0f},
                              /*is_last=*/true));
  ASSERT_OK(stage->Schedule());
  ASSERT_OK_AND_ASSIGN(Output out, stage->GetOutput());
  const AudioOutput& audio = std::get<AudioOutput>(out);
  EXPECT_EQ(audio.sample_rate_hz, model_cfg.sample_rate_hz);
  ASSERT_EQ(
      audio.pcm_samples.size(),
      static_cast<size_t>(model_cfg.patch_size * model_cfg.vae_hop_length));
  EXPECT_FLOAT_EQ(audio.pcm_samples.front(), 0.25f);
}

TEST(AudioVaeDecoderStageTest, RejectsInvalidConfigBuffersAndPatches) {
  const VoxCpmModelConfig model_cfg = MakeSmallVoxCpmModelConfig();
  StubLatentSource source;
  AudioVaeDecoderStage::Config stage_cfg{.model_config = model_cfg};

  AudioVaeDecoderStage::Config bad_cfg = stage_cfg;
  bad_cfg.model_config.vae_chunk_frames =
      bad_cfg.model_config.vae_overlap_frames;
  EXPECT_THAT(AudioVaeDecoderStage::Create(
                  &source, bad_cfg, std::make_unique<MockLiteRtRunner>()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Mismatched patch dimensions rejected on Schedule().
  std::vector<RecordedVaeCall> calls;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AudioVaeDecoderStage> stage,
      AudioVaeDecoderStage::Create(
          &source, stage_cfg,
          MakeMockVaeRunner(model_cfg, /*with_short=*/false, calls)));
  source.Push(LatentPatch{
      .latents = {1.0f}, .feat_dim = model_cfg.feat_dim + 1, .patch_size = 1});
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInvalidArgument));

  source.Push(LatentPatch{
      .latents = {1.0f}, .feat_dim = model_cfg.feat_dim, .patch_size = 2});
  EXPECT_THAT(stage->Schedule(), StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::tts::voxcpm
