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
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/openbmb/voxcpm/runner/voxcpm.pb.h"
#include "models/openbmb/voxcpm/runner/voxcpm_factory.h"
#include "models/openbmb/voxcpm/runner/voxcpm_model_config.h"
#include "models/openbmb/voxcpm/runner/voxcpm_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/stage.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/testing/test_bundle_utils.h"
#include "omni/text2speech/stream_text_source.h"
#include "omni/text2speech/tts_session.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/text2speech_metadata.pb.h"
#include "runtime/proto/text2speech_model_type.pb.h"
#include "runtime/proto/text2speech_session_config.pb.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep for ASSERT_OK
#include "tflite/schema/schema_generated.h"

namespace litert::omni::tts::voxcpm {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

std::vector<float> DrainAudioFromSession(OmniSession& session,
                                         int& out_sample_rate) {
  std::vector<float> pcm;
  while (true) {
    absl::StatusOr<OmniSession::Output> out = session.ProcessNext();
    if (!out.ok()) {
      if (absl::IsOutOfRange(out.status()) || absl::IsNotFound(out.status())) {
        absl::StatusOr<OmniSession::Output> flushed = session.Flush();
        EXPECT_OK(flushed.status());
        if (flushed.ok()) {
          if (const auto* audio = std::get_if<AudioOutput>(&*flushed)) {
            out_sample_rate = audio->sample_rate_hz;
            pcm.insert(pcm.end(), audio->pcm_samples.begin(),
                       audio->pcm_samples.end());
          }
        }
        break;
      }
      ADD_FAILURE() << "Unexpected ProcessNext error: " << out.status();
      break;
    }
    if (const auto* audio = std::get_if<AudioOutput>(&*out)) {
      out_sample_rate = audio->sample_rate_hz;
      pcm.insert(pcm.end(), audio->pcm_samples.begin(),
                 audio->pcm_samples.end());
    }
  }
  return pcm;
}

TEST(VoxCpmRegistryTest, RegistersAllAliasesAndMatchesFilename) {
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("voxcpm-1.5"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("openbmb/VoxCPM1.5"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("voxcpm1.5"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("voxcpm_1.5"));
  EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered("voxcpm"));

  ASSERT_OK_AND_ASSIGN(OmniRegistry::RegisteredModel reg,
                       OmniRegistry::Get().GetRegisteredModel("voxcpm-1.5"));
  EXPECT_EQ(reg.canonical_model_name, "voxcpm-1.5");
  EXPECT_EQ(reg.session_config_proto_type_id,
            "litert.lm.proto.Text2SpeechSessionConfig");
  EXPECT_EQ(reg.metadata_proto_type_id, "litert.lm.proto.Text2SpeechMetadata");

  ASSERT_OK_AND_ASSIGN(std::string matched,
                       OmniRegistry::Get().FindModelNameForPath(
                           "/tmp/voxcpm-1.5_int8.litertlm"));
  EXPECT_THAT(matched, HasSubstr("voxcpm"));
}

TEST(VoxCpmFactoryTest, CreateVoxCpmResourcesLoadsAllSixSubgraphs) {
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteVoxCpmBundle("voxcpm_resources_ok.litertlm"));
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  auto env = std::make_shared<Environment>(std::move(*env_or));

  ASSERT_OK_AND_ASSIGN(
      ModelResources resources,
      CreateVoxCpmResources(MakeSmallVoxCpmModelConfig(), bundle_path,
                            ":nocache", lm::Backend::CPU, /*num_threads=*/1,
                            env));

  EXPECT_EQ(resources.environment(), env);
  EXPECT_TRUE(resources.HasLmModelResources());
  EXPECT_TRUE(resources.HasCompiledModel(kResourceTextEmbedder));
  EXPECT_TRUE(resources.HasCompiledModel(kResourceTslm));
  EXPECT_TRUE(resources.HasCompiledModel(kResourceRalm));
  EXPECT_TRUE(resources.HasCompiledModel(kResourceLocEnc));
  EXPECT_TRUE(resources.HasCompiledModel(kResourceLocDit));
  EXPECT_TRUE(resources.HasCompiledModel(kResourceAudioVaeDecoder));
}

TEST(VoxCpmFactoryTest, RejectsMissingSectionsInvalidConfigAndNullArgs) {
  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  auto env = std::make_shared<Environment>(std::move(*env_or));
  const VoxCpmModelConfig config = MakeSmallVoxCpmModelConfig();

  for (absl::string_view section :
       {"tf_lite_text_embedding", "tf_lite_talker", "tf_lite_mtp_drafter",
        "tf_lite_codec_embedding", "tf_lite_acoustic", "tf_lite_vocoder"}) {
    VoxCpmTestBundleOptions opts;
    opts.omit_section = std::string(section);
    ASSERT_OK_AND_ASSIGN(
        std::string bundle_path,
        WriteVoxCpmBundle(
            std::string("voxcpm_missing_") + std::string(section) + ".litertlm",
            opts));
    EXPECT_THAT(CreateVoxCpmResources(config, bundle_path, ":nocache",
                                      lm::Backend::CPU, 1, env),
                StatusIs(absl::StatusCode::kNotFound))
        << "Expected NotFound when omitting " << section;
  }

  EXPECT_THAT(CreateVoxCpmResources(config, "/nonexistent/voxcpm.litertlm",
                                    ":nocache", lm::Backend::CPU, 1, env),
              StatusIs(absl::StatusCode::kNotFound));

  std::shared_ptr<Environment> null_env;
  EXPECT_THAT(CreateVoxCpmResources(config, "/nonexistent/voxcpm.litertlm",
                                    ":nocache", lm::Backend::CPU, 1, null_env),
              StatusIs(absl::StatusCode::kInvalidArgument));

  VoxCpmModelConfig bad_config = config;
  bad_config.vae_chunk_frames = bad_config.vae_overlap_frames;
  EXPECT_THAT(CreateVoxCpmResources(bad_config, "/nonexistent/voxcpm.litertlm",
                                    ":nocache", lm::Backend::CPU, 1, env),
              StatusIs(absl::StatusCode::kInvalidArgument));

  auto empty_resources = std::make_shared<ModelResources>(env);
  std::vector<std::unique_ptr<internal::StageBase>> stages;
  EXPECT_THAT(
      CreateVoxCpmComponents(config, std::make_unique<StreamTextSource>(),
                             empty_resources, stages),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Subgraph with mismatched tensor name must fail with InvalidArgumentError
  // (no silent positional fallback).
  ASSERT_OK_AND_ASSIGN(std::string valid_bundle,
                       WriteVoxCpmBundle("voxcpm_bad_tensor_name.litertlm"));
  ASSERT_OK_AND_ASSIGN(
      ModelResources bad_name_resources,
      CreateVoxCpmResources(config, valid_bundle, ":nocache", lm::Backend::CPU,
                            /*num_threads=*/1, env));
  const std::string bad_dit_buf = BuildMinimalTfliteModelBuffer(
      {{"wrong_x",
        {2, config.feat_dim, config.patch_size},
        tflite::TensorType_FLOAT32},
       {"mu", {2, config.hidden_size}, tflite::TensorType_FLOAT32},
       {"t", {2}, tflite::TensorType_FLOAT32},
       {"cond",
        {2, config.feat_dim, config.patch_size},
        tflite::TensorType_FLOAT32}},
      {{"velocity",
        {2, config.feat_dim, config.patch_size},
        tflite::TensorType_FLOAT32}});
  ASSERT_OK_AND_ASSIGN(CompiledModel bad_dit_cm,
                       CompileTestCpuModel(*env, bad_dit_buf));
  ASSERT_OK(bad_name_resources.AddCompiledModel(
      kResourceLocDit, std::make_shared<CompiledModel>(std::move(bad_dit_cm))));
  auto bad_name_res_ptr =
      std::make_shared<ModelResources>(std::move(bad_name_resources));
  EXPECT_THAT(
      CreateVoxCpmComponents(config, std::make_unique<StreamTextSource>(),
                             bad_name_res_ptr, stages),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Missing required tensor 'loc_dit.x'")));
}

TEST(VoxCpmEngineTest,
     EndToEndMultiSentenceSynthesisWithLeaseAcquireAndRelease) {
  VoxCpmTestBundleOptions opts;
  opts.vae_output_value = 0.25f;
  opts.min_patches = 2;
  opts.max_patches = 6;
  opts.patch_size = 2;
  opts.vae_hop_length = 8;
  opts.stop_head_fires = true;
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteVoxCpmBundle("voxcpm_engine_e2e.litertlm", opts));

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.num_threads = 1;

  lm::proto::Text2SpeechSessionConfig session_cfg;
  session_cfg.set_language("en-US");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniEngine> engine,
                       OmniEngine::Create("voxcpm-1.5", settings, &session_cfg,
                                          /*metadata=*/nullptr));

  auto input_source = std::make_unique<PushInputSource>();
  // Two sentences separated by '.' exercise multi-sentence chunking and KV
  // cache + causal AudioVAE history resets between utterances.
  ASSERT_OK(input_source->PushInput(
      OmniSession::TextInput{.text = "First. Second."}));
  input_source->Finish();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSession> session,
                       engine->CreateSession(std::move(input_source)));

  // Concurrent second session must fail while first session holds the lease.
  auto second_input = std::make_unique<PushInputSource>();
  second_input->Finish();
  EXPECT_THAT(engine->CreateSession(std::move(second_input)),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("Another VoxCPM session is already active")));

  int sample_rate_hz = 0;
  const std::vector<float> pcm =
      DrainAudioFromSession(*session, sample_rate_hz);
  EXPECT_EQ(sample_rate_hz, kDefaultSampleRateHz);
  // Each sentence stops at step `min_patches + 1 = 3` (4 patches * 2 frames *
  // 8 samples = 64 samples), so 2 sentences yield exactly 128 samples.
  ASSERT_EQ(pcm.size(), 128u);
  for (float s : pcm) {
    EXPECT_FLOAT_EQ(s, 0.25f);
  }

  // Destroying the first session releases the active-session lease so a new
  // session can be created and run cleanly.
  session.reset();
  auto third_input = std::make_unique<PushInputSource>();
  ASSERT_OK(third_input->PushInput(OmniSession::TextInput{.text = "Hello"}));
  third_input->Finish();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSession> next_session,
                       engine->CreateSession(std::move(third_input)));
  int second_sr = 0;
  const std::vector<float> second_pcm =
      DrainAudioFromSession(*next_session, second_sr);
  EXPECT_EQ(second_sr, kDefaultSampleRateHz);
  EXPECT_EQ(second_pcm.size(), 64u);
}

TEST(VoxCpmEngineTest,
     DefaultSupportedLanguagesAndNoRepeatedFieldDuplicationOnOverride) {
  // 1. Bundle whose metadata omits `supported_languages` gets default
  // `["en-US", "zh-CN"]` and default `VoxCpm` custom proto.
  VoxCpmTestBundleOptions bare_opts;
  ASSERT_OK_AND_ASSIGN(lm::proto::Text2SpeechMetadata bare_meta,
                       BuildDefaultTestMetadata(bare_opts));
  bare_meta.clear_supported_languages();
  bare_opts.custom_meta = &bare_meta;
  ASSERT_OK_AND_ASSIGN(
      std::string bare_bundle,
      WriteVoxCpmBundle("voxcpm_default_langs.litertlm", bare_opts));

  OmniEngine::Settings settings;
  settings.model_path = bare_bundle;
  settings.cache_dir = ":nocache";
  settings.num_threads = 1;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OmniSessionFactory> base_factory,
      OmniRegistry::Get().CreateSessionFactory("voxcpm-1.5", settings));
  auto* factory = dynamic_cast<TtsSessionFactory*>(base_factory.get());
  ASSERT_NE(factory, nullptr);
  EXPECT_THAT(factory->GetAvailableLanguages(), ElementsAre("en-US", "zh-CN"));
  ASSERT_TRUE(factory->metadata().tts_model_type().has_custom_model());
  lm::proto::VoxCpm unpacked;
  EXPECT_TRUE(
      factory->metadata().tts_model_type().custom_model().UnpackTo(&unpacked));

  // 2. Bundle with embedded `supported_languages` + scalar-only caller metadata
  // override must NOT duplicate `supported_languages`.
  ASSERT_OK_AND_ASSIGN(std::string full_bundle,
                       WriteVoxCpmBundle("voxcpm_override_no_dup.litertlm"));
  settings.model_path = full_bundle;

  lm::proto::Text2SpeechMetadata scalar_override;
  scalar_override.set_output_sample_rate(44100);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSessionFactory> override_base,
                       OmniRegistry::Get().CreateSessionFactory(
                           "openbmb/VoxCPM1.5", settings,
                           /*session_config=*/nullptr, &scalar_override));
  auto* override_factory =
      dynamic_cast<TtsSessionFactory*>(override_base.get());
  ASSERT_NE(override_factory, nullptr);
  EXPECT_THAT(override_factory->GetAvailableLanguages(),
              ElementsAre("en-US", "zh-CN"));
}

TEST(VoxCpmEngineTest,
     AppliesCustomModelOverrideRejectsWrongProtoAndReleasesLeaseOnError) {
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteVoxCpmBundle("voxcpm_custom_meta.litertlm"));

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.num_threads = 1;

  // 1. Valid custom_model override (disabling CFG-Zero* and setting
  // `max_patches = 2`) takes effect on inference.
  VoxCpmTestBundleOptions override_opts;
  override_opts.use_cfg_zero_star = false;
  override_opts.max_patches = 2;
  override_opts.min_patches = 2;
  ASSERT_OK_AND_ASSIGN(lm::proto::Text2SpeechMetadata override_meta,
                       BuildDefaultTestMetadata(override_opts));
  override_meta.clear_supported_languages();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OmniEngine> override_engine,
      OmniEngine::Create("voxcpm-1.5", settings, /*session_config=*/nullptr,
                         &override_meta));
  auto in = std::make_unique<PushInputSource>();
  ASSERT_OK(in->PushInput(OmniSession::TextInput{.text = "Hello"}));
  in->Finish();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSession> override_session,
                       override_engine->CreateSession(std::move(in)));
  int sr = 0;
  const std::vector<float> pcm = DrainAudioFromSession(*override_session, sr);
  // `max_patches = 2` * 2 frames * 8 samples = 32 samples.
  EXPECT_EQ(pcm.size(), 32u);

  // 2. Invalid caller override (`vae_chunk_frames <= vae_overlap_frames`) must
  // NOT be masked by embedded metadata and must fail with InvalidArgumentError.
  lm::proto::Text2SpeechMetadata invalid_override;
  lm::proto::VoxCpm bad_cfg;
  ASSERT_TRUE(override_meta.tts_model_type().custom_model().UnpackTo(&bad_cfg));
  bad_cfg.set_vae_chunk_frames(bad_cfg.vae_overlap_frames());
  ASSERT_TRUE(invalid_override.mutable_tts_model_type()
                  ->mutable_custom_model()
                  ->PackFrom(bad_cfg));
  EXPECT_THAT(OmniEngine::Create("voxcpm-1.5", settings,
                                 /*session_config=*/nullptr, &invalid_override),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Reject out-of-range `cfm_num_timesteps` in custom metadata proto.
  lm::proto::Text2SpeechMetadata invalid_steps_override;
  lm::proto::VoxCpm bad_steps_cfg;
  ASSERT_TRUE(
      override_meta.tts_model_type().custom_model().UnpackTo(&bad_steps_cfg));
  bad_steps_cfg.set_cfm_num_timesteps(std::numeric_limits<int32_t>::max());
  ASSERT_TRUE(invalid_steps_override.mutable_tts_model_type()
                  ->mutable_custom_model()
                  ->PackFrom(bad_steps_cfg));
  EXPECT_THAT(
      OmniEngine::Create("voxcpm-1.5", settings,
                         /*session_config=*/nullptr, &invalid_steps_override),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // 3. Wrong proto packed into `custom_model` -> InvalidArgumentError.
  lm::proto::Text2SpeechMetadata wrong_any_meta;
  lm::proto::Text2SpeechSessionConfig wrong_payload;
  wrong_payload.set_language("en-US");
  ASSERT_TRUE(
      wrong_any_meta.mutable_tts_model_type()->mutable_custom_model()->PackFrom(
          wrong_payload));
  EXPECT_THAT(OmniEngine::Create("voxcpm-1.5", settings,
                                 /*session_config=*/nullptr, &wrong_any_meta),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // 4. Non-custom oneof arm (`qwen3_tts`) -> InvalidArgumentError.
  lm::proto::Text2SpeechMetadata non_custom_meta;
  non_custom_meta.mutable_tts_model_type()->mutable_qwen3_tts();
  EXPECT_THAT(OmniEngine::Create("voxcpm-1.5", settings,
                                 /*session_config=*/nullptr, &non_custom_meta),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // 5. Failed session creation (empty language) must release the lease so a
  // retry still returns InvalidArgument rather than FailedPrecondition.
  lm::proto::Text2SpeechSessionConfig empty_lang_cfg;
  empty_lang_cfg.set_language("");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OmniEngine> lang_engine,
      OmniEngine::Create("voxcpm-1.5", settings, &empty_lang_cfg,
                         /*metadata=*/nullptr));
  auto bad_in1 = std::make_unique<PushInputSource>();
  bad_in1->Finish();
  EXPECT_THAT(lang_engine->CreateSession(std::move(bad_in1)),
              StatusIs(absl::StatusCode::kInvalidArgument));
  auto bad_in2 = std::make_unique<PushInputSource>();
  bad_in2->Finish();
  EXPECT_THAT(lang_engine->CreateSession(std::move(bad_in2)),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // 6. Unsupported language (`fr-FR`) must return InvalidArgumentError and
  // release the session lease cleanly.
  lm::proto::Text2SpeechSessionConfig unsupported_lang_cfg;
  unsupported_lang_cfg.set_language("fr-FR");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OmniEngine> fr_engine,
      OmniEngine::Create("voxcpm-1.5", settings, &unsupported_lang_cfg,
                         /*metadata=*/nullptr));
  auto fr_in1 = std::make_unique<PushInputSource>();
  fr_in1->Finish();
  EXPECT_THAT(fr_engine->CreateSession(std::move(fr_in1)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported language")));
  auto fr_in2 = std::make_unique<PushInputSource>();
  fr_in2->Finish();
  EXPECT_THAT(fr_engine->CreateSession(std::move(fr_in2)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsupported language")));
}

TEST(VoxCpmEngineTest, RunsDecodeOnlyBundleWithoutPrefillOrVaeShortSignatures) {
  VoxCpmTestBundleOptions opts;
  opts.include_prefill_signatures = false;
  opts.include_vae_short_signature = false;
  opts.vae_output_value = 0.5f;
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteVoxCpmBundle("voxcpm_decode_only.litertlm", opts));

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.num_threads = 1;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniEngine> engine,
                       OmniEngine::Create("voxcpm", settings));
  auto in = std::make_unique<PushInputSource>();
  ASSERT_OK(in->PushInput(OmniSession::TextInput{.text = "Hello world"}));
  in->Finish();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSession> session,
                       engine->CreateSession(std::move(in)));

  int sr = 0;
  const std::vector<float> pcm = DrainAudioFromSession(*session, sr);
  EXPECT_EQ(sr, kDefaultSampleRateHz);
  ASSERT_EQ(pcm.size(), 64u);
  EXPECT_FLOAT_EQ(pcm[0], 0.5f);
}

TEST(VoxCpmModelConfigTest, DefaultsAndParsesGpuPrecision) {
  VoxCpmModelConfig config;
  EXPECT_FALSE(config.force_fp32_on_gpu);
  EXPECT_EQ(config.gpu_precision, std::nullopt);
  EXPECT_EQ(config.tslm_gpu_precision, std::nullopt);
  EXPECT_EQ(config.ralm_gpu_precision, std::nullopt);
  EXPECT_EQ(config.loc_enc_gpu_precision, std::nullopt);
  EXPECT_EQ(config.loc_dit_gpu_precision, std::nullopt);

  const VoxCpmResolvedGpuPrecisions defaults =
      ResolveVoxCpmGpuPrecisionsForTesting(config);
  EXPECT_EQ(defaults.tslm, GpuOptions::Precision::kFp32);
  EXPECT_EQ(defaults.ralm, GpuOptions::Precision::kFp32);
  EXPECT_EQ(defaults.loc_enc, GpuOptions::Precision::kFp16);
  EXPECT_EQ(defaults.loc_dit, GpuOptions::Precision::kFp16);

  config.force_fp32_on_gpu = true;
  const VoxCpmResolvedGpuPrecisions forced_fp32 =
      ResolveVoxCpmGpuPrecisionsForTesting(config);
  EXPECT_EQ(forced_fp32.tslm, GpuOptions::Precision::kFp32);
  EXPECT_EQ(forced_fp32.ralm, GpuOptions::Precision::kFp32);
  EXPECT_EQ(forced_fp32.loc_enc, GpuOptions::Precision::kFp32);
  EXPECT_EQ(forced_fp32.loc_dit, GpuOptions::Precision::kFp32);

  config.gpu_precision = GpuOptions::Precision::kFp16;
  config.tslm_gpu_precision = GpuOptions::Precision::kFp16WithFp32Accum;
  const VoxCpmResolvedGpuPrecisions overridden =
      ResolveVoxCpmGpuPrecisionsForTesting(config);
  EXPECT_EQ(overridden.tslm, GpuOptions::Precision::kFp16WithFp32Accum);
  EXPECT_EQ(overridden.ralm, GpuOptions::Precision::kFp16);
  EXPECT_EQ(overridden.loc_enc, GpuOptions::Precision::kFp16);
  EXPECT_EQ(overridden.loc_dit, GpuOptions::Precision::kFp16);

  ASSERT_OK_AND_ASSIGN(auto empty_prec, ParseGpuPrecision(""));
  EXPECT_EQ(empty_prec, std::nullopt);
  ASSERT_OK_AND_ASSIGN(auto fp16_prec, ParseGpuPrecision("fp16"));
  EXPECT_EQ(fp16_prec, GpuOptions::Precision::kFp16);
  ASSERT_OK_AND_ASSIGN(auto accum_prec, ParseGpuPrecision("fp16_32"));
  EXPECT_EQ(accum_prec, GpuOptions::Precision::kFp16WithFp32Accum);
  ASSERT_OK_AND_ASSIGN(auto fp32_prec, ParseGpuPrecision("fp32"));
  EXPECT_EQ(fp32_prec, GpuOptions::Precision::kFp32);
  EXPECT_THAT(ParseGpuPrecision("bad"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::tts::voxcpm
