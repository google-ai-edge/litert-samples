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
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2.pb.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_factory.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_model_config.h"
#include "models/nemotron/nemotron_parse_2/runner/nemotron_parse_2_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/any2any/any2any_session.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::any2any::nemotron_parse_2 {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsSupersetOf;
using ::testing::Not;

TEST(NemotronParse2FactoryTest,
     CompilesTwoShardAndSingleShardBundlesRetainsEnvAndRejectsMissingSections) {
  NemotronParse2TestBundleOptions two_shard_opts;
  two_shard_opts.include_vision_stage1 = true;
  ASSERT_OK_AND_ASSIGN(
      std::string two_shard_path,
      WriteNemotronParse2Bundle("nemotron_factory_two_shard.litertlm",
                                two_shard_opts));

  NemotronParse2TestBundleOptions one_shard_opts;
  one_shard_opts.include_vision_stage1 = false;
  ASSERT_OK_AND_ASSIGN(
      std::string one_shard_path,
      WriteNemotronParse2Bundle("nemotron_factory_one_shard.litertlm",
                                one_shard_opts));

  Expected<Environment> env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  auto shared_env = std::make_shared<Environment>(std::move(*env));
  const NemotronParse2ModelConfig cfg = BuildTestModelConfig(two_shard_opts);

  std::shared_ptr<Environment> null_env;
  EXPECT_THAT(CreateNemotronParse2Resources(cfg, two_shard_path, ":nocache",
                                            lm::Backend::CPU, /*num_threads=*/1,
                                            null_env),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      CreateNemotronParse2Resources(cfg, "", ":nocache", lm::Backend::CPU,
                                    /*num_threads=*/1, shared_env),
      StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(CreateNemotronParse2Resources(
                  cfg, "/tmp/nonexistent_nemotron_parse_2.litertlm", ":nocache",
                  lm::Backend::CPU, /*num_threads=*/1, shared_env),
              Not(IsOk()));

  {
    ASSERT_OK_AND_ASSIGN(ModelResources resources,
                         CreateNemotronParse2Resources(
                             cfg, two_shard_path, ":nocache", lm::Backend::CPU,
                             /*num_threads=*/1, shared_env));
    EXPECT_EQ(resources.environment(), shared_env);
    EXPECT_TRUE(resources.HasLmModelResources());
    EXPECT_TRUE(resources.HasCompiledModel(kResourceVisionEncoder));
    EXPECT_TRUE(resources.HasCompiledModel(kResourceVisionEncoderStage1));
    EXPECT_TRUE(resources.HasCompiledModel(kResourceCrossKvProjector));
    EXPECT_TRUE(resources.HasCompiledModel(kResourceDecoder));
  }

  {
    ASSERT_OK_AND_ASSIGN(std::shared_ptr<lm::ModelResources> lm_resources,
                         CreateLmModelResources(one_shard_path));
    ASSERT_OK_AND_ASSIGN(
        ModelResources resources,
        CreateNemotronParse2Resources(cfg, /*model_path=*/"", ":nocache",
                                      lm::Backend::CPU, /*num_threads=*/1,
                                      shared_env, lm_resources));
    EXPECT_EQ(resources.GetLmModelResources(), lm_resources);
    EXPECT_TRUE(resources.HasCompiledModel(kResourceVisionEncoder));
    EXPECT_FALSE(resources.HasCompiledModel(kResourceVisionEncoderStage1));
    EXPECT_TRUE(resources.HasCompiledModel(kResourceCrossKvProjector));
    EXPECT_TRUE(resources.HasCompiledModel(kResourceDecoder));
  }

  NemotronParse2TestBundleOptions missing_proj_opts;
  missing_proj_opts.omit_section = std::string(kSectionCrossKvProjector);
  ASSERT_OK_AND_ASSIGN(
      std::string missing_proj_path,
      WriteNemotronParse2Bundle("nemotron_factory_missing_proj.litertlm",
                                missing_proj_opts));
  EXPECT_THAT(CreateNemotronParse2Resources(cfg, missing_proj_path, ":nocache",
                                            lm::Backend::CPU, /*num_threads=*/1,
                                            shared_env),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(NemotronParse2SessionTest, RegistersAllModelNamesInOmniRegistry) {
  constexpr absl::string_view kExpectedNames[] = {
      "nemotron-parse-2.0",
      "nemotron_parse_2",
      "nemotron-parse-2",
      "nemotron_parse_2_0",
      "nemotron-parse",
      "nemotron_parse",
      "nvidia/NVIDIA-Nemotron-Parse-2.0",
      "nvidia/nvidia-nemotron-parse-2.0",
  };
  EXPECT_THAT(OmniRegistry::Get().GetRegisteredModels(),
              IsSupersetOf(kExpectedNames));
  for (absl::string_view name : kExpectedNames) {
    EXPECT_TRUE(OmniRegistry::Get().IsModelRegistered(name)) << name;
    ASSERT_OK_AND_ASSIGN(OmniRegistry::RegisteredModel reg,
                         OmniRegistry::Get().GetRegisteredModel(name));
    EXPECT_EQ(reg.canonical_model_name, "nemotron-parse-2.0");
    EXPECT_EQ(reg.session_config_proto_type_id,
              "litert.lm.proto.Any2AnySessionConfig");
    EXPECT_EQ(reg.metadata_proto_type_id, "litert.lm.proto.Any2AnyMetadata");
  }
}

TEST(NemotronParse2SessionTest,
     RunsMultiPageParsingEnforcesSingleSessionLeaseAndHandlesFixedPadding) {
  NemotronParse2TestBundleOptions opts;
  opts.tokenizer_fixed_padding_len = 512;
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteNemotronParse2Bundle("nemotron_session_e2e.litertlm", opts));

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.backend = OmniEngine::Settings::Backend::kCpu;
  settings.num_threads = 1;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OmniEngine> engine,
      OmniEngine::Create("nvidia/NVIDIA-Nemotron-Parse-2.0", settings));

  {
    auto input_source = std::make_unique<PushInputSource>();
    PushInputSource* raw_input = input_source.get();
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSession> session,
                         engine->CreateSession(std::move(input_source)));

    EXPECT_THAT(engine->CreateSession(std::make_unique<PushInputSource>()),
                StatusIs(absl::StatusCode::kFailedPrecondition,
                         HasSubstr("Another Nemotron-Parse-2.0 session is "
                                   "already active")));

    ASSERT_OK_AND_ASSIGN(
        std::vector<uint8_t> png_bytes,
        EncodePngBytes(std::vector<uint8_t>(8 * 8 * 3, 240), /*width=*/8,
                       /*height=*/8, /*channels=*/3));
    ASSERT_OK(raw_input->PushInput(
        OmniSession::ImageInput{.image_bytes = png_bytes}));
    ASSERT_OK(raw_input->PushInput(OmniSession::EndOfInputTurn{}));

    ASSERT_OK_AND_ASSIGN(OmniSession::Output text_out, session->ProcessNext());
    ASSERT_TRUE(std::holds_alternative<TextOutput>(text_out));
    EXPECT_THAT(std::get<TextOutput>(text_out).confirmed_text,
                AllOf(HasSubstr("Invoice"), HasSubstr("<x_0.10>")));
    ASSERT_OK_AND_ASSIGN(OmniSession::Output end_out, session->ProcessNext());
    EXPECT_TRUE(std::holds_alternative<OmniSession::EndOfOutputTurn>(end_out));

    // Parse a second page within the same session with an explicit task prompt.
    ASSERT_OK(raw_input->PushInput(
        OmniSession::ImageInput{.image_bytes = std::move(png_bytes)}));
    ASSERT_OK(
        raw_input->PushInput(OmniSession::TextInput{.text = "<output_plain>"}));
    ASSERT_OK(raw_input->PushInput(OmniSession::EndOfInputTurn{}));

    ASSERT_OK_AND_ASSIGN(OmniSession::Output page2_text,
                         session->ProcessNext());
    ASSERT_TRUE(std::holds_alternative<TextOutput>(page2_text));
    EXPECT_THAT(std::get<TextOutput>(page2_text).confirmed_text,
                AllOf(HasSubstr("Invoice"), HasSubstr("<x_0.10>")));
    ASSERT_OK_AND_ASSIGN(OmniSession::Output page2_end, session->ProcessNext());
    EXPECT_TRUE(
        std::holds_alternative<OmniSession::EndOfOutputTurn>(page2_end));
  }

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OmniSession> second_session,
      engine->CreateSession(std::make_unique<PushInputSource>()));
  EXPECT_NE(second_session, nullptr);
}

TEST(NemotronParse2SessionTest,
     DefaultsLanguagePreservesMetadataOverridesAndRejectsInvalidProtosOrModes) {
  lm::proto::Any2AnyMetadata bare_meta;
  NemotronParse2TestBundleOptions opts;
  opts.custom_meta = &bare_meta;
  ASSERT_OK_AND_ASSIGN(
      std::string bare_bundle,
      WriteNemotronParse2Bundle("nemotron_bare_meta.litertlm", opts));

  OmniEngine::Settings settings;
  settings.model_path = bare_bundle;
  settings.cache_dir = ":nocache";
  settings.backend = OmniEngine::Settings::Backend::kCpu;
  settings.num_threads = 1;

  ASSERT_OK_AND_ASSIGN(lm::proto::Any2AnyMetadata size_override,
                       BuildDefaultTestMetadata());
  size_override.clear_supported_languages();

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSessionFactory> bare_factory_base,
                       OmniRegistry::Get().CreateSessionFactory(
                           "nemotron-parse-2.0", settings,
                           /*session_config=*/nullptr, &size_override));
  auto* bare_factory =
      dynamic_cast<Any2AnySessionFactory*>(bare_factory_base.get());
  ASSERT_NE(bare_factory, nullptr);
  EXPECT_THAT(bare_factory->GetAvailableLanguages(), ElementsAre("en-US"));
  ASSERT_TRUE(bare_factory->metadata().any2any_model_type().has_custom_model());
  lm::proto::NemotronParse2 unpacked;
  EXPECT_TRUE(
      bare_factory->metadata().any2any_model_type().custom_model().UnpackTo(
          &unpacked));

  ASSERT_OK_AND_ASSIGN(
      std::string full_bundle,
      WriteNemotronParse2Bundle("nemotron_override_meta.litertlm"));
  settings.model_path = full_bundle;

  lm::proto::Any2AnyMetadata scalar_override;
  scalar_override.set_system_prompt("unused");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSessionFactory> scalar_factory_base,
                       OmniRegistry::Get().CreateSessionFactory(
                           "nemotron_parse_2", settings,
                           /*session_config=*/nullptr, &scalar_override));
  auto* scalar_factory =
      dynamic_cast<Any2AnySessionFactory*>(scalar_factory_base.get());
  ASSERT_NE(scalar_factory, nullptr);
  EXPECT_THAT(scalar_factory->GetAvailableLanguages(), ElementsAre("en-US"));

  lm::proto::Any2AnySessionConfig gen_img_cfg;
  gen_img_cfg.set_generate_image(true);
  EXPECT_THAT(OmniEngine::Create("nemotron-parse-2.0", settings, &gen_img_cfg),
              StatusIs(absl::StatusCode::kUnimplemented));

  lm::proto::Any2AnySessionConfig gen_aud_cfg;
  gen_aud_cfg.set_generate_audio(true);
  EXPECT_THAT(OmniEngine::Create("nemotron-parse-2.0", settings, &gen_aud_cfg),
              StatusIs(absl::StatusCode::kUnimplemented));

  lm::proto::Any2AnyMetadata wrong_any_meta;
  lm::proto::MiniCpmO wrong_payload;
  wrong_payload.set_llm_hidden_size(8);
  ASSERT_TRUE(wrong_any_meta.mutable_any2any_model_type()
                  ->mutable_custom_model()
                  ->PackFrom(wrong_payload));
  EXPECT_THAT(OmniRegistry::Get().CreateSessionFactory(
                  "nemotron-parse-2.0", settings, /*session_config=*/nullptr,
                  &wrong_any_meta),
              StatusIs(absl::StatusCode::kInvalidArgument));

  lm::proto::Any2AnyMetadata non_custom_meta;
  non_custom_meta.mutable_any2any_model_type()->mutable_minicpm_o();
  NemotronParse2TestBundleOptions non_custom_opts;
  non_custom_opts.custom_meta = &non_custom_meta;
  ASSERT_OK_AND_ASSIGN(std::string non_custom_bundle,
                       WriteNemotronParse2Bundle("nemotron_non_custom.litertlm",
                                                 non_custom_opts));
  settings.model_path = non_custom_bundle;
  EXPECT_THAT(
      OmniRegistry::Get().CreateSessionFactory("nemotron-parse-2.0", settings),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(NemotronParse2ModelConfigTest, DefaultsAndParsesGpuPrecision) {
  NemotronParse2ModelConfig config;
  EXPECT_FALSE(config.force_fp32_on_gpu);
  EXPECT_EQ(config.gpu_precision, std::nullopt);
  EXPECT_EQ(config.vision_gpu_precision, std::nullopt);
  EXPECT_EQ(config.projector_gpu_precision, std::nullopt);
  EXPECT_EQ(config.decoder_gpu_precision, std::nullopt);

  const NemotronParse2ResolvedGpuPrecisions defaults =
      ResolveNemotronParse2GpuPrecisionsForTesting(config);
  EXPECT_EQ(defaults.vision, GpuOptions::Precision::kFp32);
  EXPECT_EQ(defaults.projector, GpuOptions::Precision::kFp32);
  EXPECT_EQ(defaults.decoder, GpuOptions::Precision::kFp32);

  config.gpu_precision = GpuOptions::Precision::kFp16;
  config.decoder_gpu_precision = GpuOptions::Precision::kFp16WithFp32Accum;
  const NemotronParse2ResolvedGpuPrecisions overridden =
      ResolveNemotronParse2GpuPrecisionsForTesting(config);
  EXPECT_EQ(overridden.vision, GpuOptions::Precision::kFp16);
  EXPECT_EQ(overridden.projector, GpuOptions::Precision::kFp16);
  EXPECT_EQ(overridden.decoder, GpuOptions::Precision::kFp16WithFp32Accum);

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
}  // namespace litert::omni::any2any::nemotron_parse_2
