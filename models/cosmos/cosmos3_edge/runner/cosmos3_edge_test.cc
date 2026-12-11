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

#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge.pb.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_factory.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_model_config.h"
#include "models/cosmos/cosmos3_edge/runner/cosmos3_edge_test_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "omni/any2any/any2any_session.h"
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/multi_staged_session.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::any2any {

// Friend accessor matching `Any2AnySessionFactory`'s `friend class
// Any2AnySessionTest` to exercise per-session `Any2AnySessionConfig` overrides
// on a shared `LeasedAny2AnySessionFactory`.
class Any2AnySessionTest {
 public:
  static absl::StatusOr<std::unique_ptr<MultiStagedSession>>
  CreateWithInputSource(
      Any2AnySessionFactory& factory,
      const lm::proto::Any2AnySessionConfig& session_config,
      std::unique_ptr<OmniSession::InputSource> input_source) {
    return factory.CreateWithInputSource(session_config,
                                         std::move(input_source));
  }
};

namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AnyOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

absl::StatusOr<std::vector<OmniSession::Output>> DrainSession(
    OmniSession& session) {
  std::vector<OmniSession::Output> outputs;
  while (true) {
    auto next = session.ProcessNext();
    if (!next.ok()) {
      if (absl::IsOutOfRange(next.status()) ||
          absl::IsNotFound(next.status())) {
        auto flushed = session.Flush();
        if (flushed.ok() && !std::holds_alternative<EndOfOutput>(*flushed)) {
          outputs.push_back(*std::move(flushed));
        }
        return outputs;
      }
      return next.status();
    }
    outputs.push_back(*std::move(next));
  }
}

TEST(Cosmos3EdgeFactoryTest, ValidatesResourcesAndMissingGenerationSections) {
  Expected<Environment> env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  auto shared_env = std::make_shared<Environment>(std::move(*env));

  Cosmos3EdgeModelConfig cfg;
  EXPECT_THAT(CreateCosmos3EdgeResources(cfg, "/tmp/not_a_litertlm_file",
                                         ":nocache", lm::Backend::CPU,
                                         /*num_threads=*/1, shared_env),
              StatusIs(absl::StatusCode::kNotFound,
                       HasSubstr("No .litertlm model container")));

  Cosmos3EdgeTestBundleOptions und_only_opts;
  und_only_opts.include_gen_models = false;
  ASSERT_OK_AND_ASSIGN(
      std::string und_only_path,
      WriteCosmos3EdgeBundle("cosmos3_und_only.litertlm", und_only_opts));
  ASSERT_OK_AND_ASSIGN(lm::proto::Any2AnyMetadata meta,
                       BuildDefaultTestMetadata(und_only_opts));
  lm::proto::Cosmos3Edge unpacked;
  ASSERT_TRUE(meta.any2any_model_type().custom_model().UnpackTo(&unpacked));
  PopulateCosmos3EdgeConfigFromProto(unpacked, cfg);

  cfg.generate_image = false;
  ASSERT_OK_AND_ASSIGN(
      ModelResources und_res,
      CreateCosmos3EdgeResources(cfg, und_only_path, ":nocache",
                                 lm::Backend::CPU, 1, shared_env));
  EXPECT_TRUE(und_res.HasCompiledModel("text_embedder"));
  EXPECT_TRUE(und_res.HasCompiledModel("vision_encoder"));
  EXPECT_TRUE(und_res.HasCompiledModel("llm_backbone"));
  EXPECT_FALSE(und_res.HasCompiledModel(cosmos3_edge::kSectionGenDit));
  EXPECT_FALSE(und_res.HasCompiledModel(cosmos3_edge::kSectionVaeDecoder));

  cfg.generate_image = true;
  EXPECT_THAT(CreateCosmos3EdgeResources(cfg, und_only_path, ":nocache",
                                         lm::Backend::CPU, 1, shared_env),
              StatusIs(absl::StatusCode::kNotFound));

  // Full bundle skips compiling `cosmos3_gen_dit` and `cosmos3_vae_decoder`
  // during Mode A (`generate_image = false`) so VLM sessions avoid extra
  // compilation cost/memory, and compiles both when `generate_image = true`.
  Cosmos3EdgeTestBundleOptions full_opts;
  ASSERT_OK_AND_ASSIGN(
      std::string full_path,
      WriteCosmos3EdgeBundle("cosmos3_full_res.litertlm", full_opts));
  for (bool gen_mode : {false, true}) {
    cfg.generate_image = gen_mode;
    ASSERT_OK_AND_ASSIGN(
        ModelResources full_res,
        CreateCosmos3EdgeResources(cfg, full_path, ":nocache", lm::Backend::CPU,
                                   1, shared_env));
    EXPECT_TRUE(full_res.HasCompiledModel("text_embedder"));
    EXPECT_TRUE(full_res.HasCompiledModel("vision_encoder"));
    EXPECT_TRUE(full_res.HasCompiledModel("llm_backbone"));
    EXPECT_EQ(full_res.HasCompiledModel(cosmos3_edge::kSectionGenDit),
              gen_mode);
    EXPECT_EQ(full_res.HasCompiledModel(cosmos3_edge::kSectionVaeDecoder),
              gen_mode);
  }
}

TEST(Cosmos3EdgeRegistryTest,
     RegistersCanonicalAndAliasNamesWithoutRepeatedFieldDuplication) {
  EXPECT_THAT(OmniRegistry::Get().GetRegisteredModel("cosmos3-edge"), IsOk());
  EXPECT_THAT(OmniRegistry::Get().GetRegisteredModel("cosmos3_edge"), IsOk());
  EXPECT_THAT(OmniRegistry::Get().GetRegisteredModel("nvidia/Cosmos3-Edge"),
              IsOk());
  EXPECT_THAT(OmniRegistry::Get().GetRegisteredModel("nvidia/cosmos3-edge"),
              IsOk());

  ASSERT_OK_AND_ASSIGN(std::string inferred,
                       OmniRegistry::Get().FindModelNameForPath(
                           "/tmp/cosmos3-edge-q8.litertlm"));
  EXPECT_THAT(inferred, AnyOf("cosmos3-edge", "cosmos3_edge"));

  Cosmos3EdgeTestBundleOptions opts;
  ASSERT_OK_AND_ASSIGN(std::string bundle_path,
                       WriteCosmos3EdgeBundle("cosmos3_meta.litertlm", opts));

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.num_threads = 1;

  lm::proto::Any2AnyMetadata scalar_override;
  scalar_override.set_system_prompt("Custom system prompt.");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSessionFactory> base_factory,
                       OmniRegistry::Get().CreateSessionFactory(
                           "cosmos3-edge", settings, /*session_config=*/nullptr,
                           &scalar_override));
  auto* factory = dynamic_cast<Any2AnySessionFactory*>(base_factory.get());
  ASSERT_NE(factory, nullptr);
  EXPECT_THAT(factory->GetAvailableLanguages(), ElementsAre("en-US"));
  EXPECT_TRUE(factory->metadata().any2any_model_type().has_custom_model());

  // Wrong `custom_model` proto type is rejected with `InvalidArgumentError`.
  lm::proto::Any2AnyMetadata bad_meta;
  lm::proto::LlmMetadata wrong_proto;
  ASSERT_TRUE(
      bad_meta.mutable_any2any_model_type()->mutable_custom_model()->PackFrom(
          wrong_proto));
  Cosmos3EdgeTestBundleOptions bad_opts = opts;
  bad_opts.custom_meta = &bad_meta;
  ASSERT_OK_AND_ASSIGN(
      std::string bad_bundle,
      WriteCosmos3EdgeBundle("cosmos3_bad_proto.litertlm", bad_opts));
  settings.model_path = bad_bundle;
  EXPECT_THAT(OmniEngine::Create("cosmos3-edge", settings),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Cosmos3EdgeEngineTest,
     EnforcesSingleSessionLeaseAndSwitchesBetweenModeAAndModeBOnSameFactory) {
  Cosmos3EdgeTestBundleOptions opts;
  opts.vae_r = 1.0f;
  opts.vae_g = 0.0f;
  opts.vae_b = -1.0f;
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteCosmos3EdgeBundle("cosmos3_dual_mode.litertlm", opts));

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.num_threads = 1;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSessionFactory> factory,
                       OmniRegistry::Get().CreateSessionFactory(
                           "nvidia/Cosmos3-Edge", settings));

  // 1. Active session lease blocks concurrent second session until destroyed,
  //    and Mode A VLM succeeds without compiling DiT or VAE sections.
  {
    auto* any2any_factory = dynamic_cast<Any2AnySessionFactory*>(factory.get());
    ASSERT_NE(any2any_factory, nullptr);
    EXPECT_FALSE(any2any_factory->model_resources()->HasCompiledModel(
        cosmos3_edge::kSectionGenDit));
    EXPECT_FALSE(any2any_factory->model_resources()->HasCompiledModel(
        cosmos3_edge::kSectionVaeDecoder));

    auto src1 = std::make_unique<PushInputSource>();
    PushInputSource* raw_src1 = src1.get();
    ASSERT_OK_AND_ASSIGN(auto session1, factory->Create(std::move(src1)));

    auto src2 = std::make_unique<PushInputSource>();
    EXPECT_THAT(factory->Create(std::move(src2)),
                StatusIs(absl::StatusCode::kFailedPrecondition));

    std::vector<uint8_t> rgb(8 * 8 * 3, 160);
    ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> png,
                         EncodePngBytes(rgb, 8, 8, 3));
    ASSERT_OK(raw_src1->PushInput(ImageInput{.image_bytes = std::move(png)}));
    ASSERT_OK(raw_src1->PushInput(TextInput{.text = "Describe"}));
    ASSERT_OK(raw_src1->PushInput(EndOfInputTurn{}));
    // Second turn in the same session exercises multi-turn KV accumulation and
    // `rope_delta` carry-over.
    ASSERT_OK(raw_src1->PushInput(TextInput{.text = "Hello"}));
    raw_src1->Finish();

    ASSERT_OK_AND_ASSIGN(std::vector<OmniSession::Output> outs,
                         DrainSession(*session1));
    std::vector<std::string> turns;
    for (const auto& o : outs) {
      if (const auto* t = std::get_if<TextOutput>(&o)) {
        turns.push_back(t->confirmed_text);
      }
    }
    EXPECT_THAT(turns, ElementsAre("Hello Hello", "Hello Hello"));
    EXPECT_FALSE(any2any_factory->model_resources()->HasCompiledModel(
        cosmos3_edge::kSectionGenDit));
    EXPECT_FALSE(any2any_factory->model_resources()->HasCompiledModel(
        cosmos3_edge::kSectionVaeDecoder));
  }

  // 2. Lease released: create a Mode B (`generate_image = true`) engine via
  //    `OmniEngine::Create` with `Any2AnySessionConfig` override and verify
  //    RGB888 `ImageOutput`.
  lm::proto::Any2AnySessionConfig gen_session_cfg;
  gen_session_cfg.set_generate_image(true);
  gen_session_cfg.set_cfg_weight(2.0f);
  gen_session_cfg.set_seed(42);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OmniEngine> gen_engine,
      OmniEngine::Create("nvidia/Cosmos3-Edge", settings, &gen_session_cfg));
  {
    auto src_gen = std::make_unique<PushInputSource>();
    PushInputSource* raw_src_gen = src_gen.get();
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSession> session_gen,
                         gen_engine->CreateSession(std::move(src_gen)));

    ASSERT_OK(raw_src_gen->PushInput(TextInput{.text = "red fox"}));
    raw_src_gen->Finish();

    ASSERT_OK_AND_ASSIGN(std::vector<OmniSession::Output> outs,
                         DrainSession(*session_gen));
    bool saw_image = false;
    for (const auto& o : outs) {
      if (const auto* img = std::get_if<ImageOutput>(&o)) {
        saw_image = true;
        EXPECT_EQ(img->width, 32);
        EXPECT_EQ(img->height, 32);
        EXPECT_EQ(img->rgb_data[0], 255);
        EXPECT_EQ(img->rgb_data[1], 128);
        EXPECT_EQ(img->rgb_data[2], 0);
      }
    }
    EXPECT_TRUE(saw_image);
  }

  // 3. Passing `ImageInput` with `generate_image = true` is rejected with
  //    `InvalidArgumentError`.
  {
    auto src_bad = std::make_unique<PushInputSource>();
    PushInputSource* raw_src_bad = src_bad.get();
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSession> session_bad,
                         gen_engine->CreateSession(std::move(src_bad)));
    ASSERT_OK(raw_src_bad->PushInput(
        ImageInput{.image_bytes = {1, 2, 3}, .width = 1, .height = 1}));
    ASSERT_OK(raw_src_bad->PushInput(TextInput{.text = "edit"}));
    raw_src_bad->Finish();
    EXPECT_THAT(DrainSession(*session_bad),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(Cosmos3EdgeEngineTest,
     SupportsPerSessionGenerateImageOverridesInBothDirections) {
  Cosmos3EdgeTestBundleOptions opts;
  opts.vae_r = 1.0f;
  opts.vae_g = 0.0f;
  opts.vae_b = -1.0f;
  ASSERT_OK_AND_ASSIGN(
      std::string bundle_path,
      WriteCosmos3EdgeBundle("cosmos3_per_session_override.litertlm", opts));

  OmniEngine::Settings settings;
  settings.model_path = bundle_path;
  settings.cache_dir = ":nocache";
  settings.num_threads = 1;

  // (a) Factory initialized with `generate_image=false` can create a Mode B
  //     session via per-session `generate_image=true` override.
  {
    lm::proto::Any2AnySessionConfig init_und_cfg;
    init_und_cfg.set_generate_image(false);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSessionFactory> base_factory,
                         OmniRegistry::Get().CreateSessionFactory(
                             "nvidia/Cosmos3-Edge", settings, &init_und_cfg));
    auto* factory = dynamic_cast<Any2AnySessionFactory*>(base_factory.get());
    ASSERT_NE(factory, nullptr);
    EXPECT_FALSE(factory->model_resources()->HasCompiledModel(
        cosmos3_edge::kSectionGenDit));
    EXPECT_FALSE(factory->model_resources()->HasCompiledModel(
        cosmos3_edge::kSectionVaeDecoder));

    lm::proto::Any2AnySessionConfig gen_override;
    gen_override.set_generate_image(true);
    gen_override.set_cfg_weight(2.0f);
    gen_override.set_seed(42);
    auto src = std::make_unique<PushInputSource>();
    PushInputSource* raw_src = src.get();
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<MultiStagedSession> session,
                         Any2AnySessionTest::CreateWithInputSource(
                             *factory, gen_override, std::move(src)));
    EXPECT_TRUE(factory->model_resources()->HasCompiledModel(
        cosmos3_edge::kSectionGenDit));
    EXPECT_TRUE(factory->model_resources()->HasCompiledModel(
        cosmos3_edge::kSectionVaeDecoder));
    ASSERT_OK(raw_src->PushInput(TextInput{.text = "red fox"}));
    raw_src->Finish();

    ASSERT_OK_AND_ASSIGN(std::vector<OmniSession::Output> outs,
                         DrainSession(*session));
    bool saw_image = false;
    for (const auto& o : outs) {
      if (const auto* img = std::get_if<ImageOutput>(&o)) {
        saw_image = true;
        EXPECT_EQ(img->width, 32);
        EXPECT_EQ(img->height, 32);
        EXPECT_EQ(img->rgb_data[0], 255);
        EXPECT_EQ(img->rgb_data[1], 128);
        EXPECT_EQ(img->rgb_data[2], 0);
      }
    }
    EXPECT_TRUE(saw_image);
  }

  // (b) Factory initialized with `generate_image=true` can create a Mode A
  //     session via per-session `generate_image=false` override and process a
  //     vision input.
  {
    lm::proto::Any2AnySessionConfig init_gen_cfg;
    init_gen_cfg.set_generate_image(true);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSessionFactory> base_factory,
                         OmniRegistry::Get().CreateSessionFactory(
                             "nvidia/Cosmos3-Edge", settings, &init_gen_cfg));
    auto* factory = dynamic_cast<Any2AnySessionFactory*>(base_factory.get());
    ASSERT_NE(factory, nullptr);

    lm::proto::Any2AnySessionConfig und_override;
    und_override.set_generate_image(false);
    auto src = std::make_unique<PushInputSource>();
    PushInputSource* raw_src = src.get();
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<MultiStagedSession> session,
                         Any2AnySessionTest::CreateWithInputSource(
                             *factory, und_override, std::move(src)));
    std::vector<uint8_t> rgb(8 * 8 * 3, 160);
    ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> png,
                         EncodePngBytes(rgb, 8, 8, 3));
    ASSERT_OK(raw_src->PushInput(ImageInput{.image_bytes = std::move(png)}));
    ASSERT_OK(raw_src->PushInput(TextInput{.text = "Describe"}));
    raw_src->Finish();

    ASSERT_OK_AND_ASSIGN(std::vector<OmniSession::Output> outs,
                         DrainSession(*session));
    std::vector<std::string> turns;
    for (const auto& o : outs) {
      if (const auto* t = std::get_if<TextOutput>(&o)) {
        turns.push_back(t->confirmed_text);
      }
    }
    EXPECT_THAT(turns, ElementsAre("Hello Hello"));
  }
}

TEST(Cosmos3EdgeModelConfigTest, DefaultsAndParsesGpuPrecision) {
  Cosmos3EdgeModelConfig config;
  EXPECT_FALSE(config.force_fp32_on_gpu);
  EXPECT_EQ(config.gpu_precision, std::nullopt);
  EXPECT_EQ(config.vision_gpu_precision, std::nullopt);
  EXPECT_EQ(config.llm_gpu_precision, std::nullopt);
  EXPECT_EQ(config.dit_gpu_precision, std::nullopt);
  EXPECT_EQ(config.vae_gpu_precision, std::nullopt);

  const Cosmos3EdgeResolvedGpuPrecisions defaults =
      ResolveCosmos3EdgeGpuPrecisionsForTesting(config);
  EXPECT_EQ(defaults.vision, GpuOptions::Precision::kFp16);
  EXPECT_EQ(defaults.llm, GpuOptions::Precision::kFp16);
  EXPECT_EQ(defaults.dit, GpuOptions::Precision::kFp16);
  EXPECT_EQ(defaults.vae, GpuOptions::Precision::kFp16);

  config.force_fp32_on_gpu = true;
  const Cosmos3EdgeResolvedGpuPrecisions forced_fp32 =
      ResolveCosmos3EdgeGpuPrecisionsForTesting(config);
  EXPECT_EQ(forced_fp32.vision, GpuOptions::Precision::kFp32);
  EXPECT_EQ(forced_fp32.llm, GpuOptions::Precision::kFp32);
  EXPECT_EQ(forced_fp32.dit, GpuOptions::Precision::kFp32);
  EXPECT_EQ(forced_fp32.vae, GpuOptions::Precision::kFp32);

  config.gpu_precision = GpuOptions::Precision::kFp16WithFp32Accum;
  config.vae_gpu_precision = GpuOptions::Precision::kFp16;
  const Cosmos3EdgeResolvedGpuPrecisions overridden =
      ResolveCosmos3EdgeGpuPrecisionsForTesting(config);
  EXPECT_EQ(overridden.vision, GpuOptions::Precision::kFp16WithFp32Accum);
  EXPECT_EQ(overridden.llm, GpuOptions::Precision::kFp16WithFp32Accum);
  EXPECT_EQ(overridden.dit, GpuOptions::Precision::kFp16WithFp32Accum);
  EXPECT_EQ(overridden.vae, GpuOptions::Precision::kFp16);

  ASSERT_OK_AND_ASSIGN(auto empty_prec, ParseGpuPrecision(""));
  EXPECT_EQ(empty_prec, std::nullopt);
  ASSERT_OK_AND_ASSIGN(auto fp16_prec, ParseGpuPrecision("fp16"));
  EXPECT_EQ(fp16_prec, GpuOptions::Precision::kFp16);
  ASSERT_OK_AND_ASSIGN(auto accum_prec, ParseGpuPrecision("fp16_32"));
  EXPECT_EQ(accum_prec, GpuOptions::Precision::kFp16WithFp32Accum);
  ASSERT_OK_AND_ASSIGN(auto fp32_prec, ParseGpuPrecision("fp32"));
  EXPECT_EQ(fp32_prec, GpuOptions::Precision::kFp32);
  EXPECT_THAT(ParseGpuPrecision("fp8"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni::any2any
