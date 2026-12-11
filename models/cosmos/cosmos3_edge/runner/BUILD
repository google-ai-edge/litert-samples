# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")
load("@com_google_protobuf//bazel:py_proto_library.bzl", "py_proto_library")
load("@litert_lm//omni:omni_runner.bzl", "omni_runner_binary")
load("@com_google_protobuf//bazel:proto_library.bzl", "proto_library")
load("@com_google_protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")

package(default_visibility = ["//models:__subpackages__"])

proto_library(
    name = "cosmos3_edge_proto",
    srcs = ["cosmos3_edge.proto"],
)

cc_proto_library(
    name = "cosmos3_edge_cc_proto",
    deps = [":cosmos3_edge_proto"],
)

py_proto_library(
    name = "cosmos3_edge_py_proto",
    visibility = ["//models/cosmos/cosmos3_edge:__subpackages__"],
    deps = [":cosmos3_edge_proto"],
)

cc_library(
    name = "cosmos3_edge_model_config",
    srcs = ["cosmos3_edge_model_config.cc"],
    hdrs = ["cosmos3_edge_model_config.h"],
    deps = [
        ":cosmos3_edge_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni/utils:tensor_utils",
    ],
)

cc_test(
    name = "cosmos3_edge_model_config_test",
    srcs = ["cosmos3_edge_model_config_test.cc"],
    deps = [
        ":cosmos3_edge_cc_proto",
        ":cosmos3_edge_model_config",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_library(
    name = "io_types",
    hdrs = ["io_types.h"],
    deps = [],
)

cc_library(
    name = "fan_out_stage",
    srcs = ["fan_out_stage.cc"],
    hdrs = ["fan_out_stage.h"],
    deps = [
        ":cosmos3_edge_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:fan_out_stage",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:stage",
    ],
)

cc_test(
    name = "fan_out_stage_test",
    srcs = ["fan_out_stage_test.cc"],
    deps = [
        ":cosmos3_edge_model_config",
        ":fan_out_stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_library(
    name = "text_stage",
    srcs = ["text_stage.cc"],
    hdrs = ["text_stage.h"],
    deps = [
        ":cosmos3_edge_model_config",
        ":cosmos3_edge_text_embedder",
        ":io_types",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:fan_out_stage",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:sequenced",
        "@litert_lm//omni/base:stage",
        "@litert_lm//support/tokenizer",
    ],
)

cc_test(
    name = "text_stage_test",
    srcs = ["text_stage_test.cc"],
    deps = [
        ":cosmos3_edge_model_config",
        ":cosmos3_edge_test_utils",
        ":cosmos3_edge_text_embedder",
        ":fan_out_stage",
        ":io_types",
        ":text_stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:sequenced",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/tokenizer",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "image_stage",
    srcs = ["image_stage.cc"],
    hdrs = ["image_stage.h"],
    deps = [
        ":cosmos3_edge_model_config",
        ":io_types",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/functional:bind_front",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_element_type",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/any2any:any2any_image_stage",
        "@litert_lm//omni/any2any:io_types",
        "@litert_lm//omni/base:fan_out_stage",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:sequenced",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/utils:image_utils",
        "@litert_lm//omni/utils:tensor_utils",
        "@litert_lm//runtime/components/preprocessor:pil_resize",
    ],
)

cc_test(
    name = "image_stage_test",
    srcs = ["image_stage_test.cc"],
    deps = [
        ":cosmos3_edge_model_config",
        ":cosmos3_edge_test_utils",
        ":fan_out_stage",
        ":image_stage",
        ":io_types",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:sequenced",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/components/preprocessor:pil_resize",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "frontend_stage",
    srcs = ["frontend_stage.cc"],
    hdrs = ["frontend_stage.h"],
    deps = [
        ":cosmos3_edge_model_config",
        ":cosmos3_edge_text_embedder",
        ":io_types",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//omni/base:fan_in_stage",
        "@litert_lm//omni/base:sequenced",
        "@litert_lm//omni/base:stage",
        "@litert_lm//support/tokenizer",
    ],
)

cc_test(
    name = "frontend_stage_test",
    srcs = ["frontend_stage_test.cc"],
    deps = [
        ":cosmos3_edge_model_config",
        ":cosmos3_edge_test_utils",
        ":cosmos3_edge_text_embedder",
        ":fan_out_stage",
        ":frontend_stage",
        ":image_stage",
        ":io_types",
        ":text_stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:mock_litert_runner",
        "@litert_lm//support/tokenizer",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_library(
    name = "und_llm_stage",
    srcs = ["und_llm_stage.cc"],
    hdrs = ["und_llm_stage.h"],
    deps = [
        ":cosmos3_edge_model_config",
        ":cosmos3_edge_text_embedder",
        ":io_types",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_api_types",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_element_type",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/any2any:any2any_sampler",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/utils:tensor_utils",
        "@litert_lm//support/tokenizer",
    ],
)

cc_test(
    name = "und_llm_stage_test",
    srcs = ["und_llm_stage_test.cc"],
    deps = [
        ":cosmos3_edge_model_config",
        ":cosmos3_edge_test_utils",
        ":cosmos3_edge_text_embedder",
        ":io_types",
        ":und_llm_stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/tokenizer",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "gen_denoiser_stage",
    srcs = ["gen_denoiser_stage.cc"],
    hdrs = ["gen_denoiser_stage.h"],
    deps = [
        ":cosmos3_edge_model_config",
        ":io_types",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_element_type",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/text2image:io_types",
        "@litert_lm//omni/text2image:text2image_math",
        "@litert_lm//omni/utils:diffusion_utils",
        "@litert_lm//omni/utils:tensor_utils",
        "@litert_lm//omni/utils:unipc_multistep_scheduler",
    ],
)

cc_test(
    name = "gen_denoiser_stage_test",
    srcs = ["gen_denoiser_stage_test.cc"],
    deps = [
        ":cosmos3_edge_model_config",
        ":cosmos3_edge_test_utils",
        ":gen_denoiser_stage",
        ":io_types",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status:statusor",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//omni/text2image:io_types",
        "@litert_lm//omni/text2image:text2image_math",
        "@litert_lm//omni/text2image:vae_decoder_stage",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "cosmos3_edge_text_embedder",
    srcs = ["cosmos3_edge_text_embedder.cc"],
    hdrs = ["cosmos3_edge_text_embedder.h"],
    deps = [
        ":cosmos3_edge_model_config",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//omni/utils:token_embedder_utils",
        "@litert_lm//support/tokenizer",
    ],
)

cc_library(
    name = "cosmos3_edge_factory",
    srcs = ["cosmos3_edge_factory.cc"],
    hdrs = ["cosmos3_edge_factory.h"],
    deps = [
        ":cosmos3_edge_model_config",
        ":cosmos3_edge_text_embedder",
        ":fan_out_stage",
        ":frontend_stage",
        ":gen_denoiser_stage",
        ":image_stage",
        ":text_stage",
        ":und_llm_stage",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/any2any:any2any_resources",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/text2image:io_types",
        "@litert_lm//omni/text2image:text2image_math",
        "@litert_lm//omni/text2image:vae_decoder_stage",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/executor:executor_settings_base",
        "@litert_lm//runtime/proto:any2any_metadata_cc_proto",
        "@litert_lm//support/tokenizer",
    ],
)

cc_library(
    name = "cosmos3_edge",
    srcs = ["cosmos3_edge.cc"],
    deps = [
        ":cosmos3_edge_cc_proto",
        ":cosmos3_edge_factory",
        ":cosmos3_edge_model_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_options",
        "@litert_lm//omni:omni_engine_header",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/any2any:any2any_session",
        "@litert_lm//omni/base:custom_model_utils",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/executor:executor_settings_base",
        "@litert_lm//runtime/proto:any2any_metadata_cc_proto",
        "@litert_lm//runtime/proto:any2any_model_type_cc_proto",
        "@litert_lm//runtime/proto:any2any_session_config_cc_proto",
    ],
    alwayslink = 1,
)

omni_runner_binary(
    name = "cosmos3_edge_runner",
    models = [":cosmos3_edge"],
)

cc_library(
    name = "cosmos3_edge_test_utils",
    testonly = 1,
    srcs = ["cosmos3_edge_test_utils.cc"],
    hdrs = ["cosmos3_edge_test_utils.h"],
    deps = [
        ":cosmos3_edge_cc_proto",
        ":cosmos3_edge_model_config",
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_expected",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/proto:any2any_metadata_cc_proto",
        "@litert_lm//runtime/proto:any2any_model_type_cc_proto",
        "@litert_lm//schema/core:litertlm_header_schema",
        "@litert_lm//support/tokenizer",
        "@litert_lm//support/tokenizer:huggingface_tokenizer",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "cosmos3_edge_test",
    srcs = ["cosmos3_edge_test.cc"],
    deps = [
        ":cosmos3_edge",
        ":cosmos3_edge_cc_proto",
        ":cosmos3_edge_factory",
        ":cosmos3_edge_model_config",
        ":cosmos3_edge_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_expected",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni:multi_staged_session",
        "@litert_lm//omni:omni_engine",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/any2any:any2any_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/executor:executor_settings_base",
        "@litert_lm//runtime/proto:any2any_metadata_cc_proto",
        "@litert_lm//runtime/proto:any2any_model_type_cc_proto",
        "@litert_lm//runtime/proto:any2any_session_config_cc_proto",
        "@litert_lm//runtime/proto:llm_metadata_cc_proto",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_test(
    name = "cosmos3_edge_runner_test",
    srcs = ["cosmos3_edge_runner_test.cc"],
    data = [
        ":cosmos3_edge_runner",
    ],
    deps = [
        ":cosmos3_edge",
        ":cosmos3_edge_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert_lm//omni:omni_runner_lib",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/testing:subprocess_test_utils",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/components/preprocessor:image_preprocessor",
        "@litert_lm//runtime/components/preprocessor:image_preprocessor_impl",
        "@litert_lm//support/util:test_utils",
    ],
)
