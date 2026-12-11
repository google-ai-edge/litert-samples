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
    name = "nemotron_parse_2_proto",
    srcs = ["nemotron_parse_2.proto"],
)

cc_proto_library(
    name = "nemotron_parse_2_cc_proto",
    deps = [":nemotron_parse_2_proto"],
)

py_proto_library(
    name = "nemotron_parse_2_py_proto",
    visibility = ["//models/nemotron/nemotron_parse_2:__subpackages__"],
    deps = [":nemotron_parse_2_proto"],
)

cc_library(
    name = "nemotron_parse_2_model_config",
    srcs = ["nemotron_parse_2_model_config.cc"],
    hdrs = ["nemotron_parse_2_model_config.h"],
    deps = [
        ":nemotron_parse_2_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni/utils:tensor_utils",
    ],
)

cc_test(
    name = "nemotron_parse_2_model_config_test",
    srcs = ["nemotron_parse_2_model_config_test.cc"],
    deps = [
        ":nemotron_parse_2_cc_proto",
        ":nemotron_parse_2_model_config",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
    ],
)

cc_library(
    name = "io_types",
    hdrs = ["io_types.h"],
    deps = [
        "@litert_archive//litert/cc:litert_tensor_buffer",
    ],
)

cc_library(
    name = "input_stage",
    srcs = ["input_stage.cc"],
    hdrs = ["input_stage.h"],
    deps = [
        ":io_types",
        ":nemotron_parse_2_model_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/utils:image_utils",
        "@litert_lm//omni/utils:token_embedder_utils",
        "@litert_lm//runtime/components/preprocessor:image_preprocessor",
        "@litert_lm//runtime/components/preprocessor:image_preprocessor_impl",
        "@litert_lm//support/tokenizer",
    ],
)

cc_test(
    name = "input_stage_test",
    srcs = ["input_stage_test.cc"],
    deps = [
        ":input_stage",
        ":io_types",
        ":nemotron_parse_2_model_config",
        ":nemotron_parse_2_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/components/preprocessor:image_preprocessor",
        "@litert_lm//support/tokenizer",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_library(
    name = "vision_encoder_stage",
    srcs = ["vision_encoder_stage.cc"],
    hdrs = ["vision_encoder_stage.h"],
    deps = [
        ":io_types",
        ":nemotron_parse_2_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_element_type",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_ranked_tensor_type",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/utils:tensor_utils",
    ],
)

cc_test(
    name = "vision_encoder_stage_test",
    srcs = ["vision_encoder_stage_test.cc"],
    deps = [
        ":io_types",
        ":nemotron_parse_2_model_config",
        ":nemotron_parse_2_test_utils",
        ":vision_encoder_stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_expected",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "decoder_stage",
    srcs = ["decoder_stage.cc"],
    hdrs = ["decoder_stage.h"],
    deps = [
        ":io_types",
        ":nemotron_parse_2_model_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_element_type",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/any2any:any2any_sampler",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/base:stateful_litert_runner",
        "@litert_lm//omni/utils:tensor_utils",
        "@litert_lm//support/tokenizer",
    ],
)

cc_test(
    name = "decoder_stage_test",
    srcs = ["decoder_stage_test.cc"],
    deps = [
        ":decoder_stage",
        ":io_types",
        ":nemotron_parse_2_model_config",
        ":nemotron_parse_2_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_expected",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/tokenizer",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_library(
    name = "nemotron_parse_2_factory",
    srcs = ["nemotron_parse_2_factory.cc"],
    hdrs = ["nemotron_parse_2_factory.h"],
    deps = [
        ":decoder_stage",
        ":input_stage",
        ":nemotron_parse_2_model_config",
        ":vision_encoder_stage",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/executor:executor_settings_base",
        "@litert_lm//runtime/proto:any2any_metadata_cc_proto",
        "@litert_lm//support/tokenizer",
    ],
)

cc_library(
    name = "nemotron_parse_2",
    srcs = ["nemotron_parse_2.cc"],
    deps = [
        ":nemotron_parse_2_cc_proto",
        ":nemotron_parse_2_factory",
        ":nemotron_parse_2_model_config",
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
        "@litert_lm//runtime/proto:any2any_metadata_cc_proto",
        "@litert_lm//runtime/proto:any2any_model_type_cc_proto",
        "@litert_lm//runtime/proto:any2any_session_config_cc_proto",
    ],
    alwayslink = 1,
)

omni_runner_binary(
    name = "nemotron_parse_2_runner",
    models = [":nemotron_parse_2"],
)

cc_library(
    name = "nemotron_parse_2_test_utils",
    testonly = 1,
    srcs = ["nemotron_parse_2_test_utils.cc"],
    hdrs = ["nemotron_parse_2_test_utils.h"],
    deps = [
        ":nemotron_parse_2_cc_proto",
        ":nemotron_parse_2_model_config",
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//omni/base:custom_model_utils",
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
    name = "nemotron_parse_2_test",
    srcs = ["nemotron_parse_2_test.cc"],
    deps = [
        ":nemotron_parse_2",
        ":nemotron_parse_2_cc_proto",
        ":nemotron_parse_2_factory",
        ":nemotron_parse_2_model_config",
        ":nemotron_parse_2_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_expected",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni:omni_engine",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/any2any:any2any_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/executor:executor_settings_base",
        "@litert_lm//runtime/proto:any2any_metadata_cc_proto",
        "@litert_lm//runtime/proto:any2any_model_type_cc_proto",
        "@litert_lm//runtime/proto:any2any_session_config_cc_proto",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_test(
    name = "nemotron_parse_2_runner_test",
    srcs = ["nemotron_parse_2_runner_test.cc"],
    data = [":nemotron_parse_2_runner"],
    deps = [
        ":nemotron_parse_2",
        ":nemotron_parse_2_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@litert_lm//omni:omni_runner_lib",
        "@litert_lm//omni/testing:subprocess_test_utils",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/util:test_utils",
    ],
)
