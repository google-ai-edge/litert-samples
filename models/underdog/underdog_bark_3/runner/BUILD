# Copyright 2027 The ODML Authors.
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

load("@com_google_protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")
load("@com_google_protobuf//bazel:proto_library.bzl", "proto_library")
load("@com_google_protobuf//bazel:py_proto_library.bzl", "py_proto_library")
load("@litert_lm//omni:omni_runner.bzl", "omni_runner_binary")
load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")

package(default_visibility = ["//models:__subpackages__"])

proto_library(
    name = "underdog_bark_3_proto",
    srcs = ["underdog_bark_3.proto"],
)

cc_proto_library(
    name = "underdog_bark_3_cc_proto",
    deps = [":underdog_bark_3_proto"],
)

py_proto_library(
    name = "underdog_bark_3_py_proto",
    visibility = ["//models/underdog/underdog_bark_3:__subpackages__"],
    deps = [":underdog_bark_3_proto"],
)

cc_library(
    name = "underdog_bark_3_model_config",
    srcs = ["underdog_bark_3_model_config.cc"],
    hdrs = ["underdog_bark_3_model_config.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//omni/utils:tensor_utils",
    ],
)

cc_library(
    name = "io_types",
    hdrs = ["io_types.h"],
)

cc_library(
    name = "mel_frontend_stage",
    srcs = ["mel_frontend_stage.cc"],
    hdrs = ["mel_frontend_stage.h"],
    deps = [
        ":io_types",
        ":underdog_bark_3_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_element_type",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/speech2text:audio_input_source_drainer",
        "@litert_lm//omni/utils:tensor_utils",
    ],
)

cc_test(
    name = "mel_frontend_stage_test",
    srcs = ["mel_frontend_stage_test.cc"],
    deps = [
        ":io_types",
        ":mel_frontend_stage",
        ":underdog_bark_3_model_config",
        ":underdog_bark_3_test_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_library(
    name = "encoder_stage",
    srcs = ["encoder_stage.cc"],
    hdrs = ["encoder_stage.h"],
    deps = [
        ":io_types",
        ":underdog_bark_3_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/utils:tensor_utils",
    ],
)

cc_test(
    name = "encoder_stage_test",
    srcs = ["encoder_stage_test.cc"],
    deps = [
        ":encoder_stage",
        ":io_types",
        ":underdog_bark_3_model_config",
        ":underdog_bark_3_test_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:stage",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_library(
    name = "tdt_decoder_stage",
    srcs = ["tdt_decoder_stage.cc"],
    hdrs = ["tdt_decoder_stage.h"],
    deps = [
        ":io_types",
        ":underdog_bark_3_model_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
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
    name = "tdt_decoder_stage_test",
    srcs = ["tdt_decoder_stage_test.cc"],
    deps = [
        ":io_types",
        ":tdt_decoder_stage",
        ":underdog_bark_3_model_config",
        ":underdog_bark_3_test_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:stage",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_library(
    name = "detokenizer_stage",
    srcs = ["detokenizer_stage.cc"],
    hdrs = ["detokenizer_stage.h"],
    deps = [
        ":io_types",
        ":underdog_bark_3_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:stage",
        "@litert_lm//support/tokenizer",
    ],
)

cc_test(
    name = "detokenizer_stage_test",
    srcs = ["detokenizer_stage_test.cc"],
    deps = [
        ":detokenizer_stage",
        ":io_types",
        ":underdog_bark_3_model_config",
        ":underdog_bark_3_test_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_googletest//:gtest_main",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:stage",
        "@litert_lm//support/tokenizer:huggingface_tokenizer",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_library(
    name = "underdog_bark_3_factory",
    srcs = ["underdog_bark_3_factory.cc"],
    hdrs = ["underdog_bark_3_factory.h"],
    deps = [
        ":detokenizer_stage",
        ":encoder_stage",
        ":mel_frontend_stage",
        ":tdt_decoder_stage",
        ":underdog_bark_3_cc_proto",
        ":underdog_bark_3_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_options",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni:omni_engine_header",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:custom_model_utils",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:model_cache",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/proto:speech2text_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_model_type_cc_proto",
        "@litert_lm//support/tokenizer",
    ],
)

cc_library(
    name = "underdog_bark_3",
    srcs = ["underdog_bark_3.cc"],
    deps = [
        ":underdog_bark_3_factory",
        ":underdog_bark_3_model_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_options",
        "@litert_lm//omni:leased_session",
        "@litert_lm//omni:omni_engine_header",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:stage",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//support/tokenizer",
    ],
    alwayslink = 1,
)

omni_runner_binary(
    name = "underdog_bark_3_runner",
    models = [":underdog_bark_3"],
)

cc_library(
    name = "underdog_bark_3_test_utils",
    testonly = 1,
    srcs = ["underdog_bark_3_test_utils.cc"],
    hdrs = ["underdog_bark_3_test_utils.h"],
    deps = [
        ":underdog_bark_3_cc_proto",
        ":underdog_bark_3_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_protobuf//:any_cc_proto",
        "@litert_archive//litert/cc:litert_layout",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_archive//tflite/schema:schema_fbs",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/proto:speech2text_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_model_type_cc_proto",
        "@litert_lm//schema/core:litertlm_header_schema",
        "@litert_lm//support/util:convert_tensor_buffer",
    ],
)

cc_test(
    name = "underdog_bark_3_test",
    srcs = ["underdog_bark_3_test.cc"],
    deps = [
        ":underdog_bark_3",
        ":underdog_bark_3_model_config",
        ":underdog_bark_3_test_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@litert_lm//omni:omni_engine",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/proto:llm_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_model_type_cc_proto",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_test(
    name = "underdog_bark_3_runner_test",
    srcs = ["underdog_bark_3_runner_test.cc"],
    data = [":underdog_bark_3_runner"],
    deps = [
        ":underdog_bark_3",
        ":underdog_bark_3_test_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@litert_lm//omni:omni_runner_lib",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/testing:subprocess_test_utils",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/util:test_utils",
    ],
)
