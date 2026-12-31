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

load("//models/stdio/omni:omni_stdio.bzl", "omni_stdio_binary")
load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")
load("@com_google_protobuf//bazel:py_proto_library.bzl", "py_proto_library")
load("@litert_lm//omni:omni_runner.bzl", "omni_runner_binary")
load("@com_google_protobuf//bazel:proto_library.bzl", "proto_library")
load("@com_google_protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")

package(default_visibility = ["//models:__subpackages__"])

proto_library(
    name = "minicpm_o_5_5_proto",
    srcs = ["minicpm_o_5_5.proto"],
)

cc_proto_library(
    name = "minicpm_o_5_5_cc_proto",
    deps = [":minicpm_o_5_5_proto"],
)

py_proto_library(
    name = "minicpm_o_5_5_py_proto",
    visibility = ["//models/openbmb/minicpm_o_5_5:__subpackages__"],
    deps = [":minicpm_o_5_5_proto"],
)

cc_library(
    name = "minicpm_o_5_5_model_config",
    srcs = ["minicpm_o_5_5_model_config.cc"],
    hdrs = ["minicpm_o_5_5_model_config.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//runtime/executor:executor_settings_base",
    ],
)

cc_library(
    name = "io_types",
    hdrs = ["io_types.h"],
)

cc_library(
    name = "text_stage",
    srcs = ["text_stage.cc"],
    hdrs = ["text_stage.h"],
    deps = [
        ":io_types",
        ":minicpm_o_5_5_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:fan_out_stage",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:sequenced",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/utils:token_embedder_utils",
        "@litert_lm//support/tokenizer",
    ],
)

cc_library(
    name = "audio_stage",
    srcs = ["audio_stage.cc"],
    hdrs = ["audio_stage.h"],
    deps = [
        ":io_types",
        ":minicpm_o_5_5_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/any2any:any2any_whisper_audio_stage",
        "@litert_lm//omni/any2any:io_types",
        "@litert_lm//omni/base:fan_out_stage",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:sequenced",
        "@litert_lm//omni/base:stage",
    ],
)

cc_library(
    name = "vision_stage",
    srcs = ["vision_stage.cc"],
    hdrs = ["vision_stage.h"],
    deps = [
        ":io_types",
        ":minicpm_o_5_5_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/functional:bind_front",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_element_type",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_ranked_tensor_type",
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
        "@litert_lm//runtime/components/preprocessor:minicpmv_image_preprocess",
        "@litert_lm//runtime/components/preprocessor:pil_resize",
    ],
)

cc_library(
    name = "frontend_stage",
    srcs = ["frontend_stage.cc"],
    hdrs = ["frontend_stage.h"],
    deps = [
        ":io_types",
        ":minicpm_o_5_5_model_config",
        ":text_stage",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert_lm//omni/any2any:io_types",
        "@litert_lm//omni/base:fan_in_stage",
        "@litert_lm//omni/base:sequenced",
        "@litert_lm//omni/base:stage",
    ],
)

cc_library(
    name = "llm_stage",
    srcs = ["llm_stage.cc"],
    hdrs = ["llm_stage.h"],
    deps = [
        ":io_types",
        ":minicpm_o_5_5_model_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//omni/any2any:any2any_llm_stage",
        "@litert_lm//omni/any2any:io_types",
        "@litert_lm//omni/base:litert_lm_runner",
        "@litert_lm//omni/base:stage",
        "@litert_lm//support/tokenizer",
    ],
)

cc_library(
    name = "tts_stage",
    srcs = ["tts_stage.cc"],
    hdrs = ["tts_stage.h"],
    deps = [
        ":io_types",
        ":minicpm_o_5_5_model_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert_lm//omni/any2any:any2any_tts_decoder",
        "@litert_lm//omni/any2any:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:stage",
        "@litert_lm//support/tokenizer",
    ],
)

cc_library(
    name = "vocoder_stage",
    srcs = ["vocoder_stage.cc"],
    hdrs = ["vocoder_stage.h"],
    deps = [
        ":minicpm_o_5_5_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@litert_lm//omni/any2any:any2any_vocoder_stage",
        "@litert_lm//omni/any2any:io_types",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:stage",
    ],
)

cc_library(
    name = "minicpm_o_5_5_factory",
    srcs = ["minicpm_o_5_5_factory.cc"],
    hdrs = ["minicpm_o_5_5_factory.h"],
    deps = [
        ":audio_stage",
        ":frontend_stage",
        ":llm_stage",
        ":minicpm_o_5_5_cc_proto",
        ":minicpm_o_5_5_model_config",
        ":text_stage",
        ":tts_stage",
        ":vision_stage",
        ":vocoder_stage",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/c:litert_environment_options",
        "@litert_archive//litert/cc:litert_buffer_ref",
        "@litert_archive//litert/cc:litert_common",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_environment_options",
        "@litert_archive//litert/cc:litert_expected",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_options",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_archive//litert/cc/options:litert_cpu_options",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/any2any:any2any_input_fan_out_stage",
        "@litert_lm//omni/any2any:any2any_resources",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_lm_runner",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/executor:executor_settings_base",
        "@litert_lm//runtime/executor:litert_compiled_model_executor_utils",
        "@litert_lm//runtime/executor:llm_executor",
        "@litert_lm//runtime/executor:llm_executor_io_types",
        "@litert_lm//runtime/executor:llm_executor_settings",
        "@litert_lm//runtime/executor:llm_litert_compiled_model_executor_factory",
        "@litert_lm//runtime/executor:magic_number_configs_helper",
        "@litert_lm//runtime/proto:any2any_metadata_cc_proto",
        "@litert_lm//runtime/proto:any2any_model_type_cc_proto",
        "@litert_lm//runtime/proto:any2any_session_config_cc",
        "@litert_lm//runtime/proto:llm_metadata_cc_proto",
        "@litert_lm//runtime/util:scoped_file",
        "@litert_lm//support/tokenizer",
    ],
)

cc_library(
    name = "minicpm_o_5_5",
    srcs = ["minicpm_o_5_5.cc"],
    deps = [
        ":minicpm_o_5_5_cc_proto",
        ":minicpm_o_5_5_factory",
        ":minicpm_o_5_5_model_config",
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_options",
        "@litert_archive//litert/cc/options:litert_gpu_options",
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
    name = "minicpm_o_5_5_runner",
    models = [":minicpm_o_5_5"],
)

omni_stdio_binary(
    name = "minicpm_o_5_5_stdio",
    models = [":minicpm_o_5_5"],
)

cc_library(
    name = "minicpm_o_5_5_test_utils",
    testonly = 1,
    srcs = ["minicpm_o_5_5_test_utils.cc"],
    hdrs = ["minicpm_o_5_5_test_utils.h"],
    deps = [
        ":minicpm_o_5_5_cc_proto",
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//omni/any2any:any2any_test_utils",
        "@litert_lm//runtime/proto:any2any_metadata_cc_proto",
        "@litert_lm//runtime/proto:any2any_model_type_cc_proto",
        "@litert_lm//schema/core:litertlm_header_schema",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "minicpm_o_5_5_test",
    srcs = ["minicpm_o_5_5_test.cc"],
    deps = [
        ":frontend_stage",
        ":io_types",
        ":llm_stage",
        ":minicpm_o_5_5",
        ":minicpm_o_5_5_cc_proto",
        ":minicpm_o_5_5_factory",
        ":minicpm_o_5_5_model_config",
        ":minicpm_o_5_5_test_utils",
        ":text_stage",
        ":tts_stage",
        ":vision_stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_element_type",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_layout",
        "@litert_archive//litert/cc:litert_ranked_tensor_type",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni:omni_engine",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/any2any:any2any_input_fan_out_stage",
        "@litert_lm//omni/any2any:any2any_resources",
        "@litert_lm//omni/any2any:io_types",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_lm_runner",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:mock_litert_runner",
        "@litert_lm//omni/base:stage",
        "@litert_lm//runtime/executor:executor_settings_base",
        "@litert_lm//runtime/executor:llm_executor_io_types",
        "@litert_lm//runtime/proto:any2any_metadata_cc_proto",
        "@litert_lm//runtime/proto:any2any_model_type_cc_proto",
        "@litert_lm//runtime/proto:any2any_session_config_cc_proto",
        "@litert_lm//support/tokenizer",
        "@litert_lm//support/tokenizer:huggingface_tokenizer",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_test(
    name = "minicpm_o_5_5_runner_test",
    srcs = ["minicpm_o_5_5_runner_test.cc"],
    data = [":minicpm_o_5_5_runner"],
    deps = [
        ":minicpm_o_5_5",
        ":minicpm_o_5_5_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/strings",
        "@litert_lm//omni:omni_runner_lib",
        "@litert_lm//omni/testing:subprocess_test_utils",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/util:test_utils",
    ],
)
