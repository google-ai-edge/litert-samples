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
    name = "voxcpm_proto",
    srcs = ["voxcpm.proto"],
)

cc_proto_library(
    name = "voxcpm_cc_proto",
    deps = [":voxcpm_proto"],
)

py_proto_library(
    name = "voxcpm_py_proto",
    visibility = ["//models/openbmb/voxcpm:__subpackages__"],
    deps = [":voxcpm_proto"],
)

cc_library(
    name = "voxcpm_model_config",
    srcs = ["voxcpm_model_config.cc"],
    hdrs = ["voxcpm_model_config.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni/utils:tensor_utils",
    ],
)

cc_library(
    name = "io_types",
    hdrs = ["io_types.h"],
)

cc_library(
    name = "text_frontend_stage",
    srcs = ["text_frontend_stage.cc"],
    hdrs = ["text_frontend_stage.h"],
    deps = [
        ":io_types",
        ":voxcpm_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/utils:text_utils",
        "@litert_lm//omni/utils:token_embedder_utils",
        "@litert_lm//support/tokenizer",
    ],
)

cc_library(
    name = "latent_generator_stage",
    srcs = ["latent_generator_stage.cc"],
    hdrs = ["latent_generator_stage.h"],
    deps = [
        ":io_types",
        ":voxcpm_model_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_element_type",
        "@litert_archive//litert/cc:litert_layout",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_ranked_tensor_type",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/utils:diffusion_utils",
        "@litert_lm//omni/utils:tensor_utils",
    ],
)

cc_library(
    name = "audio_vae_decoder_stage",
    srcs = ["audio_vae_decoder_stage.cc"],
    hdrs = ["audio_vae_decoder_stage.h"],
    deps = [
        ":io_types",
        ":voxcpm_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/text2speech:vocoder",
        "@litert_lm//omni/utils:tensor_utils",
    ],
)

cc_library(
    name = "voxcpm_factory",
    srcs = ["voxcpm_factory.cc"],
    hdrs = ["voxcpm_factory.h"],
    deps = [
        ":audio_vae_decoder_stage",
        ":latent_generator_stage",
        ":text_frontend_stage",
        ":voxcpm_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/text2speech:stream_text_source",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/executor:executor_settings_base",
        "@litert_lm//runtime/proto:text2speech_metadata_cc_proto",
        "@litert_lm//support/tokenizer",
    ],
)

cc_library(
    name = "voxcpm",
    srcs = ["voxcpm.cc"],
    deps = [
        ":voxcpm_cc_proto",
        ":voxcpm_factory",
        ":voxcpm_model_config",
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
        "@litert_lm//omni/base:custom_model_utils",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/text2speech:stream_text_source",
        "@litert_lm//omni/text2speech:tts_session",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/proto:text2speech_metadata_cc_proto",
        "@litert_lm//runtime/proto:text2speech_model_type_cc_proto",
        "@litert_lm//runtime/proto:text2speech_session_config_cc_proto",
    ],
    alwayslink = 1,
)

omni_runner_binary(
    name = "voxcpm_runner",
    models = [":voxcpm"],
)

cc_library(
    name = "voxcpm_test_utils",
    testonly = 1,
    srcs = ["voxcpm_test_utils.cc"],
    hdrs = ["voxcpm_test_utils.h"],
    deps = [
        ":voxcpm_cc_proto",
        ":voxcpm_model_config",
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//omni/base:custom_model_utils",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/proto:text2speech_metadata_cc_proto",
        "@litert_lm//runtime/proto:text2speech_model_type_cc_proto",
        "@litert_lm//schema/core:litertlm_header_schema",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "text_frontend_stage_test",
    srcs = ["text_frontend_stage_test.cc"],
    deps = [
        ":io_types",
        ":text_frontend_stage",
        ":voxcpm_model_config",
        ":voxcpm_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:mock_litert_runner",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/tokenizer",
        "@litert_lm//support/tokenizer:huggingface_tokenizer",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "latent_generator_stage_test",
    srcs = ["latent_generator_stage_test.cc"],
    deps = [
        ":io_types",
        ":latent_generator_stage",
        ":voxcpm_model_config",
        ":voxcpm_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_layout",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:mock_litert_runner",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//omni/utils:diffusion_utils",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "audio_vae_decoder_stage_test",
    srcs = ["audio_vae_decoder_stage_test.cc"],
    deps = [
        ":audio_vae_decoder_stage",
        ":io_types",
        ":voxcpm_model_config",
        ":voxcpm_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:mock_litert_runner",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "voxcpm_test",
    srcs = ["voxcpm_test.cc"],
    deps = [
        ":voxcpm",
        ":voxcpm_cc_proto",
        ":voxcpm_factory",
        ":voxcpm_model_config",
        ":voxcpm_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni:omni_engine",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//omni/text2speech:stream_text_source",
        "@litert_lm//omni/text2speech:tts_session",
        "@litert_lm//runtime/executor:executor_settings_base",
        "@litert_lm//runtime/proto:text2speech_metadata_cc_proto",
        "@litert_lm//runtime/proto:text2speech_model_type_cc_proto",
        "@litert_lm//runtime/proto:text2speech_session_config_cc_proto",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "voxcpm_runner_test",
    srcs = ["voxcpm_runner_test.cc"],
    data = [":voxcpm_runner"],
    deps = [
        ":voxcpm",
        ":voxcpm_model_config",
        ":voxcpm_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/strings",
        "@litert_lm//omni:omni_runner_lib",
        "@litert_lm//omni/testing:subprocess_test_utils",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/util:test_utils",
    ],
)
