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
    name = "voxtral_mini_4b_realtime_proto",
    srcs = ["voxtral_mini_4b_realtime.proto"],
)

cc_proto_library(
    name = "voxtral_mini_4b_realtime_cc_proto",
    deps = [":voxtral_mini_4b_realtime_proto"],
)

py_proto_library(
    name = "voxtral_mini_4b_realtime_py_proto",
    visibility = ["//models/voxtral/voxtral_mini_4b_realtime:__subpackages__"],
    deps = [":voxtral_mini_4b_realtime_proto"],
)

cc_library(
    name = "voxtral_mini_4b_realtime_model_config",
    srcs = ["voxtral_mini_4b_realtime_model_config.cc"],
    hdrs = ["voxtral_mini_4b_realtime_model_config.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni/utils:tensor_utils",
    ],
)

cc_library(
    name = "io_types",
    hdrs = ["io_types.h"],
)

cc_library(
    name = "streaming_mel_stage",
    srcs = ["streaming_mel_stage.cc"],
    hdrs = ["streaming_mel_stage.h"],
    deps = [
        ":io_types",
        ":voxtral_mini_4b_realtime_model_config",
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
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/speech2text:audio_input_source_drainer",
        "@litert_lm//omni/utils:audio_utils",
        "@litert_lm//support/preprocessor:audio_preprocessor",
        "@litert_lm//support/preprocessor:audio_preprocessor_miniaudio",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:io_types",
    ],
)

cc_library(
    name = "causal_audio_encoder_stage",
    srcs = ["causal_audio_encoder_stage.cc"],
    hdrs = ["causal_audio_encoder_stage.h"],
    deps = [
        ":io_types",
        ":voxtral_mini_4b_realtime_model_config",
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
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_element_type",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/utils:tensor_utils",
    ],
)

cc_library(
    name = "delayed_streams_decoder_stage",
    srcs = ["delayed_streams_decoder_stage.cc"],
    hdrs = ["delayed_streams_decoder_stage.h"],
    deps = [
        ":io_types",
        ":voxtral_mini_4b_realtime_model_config",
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
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_element_type",
        "@litert_archive//litert/cc:litert_layout",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_ranked_tensor_type",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/any2any:any2any_sampler",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_lm_runner",
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/utils:streaming_word_boundary_emitter",
        "@litert_lm//omni/utils:tensor_utils",
        "@litert_lm//omni/utils:token_embedder_utils",
        "@litert_lm//runtime/executor:llm_executor_io_types",
        "@litert_lm//support/tokenizer",
        "@litert_lm//support/tokenizer:buffered_streaming_detokenizer",
        "@litert_lm//support/util:convert_tensor_buffer",
    ],
)

cc_library(
    name = "voxtral_mini_4b_realtime_factory",
    srcs = ["voxtral_mini_4b_realtime_factory.cc"],
    hdrs = ["voxtral_mini_4b_realtime_factory.h"],
    deps = [
        ":causal_audio_encoder_stage",
        ":delayed_streams_decoder_stage",
        ":streaming_mel_stage",
        ":voxtral_mini_4b_realtime_cc_proto",
        ":voxtral_mini_4b_realtime_model_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/any2any:any2any_resources",
        "@litert_lm//omni/base:custom_model_utils",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:litert_lm_runner",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/executor:executor_settings_base",
        "@litert_lm//runtime/proto:any2any_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_model_type_cc_proto",
        "@litert_lm//support/tokenizer",
    ],
)

cc_library(
    name = "voxtral_mini_4b_realtime",
    srcs = ["voxtral_mini_4b_realtime.cc"],
    deps = [
        ":voxtral_mini_4b_realtime_cc_proto",
        ":voxtral_mini_4b_realtime_factory",
        ":voxtral_mini_4b_realtime_model_config",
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
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni:leased_session",
        "@litert_lm//omni:omni_engine_header",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:custom_model_utils",
        "@litert_lm//omni/base:model_resources",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/base:stage",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/proto:speech2text_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_model_type_cc_proto",
        "@litert_lm//runtime/proto:speech2text_session_config_cc_proto",
    ],
    alwayslink = 1,
)

omni_runner_binary(
    name = "voxtral_mini_4b_realtime_runner",
    models = [":voxtral_mini_4b_realtime"],
)

cc_library(
    name = "voxtral_mini_4b_realtime_test_utils",
    testonly = 1,
    srcs = ["voxtral_mini_4b_realtime_test_utils.cc"],
    hdrs = ["voxtral_mini_4b_realtime_test_utils.h"],
    deps = [
        ":voxtral_mini_4b_realtime_cc_proto",
        ":voxtral_mini_4b_realtime_model_config",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_lm//omni/any2any:any2any_test_utils",
        "@litert_lm//omni/base:custom_model_utils",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/proto:speech2text_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_model_type_cc_proto",
        "@litert_lm//schema/core:litertlm_header_schema",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "streaming_mel_stage_test",
    srcs = ["streaming_mel_stage_test.cc"],
    deps = [
        ":io_types",
        ":streaming_mel_stage",
        ":voxtral_mini_4b_realtime_model_config",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_test(
    name = "causal_audio_encoder_stage_test",
    srcs = ["causal_audio_encoder_stage_test.cc"],
    deps = [
        ":causal_audio_encoder_stage",
        ":io_types",
        ":voxtral_mini_4b_realtime_model_config",
        ":voxtral_mini_4b_realtime_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "delayed_streams_decoder_stage_test",
    srcs = ["delayed_streams_decoder_stage_test.cc"],
    deps = [
        ":delayed_streams_decoder_stage",
        ":io_types",
        ":voxtral_mini_4b_realtime_model_config",
        ":voxtral_mini_4b_realtime_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:mock_litert_lm_runner",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/executor:llm_executor_io_types",
        "@litert_lm//support/tokenizer",
        "@litert_lm//support/tokenizer:huggingface_tokenizer",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_test(
    name = "voxtral_mini_4b_realtime_test",
    srcs = ["voxtral_mini_4b_realtime_test.cc"],
    deps = [
        ":voxtral_mini_4b_realtime",
        ":voxtral_mini_4b_realtime_cc_proto",
        ":voxtral_mini_4b_realtime_factory",
        ":voxtral_mini_4b_realtime_model_config",
        ":voxtral_mini_4b_realtime_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_lm//omni:omni_engine",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/proto:speech2text_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_model_type_cc_proto",
        "@litert_lm//runtime/proto:speech2text_session_config_cc_proto",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_test(
    name = "voxtral_mini_4b_realtime_runner_test",
    srcs = ["voxtral_mini_4b_realtime_runner_test.cc"],
    data = [
        ":voxtral_mini_4b_realtime_runner",
    ],
    deps = [
        ":voxtral_mini_4b_realtime",
        ":voxtral_mini_4b_realtime_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@litert_lm//omni:omni_runner_lib",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/testing:subprocess_test_utils",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/util:test_utils",
    ],
)
