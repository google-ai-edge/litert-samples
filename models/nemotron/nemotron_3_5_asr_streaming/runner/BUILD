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
    name = "nemotron_3_5_asr_streaming_proto",
    srcs = ["nemotron_3_5_asr_streaming.proto"],
)

cc_proto_library(
    name = "nemotron_3_5_asr_streaming_cc_proto",
    deps = [":nemotron_3_5_asr_streaming_proto"],
)

py_proto_library(
    name = "nemotron_3_5_asr_streaming_py_proto",
    visibility = ["//models/nemotron/nemotron_3_5_asr_streaming:__subpackages__"],
    deps = [":nemotron_3_5_asr_streaming_proto"],
)

cc_library(
    name = "nemotron_3_5_asr_streaming_model_config",
    srcs = ["nemotron_3_5_asr_streaming_model_config.cc"],
    hdrs = ["nemotron_3_5_asr_streaming_model_config.h"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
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
    name = "streaming_mel_frontend_stage",
    srcs = ["streaming_mel_frontend_stage.cc"],
    hdrs = ["streaming_mel_frontend_stage.h"],
    deps = [
        ":io_types",
        ":nemotron_3_5_asr_streaming_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/speech2text:audio_input_source_drainer",
        "@litert_lm//omni/utils:audio_utils",
        "@litert_lm//support/preprocessor:audio_preprocessor_miniaudio",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:io_types",
    ],
)

cc_test(
    name = "streaming_mel_frontend_stage_test",
    srcs = ["streaming_mel_frontend_stage_test.cc"],
    deps = [
        ":io_types",
        ":nemotron_3_5_asr_streaming_model_config",
        ":streaming_mel_frontend_stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_library(
    name = "streaming_conformer_stage",
    srcs = ["streaming_conformer_stage.cc"],
    hdrs = ["streaming_conformer_stage.h"],
    deps = [
        ":io_types",
        ":nemotron_3_5_asr_streaming_model_config",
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
    name = "streaming_conformer_stage_test",
    srcs = ["streaming_conformer_stage_test.cc"],
    deps = [
        ":io_types",
        ":nemotron_3_5_asr_streaming_model_config",
        ":nemotron_3_5_asr_streaming_test_utils",
        ":streaming_conformer_stage",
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
        "@litert_lm//omni/base:litert_runner",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "rnnt_decoder_stage",
    srcs = ["rnnt_decoder_stage.cc"],
    hdrs = ["rnnt_decoder_stage.h"],
    deps = [
        ":io_types",
        ":nemotron_3_5_asr_streaming_model_config",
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
    name = "rnnt_decoder_stage_test",
    srcs = ["rnnt_decoder_stage_test.cc"],
    deps = [
        ":io_types",
        ":nemotron_3_5_asr_streaming_model_config",
        ":nemotron_3_5_asr_streaming_test_utils",
        ":rnnt_decoder_stage",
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
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//support/util:convert_tensor_buffer",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "streaming_detokenizer_stage",
    srcs = ["streaming_detokenizer_stage.cc"],
    hdrs = ["streaming_detokenizer_stage.h"],
    deps = [
        ":io_types",
        ":nemotron_3_5_asr_streaming_model_config",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:stage",
        "@litert_lm//omni/utils:text_utils",
        "@litert_lm//support/tokenizer",
    ],
)

cc_test(
    name = "streaming_detokenizer_stage_test",
    srcs = ["streaming_detokenizer_stage_test.cc"],
    deps = [
        ":io_types",
        ":nemotron_3_5_asr_streaming_model_config",
        ":nemotron_3_5_asr_streaming_test_utils",
        ":streaming_detokenizer_stage",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/strings",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:stage",
        "@litert_lm//support/tokenizer:huggingface_tokenizer",
        "@litert_lm//support/util:test_utils",
    ],
)

cc_library(
    name = "nemotron_3_5_asr_streaming_factory",
    srcs = ["nemotron_3_5_asr_streaming_factory.cc"],
    hdrs = ["nemotron_3_5_asr_streaming_factory.h"],
    deps = [
        ":nemotron_3_5_asr_streaming_cc_proto",
        ":nemotron_3_5_asr_streaming_model_config",
        ":rnnt_decoder_stage",
        ":streaming_conformer_stage",
        ":streaming_detokenizer_stage",
        ":streaming_mel_frontend_stage",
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
    name = "nemotron_3_5_asr_streaming",
    srcs = ["nemotron_3_5_asr_streaming.cc"],
    deps = [
        ":nemotron_3_5_asr_streaming_factory",
        ":nemotron_3_5_asr_streaming_model_config",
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
        "@litert_lm//runtime/proto:speech2text_session_config_cc_proto",
        "@litert_lm//support/tokenizer",
    ],
    alwayslink = 1,
)

omni_runner_binary(
    name = "nemotron_3_5_asr_streaming_runner",
    models = [":nemotron_3_5_asr_streaming"],
)

cc_library(
    name = "nemotron_3_5_asr_streaming_test_utils",
    testonly = 1,
    srcs = ["nemotron_3_5_asr_streaming_test_utils.cc"],
    hdrs = ["nemotron_3_5_asr_streaming_test_utils.h"],
    deps = [
        ":nemotron_3_5_asr_streaming_cc_proto",
        ":nemotron_3_5_asr_streaming_model_config",
        "@com_google_protobuf//:any_cc_proto",
        "@com_google_googletest//:gtest",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/proto:speech2text_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_model_type_cc_proto",
        "@litert_lm//schema/core:litertlm_header_schema",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "nemotron_3_5_asr_streaming_test",
    srcs = ["nemotron_3_5_asr_streaming_test.cc"],
    deps = [
        ":nemotron_3_5_asr_streaming",
        ":nemotron_3_5_asr_streaming_cc_proto",
        ":nemotron_3_5_asr_streaming_model_config",
        ":nemotron_3_5_asr_streaming_test_utils",
        "@com_google_googletest//:gtest_main",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@litert_lm//omni:omni_engine",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/testing:test_bundle_utils",
        "@litert_lm//runtime/proto:llm_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_metadata_cc_proto",
        "@litert_lm//runtime/proto:speech2text_model_type_cc_proto",
        "@litert_lm//runtime/proto:speech2text_session_config_cc_proto",
        "@litert_lm//support/util:test_utils",
        "@litert_archive//tflite/schema:schema_fbs",
    ],
)

cc_test(
    name = "nemotron_3_5_asr_streaming_runner_test",
    srcs = ["nemotron_3_5_asr_streaming_runner_test.cc"],
    data = [
        ":nemotron_3_5_asr_streaming_runner",
    ],
    deps = [
        ":nemotron_3_5_asr_streaming",
        ":nemotron_3_5_asr_streaming_test_utils",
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
