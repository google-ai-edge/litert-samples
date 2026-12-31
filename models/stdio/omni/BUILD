# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Keeps a model of LiteRT Omni loaded and answers requests for speech and
# pictures on stdin. See ../README.md.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//models/stdio/omni:omni_stdio.bzl", "omni_stdio_binary")

package(default_visibility = ["//visibility:public"])

exports_files(["windows.manifest"])

cc_library(
    name = "omni_stdio_lib",
    srcs = ["omni_stdio.cc"],
    hdrs = ["omni_stdio.h"],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/cleanup",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/synchronization",
        "@litert_lm//omni:omni_engine_header",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/any2any:any2any_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//omni/text2image:text2image_session",
        "@litert_lm//omni/text2speech:tts_session",
        "@litert_lm//runtime/proto:any2any_session_config_cc_proto",
        "@litert_lm//runtime/proto:speech2text_session_config_cc_proto",
        "@litert_lm//runtime/proto:text2image_session_config_cc_proto",
        "@litert_lm//runtime/proto:text2speech_session_config_cc_proto",
        "@nlohmann_json//:json",
        "@stb//:stb_image_write",
    ] + select({
        "@platforms//os:macos": ["@miniaudio//:miniaudio_objc"],
        "//conditions:default": ["@miniaudio"],
    }),
)

cc_test(
    name = "omni_stdio_test",
    srcs = ["omni_stdio_test.cc"],
    deps = [
        ":omni_stdio_lib",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_options",
        "@litert_lm//omni:omni_engine_header",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni:omni_session",
        "@litert_lm//omni/base:io_types",
        "@litert_lm//omni/text2image:text2image_session",
        "@litert_lm//runtime/components:model_resources",
        "@litert_lm//runtime/proto:any2any_session_config_cc_proto",
        "@litert_lm//runtime/proto:text2image_metadata_cc_proto",
        "@litert_lm//runtime/proto:text2speech_session_config_cc_proto",
        "@nlohmann_json//:json",
    ],
)

cc_library(
    name = "omni_stdio_main",
    srcs = ["omni_stdio_main.cc"],
    deps = [
        ":omni_stdio_lib",
        "@com_google_absl//absl/base:log_severity",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:globals",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@litert_lm//omni:omni_engine_header",
        "@litert_lm//omni:omni_registry",
        "@litert_lm//omni/base:model_utils",
        "@litert_lm//runtime/executor:default_gpu_accelerator",
    ],
    alwayslink = 1,
)

# An example with one model. `models` can have models of LiteRT-LM, such as this
# one, and models of this repo, such as `//models/<family>/<model>/runner:<name>`.
omni_stdio_binary(
    name = "omni_stdio",
    models = ["@litert_lm//omni/speech2text:whisper"],
)
