# Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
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

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "edgetam_graph",
    srcs = ["edgetam_graph.cc"],
    hdrs = ["edgetam_graph.h"],
    deps = [
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_config",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_graph",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_graph",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@litert_archive//tensor",
        "@litert_archive//tensor:arithmetic",
        "@litert_archive//tensor:buffer",
        "@litert_archive//tensor:datatypes",
        "@litert_archive//tensor/backends/tflite:arithmetic_tflite",
    ],
)

cc_library(
    name = "edgetam_graph_mldrift",
    srcs = ["edgetam_graph.cc"],
    hdrs = ["edgetam_graph.h"],
    defines = ["SAM2_ENABLE_ML_DRIFT"],
    deps = [
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_config",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_graph_mldrift",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_graph_mldrift",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@litert_archive//tensor",
        "@litert_archive//tensor:arithmetic",
        "@litert_archive//tensor:buffer",
        "@litert_archive//tensor:datatypes",
        "@litert_archive//tensor/backends/ml_drift:arithmetic_ml_drift",
        "@litert_archive//tensor/backends/tflite:arithmetic_tflite",
    ],
)

cc_binary(
    name = "edgetam_parity_main",
    srcs = ["edgetam_parity_main.cc"],
    deps = [
        ":edgetam_graph",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_graph",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_weights",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_graph",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@litert_archive//litert/cc:litert_common",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_options",
        "@litert_archive//tensor",
        "@litert_archive//tensor/backends/tflite:tflite_flatbuffer_conversion",
        "@litert_archive//tensor/runners/litert:litert_dynamic_runner",
    ],
)
