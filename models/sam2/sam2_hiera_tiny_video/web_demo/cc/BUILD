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
# ==============================================================================

# SAM 2 video as a LiteRT ModelChain over Tensor API models.
#
# Built in the litert-samples workspace, which provides @litert_archive and
# the SAM 2 Tensor API graph libraries (//models/sam2/...):
#   bazel build //models/sam2/sam2_hiera_tiny_video/web_demo/cc:sam2_chain_main

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_cc//cc:objc_library.bzl", "objc_library")
load(
    "@litert_archive//litert/build_common:special_rule.bzl",
    "litert_gpu_accelerator_prebuilts",
)

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "chain_graphs",
    srcs = ["chain_graphs.cc"],
    hdrs = ["chain_graphs.h"],
    deps = [
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/edgetam_video:edgetam_graph",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_config",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_graph",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_graph",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@litert_archive//tensor",
        "@litert_archive//tensor:arithmetic",
        "@litert_archive//tensor:buffer",
        "@litert_archive//tensor:datatypes",
        "@litert_archive//tensor/backends/tflite:arithmetic_tflite",
        "@litert_archive//tensor/backends/tflite:tflite_flatbuffer_conversion",
    ],
)

cc_library(
    name = "da2_graph",
    srcs = ["da2_graph.cc"],
    hdrs = ["da2_graph.h"],
    deps = [
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_graph",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@litert_archive//tensor",
        "@litert_archive//tensor:arithmetic",
        "@litert_archive//tensor:buffer",
        "@litert_archive//tensor:datatypes",
        "@litert_archive//tensor/backends/tflite:arithmetic_tflite",
        "@litert_archive//tensor/backends/tflite:tflite_flatbuffer_conversion",
    ],
)

cc_binary(
    name = "da2_main",
    srcs = ["da2_main.cc"],
    deps = [
        ":da2_graph",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_weights",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/status",
        "@litert_archive//tensor/backends/tflite:tflite_flatbuffer_conversion",
    ],
)

cc_library(
    name = "host_plan",
    srcs = ["host_plan.cc"],
    hdrs = ["host_plan.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert_archive//tensor/examples/gemma3:safetensor_loader",
        "@litert_archive//tensor/examples/utils:safetensors",
    ],
)

cc_library(
    name = "signature_stage",
    srcs = ["signature_stage.cc"],
    hdrs = ["signature_stage.h"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_archive//litert/cc:litert_tensor_buffer_types",
        "@litert_archive//tensor/runners:model_chain",
        "@litert_archive//tensor/runners/litert:litert_buffer",
    ],
)

cc_library(
    name = "sam2_pipeline",
    srcs = ["sam2_pipeline.cc"],
    hdrs = ["sam2_pipeline.h"],
    deps = [
        ":chain_graphs",
        ":host_plan",
        ":signature_stage",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//tensor/backends/tflite:tflite_flatbuffer_conversion",
        "@litert_archive//tensor/runners:model_chain",
        "@litert_archive//tensor/runners/litert:litert_buffer",
    ],
)

cc_binary(
    name = "sam2_chain_main",
    srcs = ["sam2_chain_main.cc"],
    data = litert_gpu_accelerator_prebuilts(),
    deps = [
        ":chain_graphs",
        ":host_plan",
        ":sam2_pipeline",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_weights",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_weights",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_options",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_archive//tensor/backends/tflite:tflite_flatbuffer_conversion",
    ],
)

cc_test(
    name = "host_plan_test",
    srcs = ["host_plan_test.cc"],
    args = ["--goldens=$(location //models/sam2/sam2_hiera_tiny_video/web_demo/cc/testdata:goldens.safetensors)"],
    data = [
        "//models/sam2/sam2_hiera_tiny_video/web_demo/cc/testdata:goldens.safetensors",
        "//models/sam2/sam2_hiera_tiny_video/web_demo/cc/testdata:sam2_host_consts.safetensors",
    ],
    deps = [
        ":host_plan",
        "@com_google_googletest//:gtest",
        "@litert_archive//tensor/examples/gemma3:safetensor_loader",
        "@litert_archive//tensor/examples/utils:safetensors",
    ],
)

cc_test(
    name = "chain_graphs_test",
    srcs = ["chain_graphs_test.cc"],
    deps = [
        ":chain_graphs",
        ":da2_graph",
        ":host_plan",
        ":sam2_pipeline",
        ":signature_stage",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_config",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_graph",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_graph",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_weights",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_options",
        "@litert_archive//tensor",
        "@litert_archive//tensor:buffer",
        "@litert_archive//tensor:datatypes",
        "@litert_archive//tensor/backends/tflite:tflite_flatbuffer_conversion",
        "@litert_archive//tensor/runners:model_chain",
        "@litert_archive//tensor/runners/litert:litert_buffer",
    ],
)

cc_library(
    name = "ml_drift_extra_ops",
    srcs = ["ml_drift_extra_ops.cc"],
    hdrs = ["ml_drift_extra_ops.h"],
    deps = [
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@flatbuffers",
        "@litert_archive//tensor",
        "@litert_archive//tensor:arithmetic_graph",
        "@litert_archive//tensor:datatypes",
        "@litert_archive//tensor/backends/ml_drift:arithmetic_ml_drift",
        "@litert_archive//tensor/backends/ml_drift:ml_drift_conversion",
        "@litert_archive//tensor/backends/ml_drift:ml_drift_helpers",
        "@litert_archive//tensor/internal:graph",
        "@litert_archive//tensor/internal:graph_traversal",
        "@litert_archive//tensor/utils:macros",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:kernel_info",
        "@ml_drift//ml_drift/common:operations",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common:shape",
        "@ml_drift//ml_drift/common:tensor",
        "@ml_drift//ml_drift/common:types",
        "@ml_drift//ml_drift/common/kernels:elementwise",
        "@ml_drift//ml_drift/common/task:compiler_options",
        "@ml_drift//ml_drift/common/task:gpu_operation",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/common/task:tuning_type",
        "@ml_drift//ml_drift/common/task:weights_conversion",
        "@ml_drift//ml_drift/common/task:weights_layout",
    ],
)

cc_library(
    name = "chain_graphs_mldrift",
    srcs = ["chain_graphs.cc"],
    hdrs = ["chain_graphs.h"],
    defines = ["SAM2_ENABLE_ML_DRIFT"],
    deps = [
        ":ml_drift_extra_ops",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/edgetam_video:edgetam_graph_mldrift",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_config",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_graph_mldrift",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_graph_mldrift",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@litert_archive//tensor",
        "@litert_archive//tensor:arithmetic",
        "@litert_archive//tensor:buffer",
        "@litert_archive//tensor:datatypes",
        "@litert_archive//tensor/backends/ml_drift:arithmetic_ml_drift",
        "@litert_archive//tensor/backends/tflite:arithmetic_tflite",
        "@litert_archive//tensor/backends/tflite:tflite_flatbuffer_conversion",
    ],
)

cc_library(
    name = "da2_graph_mldrift",
    srcs = ["da2_graph.cc"],
    hdrs = ["da2_graph.h"],
    defines = ["SAM2_ENABLE_ML_DRIFT"],
    deps = [
        ":ml_drift_extra_ops",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_graph_mldrift",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@flatbuffers",
        "@litert_archive//tensor",
        "@litert_archive//tensor:arithmetic",
        "@litert_archive//tensor:buffer",
        "@litert_archive//tensor:datatypes",
        "@litert_archive//tensor/backends/ml_drift:arithmetic_ml_drift",
        "@litert_archive//tensor/backends/tflite:arithmetic_tflite",
        "@litert_archive//tensor/backends/tflite:tflite_flatbuffer_conversion",
    ],
)

cc_test(
    name = "sam2_mldrift_test",
    srcs = ["sam2_mldrift_test.cc"],
    defines = ["SAM2_ENABLE_ML_DRIFT"],
    deps = [
        ":chain_graphs_mldrift",
        ":da2_graph_mldrift",
        ":ml_drift_extra_ops",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/edgetam_video:edgetam_graph_mldrift",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_config",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_graph_mldrift",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_graph_mldrift",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_weights_mldrift",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_googletest//:gtest",
        "@litert_archive//tensor",
        "@litert_archive//tensor:buffer",
        "@litert_archive//tensor:datatypes",
        "@litert_archive//tensor/backends/ml_drift:arithmetic_ml_drift",
        "@litert_archive//tensor/backends/ml_drift:ml_drift_conversion",
        "@litert_archive//tensor/backends/ml_drift:ml_drift_helpers",
        "@ml_drift//ml_drift/common:data_type",
        "@ml_drift//ml_drift/common:gpu_info",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:gpu_model_builder",
        "@ml_drift//ml_drift/common:model_hints",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common/task:tensor_desc",
        "@ml_drift//ml_drift/webgpu:preprocessor",
    ],
)

objc_library(
    name = "sam2_mldrift_metal_lib",
    srcs = ["sam2_mldrift_metal_main.mm"],
    defines = ["SAM2_ENABLE_ML_DRIFT"],
    target_compatible_with = select({
        "@platforms//os:macos": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":host_plan",
        ":ml_drift_extra_ops",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_config",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_graph_mldrift",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_weights_mldrift",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_graph_mldrift",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_weights_mldrift",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert_archive//tensor",
        "@litert_archive//tensor:buffer",
        "@litert_archive//tensor:datatypes",
        "@litert_archive//tensor/runners/ml_drift:compiled_ml_drift_model_runner",
        "@litert_archive//tensor/runners/ml_drift:ml_drift_metal_model_runner",
        "@ml_drift//ml_drift/common:gpu_model",
        "@ml_drift//ml_drift/common:precision",
        "@ml_drift//ml_drift/common/task:profiling_info",
        "@ml_drift//ml_drift/metal:metal_spatial_tensor",
    ],
)

cc_binary(
    name = "sam2_mldrift_main",
    target_compatible_with = select({
        "@platforms//os:macos": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [":sam2_mldrift_metal_lib"],
)

# Persistent real-time analysis server (stdin / stdout protocol, see the .cc).
cc_binary(
    name = "sam2_stream_main",
    srcs = ["sam2_stream_main.cc"],
    data = litert_gpu_accelerator_prebuilts(),
    deps = [
        ":chain_graphs",
        ":host_plan",
        ":sam2_pipeline",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image:sam2_weights",
        "//models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video:sam2v_weights",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_options",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@litert_archive//tensor/backends/tflite:tflite_flatbuffer_conversion",
    ],
)
