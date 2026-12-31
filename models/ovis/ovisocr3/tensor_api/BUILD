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


load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

package(default_visibility = ["//visibility:public"])

SRCS = [
    "decoder.cc",
    "decoder.h",
    "ovisocr3_main.cc",
    "preprocess.cc",
    "preprocess.h",
    "vision_graph.cc",
    "vision_graph.h",
    "vision_weights.cc",
    "vision_weights.h",
]

DEPS = [
    "@com_google_absl//absl/container:flat_hash_map",
    "@com_google_absl//absl/crc:crc32c",
    "@com_google_absl//absl/flags:flag",
    "@com_google_absl//absl/flags:parse",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings",
    "@com_google_absl//absl/types:span",
    "@litert_archive//tensor",
    "@litert_archive//tensor:arithmetic",
    "@litert_archive//tensor:buffer",
    "@litert_archive//tensor:datatypes",
    "@litert_archive//tensor/backends/xnnpack:arithmetic",
    "@litert_archive//tensor/examples/ops/transformer:transformer_ops",
    "@litert_archive//tensor/examples/ops/transformer:transformer_ops_xnnpack",
    "@litert_archive//tensor/examples/utils:safetensor_loader",
    "@litert_archive//tensor/examples/utils:tensor_mapping",
    "@litert_archive//tensor/models/common:decoder_forward_pass",
    "@litert_archive//tensor/models/common:hf_config",
    "@litert_archive//tensor/models/common:xnnpack_runtime_backend",
    "@litert_archive//tensor/models/qwen3_5:qwen3_5_config",
    "@litert_archive//tensor/models/qwen3_5:qwen3_5_forward_pass",
    "@litert_archive//tensor/models/qwen3_5:qwen3_5_weights",
    "@litert_archive//tensor/runners/xnnpack:runner",
    "@litert_archive//tensor/utils:macros",
    "@stblib//:stb_image_hdrs",
    "@tokenizers_cpp//:huggingface_tokenizer",
]

# Abseil strips flag names on Android by default. Keep them so that the
# command-line flags below can be parsed there.
FLAG_COPTS = ["-DABSL_FLAGS_STRIP_NAMES=0"]

cc_binary(
    name = "ovisocr3_main",
    srcs = SRCS,
    copts = FLAG_COPTS,
    deps = DEPS,
)

cc_binary(
    name = "ovisocr3_gpu",
    srcs = SRCS,
    copts = FLAG_COPTS,
    local_defines = ["OVIS_GPU"],
    tags = ["manual"],
    deps = DEPS + [
        "@litert_archive//tensor/backends/ml_drift:arithmetic_ml_drift",
        "@litert_archive//tensor/examples/ops/transformer:transformer_ops_ml_drift",
        "@litert_archive//tensor/models/common:ml_drift_runtime_backend",
        "@litert_archive//tensor/models/qwen3_5:qwen3_5_ops_ml_drift",
    ] + select({
        "@platforms//os:macos": [
            "@litert_archive//tensor/runners/ml_drift:compiled_ml_drift_metal_model_runner",
        ],
        "//conditions:default": [
            "@litert_archive//tensor/runners/ml_drift:compiled_ml_drift_model_runner",
            "@litert_archive//tensor/runners/ml_drift:ml_drift_cl_model_runner",
        ],
    }),
)
