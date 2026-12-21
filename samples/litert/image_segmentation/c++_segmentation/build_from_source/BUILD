load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

# Copyright 2025 Google LLC.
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
load(
    "@litert_archive//litert/build_common:special_rule.bzl",
    "gl_native_deps",
    "gles_deps",
    "gles_linkopts",
    "litert_android_linkopts",
)

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = ["//visibility:public"],
)

filegroup(
    name = "shader_files",
    srcs = [
        "shaders/deinterleave_masks.glsl",
        "shaders/mask_blend_compute.glsl",
        "shaders/passthrough_shader.vert",
        "shaders/preprocess_compute.glsl",
        "shaders/resize_compute.glsl",
    ],
)

filegroup(
    name = "test_images",
    srcs = [
        "test_images/image.jpeg",
    ],
)

filegroup(
    name = "model_files",
    srcs = [
        "models/selfie_multiclass_256x256.tflite",
        "models/selfie_multiclass_256x256_SM8750.tflite",
        "models/selfie_multiclass_256x256_Tensor_G5.tflite",
        "models/selfie_multiclass_256x256_Tensor_G6.tflite",
    ],
)

cc_binary(
    name = "cpp_segmentation_cpu",
    srcs = [
        "main_cpu.cc",
    ],
    copts = [
        "-I.",
    ],
    data = [
        ":model_files",
        ":shader_files",
        ":test_images",
        "@litert_archive//litert/c:litert_runtime_c_api_shared_lib",  # buildcleaner: keep
    ],
    linkopts = litert_android_linkopts() + gles_linkopts(),
    deps = [
        ":image_processor",
        ":image_utils",
        ":timing_utils",
        "@litert_archive//litert/c:litert_common",
        "@litert_archive//litert/cc:litert_common",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_model",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ] + gles_deps() + gl_native_deps(),
)

# CPU-only segmentation target with no OpenGL/EGL dependency.
# Intended for platforms where GLES compute shaders are unavailable (e.g. Windows).
cc_binary(
    name = "cpp_segmentation_cpu_no_gl",
    srcs = [
        "main_cpu_no_gl.cc",
    ],
    copts = [
        "-I.",
    ],
    data = [
        ":model_files",
        ":test_images",
    ],
    deps = [
        ":image_utils",
        ":timing_utils",
        "@litert_archive//litert/c:litert_common",
        "@litert_archive//litert/cc:litert_common",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_model",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

# Intel NPU segmentation target with no OpenGL/EGL dependency.
# Intended for Windows desktop with Intel NPU via OpenVINO.
cc_binary(
    name = "cpp_segmentation_npu_intel",
    srcs = [
        "main_npu_no_gl.cc",
    ],
    copts = [
        "-I.",
    ],
    data = [
        ":model_files",
        ":test_images",
        "@litert_archive//litert/vendors/intel_openvino/compiler:LiteRtCompilerPlugin",
        "@litert_archive//litert/vendors/intel_openvino/dispatch:LiteRtDispatch",
        "@intel_openvino//:openvino/runtime/bin/intel64/Release/openvino.dll",
        "@intel_openvino//:openvino/runtime/bin/intel64/Release/openvino_tensorflow_lite_frontend.dll",
        "@intel_openvino//:openvino/runtime/bin/intel64/Release/openvino_intel_npu_plugin.dll",
        "@intel_openvino//:openvino/runtime/bin/intel64/Release/openvino_intel_npu_compiler.dll",
        "@intel_openvino//:openvino/runtime/bin/intel64/Release/openvino_auto_plugin.dll",
        "@intel_openvino//:openvino/runtime/3rdparty/tbb/bin/tbb12.dll",
    ],
    deps = [
        ":image_utils",
        ":timing_utils",
        "@litert_archive//litert/c:litert_common",
        "@litert_archive//litert/cc:litert_common",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_model",
        "@litert_archive//litert/cc:litert_options",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ],
)

cc_binary(
    name = "cpp_segmentation_gpu",
    srcs = [
        "main_gpu.cc",
    ],
    copts = [
        "-I.",
    ],
    data = [
        ":model_files",
        ":shader_files",
        ":test_images",
        "@litert_archive//litert/c:litert_runtime_c_api_shared_lib",  # buildcleaner: keep
        "@litert_prebuilts//:android_arm64/libLiteRtClGlAccelerator.so",  # copybara:comment
        # copybara:uncomment "//litert/runtime/accelerators/gpu:ml_drift_cl_accelerator_so",
    ],
    linkopts = litert_android_linkopts() + gles_linkopts(),
    deps = [
        ":image_processor",
        ":image_utils",
        ":timing_utils",
        "@litert_archive//litert/c:litert_tensor_buffer_types",
        "@litert_archive//litert/cc:litert_common",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_event",
        "@litert_archive//litert/cc:litert_expected",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_model",
        "@litert_archive//litert/cc:litert_options",
        "@litert_archive//litert/cc:litert_ranked_tensor_type",
        "@litert_archive//litert/cc:litert_tensor_buffer",
        "@litert_archive//litert/cc:litert_tensor_buffer_requirements",
        "@litert_archive//litert/cc:litert_tensor_buffer_types",
        "@litert_archive//litert/cc/options:litert_gpu_options",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ] + gles_deps() + gl_native_deps(),
)

cc_binary(
    name = "cpp_segmentation_npu",
    srcs = [
        "main_npu.cc",
    ],
    copts = [
        "-I.",
    ],
    data = [
        ":model_files",
        ":shader_files",
        ":test_images",
        "@litert_archive//litert/c:litert_runtime_c_api_shared_lib",  # buildcleaner: keep
        "@litert_archive//litert/vendors/qualcomm/compiler:libLiteRtCompilerPlugin_Qualcomm.so",
        "@litert_archive//litert/vendors/qualcomm/dispatch:dispatch_api_so",
        "@qairt//:lib/aarch64-android/libQnnHtp.so",
        "@qairt//:lib/aarch64-android/libQnnHtpPrepare.so",
        "@qairt//:lib/aarch64-android/libQnnHtpV75Stub.so",
        "@qairt//:lib/aarch64-android/libQnnHtpV79Stub.so",
        "@qairt//:lib/aarch64-android/libQnnSystem.so",
        "@qairt//:lib/hexagon-v75/unsigned/libQnnHtpV75Skel.so",
        "@qairt//:lib/hexagon-v79/unsigned/libQnnHtpV79Skel.so",
    ],
    linkopts = gles_linkopts(),
    deps = [
        ":image_processor",
        ":image_utils",
        ":timing_utils",
        "@litert_archive//litert/cc:litert_common",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_model",
        "@litert_archive//litert/cc:litert_options",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ] + gles_deps() + gl_native_deps(),
)

cc_binary(
    name = "cpp_segmentation_npu_google_tensor",
    srcs = [
        "main_npu.cc",
    ],
    copts = [
        "-I.",
    ],
    data = [
        ":model_files",
        ":shader_files",
        ":test_images",
        "@litert_archive//litert/c:litert_runtime_c_api_shared_lib",  # buildcleaner: keep
        "@litert_archive//litert/vendors/google_tensor/compiler:libLiteRtCompilerPlugin_google_tensor.so",
        "@litert_archive//litert/vendors/google_tensor/dispatch:dispatch_api_so",
    ],
    linkopts = gles_linkopts(),
    deps = [
        ":image_processor",
        ":image_utils",
        ":timing_utils",
        "@litert_archive//litert/cc:litert_common",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_model",
        "@litert_archive//litert/cc:litert_options",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ] + gles_deps() + gl_native_deps(),
)

# Samsung Exynos NPU target.
# The ONE API runtime (libEden_nn.so etc.) is a system lib on Samsung Exynos
# devices (e.g. Exynos 2600 in Galaxy S26); nothing extra to download or link.
cc_binary(
    name = "cpp_segmentation_npu_samsung",
    srcs = [
        "main_npu.cc",
    ],
    copts = [
        "-I.",
    ],
    data = [
        ":model_files",
        ":shader_files",
        ":test_images",
        "@litert_archive//litert/c:litert_runtime_c_api_shared_lib",  # buildcleaner: keep
        "@litert_archive//litert/vendors/samsung/dispatch:dispatch_api_so",  # libLiteRtDispatch_Samsung.so
        "@litert_archive//litert/vendors/samsung/compiler:libLiteRtCompilerPlugin_Samsung.so",
    ],
    linkopts = gles_linkopts(),
    deps = [
        ":image_processor",
        ":image_utils",
        ":timing_utils",
        "@litert_archive//litert/cc:litert_common",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_model",
        "@litert_archive//litert/cc:litert_options",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ] + gles_deps() + gl_native_deps(),
)

# MediaTek NPU target — does NOT depend on the Qualcomm QAIRT SDK.
# The NeuroPilot runtime (libneuronusdk_adapter.mtk.so etc.) is a system lib
# in /system_ext/lib64/ on MediaTek devices; nothing to download or link against.
cc_binary(
    name = "cpp_segmentation_npu_mtk",
    srcs = [
        "main_npu.cc",
    ],
    copts = [
        "-I.",
    ],
    data = [
        ":model_files",
        ":shader_files",
        ":test_images",
        "@litert_archive//litert/c:litert_runtime_c_api_shared_lib",  # buildcleaner: keep
        "@litert_archive//litert/vendors/mediatek/dispatch:dispatch_api_so",  # libLiteRtDispatch_MediaTek.so (version-matched with compiler plugin)
        "@litert_archive//litert/vendors/mediatek/compiler:compiler_plugin_so",  # libLiteRtCompilerPlugin_MediaTek.so
    ],
    linkopts = gles_linkopts(),
    deps = [
        ":image_processor",
        ":image_utils",
        ":timing_utils",
        "@litert_archive//litert/cc:litert_common",
        "@litert_archive//litert/cc:litert_compiled_model",
        "@litert_archive//litert/cc:litert_environment",
        "@litert_archive//litert/cc:litert_macros",
        "@litert_archive//litert/cc:litert_model",
        "@litert_archive//litert/cc:litert_options",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
    ] + gles_deps() + gl_native_deps(),
)



cc_library(
    name = "image_utils",
    srcs = ["image_utils.cc"],
    hdrs = ["image_utils.h"],
    deps = [
        "@stblib//:stb_image_hdrs",
    ],
)

cc_library(
    name = "image_processor",
    srcs = ["image_processor.cc"],
    hdrs = ["image_processor.h"],
    linkopts = gles_linkopts(),
    deps = [
        ":image_utils",
        "@com_google_absl//absl/log:absl_check",
    ] + gles_deps(),
)

cc_library(
    name = "timing_utils",
    srcs = ["timing_utils.cc"],
    hdrs = ["timing_utils.h"],
    deps = [
        "@com_google_absl//absl/time",
    ],
)
