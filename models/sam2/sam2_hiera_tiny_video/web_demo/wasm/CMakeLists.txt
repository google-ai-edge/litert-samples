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

# wasm build of the SAM 2 ModelChain pipeline (emscripten, JSPI).
#
# Compiles, from the same sources as the native Bazel build:
#   - the LiteRT Tensor API (graph building + .tflite serialization)
#   - the SAM 2 Tensor API graphs (litert-samples)
#   - LiteRT's ModelChain (tensor/runners/model_chain.cc) and C++ API headers
#   - this project's pipeline (../cc)
# against litert_js_runtime.cc, a LiteRT runtime that executes on WebGPU
# through LiteRT.js. Configure through build.sh.

cmake_minimum_required(VERSION 3.22)
project(sam2_chain_wasm CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

foreach(v LITERT_ROOT SAMPLES_ROOT ABSL_ROOT FLATBUFFERS_ROOT GEN_DIR)
  if(NOT DEFINED ${v})
    message(FATAL_ERROR "${v} must be set (see build.sh)")
  endif()
endforeach()
set(CC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../cc)

set(ABSL_PROPAGATE_CXX_STD ON)
# Keep local paths out of __FILE__ strings in the checked-in wasm.
foreach(dir LITERT_ROOT ABSL_ROOT FLATBUFFERS_ROOT MLDRIFT_ROOT GEN_DIR SAMPLES_ROOT EMSCRIPTEN_ROOT_PATH)
  if(${dir})
    get_filename_component(name ${${dir}} NAME)
    add_compile_options(-ffile-prefix-map=${${dir}}=${name})
  endif()
endforeach()

set(ABSL_BUILD_TESTING OFF)
add_subdirectory(${ABSL_ROOT} absl EXCLUDE_FROM_ALL)

set(SAM2 ${SAMPLES_ROOT}/models/sam2/sam2_hiera_tiny_video/tensor_api)
add_executable(sam2_chain
  # LiteRT Tensor API
  ${LITERT_ROOT}/tensor/tensor.cc
  ${LITERT_ROOT}/tensor/buffer.cc
  ${LITERT_ROOT}/tensor/internal/graph.cc
  ${LITERT_ROOT}/tensor/internal/graph_probe.cc
  ${LITERT_ROOT}/tensor/internal/graph_traversal.cc
  ${LITERT_ROOT}/tensor/internal/shape.cc
  ${LITERT_ROOT}/tensor/backends/tflite/arithmetic_tflite.cc
  ${GEN_DIR}/tflite_flatbuffer_conversion.cc
  ${LITERT_ROOT}/tensor/examples/gemma3/safetensor_loader.cc
  ${LITERT_ROOT}/tensor/examples/utils/safetensor_loader.cc
  ${LITERT_ROOT}/tensor/examples/utils/safetensors.cc
  ${LITERT_ROOT}/tensor/examples/utils/minijson.cc
  ${LITERT_ROOT}/tensor/utils/mapped_file.cc
  ${LITERT_ROOT}/tensor/utils/parallel.cc
  ${LITERT_ROOT}/tensor/utils/anonymous_memory.cc
  # LiteRT ModelChain + the two LiteRT C sources the C++ API calls directly
  ${LITERT_ROOT}/tensor/runners/model_chain.cc
  ${LITERT_ROOT}/litert/c/internal/litert_logging.cc
  ${LITERT_ROOT}/litert/c/litert_layout.cc
  # SAM 2 Tensor API graphs
  ${SAM2}/sam2_image/sam2_graph.cc
  ${SAM2}/sam2_image/sam2_weights.cc
  ${SAM2}/sam2_video/sam2v_graph.cc
  ${SAM2}/sam2_video/sam2v_weights.cc
  ${SAM2}/edgetam_video/edgetam_graph.cc
  # Pipeline
  ${CC_DIR}/chain_graphs.cc
  ${CC_DIR}/host_plan.cc
  ${CC_DIR}/signature_stage.cc
  ${CC_DIR}/sam2_pipeline.cc
  # Browser runtime + JS API
  litert_js_runtime.cc
  sam2_wasm.cc
)

# No pthreads in the wasm builds: ParallelFor runs inline.
target_compile_definitions(sam2_chain PRIVATE LITERT_TENSOR_NO_PTHREADPOOL)
target_include_directories(sam2_chain PRIVATE
  ${GEN_DIR}              # runtime_stubs.inc, tflite/schema/mutable/schema_generated.h
  ${LITERT_ROOT}
  ${SAMPLES_ROOT}
  ${CC_DIR}
  ${FLATBUFFERS_ROOT}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_options(sam2_chain PRIVATE -O2 -w -fwasm-exceptions)

target_link_libraries(sam2_chain PRIVATE
  absl::btree absl::check absl::flat_hash_map absl::flat_hash_set absl::log
  absl::status absl::statusor absl::status_builder absl::strings absl::str_format absl::span
  absl::inlined_vector absl::random_random absl::algorithm_container
  absl::optional absl::cleanup
)

target_link_options(sam2_chain PRIVATE
  -O2
  -fwasm-exceptions
  -lembind
  --profiling-funcs
  -sJSPI
  -sMODULARIZE=1
  -sEXPORT_ES6=1
  -sEXPORT_NAME=createSam2Chain
  -sENVIRONMENT=web
  -sALLOW_MEMORY_GROWTH=1
  -sMAXIMUM_MEMORY=4GB
  -sINITIAL_MEMORY=64MB
  -sSTACK_SIZE=4MB
  -sFORCE_FILESYSTEM=1
  -sEXPORTED_RUNTIME_METHODS=FS
  -sINCOMING_MODULE_JS_API=litert,print,printErr,locateFile
  --js-library=${CMAKE_CURRENT_SOURCE_DIR}/litert_js_bridge.js
)
set_target_properties(sam2_chain PROPERTIES SUFFIX ".mjs"
  LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/litert_js_bridge.js)

# ---- Direct Tensor API -> ML Drift WebGPU WASM target (zero .tflite, zero LiteRT.js)
option(SAM2_MLDRIFT_WEBGPU "Build direct ML Drift WebGPU target (sam2_mldrift)" OFF)
if(SAM2_MLDRIFT_WEBGPU)
  foreach(v MLDRIFT_ROOT FP16_ROOT FARMHASH_ROOT)
    if(NOT DEFINED ${v})
      message(FATAL_ERROR "${v} must be set when SAM2_MLDRIFT_WEBGPU=ON (see build_mldrift.sh)")
    endif()
  endforeach()

  file(GLOB_RECURSE MLDRIFT_COMMON_SRCS CONFIGURE_DEPENDS
    ${MLDRIFT_ROOT}/ml_drift/common/*.cc)
  file(GLOB MLDRIFT_WEBGPU_SRCS CONFIGURE_DEPENDS
    ${MLDRIFT_ROOT}/ml_drift/webgpu/*.cc)
  set(MLDRIFT_SRCS ${MLDRIFT_COMMON_SRCS} ${MLDRIFT_WEBGPU_SRCS})
  list(FILTER MLDRIFT_SRCS EXCLUDE REGEX
    "(_test\\.cc$|test_util|testing|benchmark|api_cl_gl_vk\\.cc$|custom_parsers\\.cc$|custom_transformations\\.cc$|gpu_model_dumper\\.cc$)")

  add_executable(sam2_mldrift
    # LiteRT Tensor API + ML Drift backend
    ${LITERT_ROOT}/tensor/tensor.cc
    ${LITERT_ROOT}/tensor/buffer.cc
    ${LITERT_ROOT}/tensor/internal/graph.cc
    ${LITERT_ROOT}/tensor/internal/graph_probe.cc
    ${LITERT_ROOT}/tensor/internal/graph_traversal.cc
    ${LITERT_ROOT}/tensor/internal/shape.cc
    ${LITERT_ROOT}/tensor/backends/tflite/arithmetic_tflite.cc
    ${GEN_DIR}/tflite_flatbuffer_conversion.cc
    ${LITERT_ROOT}/tensor/backends/ml_drift/arithmetic_ml_drift.cc
    ${LITERT_ROOT}/tensor/backends/ml_drift/ml_drift_conversion.cc
    ${LITERT_ROOT}/tensor/backends/ml_drift/ml_drift_helpers.cc
    ${LITERT_ROOT}/tensor/backends/ml_drift/metal_decode_quantized_fc.cc
    ${LITERT_ROOT}/tensor/backends/ml_drift/prefill_tiled_quantized_fc.cc
    ${LITERT_ROOT}/tensor/backends/ml_drift/hoisted_quantized_fc.cc
    ${LITERT_ROOT}/ml_drift_delegate/delegate/composite/tiled_quantized_fully_connected_kernel.cc
    ${LITERT_ROOT}/tensor/examples/gemma3/safetensor_loader.cc
    ${LITERT_ROOT}/tensor/examples/utils/safetensor_loader.cc
    ${LITERT_ROOT}/tensor/examples/utils/safetensors.cc
    ${LITERT_ROOT}/tensor/examples/utils/minijson.cc
    ${LITERT_ROOT}/tensor/utils/mapped_file.cc
    ${LITERT_ROOT}/tensor/utils/parallel.cc
    ${LITERT_ROOT}/tensor/utils/anonymous_memory.cc
    # LiteRT ModelChain + C helpers
    ${LITERT_ROOT}/tensor/runners/model_chain.cc
    ${LITERT_ROOT}/litert/c/internal/litert_logging.cc
    ${LITERT_ROOT}/litert/c/litert_layout.cc
    # ML Drift common + WebGPU backend + deps
    ${MLDRIFT_SRCS}
    ${FARMHASH_ROOT}/src/farmhash.cc
    ${FLATBUFFERS_ROOT}/src/util.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/xnnpack_shim/xnnpack_shim.cc
    # SAM 2 + Depth Anything V2 + Frame Tensor API graphs
    ${SAM2}/sam2_image/sam2_graph.cc
    ${SAM2}/sam2_image/sam2_weights.cc
    ${SAM2}/sam2_video/sam2v_graph.cc
    ${SAM2}/sam2_video/sam2v_weights.cc
    ${SAM2}/edgetam_video/edgetam_graph.cc
    ${CC_DIR}/ml_drift_extra_ops.cc
    ${CC_DIR}/chain_graphs.cc
    ${CC_DIR}/da2_graph.cc
    ${CC_DIR}/host_plan.cc
    ${CC_DIR}/signature_stage.cc
    ${CC_DIR}/sam2_pipeline.cc
    # Direct ML Drift WebGPU runtime + JS bindings
    mldrift_webgpu_runtime.cc
    sam2_mldrift_wasm.cc
  )

  target_compile_definitions(sam2_mldrift PRIVATE SAM2_ENABLE_ML_DRIFT
    LITERT_TENSOR_NO_PTHREADPOOL)
  target_include_directories(sam2_mldrift PRIVATE
    ${GEN_DIR}              # runtime_stubs.inc, ml_drift/*_generated.h, tflite/schema/...
    ${GEN_DIR}/ml_drift/common
    ${GEN_DIR}/ml_drift/common/task
    ${CMAKE_CURRENT_SOURCE_DIR}/xnnpack_shim
    ${LITERT_ROOT}
    ${MLDRIFT_ROOT}
    ${FP16_ROOT}/include
    ${FARMHASH_ROOT}/src
    ${SAMPLES_ROOT}
    ${CC_DIR}
    ${FLATBUFFERS_ROOT}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_compile_options(sam2_mldrift PRIVATE
    -O2 -w -fwasm-exceptions --use-port=emdawnwebgpu)
  set_source_files_properties(
    ${MLDRIFT_ROOT}/ml_drift/webgpu/metrics_collector.cc
    PROPERTIES COMPILE_OPTIONS "-include;absl/strings/str_cat.h")
  target_link_libraries(sam2_mldrift PRIVATE
    absl::absl_check absl::absl_log absl::algorithm_container absl::base
    absl::btree absl::check absl::cleanup absl::core_headers absl::flat_hash_map
    absl::flat_hash_set absl::hash absl::inlined_vector absl::int128
    absl::leak_check absl::log absl::memory absl::no_destructor
    absl::node_hash_map absl::optional absl::random_random absl::span
    absl::status absl::status_builder absl::status_macros absl::statusor
    absl::str_format absl::strings absl::synchronization absl::time
  )
  target_link_options(sam2_mldrift PRIVATE
    -O2
    -fwasm-exceptions
    --use-port=emdawnwebgpu
    -lembind
    --profiling-funcs
    -sJSPI
    -sMODULARIZE=1
    -sEXPORT_ES6=1
    -sEXPORT_NAME=createSam2MlDrift
    -sENVIRONMENT=web
    -sALLOW_MEMORY_GROWTH=1
    -sMAXIMUM_MEMORY=4GB
    -sINITIAL_MEMORY=128MB
    -sSTACK_SIZE=4MB
    -sFORCE_FILESYSTEM=1
    -sEXPORTED_RUNTIME_METHODS=FS,WebGPU
    -sINCOMING_MODULE_JS_API=print,printErr,locateFile
  )
  set_target_properties(sam2_mldrift PROPERTIES SUFFIX ".mjs")
endif()
