// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// Minimal XNNPACK shim implementation for ML Drift WebGPU WASM builds.

#include "xnnpack.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "fp16.h"

struct pthreadpool;
typedef struct pthreadpool* pthreadpool_t;

namespace {

template <typename T>
enum xnn_status ConstantPadNd(size_t num_dims, const size_t* input_shape,
                              const size_t* pre_paddings,
                              const size_t* post_paddings, const void* input,
                              void* output, const void* padding_value) {
  if (num_dims == 0 || !input_shape || !pre_paddings || !post_paddings ||
      !input || !output || !padding_value) {
    return xnn_status_invalid_parameter;
  }
  std::vector<size_t> out_shape(num_dims);
  size_t total_out = 1;
  for (size_t d = 0; d < num_dims; ++d) {
    out_shape[d] = pre_paddings[d] + input_shape[d] + post_paddings[d];
    total_out *= out_shape[d];
  }
  T pad_val;
  std::memcpy(&pad_val, padding_value, sizeof(T));
  T* out = static_cast<T*>(output);
  const T* in = static_cast<const T*>(input);
  for (size_t i = 0; i < total_out; ++i) out[i] = pad_val;

  std::vector<size_t> in_strides(num_dims, 1);
  std::vector<size_t> out_strides(num_dims, 1);
  for (size_t d = num_dims; d-- > 1;) {
    in_strides[d - 1] = in_strides[d] * input_shape[d];
    out_strides[d - 1] = out_strides[d] * out_shape[d];
  }

  size_t total_in = 1;
  for (size_t d = 0; d < num_dims; ++d) total_in *= input_shape[d];
  if (total_in == 0) return xnn_status_success;

  const size_t inner = input_shape[num_dims - 1];
  const size_t outer = total_in / inner;
  const size_t pre_inner = pre_paddings[num_dims - 1];
  for (size_t row = 0; row < outer; ++row) {
    size_t rem = row;
    size_t out_off = pre_inner;
    for (size_t d = num_dims - 1; d-- > 0;) {
      const size_t idx = rem % input_shape[d];
      rem /= input_shape[d];
      out_off += (idx + pre_paddings[d]) * out_strides[d];
    }
    std::memcpy(out + out_off, in + row * inner, inner * sizeof(T));
  }
  return xnn_status_success;
}

template <typename T>
enum xnn_status TransposeNd(const void* input, void* output, size_t num_dims,
                            const size_t* input_shape,
                            const size_t* output_perm) {
  if (num_dims == 0 || !input || !output || !input_shape || !output_perm) {
    return xnn_status_invalid_parameter;
  }
  std::vector<size_t> in_strides(num_dims, 1);
  for (size_t d = num_dims; d-- > 1;) {
    in_strides[d - 1] = in_strides[d] * input_shape[d];
  }
  std::vector<size_t> out_shape(num_dims);
  std::vector<size_t> src_stride_for_out(num_dims);
  size_t total = 1;
  for (size_t d = 0; d < num_dims; ++d) {
    const size_t p = output_perm[d];
    out_shape[d] = input_shape[p];
    src_stride_for_out[d] = in_strides[p];
    total *= out_shape[d];
  }
  if (total == 0) return xnn_status_success;

  const T* in = static_cast<const T*>(input);
  T* out = static_cast<T*>(output);
  const size_t inner = out_shape[num_dims - 1];
  const size_t inner_src_stride = src_stride_for_out[num_dims - 1];
  const size_t outer = total / inner;

  for (size_t row = 0; row < outer; ++row) {
    size_t rem = row;
    size_t src_base = 0;
    for (size_t d = num_dims - 1; d-- > 0;) {
      const size_t idx = rem % out_shape[d];
      rem /= out_shape[d];
      src_base += idx * src_stride_for_out[d];
    }
    T* dst_row = out + row * inner;
    if (inner_src_stride == 1) {
      std::memcpy(dst_row, in + src_base, inner * sizeof(T));
    } else {
      for (size_t j = 0; j < inner; ++j) {
        dst_row[j] = in[src_base + j * inner_src_stride];
      }
    }
  }
  return xnn_status_success;
}

}  // namespace

extern "C" {

enum xnn_status xnn_initialize(const struct xnn_allocator*) {
  return xnn_status_success;
}

enum xnn_status xnn_run_convert_nc_f32_f16(
    size_t channels, size_t input_stride, size_t output_stride,
    size_t batch_size, const float* input, void* output, uint32_t /*flags*/,
    pthreadpool_t /*threadpool*/) {
  uint16_t* dst = static_cast<uint16_t*>(output);
  for (size_t b = 0; b < batch_size; ++b) {
    const float* src_row = input + b * input_stride;
    uint16_t* dst_row = dst + b * output_stride;
    for (size_t c = 0; c < channels; ++c) {
      dst_row[c] = fp16_ieee_from_fp32_value(src_row[c]);
    }
  }
  return xnn_status_success;
}

enum xnn_status xnn_run_constant_pad_nd_x8(
    uint32_t /*flags*/, size_t num_dims, const size_t* input_shape,
    const size_t* pre_paddings, const size_t* post_paddings, const void* input,
    void* output, const void* padding_value, pthreadpool_t /*threadpool*/) {
  return ConstantPadNd<uint8_t>(num_dims, input_shape, pre_paddings,
                                post_paddings, input, output, padding_value);
}

enum xnn_status xnn_run_constant_pad_nd_x16(
    uint32_t /*flags*/, size_t num_dims, const size_t* input_shape,
    const size_t* pre_paddings, const size_t* post_paddings, const void* input,
    void* output, const void* padding_value, pthreadpool_t /*threadpool*/) {
  return ConstantPadNd<uint16_t>(num_dims, input_shape, pre_paddings,
                                 post_paddings, input, output, padding_value);
}

enum xnn_status xnn_run_constant_pad_nd_x32(
    uint32_t /*flags*/, size_t num_dims, const size_t* input_shape,
    const size_t* pre_paddings, const size_t* post_paddings, const void* input,
    void* output, const void* padding_value, pthreadpool_t /*threadpool*/) {
  return ConstantPadNd<uint32_t>(num_dims, input_shape, pre_paddings,
                                 post_paddings, input, output, padding_value);
}

enum xnn_status xnn_run_transpose_nd_x8(
    const void* input, void* output, size_t num_dims, const size_t* input_shape,
    const size_t* output_perm, uint32_t /*flags*/,
    pthreadpool_t /*threadpool*/) {
  return TransposeNd<uint8_t>(input, output, num_dims, input_shape,
                              output_perm);
}

enum xnn_status xnn_run_transpose_nd_x16(
    const void* input, void* output, size_t num_dims, const size_t* input_shape,
    const size_t* output_perm, uint32_t /*flags*/,
    pthreadpool_t /*threadpool*/) {
  return TransposeNd<uint16_t>(input, output, num_dims, input_shape,
                               output_perm);
}

enum xnn_status xnn_run_transpose_nd_x32(
    const void* input, void* output, size_t num_dims, const size_t* input_shape,
    const size_t* output_perm, uint32_t /*flags*/,
    pthreadpool_t /*threadpool*/) {
  return TransposeNd<uint32_t>(input, output, num_dims, input_shape,
                               output_perm);
}

enum xnn_status xnn_run_transpose_nd_x64(
    const void* input, void* output, size_t num_dims, const size_t* input_shape,
    const size_t* output_perm, uint32_t /*flags*/,
    pthreadpool_t /*threadpool*/) {
  return TransposeNd<uint64_t>(input, output, num_dims, input_shape,
                               output_perm);
}

}  // extern "C"
