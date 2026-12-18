/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "preprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>

#include "absl/status/status.h"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#include "stb_image.h"
#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "stb_image_resize.h"

namespace ovis {
absl::StatusOr<Image> ReadImage(const std::string& path, int cap) {
  if (cap < 1 || cap > 1024)
    return absl::InvalidArgumentError(
        "--max_image_tokens must be in [1, 1024]");
  std::unique_ptr<FILE, decltype(&std::fclose)> file(
      std::fopen(path.c_str(), "rb"), std::fclose);
  if (!file) return absl::NotFoundError("Cannot open image: " + path);
  // The header is read first and the file is then rewound for the pixels.
  if (std::fseek(file.get(), 0, SEEK_SET) != 0)
    return absl::InvalidArgumentError("Image must be a seekable file: " + path);
  int w, h, n;
  if (!stbi_info_from_file(file.get(), &w, &h, &n) || w <= 0 || h <= 0)
    return absl::InvalidArgumentError("Cannot decode PNG or JPEG: " + path);
  if (std::max(w, h) > 200.0 * std::min(w, h))
    return absl::InvalidArgumentError("Image aspect ratio exceeds 200");

  // Bound the RGB buffer of the source image before decoding any pixels.
  constexpr double kMaxSourcePixels = 134217728;
  if (double(w) * h > kMaxSourcePixels)
    return absl::InvalidArgumentError("Image exceeds 134217728 pixels");

  // Qwen2-VL smart_resize with the checkpoint's pixel budgets. Python's
  // round uses ties to even. Both branches scale from the source dimensions.
  constexpr double kMinPixels = 65536, kMaxPixels = 16777216;
  const double area = double(w) * h;
  int x = std::nearbyint(w / 32.0), y = std::nearbyint(h / 32.0);
  const double rounded = double(x) * y * 1024;
  if (rounded > kMaxPixels) {
    double beta = std::sqrt(area / kMaxPixels);
    x = std::max(1, int(std::floor(w / beta / 32)));
    y = std::max(1, int(std::floor(h / beta / 32)));
  } else if (rounded < kMinPixels) {
    double beta = std::sqrt(kMinPixels / area);
    x = std::ceil(w * beta / 32);
    y = std::ceil(h * beta / 32);
  }

  // The sample cap takes precedence over the processor's minimum. Refit
  // from the original aspect ratio and keep at least one cell per axis.
  if (x * y > cap) {
    std::cerr << "Processor grid " << x << "x" << y
              << " exceeds image token cap " << cap << "\n";
    double scale = std::sqrt(cap / area);
    x = std::clamp(int(w * scale), 1, cap);
    y = std::clamp(int(h * scale), 1, cap / x);
  }
  int decoded_w, decoded_h;
  std::unique_ptr<unsigned char, decltype(&stbi_image_free)> src(
      stbi_load_from_file(file.get(), &decoded_w, &decoded_h, &n, 3),
      stbi_image_free);
  if (!src || decoded_w != w || decoded_h != h)
    return absl::InvalidArgumentError("Cannot decode PNG or JPEG: " + path);
  Image image{y, x, {}};
  int width = 32 * x, height = 32 * y;
  std::vector<unsigned char> resized;
  auto* pixels = src.get();
  if (width != w || height != h) {
    std::cerr << "Resized " << w << "x" << h << " to " << width << "x" << height
              << " (" << x * y << " image tokens)\n";
    resized.resize(width * height * 3);
    if (!stbir_resize_uint8_generic(pixels, w, h, 0, resized.data(), width,
                                    height, 0, 3, -1, 0, STBIR_EDGE_CLAMP,
                                    STBIR_FILTER_CATMULLROM,
                                    STBIR_COLORSPACE_LINEAR, nullptr))
      return absl::InternalError("Bicubic resize failed");
    pixels = resized.data();
  }
  image.patches.reserve(image.tokens() * 4 * 1536);
  // Each merged cell contains four row-major patches, each [C,T,H,W].
  for (int k = 0; k < image.tokens() * 4; ++k) {
    int row = 2 * (k / 4 / x) + (k / 2) % 2, col = 2 * (k / 4 % x) + k % 2;
    for (int c = 0; c < 3; ++c)
      for (int t = 0; t < 2; ++t)
        for (int i = 0; i < 16; ++i)
          for (int j = 0; j < 16; ++j) {
            int offset = ((16 * row + i) * width + 16 * col + j) * 3 + c;
            image.patches.push_back(pixels[offset] * (2.f / 255.f) - 1.f);
          }
  }
  return image;
}

Tables VisionTables(const Image& image, absl::Span<const float> learned) {
  Tables tables;
  int n = image.tokens() * 4, w = image.cols * 2, h = image.rows * 2;
  tables.pos.resize(n * 768);
  tables.cos.resize(n * 64);
  tables.sin.resize(n * 64);
  for (int k = 0; k < n; ++k) {
    int r = 2 * (k / 4 / image.cols) + (k / 2) % 2,
        c = 2 * (k / 4 % image.cols) + k % 2;
    // Bilinear interpolation of the 48 x 48 grid with aligned corners.
    float y = r * 47.f / (h - 1), x = c * 47.f / (w - 1);
    int y0 = y, x0 = x;
    for (int a = 0; a < 2; ++a)
      for (int b = 0; b < 2; ++b) {
        float alpha = (a ? y - y0 : 1 - (y - y0)) * (b ? x - x0 : 1 - (x - x0));
        int index = std::min(y0 + a, 47) * 48 + std::min(x0 + b, 47);
        for (int i = 0; i < 768; ++i)
          tables.pos[k * 768 + i] += alpha * learned[index * 768 + i];
      }
    for (int j = 0; j < 32; ++j) {
      float phase = (j < 16 ? r : c) / std::pow(10000.f, (j % 16) / 16.f);
      int p = k * 64 + j;
      tables.cos[p] = tables.cos[p + 32] = std::cos(phase);
      tables.sin[p] = tables.sin[p + 32] = std::sin(phase);
    }
  }
  return tables;
}
}  // namespace ovis
