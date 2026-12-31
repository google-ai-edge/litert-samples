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

#ifndef OVIS_OCR3_PREPROCESS_H_
#define OVIS_OCR3_PREPROCESS_H_
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace ovis {
struct Image {
  int rows, cols;  // Merged grid, in units of 32 pixels.
  std::vector<float> patches;
  int tokens() const { return rows * cols; }
};
struct Tables {
  std::vector<float> pos, cos, sin;
};
absl::StatusOr<Image> ReadImage(const std::string& path, int cap);
Tables VisionTables(const Image& image, absl::Span<const float> learned);
}  // namespace ovis
#endif
