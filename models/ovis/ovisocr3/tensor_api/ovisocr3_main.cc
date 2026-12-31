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

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "decoder.h"
#include "preprocess.h"
#include "tensor/utils/macros.h"
#include "vision_graph.h"
#include "vision_weights.h"

ABSL_FLAG(std::string, model_dir, "", "OvisOCR3 checkpoint directory");
ABSL_FLAG(std::string, image, "", "PNG or JPEG document");
ABSL_FLAG(std::string, prompt_file, "",
          "Default: prompts/plain_ocr.txt inside model_dir");
ABSL_FLAG(int, max_new_tokens, 128, "Maximum generated tokens");
ABSL_FLAG(int, max_image_tokens, 768,
          "Image token cap (1 to 1024), each token covers 32 x 32 pixels");
ABSL_FLAG(std::string, weights, "fp32", "Text decoder weights: fp32 or int8");
ABSL_FLAG(std::string, backend, "cpu", "cpu or gpu (requires ovisocr3_gpu)");
ABSL_FLAG(std::string, dump_dir, "", "Destination for raw verification files");

namespace ovis {
namespace {
absl::StatusOr<std::string> Read(const std::string& path) {
  std::ifstream in(path);
  if (!in) return absl::NotFoundError("Cannot open " + path);
  std::string s;
  char chunk[8192];
  while (in.read(chunk, sizeof(chunk)) || in.gcount())
    s.append(chunk, in.gcount());
  if (s.empty() || in.bad())
    return absl::InvalidArgumentError("Empty or unreadable file: " + path);
  return s;
}

template <class T>
absl::Status Save(const std::string& path, const std::vector<T>& data) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(data.data()),
            data.size() * sizeof(T));
  out.close();
  if (!out) return absl::InternalError("Cannot write " + path);
  return absl::OkStatus();
}

absl::Status Run() {
  std::string dir = absl::GetFlag(FLAGS_model_dir);
  std::string file = absl::GetFlag(FLAGS_prompt_file);
  if (file.empty()) file = dir + "/prompts/plain_ocr.txt";
  std::string dump = absl::GetFlag(FLAGS_dump_dir);
  int limit = absl::GetFlag(FLAGS_max_new_tokens),
      cap = absl::GetFlag(FLAGS_max_image_tokens);
  std::string backend = absl::GetFlag(FLAGS_backend);
  bool gpu = backend == "gpu";
  if (!gpu && backend != "cpu")
    return absl::InvalidArgumentError("Expected --backend=cpu or gpu");
#ifndef OVIS_GPU
  if (gpu)
    return absl::InvalidArgumentError("Build ovisocr3_gpu for --backend=gpu");
#endif
  if (dir.empty() || absl::GetFlag(FLAGS_image).empty())
    return absl::InvalidArgumentError("Specify --model_dir and --image");
  if (limit <= 0)
    return absl::InvalidArgumentError("--max_new_tokens must be positive");
  const auto mode = absl::GetFlag(FLAGS_weights);
  if (mode != "fp32" && mode != "int8")
    return absl::InvalidArgumentError("Expected --weights=fp32 or int8");
  LRT_TENSOR_ASSIGN_OR_RETURN(auto image,
                              ReadImage(absl::GetFlag(FLAGS_image), cap));
  const std::string weights = dir + "/model.safetensors";
  if (!std::ifstream(weights, std::ios::binary))
    return absl::NotFoundError("Missing or unreadable weights: " + weights);
  LRT_TENSOR_ASSIGN_OR_RETURN(auto config, Read(dir + "/config.json"));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto generation,
                              Read(dir + "/generation_config.json"));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto tokenizer, Read(dir + "/tokenizer.json"));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto prompt, Read(file));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto input, Prepare(config, generation, tokenizer, prompt, image, limit));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto checkpoint,
                              LoadWeights(weights, mode == "int8"));
  if (!dump.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(dump, ec);
    if (ec)
      return absl::InternalError("Cannot create " + dump + ": " + ec.message());
    LRT_TENSOR_RETURN_IF_ERROR(Save(dump + "/pixel_values.f32", image.patches));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto vision, Encode(image, *checkpoint.weights, gpu, !dump.empty()));
  if (!dump.empty()) {
    LRT_TENSOR_RETURN_IF_ERROR(Save(dump + "/vision.f32", vision.merged));
    LRT_TENSOR_RETURN_IF_ERROR(
        Save(dump + "/position_add.f32", vision.position_add));
    LRT_TENSOR_RETURN_IF_ERROR(Save(dump + "/block0.f32", vision.block0));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto result, Decode(input, image, vision.merged, checkpoint, limit, gpu));
  if (!dump.empty()) {
    LRT_TENSOR_RETURN_IF_ERROR(
        Save(dump + "/generated_ids.i32", result.generated));
    LRT_TENSOR_RETURN_IF_ERROR(Save(dump + "/logits.f32", result.logits));
    LRT_TENSOR_RETURN_IF_ERROR(Save(dump + "/input_ids.i32", input.ids));
  }
  std::cout << result.text;
  return absl::OkStatus();
}
}  // namespace
}  // namespace ovis

int main(int argc, char** argv) {
  absl::ParseCommandLine(argc, argv);
  auto status = ovis::Run();
  if (!status.ok()) {
    std::cerr << status << "\n";
    return 1;
  }
  return 0;
}
