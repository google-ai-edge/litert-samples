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

#include "decoder.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <utility>

#include "absl/crc/crc32c.h"
#include "absl/status/status.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/hf_config.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_weights.h"
#include "tensor/utils/macros.h"
#ifdef OVIS_GPU
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/qwen3_5/qwen3_5_ops_ml_drift.h"
#endif

namespace ovis {
namespace {
namespace qwen = litert::tensor::models::qwen3_5;
namespace common = litert::tensor::models::common;
using Traits = qwen::Qwen3_5ModelTraits;

absl::StatusOr<std::unique_ptr<qwen::RuntimeBackend>> Backend(bool gpu) {
#ifdef OVIS_GPU
  if (gpu) {
    using Gpu = common::MlDriftRuntimeBackend<Traits>;
    LRT_TENSOR_RETURN_IF_ERROR(Gpu::CheckAvailable());
    common::MlDriftBackendOptions options;
    options.gpu_api = common::MlDriftBackendOptions::GpuApi::kNative;
    return std::make_unique<Gpu>(options);
  }
#endif
  common::XnnpackBackendOptions options;
  options.num_threads = 4;
  // Keep the full cache interface so the explicit mask is used on decode too.
  options.max_values_for_dynamic_kv_reshape = 0;
  return std::make_unique<common::XnnpackRuntimeBackend<Traits>>(options);
}

struct Layout {
  int first, rows, cols;
  float theta;
  int delta() const { return std::max(rows, cols) - rows * cols; }
  bool IsImage(int p) const { return p >= first && p < first + rows * cols; }

  // One still image. Its T coordinate is fixed. Subsequent text continues
  // one past the largest coordinate on any axis, including during decode.
  void Rope(int p, float* cos, float* sin) const {
    int text = p < first ? p : p + delta();
    int axes[3] = {text, text, text};
    if (IsImage(p)) {
      axes[0] = first;
      axes[1] = first + (p - first) / cols;
      axes[2] = first + (p - first) % cols;
    }
    // Interleave T, H, W over 32 pairs (11, 11, 10), then duplicate.
    for (int i = 0; i < 32; ++i) {
      float phase = axes[i % 3] / std::pow(theta, i / 32.f);
      cos[i] = cos[i + 32] = std::cos(phase);
      sin[i] = sin[i + 32] = std::sin(phase);
    }
  }
};

int Chunk(int left, bool gpu) {
  if (gpu)
    for (int n : {1024, 512, 256, 128})
      if (n <= left) return n;
  return std::min(left, 64);
}
}  // namespace

absl::StatusOr<Input> Prepare(const std::string& config_json,
                              const std::string& generation_json,
                              const std::string& tokenizer_json,
                              const std::string& prompt, const Image& image,
                              int limit) {
  Input input;
  using common::HfConfigReader;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto root, HfConfigReader::Parse(config_json));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto gen, HfConfigReader::Parse(generation_json));
  auto text = root.text();
  LRT_TENSOR_ASSIGN_OR_RETURN(auto rope, text.Object("rope_parameters"));
  LRT_TENSOR_RETURN_IF_ERROR(
      rope.RequireKeys({"rope_theta", "partial_rotary_factor", "rope_type",
                        "mrope_interleaved", "mrope_section"}));
  bool interleaved = false;
  std::string type;
  std::vector<int> section;
  LRT_TENSOR_RETURN_IF_ERROR(rope.Read("rope_type", &type));
  LRT_TENSOR_RETURN_IF_ERROR(rope.Read("mrope_interleaved", &interleaved));
  LRT_TENSOR_RETURN_IF_ERROR(rope.Read("mrope_section", &section));
  if (type != "default" || !interleaved ||
      section != std::vector<int>{11, 11, 10})
    return absl::InvalidArgumentError(
        "Expected default RoPE, mrope_interleaved=true and "
        "mrope_section=[11,11,10]");
  LRT_TENSOR_RETURN_IF_ERROR(text.RequireKeys(
      {"layer_types", "max_position_embeddings", "eos_token_id"}));
  auto& config = input.config;
  LRT_TENSOR_ASSIGN_OR_RETURN(config,
                              qwen::Config::FromHfConfigJson(config_json));
  if (config.rope_theta != 1.e7f || config.partial_rotary_factor != 0.25f)
    return absl::InvalidArgumentError(
        "Expected rope_theta=10000000 and partial_rotary_factor=0.25");
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  if (config.hidden_size != 1024 || config.RotaryDim() != 64 ||
      config.vocab_size != 248320 || !config.tie_word_embeddings)
    return absl::InvalidArgumentError(
        "Expected OvisOCR3 text config with tied embeddings");
  int context = 0, pad = -1, start = -1, end = -1, eos = -1;
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("max_position_embeddings", &context));
  LRT_TENSOR_RETURN_IF_ERROR(text.Read("eos_token_id", &eos));
  LRT_TENSOR_RETURN_IF_ERROR(root.Read("image_token_id", &pad));
  LRT_TENSOR_RETURN_IF_ERROR(root.Read("vision_start_token_id", &start));
  LRT_TENSOR_RETURN_IF_ERROR(root.Read("vision_end_token_id", &end));
  LRT_TENSOR_RETURN_IF_ERROR(gen.Read("eos_token_id", &input.eos));
  std::sort(input.eos.begin(), input.eos.end());
  if (context <= 0 || context > 262144)
    return absl::InvalidArgumentError("Unsupported max_position_embeddings");
  if (pad != 248056 || start != 248053 || end != 248054)
    return absl::InvalidArgumentError(
        "Unsupported image_token_id or vision start/end token IDs");
  if (eos != 248044 || input.eos != std::vector<int>{eos, 248046})
    return absl::InvalidArgumentError(
        "Unsupported eos_token_id in config.json or generation_config.json");

#ifndef OVIS_CHECKED_TOKENIZER
  // The stock samples dependency unwraps parse errors. Accept only the
  // pinned tokenizer's size and checksum when using that dependency.
  if (tokenizer_json.size() != 12807982 ||
      absl::ComputeCrc32c(tokenizer_json) != absl::crc32c_t{0x0bfb58a9})
    return absl::InvalidArgumentError(
        "Invalid tokenizer.json: expected the original OvisOCR3 tokenizer");
#endif
  input.tokenizer.reset(
      tokenizers_new_from_str(tokenizer_json.data(), tokenizer_json.size()));
  if (!input.tokenizer)
    return absl::InvalidArgumentError(
        "Invalid tokenizer.json: cannot load tokenizer");
  auto id = [&](const std::string& token) {
    int32_t value = -1;
    tokenizers_token_to_id(input.tokenizer.get(), token.data(), token.size(),
                           &value);
    return value;
  };
  if (id("<|image_pad|>") != pad || id("<|vision_start|>") != start ||
      id("<|vision_end|>") != end || id("<|endoftext|>") != eos ||
      id("<|im_end|>") != input.eos.back())
    return absl::InvalidArgumentError(
        "tokenizer.json special tokens disagree with checkpoint");
  auto& ids = input.ids;
  auto append = [&](const std::string& part) {
    TokenizerEncodeResult encoded;
    tokenizers_encode(input.tokenizer.get(), part.data(), part.size(), 0,
                      &encoded);
    if (!encoded.token_ids)
      return absl::InvalidArgumentError(
          "Cannot encode prompt: check UTF-8 and tokenizer.json");
    ids.insert(ids.end(), encoded.token_ids, encoded.token_ids + encoded.len);
    tokenizers_free_encode_results(&encoded, 1);
    return absl::OkStatus();
  };
  LRT_TENSOR_RETURN_IF_ERROR(append("<|im_start|>user\n<|vision_start|>"));
  input.first = ids.size();
  ids.insert(ids.end(), image.tokens(), pad);
  LRT_TENSOR_RETURN_IF_ERROR(append(absl::StrCat(
      "<|vision_end|>", absl::StripAsciiWhitespace(prompt),
      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")));
  const int after = input.first + image.tokens();
  if (input.first == 0 || after >= ids.size() ||
      ids[input.first - 1] != start || ids[after] != end ||
      std::count(ids.begin(), ids.end(), start) != 1 ||
      std::count(ids.begin(), ids.end(), end) != 1 ||
      std::count(ids.begin(), ids.end(), pad) != image.tokens())
    return absl::InvalidArgumentError(
        "Prompt must not contain reserved tokens <|image_pad|>, "
        "<|vision_start|> or <|vision_end|>");
  if (ids.size() + limit > context)
    return absl::InvalidArgumentError("Sequence exceeds context length");
  return input;
}

absl::StatusOr<Result> Decode(const Input& input, const Image& image,
                              const std::vector<float>& features,
                              Checkpoint& checkpoint, int limit, bool gpu) {
  if (features.size() != image.tokens() * 1024u)
    return absl::InvalidArgumentError("Unexpected vision feature count");
  Result result;
  const auto& config = input.config;
  const auto& ids = input.ids;
  Layout layout{input.first, image.rows, image.cols, config.rope_theta};
  int length = ids.size(), capacity = length + limit;
  std::cerr << "Prefill " << length << " tokens, rope_delta=" << layout.delta()
            << "\n";
  auto& weights = *checkpoint.weights;
  auto& table = checkpoint.embeddings;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto& buffer, table.GetBuffer());
  LRT_TENSOR_ASSIGN_OR_RETURN(auto backend, Backend(gpu));
  // Both public backends own KV, convolution and recurrent state across passes.
  LRT_TENSOR_RETURN_IF_ERROR(backend->ResetState(config, capacity));
  std::map<int, std::unique_ptr<qwen::ForwardPass>> passes;
  auto& generated = result.generated;
  for (int pos = 0; pos < capacity;) {
    int count = pos < length ? Chunk(length - pos, gpu) : 1;
    auto& pass = passes[count];
    if (!pass) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          pass, backend->Compile(config, weights, count, capacity, true));
    }
    std::vector<float> embeddings(count * 1024), cos(count * 64),
        sin(count * 64);
    {
      auto rows = buffer.Lock();
      for (int i = 0; i < count; ++i) {
        int p = pos + i;
        int id = p < length ? ids[p] : generated.back();
        if (id < 0 || id >= config.vocab_size)
          return absl::InvalidArgumentError("Token outside vocabulary");
        auto* dst = embeddings.data() + i * 1024;
        if (layout.IsImage(p)) {
          std::copy_n(features.data() + (p - layout.first) * 1024, 1024, dst);
        } else if (table.GetType() == litert::tensor::Type::kBF16) {
          auto data = rows.As<const litert::tensor::bf16_t>();
          std::copy_n(data.data() + id * 1024, 1024, dst);
        } else {
          auto data = rows.As<const float>();
          std::copy_n(data.data() + id * 1024, 1024, dst);
        }
        layout.Rope(p, cos.data() + i * 64, sin.data() + i * 64);
      }
    }
    auto mask = common::CausalRingBufferMask(pos, count, capacity);
    qwen::ForwardInputs in;
    in.start_pos = pos;
    in.embedded_input = embeddings;
    in.attention_mask = mask;
    in.rope_cos = cos;
    in.rope_sin = sin;
    in.last_token_logits_only = true;
    LRT_TENSOR_ASSIGN_OR_RETURN(auto out, pass->Run(in));
    pos += count;
    if (pos < length) continue;
    if (out.logits.size() != config.vocab_size)
      return absl::InternalError("Expected last-position logits");
    int id = std::max_element(out.logits.begin(), out.logits.end()) -
             out.logits.begin();
    if (pos == length) result.logits = std::move(out.logits);
    generated.push_back(id);
    if (std::find(input.eos.begin(), input.eos.end(), id) != input.eos.end() ||
        generated.size() == limit)
      break;
  }
  // The C binding exposes skip_special_tokens, including non-EOS markers.
  // The stopping token stays in the ID dump and is never printed.
  std::vector<uint32_t> tokens(generated.begin(), generated.end());
  if (!tokens.empty() && std::find(input.eos.begin(), input.eos.end(),
                                   generated.back()) != input.eos.end())
    tokens.pop_back();
  tokenizers_decode(input.tokenizer.get(), tokens.data(), tokens.size(),
                    /*skip_special_token=*/1);
  const char* text;
  size_t size;
  tokenizers_get_decode_str(input.tokenizer.get(), &text, &size);
  result.text.assign(text, size);
  return result;
}
}  // namespace ovis
