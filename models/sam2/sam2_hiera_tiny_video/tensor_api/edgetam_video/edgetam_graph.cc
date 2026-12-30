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

// EdgeTAM — RepViT-M1 image encoder + config. See edgetam_graph.h.

#include "models/sam2/sam2_hiera_tiny_video/tensor_api/edgetam_video/edgetam_graph.h"

#include <string>
#include <vector>

#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensor/arithmetic.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"

namespace litert::tensor::examples::edgetam {

namespace {

const TfTensor& W(const WeightMap& weights, const std::string& name) {
  auto it = weights.find(name);
  ABSL_CHECK(it != weights.end()) << "missing weight: " << name;
  return it->second;
}

std::vector<float> HostFloats(const TfTensor& t) {
  auto buffer = t.GetBuffer();
  ABSL_CHECK(buffer.ok()) << "weight has no buffer";
  auto lock = buffer->Lock();
  const float* d = reinterpret_cast<const float*>(lock.data());
  return std::vector<float>(d, d + lock.size() / sizeof(float));
}

bool Has(const WeightMap& weights, const std::string& name) {
  return weights.contains(name);
}

// torch padding=1 for a stride-2 3x3 conv samples from -1; TFLite SAME at
// stride 2 pads 0 before / 1 after, so pad explicitly and run VALID.
TfTensor Pad1(const TfTensor& x) {
  TfTensor paddings({.type = Type::kI32,
                     .shape = {4, 2},
                     .buffer = OwningCpuBuffer::Copy<Type::kI32>(
                         {0, 0, 1, 1, 1, 1, 0, 0})});
  return Pad(x, paddings);
}

std::vector<uint8_t> PadConvAttributes(int stride, int pad) {
  flexbuffers::Builder fbb;
  fbb.Map([&] {
    fbb.Int("stride_h", stride);
    fbb.Int("stride_w", stride);
    fbb.Int("pad_h", pad);
    fbb.Int("pad_w", pad);
  });
  fbb.Finish();
  return fbb.GetBuffer();
}

// k x k conv with torch padding k/2. With composites on (the Direct ML Drift
// build) it is one sam2.pad_conv2d / sam2.pad_dwconv2d composite, which ML
// Drift lowers to a single padded convolution (same as SAM 2's encoder);
// otherwise TFLite SAME at stride 1 and explicit pad + VALID at stride 2.
TfTensor PaddedConv(const sam2::Sam2Config& cfg, const TfTensor& x,
                    const TfTensor& w, const TfTensor& b, int stride,
                    bool depthwise) {
  auto raw = [stride, depthwise](TfTensor dx, TfTensor dw, TfTensor db) {
    if (stride == 1) {
      return depthwise ? DepthwiseConv2D(dx, dw, db, 1, 1, kPaddingSame)
                       : Conv2D(dx, dw, db, 1, 1, kPaddingSame);
    }
    return depthwise
               ? DepthwiseConv2D(Pad1(dx), dw, db, stride, stride, kPaddingValid)
               : Conv2D(Pad1(dx), dw, db, stride, stride, kPaddingValid);
  };
  if (!cfg.use_sdpa_composite) return raw(x, w, b);
  StableHLOCompositeOptions opts{
      .name = depthwise ? "sam2.pad_dwconv2d" : "sam2.pad_conv2d",
      .composite_attributes = PadConvAttributes(stride, /*pad=*/1)};
  return StableHLOComposite(opts, raw, x, w, b);
}

TfTensor Conv(const sam2::Sam2Config& cfg, const TfTensor& x,
              const WeightMap& weights, const std::string& p, int stride = 1) {
  const TfTensor& w = W(weights, p + ".weight");
  const TfTensor& b = W(weights, p + ".bias");
  if (w.GetShape()[1] == 1) {
    // 1x1 conv == FullyConnected over channels ([O,1,1,I] OHWI -> [O,I]): one
    // op every backend lowers (Direct ML Drift has no generic Conv2D path for
    // narrow / single-pixel inputs such as the SE squeeze).
    const auto& s = w.GetShape();
    TfTensor fc_w({.name = p + ".fc",
                   .type = Type::kFP32,
                   .shape = {s[0], s[3]},
                   .buffer = OwningCpuBuffer::Copy<Type::kFP32>(HostFloats(w))});
    return FullyConnected(x, fc_w, b);
  }
  return PaddedConv(cfg, x, w, b, stride, /*depthwise=*/false);
}

TfTensor DwConv(const sam2::Sam2Config& cfg, const TfTensor& x,
                const WeightMap& weights, const std::string& p,
                int stride = 1) {
  return PaddedConv(cfg, x, W(weights, p + ".weight"), W(weights, p + ".bias"),
                    stride, /*depthwise=*/true);
}

// RepVitMlp: 1x1 -> exact GELU -> 1x1.
TfTensor Mlp(const sam2::Sam2Config& cfg, const TfTensor& x,
             const WeightMap& weights, const std::string& p) {
  return Conv(cfg, Gelu(Conv(cfg, x, weights, p + ".conv1")), weights,
              p + ".conv2");
}

// timm SEModule: x * sigmoid(fc2(relu(fc1(mean_hw(x))))).
TfTensor SqueezeExcite(const sam2::Sam2Config& cfg, const TfTensor& x,
                       const WeightMap& weights, const std::string& p) {
  TfTensor s = Mean(x, {1, 2}, /*keep_dims=*/true);
  s = Relu(Conv(cfg, s, weights, p + ".fc1"));
  s = Logistic(Conv(cfg, s, weights, p + ".fc2"));
  return Mul(x, s);
}

// Re-parameterized RepViTBlock: token mixer (3x3 depthwise, identity and 1x1
// branches folded in), optional SE, then the residual channel-mixer MLP.
TfTensor RepVitBlock(const sam2::Sam2Config& cfg, const TfTensor& x_in,
                     const WeightMap& weights, const std::string& p) {
  TfTensor x = DwConv(cfg, x_in, weights, p + ".token_mixer");
  if (Has(weights, p + ".se.fc1.weight")) {
    x = SqueezeExcite(cfg, x, weights, p + ".se");
  }
  return Add(x, Mlp(cfg, x, weights, p + ".channel_mixer"));
}

}  // namespace

sam2_video::Sam2VideoConfig MakeEdgeTamConfig(int image_size) {
  ABSL_CHECK_EQ(image_size % 256, 0)
      << "EdgeTAM needs an input size multiple of 256";
  sam2_video::Sam2VideoConfig config;
  config.image.image_size = image_size;
  config.image.fold_no_mem_embed = false;
  config.ma_layers = 2;
  config.slot_tokens = 512;  // 256 1D + 256 2D perceiver latents
  config.perceiver = true;
  return config;
}

sam2::EncoderOutputs BuildEdgeTamEncoder(const sam2::Sam2Config& config,
                                         const sam2::EncoderInputs& inputs,
                                         const WeightMap& weights) {
  // Stem: two stride-2 3x3 convs with GELU between (stride 4 total).
  const sam2::Sam2Config& cfg = config;
  TfTensor x = Gelu(Conv(cfg, inputs.pixels, weights, "trunk.stem.conv1", 2));
  x = Conv(cfg, x, weights, "trunk.stem.conv2", 2);

  std::vector<TfTensor> stage_outputs;
  for (int s = 0; s < 4; ++s) {
    const std::string stage = absl::StrCat("trunk.stages_", s);
    const std::string ds = stage + ".downsample";
    if (Has(weights, ds + ".spatial_downsample.weight")) {
      // RepVitDownsample: block, 3x3/s2 depthwise, 1x1 channel up, residual
      // FFN.
      x = RepVitBlock(cfg, x, weights, ds + ".pre_block");
      x = DwConv(cfg, x, weights, ds + ".spatial_downsample", 2);
      x = Conv(cfg, x, weights, ds + ".channel_downsample");
      x = Add(x, Mlp(cfg, x, weights, ds + ".ffn"));
    }
    for (int b = 0;
         Has(weights, absl::StrCat(stage, ".blocks.", b, ".token_mixer.weight"));
         ++b) {
      x = RepVitBlock(cfg, x, weights, absl::StrCat(stage, ".blocks.", b));
    }
    stage_outputs.push_back(x);  // strides 4, 8, 16, 32
  }
  ABSL_CHECK_EQ(stage_outputs.back().GetShape()[1], config.image_size / 32);
  return sam2::BuildFpnNeck(config, stage_outputs, weights);
}

}  // namespace litert::tensor::examples::edgetam
