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

// Verifies that the SAM 2.1 Hiera-Tiny video graphs (encode, prompt1,
// track1/track2, batched trackb7_1) lower directly from the Tensor API into
// ml_drift::GpuModel with zero .tflite serialization.

#include <iostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/webgpu/preprocessor.h"  // from @ml_drift
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/edgetam_video/edgetam_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_config.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_weights.h"
#include "models/sam2/sam2_hiera_tiny_video/web_demo/cc/chain_graphs.h"
#include "models/sam2/sam2_hiera_tiny_video/web_demo/cc/da2_graph.h"
#include "models/sam2/sam2_hiera_tiny_video/web_demo/cc/ml_drift_extra_ops.h"
#include "tensor/backends/ml_drift/ml_drift_conversion.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"

namespace {

using ::litert::tensor::AppendGpuModelBuilder;
using ::litert::tensor::MlDriftBuildContext;
using ::litert::tensor::OwningCpuBuffer;
using ::litert::tensor::TensorHandle;
using ::litert::tensor::Type;
namespace sam2 = ::litert::tensor::examples::sam2;
namespace s2v = ::litert::tensor::examples::sam2_video;

ml_drift::GpuInfo MakeAppleWebGpuInfo() {
  ml_drift::GpuInfo info;
  info.vendor = ml_drift::GpuVendor::kApple;
  info.gpu_api = ml_drift::GpuApi::kWebGpu;
  info.webgpu_info.supports_fp16 = true;
  info.webgpu_info.max_compute_workgroup_size_x = 256;
  info.webgpu_info.max_compute_workgroup_size_y = 256;
  info.webgpu_info.max_compute_workgroup_size_z = 64;
  info.webgpu_info.max_compute_invocations_per_workgroup = 256;
  info.webgpu_info.max_compute_workgroup_storage_size = 32768;
  return info;
}

void VerifyLowersToMlDrift(const std::string& name,
                           const std::vector<sam2::TfTensor>& ins,
                           const std::vector<sam2::TfTensor>& outs) {
  ml_drift::GpuInfo info = MakeAppleWebGpuInfo();
  ml_drift::ModelHints hints;
  hints.Add(ml_drift::ModelHints::kFastTuning);
  ml_drift::GpuModelBuilder builder(
      info, hints, ml_drift::CalculationsPrecision::kF16,
      ml_drift::TensorStorageType::kBuffer);

  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = ml_drift::DataType::kFloat16;

  std::vector<TensorHandle> out_handles(outs.begin(), outs.end());
  auto mapped =
      litert::tensor::AppendGpuModelBuilderWebGpuTiled(ctx, out_handles);
  ASSERT_TRUE(mapped.ok()) << name << " AppendGpuModelBuilderWebGpuTiled failed: "
                           << mapped.status();

  std::vector<ml_drift::ValueId> in_ids, out_ids;
  for (const auto& t : ins) {
    auto it = mapped->find(t.GetRaw());
    if (it != mapped->end()) in_ids.push_back(it->second.id);
  }
  for (const auto& t : outs) {
    auto it = mapped->find(t.GetRaw());
    ASSERT_NE(it, mapped->end()) << name << " missing output handle";
    out_ids.push_back(it->second.id);
  }

  ml_drift::GpuModel gpu_model;
  auto st = builder.GetGpuModel(in_ids, out_ids, &gpu_model);
  ASSERT_TRUE(st.ok()) << name << " GetGpuModel failed: " << st;
  EXPECT_GT(gpu_model.nodes.size(), 0u) << name;
  int flash_sdpa_count = 0, rope_count = 0, softmax_reduce_count = 0, ln_count = 0,
      tgemm_count = 0;
  for (const auto& n : gpu_model.nodes) {
    if (n.name == "flash_sdpa" || n.name == "flash_sdpa_bnhd") ++flash_sdpa_count;
    if (n.name == "sam2_rope") ++rope_count;
    if (n.name.find("softmax (reduce)") != std::string::npos) ++softmax_reduce_count;
    if (n.name == "layer_normalization") ++ln_count;
    const bool is_tgemm = n.name.rfind("sam2_tiled_gemm", 0) == 0;
    if (is_tgemm) ++tgemm_count;
    if ((n.name == "flash_sdpa" || n.name == "flash_sdpa_bnhd" ||
         n.name == "sam2_rope" || is_tgemm ||
         n.name.find("softmax (reduce)") != std::string::npos) &&
        n.gpu_operation) {
      // Verify generated custom shaders convert cleanly to WGSL.
      std::string wgsl = n.gpu_operation->code_;
      ml_drift::webgpu::ExtensionsInfo ext;
      auto cst = ml_drift::webgpu::ConvertToWGSL(info.webgpu_info, &wgsl, &ext);
      EXPECT_TRUE(cst.ok()) << name << " " << n.name
                            << " ConvertToWGSL failed: " << cst;
      if (n.name == "flash_sdpa" || n.name == "flash_sdpa_bnhd") {
        EXPECT_NE(wgsl.find("vec4<f16>"), std::string::npos)
            << name << " " << n.name << " expected FP16 vec4<f16> in WGSL";
        EXPECT_EQ(wgsl.find("vec4<f16>(0.0f"), std::string::npos)
            << name << " " << n.name << " invalid WGSL vec4<f16>(0.0f)";
        EXPECT_EQ(wgsl.find("vec4<f16>(acc_scale"), std::string::npos)
            << name << " " << n.name << " invalid WGSL vec4<f16>(acc_scale)";
      }
    }
  }
  std::cout << "[ML Drift] " << name << ": " << gpu_model.nodes.size()
            << " fused GPU nodes (" << tgemm_count << " tiled_gemm, "
            << flash_sdpa_count << " flash_sdpa, "
            << rope_count << " rope, " << softmax_reduce_count
            << " softmax_reduce, " << ln_count << " layer_norm), "
            << gpu_model.const_tensors.size() << " const tensors" << std::endl;
  if (name == "encode_384" || name == "trackb7_1_384") {
    std::map<std::string, int> hist;
    for (const auto& n : gpu_model.nodes) hist[n.name]++;
    std::vector<std::pair<int, std::string>> sorted;
    for (const auto& [k, v] : hist) sorted.push_back({v, k});
    std::sort(sorted.rbegin(), sorted.rend());
    for (size_t i = 0; i < std::min<size_t>(sorted.size(), 15); ++i) {
      std::cout << "    " << sorted[i].first << "x " << sorted[i].second
                << std::endl;
    }
  }
  if (name == "trackb7_1_384") {
    EXPECT_EQ(rope_count, 16) << "Expected all 16 BuildMemCond RoPE ops fused!";
    EXPECT_EQ(softmax_reduce_count, 8)
        << "Expected all 8 BuildMemCond H=256 attentions to use SoftmaxBatchedMatMul!";
  }

  // Diagnostic: check EVERY node in gpu_model for ANY buffer binding whose
  // actual byte size < min WGSL element size (or == 8 bytes with b3 / grid 1,1,1)
  auto tensor_bytes = [&](ml_drift::ValueId id) -> uint64_t {
    if (auto it = gpu_model.tensors.find(id); it != gpu_model.tensors.end()) {
      return it->second.GetMemorySizeInBytes();
    }
    if (auto it = gpu_model.const_tensors.find(id);
        it != gpu_model.const_tensors.end()) {
      return it->second.GetMemorySizeInBytes();
    }
    return 999999999ULL;
  };
  for (size_t ni = 0; ni < gpu_model.nodes.size(); ++ni) {
    const auto& node = gpu_model.nodes[ni];
    if (!node.gpu_operation) continue;
    // ML Drift BatchedMatMul (mat_mul_as_convolution / batched_mat_mul_as_fc)
    // batches along H (`different_weights_for_height=true`), NOT B.
    if (node.name.find("mat_mul_as_convolution") != std::string::npos ||
        node.name.find("batched_mat_mul_as_fc") != std::string::npos) {
      for (ml_drift::ValueId id : node.inputs) {
        if (auto it = gpu_model.tensors.find(id); it != gpu_model.tensors.end()) {
          EXPECT_EQ(it->second.GetBHWCShape().b, 1)
              << name << " node[" << ni << "] " << node.name
              << " has B=" << it->second.GetBHWCShape().b
              << " > 1 (ML Drift BatchedMatMul only batches along H!)";
        }
      }
    }
    const auto& op = *node.gpu_operation;
    std::map<std::string, ml_drift::GPUBufferDescriptor> bufs;
    std::map<std::string, uint64_t> obj_sizes;
    for (const auto& [k, obj] : op.args_.GetObjects()) {
      for (const auto& [rname, bdesc] : obj->GetGPUResources(info).buffers) {
        bufs[k + "_" + rname] = bdesc;
        if (const auto* bd = ml_drift::AsBufferDescriptor(obj.get())) {
          obj_sizes[k + "_" + rname] = bd->data.size();
        } else if (const auto* td = ml_drift::AsTensorDescriptor(obj.get())) {
          obj_sizes[k + "_" + rname] = td->GetMemorySizeInBytes();
        }
      }
    }
    for (const auto& [k, obj] : op.args_.GetObjectRefs()) {
      for (const auto& [rname, bdesc] : obj->GetGPUResources(info).buffers) {
        bufs[k + "_" + rname] = bdesc;
      }
    }
    for (size_t k = 0; k < node.inputs.size() && k < op.GetSrcTensorsNames().size(); ++k) {
      obj_sizes[op.GetSrcTensorsNames()[k] + "_buffer"] = tensor_bytes(node.inputs[k]);
    }
    for (size_t k = 0; k < node.outputs.size() && k < op.GetDstTensorsNames().size(); ++k) {
      obj_sizes[op.GetDstTensorsNames()[k] + "_buffer"] = tensor_bytes(node.outputs[k]);
    }
    int bidx = 0;
    for (const auto& [bk, bd] : bufs) {
      uint64_t sz = obj_sizes.count(bk) ? obj_sizes[bk] : 0;
      uint64_t elem_bytes = static_cast<uint64_t>(bd.element_size) *
                            ml_drift::SizeOf(bd.data_type);
      uint64_t min_bytes = elem_bytes;
      if (bd.memory_type == ml_drift::MemoryType::kConstant &&
          !bd.attributes.empty()) {
        min_bytes = elem_bytes * std::stoull(bd.attributes[0]);
      }
      EXPECT_GE(sz, min_bytes)
          << name << " node[" << ni << "] " << node.name << " binding=" << bidx
          << " " << bk << " actual_sz=" << sz << " min_bytes=" << min_bytes
          << " es=" << bd.element_size
          << " dt=" << static_cast<int>(bd.data_type)
          << " mt=" << static_cast<int>(bd.memory_type);
      ++bidx;
    }
  }
}

TEST(Sam2MlDriftTest, FullPipelineFramePackAndDepthLowerDirectly) {
  auto sink = [](const std::string& name,
                 const std::vector<sam2::TfTensor>& ins,
                 const std::vector<sam2::TfTensor>& outs) -> absl::Status {
    VerifyLowersToMlDrift(name, ins, outs);
    return ::testing::Test::HasFailure() ? absl::InternalError(name)
                                         : absl::OkStatus();
  };

  // 1. Frame pre/post-processing: preprocess + all 5 composite modes
  const auto geo = sam2_chain::FrameGeometry::For(985, 554);
  sam2_chain::FrameModelOptions opts;
  opts.specialized_composites = true;
  opts.fast_composite = true;
  ASSERT_TRUE(
      sam2_chain::AddFrameSignatures(sink, geo, /*image_size=*/384,
                                     /*depth_size=*/196, opts)
          .ok());

  // 2. Pack + GPU RelFeatures (rel_grid=48, depth)
  ASSERT_TRUE(sam2_chain::AddPackSignature(sink, /*image_size=*/384,
                                           /*depth_size=*/196, /*maps=*/true,
                                           /*feats=*/true, /*rel_grid=*/48)
                  .ok());
  // 2b. The live page's layout: no maps, GPU RelFeatures + GPU camera shift
  // (pixels + cam_prev in, cam_thumb out). Built in a separate sink call with
  // its own name so both pack variants are checked.
  ASSERT_TRUE(sam2_chain::AddPackSignature(
                  [&](const std::string&, const std::vector<sam2::TfTensor>& ins,
                      const std::vector<sam2::TfTensor>& outs) {
                    return sink("pack_cam", ins, outs);
                  },
                  /*image_size=*/384, /*depth_size=*/196,
                  /*maps=*/false, /*feats=*/true, /*rel_grid=*/0, /*cam=*/true)
                  .ok());

  // 3. Depth Anything V2 (grid=14, fp16_safe=true)
  sam2_chain::da2::Da2Config da2_cfg;
  da2_cfg.input_size = 384;
  da2_cfg.grid = 14;
  da2_cfg.fp16_safe = true;
  da2_cfg.use_sdpa_composite = true;
  da2_cfg.use_layer_norm_composite = true;
  sam2::WeightMap da2_weights;
  for (const auto& spec : sam2_chain::da2::GetDa2WeightSpecs(da2_cfg)) {
    size_t n = 1;
    for (int d : spec.shape) n *= static_cast<size_t>(d);
    std::vector<float> v(n, 0.01f);
    da2_weights.emplace(
        spec.name,
        sam2::TfTensor({.name = spec.name,
                        .type = Type::kFP32,
                        .shape = spec.shape,
                        .buffer = OwningCpuBuffer::Copy<Type::kFP32>(v)}));
  }
  ASSERT_TRUE(
      sam2_chain::da2::AddDepthSignature(sink, da2_cfg, da2_weights).ok());
}

TEST(Sam2MlDriftTest, AllSam2SignaturesLowerDirectlyToGpuModel) {
  s2v::Sam2VideoConfig cfg;
  cfg.image.image_size = 384;
  cfg.image.fold_no_mem_embed = false;
  cfg.image.use_sdpa_composite = true;
  cfg.image.use_layer_norm_composite = true;
  auto weights = sam2::MakeSyntheticWeights(cfg.image, /*seed=*/42);
  s2v::MakeSyntheticVideoWeights(cfg, /*seed=*/43, weights);

  // 1. encode
  {
    auto enc_in = sam2::MakeEncoderInputs(cfg.image);
    auto enc_out = sam2::BuildEncoder(cfg.image, enc_in, weights);
    VerifyLowersToMlDrift("encode_384", enc_in.AsList(), enc_out.AsList());
  }

  // 2. prompt1
  {
    s2v::ConstCache cache;
    auto dec_in = s2v::MakeVideoDecoderInputs(cfg);
    sam2::TfTensor pix_raw(
        {.name = "pix_raw",
         .type = Type::kFP32,
         .shape = {1, cfg.image.embed_grid(), cfg.image.embed_grid(),
                   cfg.hidden}});
    dec_in.pix_feat = pix_raw;
    auto out = s2v::BuildStep(cfg, dec_in, pix_raw, weights, /*multimask=*/true,
                              /*binarize_mode=*/1, &cache);
    VerifyLowersToMlDrift(
        "prompt1_384",
        {pix_raw, dec_in.feat_s1, dec_in.feat_s0, dec_in.sparse, dec_in.nomem},
        out.AsList());
  }

  // 3. batched trackb7_1 (7 objects, 1 memory slot)
  {
    s2v::ConstCache cache;
    const int B = 7, nmm = 1, hw = cfg.hw();
    s2v::MemCondInputs mc = s2v::MakeMemCondInputs(cfg, nmm);
    mc.mem_bank = sam2::TfTensor(
        {.name = "mem_bank",
         .type = Type::kFP32,
         .shape = {1, B * nmm, hw, cfg.mem_ch}});
    mc.slot_tpe = sam2::TfTensor(
        {.name = "slot_tpe",
         .type = Type::kFP32,
         .shape = {1, B * nmm, 1, cfg.mem_ch}});
    mc.ptr_tok = sam2::TfTensor(
        {.name = "ptr_tok",
         .type = Type::kFP32,
         .shape = {1, B, cfg.n_ptr(), cfg.mem_ch}});
    mc.ptr_pos = sam2::TfTensor(
        {.name = "ptr_pos",
         .type = Type::kFP32,
         .shape = {1, B, cfg.n_ptr(), cfg.mem_ch}});
    mc.key_mask = sam2::TfTensor(
        {.name = "key_mask",
         .type = Type::kFP32,
         .shape = {1, B, 1, cfg.mem_len(nmm)}});

    auto dec_in = s2v::MakeVideoDecoderInputs(cfg);
    dec_in.pix_feat = s2v::BuildMemCond(cfg, nmm, mc, weights, &cache, B);
    std::vector<float> zero_sparse(2 * cfg.hidden, 0.f);
    dec_in.sparse = sam2::TfTensor(
        {.type = Type::kFP32,
         .shape = {1, 2, cfg.hidden},
         .buffer = OwningCpuBuffer::Copy<Type::kFP32>(zero_sparse)});
    auto out = s2v::BuildStep(cfg, dec_in, mc.pix_raw, weights,
                              /*multimask=*/true, /*binarize_mode=*/0, &cache,
                              B);
    std::vector<sam2::TfTensor> ins = mc.AsList();
    ins.push_back(dec_in.feat_s1);
    ins.push_back(dec_in.feat_s0);
    ins.push_back(dec_in.nomem);
    VerifyLowersToMlDrift("trackb7_1_384", ins, out.AsList());
  }
}

// EdgeTAM weights with the export's names and shapes and constant values: the
// SAM 2 parts, plus the RepViT trunk (one block per stage) and the perceiver.
sam2::WeightMap MakeSyntheticEdgeTamWeights(const s2v::Sam2VideoConfig& cfg) {
  sam2::WeightMap w = sam2::MakeSyntheticWeights(cfg.image, /*seed=*/42);
  s2v::MakeSyntheticVideoWeights(cfg, /*seed=*/43, w);
  auto add = [&](const std::string& name, const std::vector<int>& shape) {
    size_t n = 1;
    for (int d : shape) n *= d;
    w[name] = sam2::TfTensor(
        {.name = name,
         .type = Type::kFP32,
         .shape = shape,
         .buffer = OwningCpuBuffer::Copy<Type::kFP32>(
             std::vector<float>(n, 0.02f))});
  };
  auto conv = [&](const std::string& name, int out, int in, int k = 1) {
    add(name + ".weight", {out, k, k, in});
    add(name + ".bias", {out});
  };
  auto dwconv = [&](const std::string& name, int ch) {
    add(name + ".weight", {1, 3, 3, ch});
    add(name + ".bias", {ch});
  };
  auto mlp = [&](const std::string& name, int ch) {
    conv(name + ".conv1", 2 * ch, ch);
    conv(name + ".conv2", ch, 2 * ch);
  };

  conv("trunk.stem.conv1", 24, 3, 3);
  conv("trunk.stem.conv2", 48, 24, 3);
  for (int s = 0, ch = 48; s < 4; ++s, ch *= 2) {
    const std::string stage = "trunk.stages_" + std::to_string(s);
    if (s > 0) {
      const std::string ds = stage + ".downsample";
      dwconv(ds + ".pre_block.token_mixer", ch / 2);
      mlp(ds + ".pre_block.channel_mixer", ch / 2);
      dwconv(ds + ".spatial_downsample", ch / 2);
      conv(ds + ".channel_downsample", ch, ch / 2);
      mlp(ds + ".ffn", ch);
    }
    dwconv(stage + ".blocks.0.token_mixer", ch);
    conv(stage + ".blocks.0.se.fc1", ch / 4, ch);
    conv(stage + ".blocks.0.se.fc2", ch, ch / 4);
    mlp(stage + ".blocks.0.channel_mixer", ch);
    conv("neck.convs." + std::to_string(3 - s), 256, ch);
  }

  const int mc = cfg.mem_ch, latents = cfg.slot_tokens / 2;
  const std::string sp = "spatial_perceiver.";
  add(sp + "latents_1d", {latents, mc});
  add(sp + "latents_2d", {latents, mc});
  auto norm = [&](const std::string& name) {
    add(name + ".weight", {mc});
    add(name + ".bias", {mc});
  };
  norm(sp + "layer_norm");
  for (int i = 0; i < 2; ++i) {
    const std::string l = sp + "layers." + std::to_string(i) + ".";
    for (const char* n : {"layer_norm_input", "layer_norm_latents",
                          "layer_norm_self", "mlp.layer_norm",
                          "self_mlp.layer_norm"}) {
      norm(l + n);
    }
    for (const char* a : {"cross_attention", "self_attention"}) {
      for (const char* q : {"q_proj", "k_proj", "v_proj", "o_proj"}) {
        add(l + a + "." + q + ".weight", {mc, mc});
      }
    }
    for (const char* m : {"mlp", "self_mlp"}) {
      add(l + m + ".up_proj.weight", {4 * mc, mc});
      add(l + m + ".down_proj.weight", {mc, 4 * mc});
    }
  }
  add("tables.mem_pos", {cfg.slot_tokens, mc});
  add("tables.perceiver_pos", {cfg.hw(), mc});
  add("tables.rope_cos_k", {cfg.slot_tokens, cfg.hidden});
  add("tables.rope_sin_k", {cfg.slot_tokens, cfg.hidden});
  return w;
}

// EdgeTAM reaches fusions SAM 2 does not, e.g. an elementwise op that ML Drift
// links into the tiled GEMM.
TEST(Sam2MlDriftTest, AllEdgeTamSignaturesLowerDirectlyToGpuModel) {
  s2v::Sam2VideoConfig cfg =
      litert::tensor::examples::edgetam::MakeEdgeTamConfig(512);
  cfg.image.use_sdpa_composite = true;
  cfg.image.use_layer_norm_composite = true;
  auto weights = MakeSyntheticEdgeTamWeights(cfg);
  std::vector<std::string> seen;
  auto sink = [&](const std::string& name,
                  const std::vector<sam2::TfTensor>& ins,
                  const std::vector<sam2::TfTensor>& outs) -> absl::Status {
    seen.push_back(name);
    VerifyLowersToMlDrift("edgetam_" + name, ins, outs);
    return absl::OkStatus();
  };
  auto st = sam2_chain::AddSam2Signatures(
      sink, cfg, weights, std::vector<float>(2 * cfg.hidden, 0.f),
      /*track_batches=*/{2, 6}, /*track_nmms=*/{1, 2}, /*max_clicks=*/2);
  ASSERT_TRUE(st.ok()) << st;
  EXPECT_GE(seen.size(), 6u);
}

// Lowers every signature with weights shared by name, as the web runtime does,
// and checks that each constant ends up with data of its own shape.
void VerifySharedWeights(const s2v::Sam2VideoConfig& cfg,
                         const sam2::WeightMap& weights, int tiled_mode) {
  ml_drift::GpuInfo info = MakeAppleWebGpuInfo();
  absl::flat_hash_map<std::string, ml_drift::TensorDescriptor> shared_descs;
  absl::flat_hash_set<std::string> uploaded_shared;

  auto sink = [&](const std::string& name,
                  const std::vector<sam2::TfTensor>& ins,
                  const std::vector<sam2::TfTensor>& outs) -> absl::Status {
    ml_drift::ModelHints hints;
    hints.Add(ml_drift::ModelHints::kFastTuning);
    ml_drift::GpuModelBuilder builder(
        info, hints, ml_drift::CalculationsPrecision::kF16,
        ml_drift::TensorStorageType::kBuffer);
    MlDriftBuildContext bctx;
    bctx.gpu_model_builder = &builder;
    bctx.default_float_type = ml_drift::DataType::kFloat16;
    bctx.shared_weight_descriptors = &shared_descs;

    std::vector<TensorHandle> out_handles(outs.begin(), outs.end());
    auto mapped = litert::tensor::AppendGpuModelBuilderWebGpuTiled(
        bctx, out_handles, tiled_mode);
    if (!mapped.ok()) return mapped.status();

    std::vector<ml_drift::ValueId> in_ids, out_ids;
    for (const auto& t : ins) {
      if (auto it = mapped->find(t.GetRaw()); it != mapped->end()) {
        in_ids.push_back(it->second.id);
      }
    }
    for (const auto& t : outs) {
      out_ids.push_back(mapped->at(t.GetRaw()).id);
    }
    ml_drift::GpuModel gpu_model;
    auto st = builder.GetGpuModel(in_ids, out_ids, &gpu_model);
    if (!st.ok()) return st;

    // Verify every signature input/output descriptor matches CanonicalDescriptor!
    auto check_canonical = [&](const std::vector<sam2::TfTensor>& ts, const char* dir) {
      for (const auto& t : ts) {
        auto mit = mapped->find(t.GetRaw());
        if (mit == mapped->end()) continue;
        auto tit = gpu_model.tensors.find(mit->second.id);
        if (tit == gpu_model.tensors.end()) continue;
        const auto& actual = tit->second;
        auto bhwc = litert::tensor::ShapeToBHWC(t.GetShape());
        ASSERT_TRUE(bhwc.ok());
        ml_drift::Layout exp_layout =
            bhwc->b == 1 ? ml_drift::Layout::kHWC : ml_drift::Layout::kBHWC;
        ml_drift::TensorDescriptor expected(
            ml_drift::DataType::kFloat16, ml_drift::TensorStorageType::kBuffer,
            exp_layout, ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
        expected.SetBHWCShape(*bhwc);
        if (!(actual == expected) || actual.GetBHWCShape() != expected.GetBHWCShape()) {
          ADD_FAILURE() << "DESCRIPTOR MISMATCH in " << name << " " << dir << " "
                        << t.GetName()
                        << " actual=" << ml_drift::ToStringWithShape(actual)
                        << " expected=" << ml_drift::ToStringWithShape(expected);
        }
      }
    };
    check_canonical(ins, "in");
    check_canonical(outs, "out");

    for (const auto& [wname, handle] : bctx.weight_name_to_handle) {
      auto cit = gpu_model.const_tensors.find(handle.id);
      if (cit == gpu_model.const_tensors.end()) continue;
      if (auto sdit = shared_descs.find(wname); sdit != shared_descs.end()) {
        EXPECT_EQ(sdit->second.GetBHWDCShape(), cit->second.GetBHWDCShape())
            << name << " '" << wname << "' names constants of two shapes";
      }
      if (!uploaded_shared.contains(wname)) {
        const ml_drift::TensorDescriptor* upload = &cit->second;
        auto sdit = shared_descs.find(wname);
        if (sdit != shared_descs.end() && !sdit->second.GetData().empty()) {
          upload = &sdit->second;
        }
        EXPECT_FALSE(upload->GetData().empty())
            << name << " shared weight '" << wname << "' has EMPTY data!";
        if (sdit != shared_descs.end()) {
          sdit->second = litert::tensor::CopyDescriptorWithoutData(sdit->second);
        }
        uploaded_shared.insert(wname);
      }
      gpu_model.const_tensors.erase(cit);
    }
    int empty_remaining = 0;
    for (const auto& [id, td] : gpu_model.const_tensors) {
      if (td.GetData().empty()) {
        ++empty_remaining;
        std::cout << "  EMPTY const_tensor in " << name << " id=" << id
                  << " bytes=" << td.GetMemorySizeInBytes() << std::endl;
      }
    }
    EXPECT_EQ(empty_remaining, 0) << name << " has empty const_tensors!";
    return absl::OkStatus();
  };

  auto st = sam2_chain::AddSam2Signatures(
      sink, cfg, weights, std::vector<float>(2 * cfg.hidden, 0.f),
      /*track_batches=*/{2, 6}, /*track_nmms=*/{1, 2}, /*max_clicks=*/2);
  ASSERT_TRUE(st.ok()) << st;
}

TEST(Sam2MlDriftTest, SharedWeightsNoEmptyConstTensors) {
  s2v::Sam2VideoConfig cfg;
  cfg.image.image_size = 384;
  cfg.image.use_sdpa_composite = true;
  cfg.image.use_layer_norm_composite = true;
  auto weights = sam2::MakeSyntheticWeights(cfg.image, /*seed=*/42);
  s2v::MakeSyntheticVideoWeights(cfg, /*seed=*/43, weights);
  VerifySharedWeights(cfg, weights, /*tiled_mode=*/0);
  VerifySharedWeights(cfg, weights, /*tiled_mode=*/1);
}

// The perceiver uses the same weights twice in one graph and bakes constants
// per batch size.
TEST(Sam2MlDriftTest, EdgeTamSharedWeightsNoEmptyConstTensors) {
  s2v::Sam2VideoConfig cfg =
      litert::tensor::examples::edgetam::MakeEdgeTamConfig(512);
  cfg.image.use_sdpa_composite = true;
  cfg.image.use_layer_norm_composite = true;
  auto weights = MakeSyntheticEdgeTamWeights(cfg);
  VerifySharedWeights(cfg, weights, /*tiled_mode=*/0);
  VerifySharedWeights(cfg, weights, /*tiled_mode=*/1);
}

}  // namespace

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
