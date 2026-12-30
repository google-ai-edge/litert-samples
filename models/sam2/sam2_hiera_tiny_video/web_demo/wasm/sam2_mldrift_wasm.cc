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

// Direct Tensor API -> ML Drift WebGPU WASM bindings for the full SAM 2 video
// pipeline (preprocess, encode, prompt, track/trackb, Depth Anything V2,
// composite_*, pack). Zero .tflite serialization, zero
// @litertjs/core: loads .safetensors weights directly, lowers Tensor API graphs
// straight into ml_drift::GpuModel -> ml_drift::webgpu::InferenceContext, and
// shares WGPUBuffers zero-copy across all stages and into JS WebGPU shaders.

#include <emscripten/bind.h>
#include <emscripten/em_js.h>
#include <emscripten/val.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "chain_graphs.h"
#include "da2_graph.h"
#include "host_plan.h"
#include "litert/cc/litert_environment.h"
#include "mldrift_webgpu_runtime.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_image/sam2_weights.h"
#include "models/sam2/sam2_hiera_tiny_video/tensor_api/sam2_video/sam2v_weights.h"
#include "sam2_pipeline.h"
#include "tensor/examples/gemma3/safetensor_loader.h"

namespace sam2_chain {
namespace {

using emscripten::val;
namespace sam2 = ::litert::tensor::examples::sam2;

int BufferId(const std::shared_ptr<LitertBuffer>& b) {
  return b ? MlDriftBufferJsId(b->tensor_buffer().Get()) : 0;
}

val Floats(const std::vector<float>& v) {
  val out = val::global("Float32Array").new_(v.size());
  out.call<void>("set", val(emscripten::typed_memory_view(v.size(), v.data())));
  return out;
}

std::vector<int> IntArray(const val& arr) {
  std::vector<int> out;
  if (arr.isNull() || arr.isUndefined()) return out;
  const int n = arr["length"].as<int>();
  out.reserve(n);
  for (int i = 0; i < n; ++i) out.push_back(arr[i].as<int>());
  return out;
}

}  // namespace

// clang-format off
EM_JS(uintptr_t, mld_import_js_device, (emscripten::EM_VAL dev_handle), {
  const dev = Emval.toValue(dev_handle);
  if (!dev) return 0;
  if (typeof WebGPU !== 'undefined') {
    if (WebGPU.importJsDevice) return WebGPU.importJsDevice(dev);
    if (WebGPU.mgrDevice && WebGPU.mgrDevice.create) return WebGPU.mgrDevice.create(dev);
  }
  return 0;
});
// clang-format on

class Sam2Chain {
 public:
  bool InitWebGpu(val js_device, std::string vendor, std::string architecture,
                  std::string device_name, std::string description, bool fp16) {
    const uintptr_t raw = mld_import_js_device(js_device.as_handle());
    return Check(MlDriftWebGpuInit(raw, vendor, architecture, device_name,
                                   description, fp16));
  }

  bool IsFp16() const { return MlDriftWebGpuIsFp16(); }
  bool IsDirectMlDrift() const { return true; }
  bool IsEdgeTam() const { return is_edgetam_; }

  // Direct Tensor API -> ML Drift WebGPU initialization from .safetensors
  // weights (zero .tflite). Lowers encode, prompt{1..max_clicks}, track{nmms},
  // and trackb{B}_{nmms} directly into ML Drift WebGPU.
  bool InitFromWeights(std::string weights_path, int image_size,
                       std::string host_consts_path, int nmm, val track_batches,
                       val track_nmms, int max_clicks, bool fp16) {
    auto consts = HostConsts::Load(host_consts_path);
    if (!consts.ok()) return Fail(consts.status());
    auto env = litert::Environment::Create({});
    if (!env) return Fail(absl::InternalError("Environment::Create failed"));
    env_ = std::make_shared<litert::Environment>(std::move(*env));
    fp16_ = fp16 && MlDriftWebGpuIsFp16();

    s2v::Sam2VideoConfig config;
    config.image.image_size = image_size;
    config.image.use_sdpa_composite = true;
    config.image.use_layer_norm_composite = true;
    WeightMap weights;  // SAM 2.1 or EdgeTAM (adapts `config`)
    if (auto st = s2v::LoadAnyVideoWeights(weights_path, config, weights);
        !st.ok()) {
      return Fail(st);
    }
    is_edgetam_ = config.perceiver;

    std::vector<int> batches = IntArray(track_batches);
    if (batches.empty()) batches = options_.track_batches;
    std::vector<int> nmms = IntArray(track_nmms);
    if (nmms.empty()) nmms = {nmm};
    const int clicks = max_clicks > 0 ? max_clicks : 4;

    // Eagerly compile `encode` + `prompt1` so initial click is instant; other
    // signatures (prompt2..k, trackb{B}_{n}) compile lazily on first run.
    std::vector<std::string> eager = {"encode", PromptSignature(1)};
    auto sam2_model = MlDriftBuildCompiledModel(
        env_,
        [&](const SignatureSink& sink) {
          return AddSam2Signatures(sink, config, weights, consts->track_sparse,
                                   batches, nmms, clicks);
        },
        fp16_, eager);
    if (!sam2_model.ok()) return Fail(sam2_model.status());

    PipelineOptions options = options_;
    options.nmm = nmm;
    if (!batches.empty()) options.track_batches = batches;
    options.compile_frame =
        [env = env_, fp16 = fp16_](
            const FrameGeometry& geo, int img_size, int depth_size,
            const FrameModelOptions& fopts, bool pack_maps, bool pack_feats, int rel_grid)
            -> absl::StatusOr<std::shared_ptr<litert::CompiledModel>> {
      return MlDriftBuildCompiledModel(
          env,
          [&](const SignatureSink& sink) -> absl::Status {
            if (auto st =
                    AddFrameSignatures(sink, geo, img_size, depth_size, fopts);
                !st.ok()) {
              return st;
            }
            return AddPackSignature(sink, img_size, depth_size, pack_maps, pack_feats, rel_grid,
                                    fopts.pack_cam);
          },
          fp16, {"preprocess"});
    };

    auto dummy_compile = [](const std::string& p)
        -> absl::StatusOr<std::shared_ptr<litert::CompiledModel>> {
      return absl::UnimplementedError(
          absl::StrCat("unexpected .tflite compile in direct ML Drift mode: ", p));
    };

    auto p = Sam2Pipeline::Create(env_, *sam2_model, *std::move(consts),
                                  dummy_compile, options);
    if (!p.ok()) return Fail(p.status());
    pipeline_ = std::move(*p);
    return true;
  }

  // Direct Depth Anything V2 from .safetensors weights (zero .tflite).
  bool SetDepthFromWeights(std::string weights_path, int grid, bool fp16) {
    if (!pipeline_ || !env_) {
      return Fail(absl::FailedPreconditionError("initFromWeights first"));
    }
    da2::Da2Config cfg;
    cfg.input_size = pipeline_->image_size();
    cfg.grid = grid > 0 ? grid : 19;
    cfg.fp16_safe = true;
    cfg.use_sdpa_composite = true;
    cfg.use_layer_norm_composite = true;
    WeightMap weights;
    if (auto st = sam2::LoadWeightSpecs(weights_path, da2::GetDa2WeightSpecs(cfg),
                                        weights);
        !st.ok()) {
      return Fail(st);
    }
    auto model = MlDriftBuildCompiledModel(
        env_,
        [&](const SignatureSink& sink) {
          return da2::AddDepthSignature(sink, cfg, weights);
        },
        fp16 && MlDriftWebGpuIsFp16());
    if (!model.ok()) return Fail(model.status());
    return Check(pipeline_->SetDepthModel(*model));
  }

  int DepthSize() const { return pipeline_ ? pipeline_->depth_size() : 0; }
  val ReadDepth(int t) {
    auto d = pipeline_->Depth(t);
    return d ? Read(*d) : val::null();
  }

  int ImageSize() const { return pipeline_ ? pipeline_->image_size() : 0; }
  void SetMemorySize(int nmm) { pipeline_->SetMemorySize(nmm); }
  void SetResultRetention(int frames) { pipeline_->SetResultRetention(frames); }
  void SetEffect(int effect, float stroke) {
    pipeline_->SetEffect(static_cast<Effect>(effect), stroke);
  }
  void ClearObject(int object) { pipeline_->ClearObject(object); }
  int CondFrame(int object) const { return pipeline_->cond_frame(object); }

  bool SetGeometry(int width, int height) {
    return Check(pipeline_->SetGeometry(width, height));
  }
  int FrameStride() const { return pipeline_->geometry().stride; }
  int FrameBuffer() const { return BufferId(pipeline_->frame()); }
  int OutputBuffer() const { return BufferId(pipeline_->output()); }
  int MaskBuffer(int object, int t) const {
    const FrameResult* r = pipeline_ ? pipeline_->Result(object, t) : nullptr;
    return r ? BufferId(r->low_mask) : 0;
  }

  bool Encode(int t) { return Check(pipeline_->Encode(t)); }

  void SetPipelineOptions(val batches, bool composite, bool pack_maps,
                          bool pack_feats) {
    options_.track_batches = IntArray(batches);
    options_.composite = composite;
    options_.pack_maps = pack_maps;
    options_.pack_feats = pack_feats;
  }
  void SetFastOptions(bool fast_composite, int rel_grid) {
    options_.fast_composite = fast_composite;
    options_.rel_grid = rel_grid;
  }
  // Pack(t) + GPU camera shift (2 floats at the end of the pack). Before init.
  void SetPackCamera(bool on) { options_.pack_cam = on; }
  bool EncodeWithDepth(int t, bool with_depth) {
    return Check(pipeline_->Encode(t, with_depth));
  }
  bool Pack(int t) { return Check(pipeline_->Pack(t)); }
  int PackedFloats() const {
    auto p = pipeline_ ? pipeline_->packed() : nullptr;
    if (!p) return 0;
    auto n = p->PackedSize();
    return n.ok() ? static_cast<int>(*n / sizeof(float)) : 0;
  }
  int PackedBuffer() const { return BufferId(pipeline_->packed()); }
  int PackedDepthFrame() const { return pipeline_->packed_depth_frame(); }
  val ReadPacked() {
    auto p = pipeline_->packed();
    return p ? Read(*p) : val::null();
  }
  void Reset() { pipeline_->Reset(); }

  bool Prompt(int object, int t, val clicks) {
    std::vector<Click> cs;
    const int n = clicks["length"].as<int>();
    for (int i = 0; i < n; ++i) {
      val c = clicks[i];
      cs.push_back(
          {c["x"].as<float>(), c["y"].as<float>(), c["label"].as<int>()});
    }
    return Check(pipeline_->Prompt(object, t, cs));
  }
  bool Track(int t) { return Check(pipeline_->Track(t)); }
  bool Composite(int t) { return Check(pipeline_->Composite(t)); }

  val TrackedObjects(int t) const {
    val out = val::array();
    for (int k : pipeline_->TrackedObjects(t)) out.call<void>("push", k);
    return out;
  }
  bool HasResult(int object, int t) const {
    return pipeline_->Result(object, t) != nullptr;
  }

  val ReadMask(int object, int t) {
    const FrameResult* r = pipeline_->Result(object, t);
    return r ? Read(*r->low_mask) : val::null();
  }
  val ReadMasks(val slots, int t) {
    const int n = slots["length"].as<int>();
    std::vector<LiteRtTensorBuffer> bufs(n, nullptr);
    for (int i = 0; i < n; ++i) {
      const int slot = slots[i].as<int>();
      const FrameResult* r = pipeline_->Result(slot, t);
      if (r && r->low_mask) bufs[i] = r->low_mask->tensor_buffer().Get();
    }
    auto batch = MlDriftReadFloatBuffersBatch(bufs);
    if (!batch.ok()) {
      Fail(batch.status());
      val res = val::array();
      for (int i = 0; i < n; ++i) res.call<void>("push", val::null());
      return res;
    }
    val res = val::array();
    for (int i = 0; i < n; ++i) {
      res.call<void>("push", bufs[i] ? Floats((*batch)[i]) : val::null());
    }
    return res;
  }
  val ReadScores(int object, int t) {
    const FrameResult* r = pipeline_->Result(object, t);
    if (!r) return val::null();
    auto batch = MlDriftReadFloatBuffersBatch(
        {r->object_score->tensor_buffer().Get(),
         r->iou->tensor_buffer().Get()});
    if (!batch.ok() || (*batch)[0].empty() || (*batch)[1].empty()) {
      return val::null();
    }
    return Floats({(*batch)[0][0], (*batch)[1][0]});
  }
  void Flush() { MlDriftFlush(); }
  val ReadPixels() {
    auto px = pipeline_->pixels();
    return px.ok() ? Read(**px) : val::null();
  }
  val ReadOutput() { return Read(*pipeline_->output()); }

  void SetTiledGemmMode(int mode) { MlDriftSetTiledGemmMode(mode); }
  void SetProfileMode(std::string mode) { MlDriftSetProfileMode(mode); }
  val TakeProfiles() {
    val out = val::array();
    for (const auto& r : MlDriftTakeProfiles()) {
      val o = val::object();
      o.set("key", r.key);
      o.set("run", r.run_ms);
      o.set("copy", 0.0);
      o.set("copied", 0);
      o.set("gpu", r.gpu_ms);
      out.call<void>("push", o);
    }
    return out;
  }
  val TakeOpProfiles() {
    val out = val::array();
    for (const auto& sp : MlDriftTakeOpProfiles()) {
      val o = val::object();
      o.set("sig", sp.sig);
      o.set("totalMs", sp.total_ms);
      val by_op = val::array();
      for (const auto& op : sp.by_op) {
        val e = val::object();
        e.set("name", op.name);
        e.set("count", op.count);
        e.set("ms", op.ms);
        by_op.call<void>("push", e);
      }
      o.set("byOp", by_op);
      val top_nodes = val::array();
      for (const auto& nd : sp.top_nodes) {
        val e = val::object();
        e.set("idx", nd.idx);
        e.set("name", nd.name);
        e.set("ms", nd.ms);
        top_nodes.call<void>("push", e);
      }
      o.set("topNodes", top_nodes);
      out.call<void>("push", o);
    }
    return out;
  }
  void WaitQueueDone() { MlDriftWaitQueueDone(); }

  val GpuBufferStats() const {
    const auto st = MlDriftGpuBufferStats();
    val o = val::object();
    o.set("count", st.count);
    o.set("mb", st.mb);
    return o;
  }

  val Times() const {
    val o = val::object();
    const StageTimes& t = pipeline_->last_times();
    o.set("encode", t.encode_ms);
    o.set("step", t.step_ms);
    o.set("composite", t.composite_ms);
    o.set("depth", t.depth_ms);
    return o;
  }
  std::string LastError() const { return error_; }

 private:
  bool Fail(const absl::Status& st) {
    error_ = std::string(st.message());
    return false;
  }
  bool Check(const absl::Status& st) { return st.ok() ? true : Fail(st); }
  val Read(LitertBuffer& b) {
    auto v = ReadFloats(b);
    if (!v.ok()) {
      Fail(v.status());
      return val::null();
    }
    return Floats(*v);
  }

  std::shared_ptr<litert::Environment> env_;
  std::unique_ptr<Sam2Pipeline> pipeline_;
  PipelineOptions options_;
  bool fp16_ = true;
  bool is_edgetam_ = false;
  std::string error_;
};

}  // namespace sam2_chain

EMSCRIPTEN_BINDINGS(sam2_mldrift) {
  using emscripten::async;
  using sam2_chain::Sam2Chain;
  emscripten::class_<Sam2Chain>("Sam2Chain")
      .constructor<>()
      .function("initWebGpu", &Sam2Chain::InitWebGpu)
      .function("isFp16", &Sam2Chain::IsFp16)
      .function("isDirectMlDrift", &Sam2Chain::IsDirectMlDrift)
      .function("isEdgeTam", &Sam2Chain::IsEdgeTam)
      .function("initFromWeights", &Sam2Chain::InitFromWeights, async())
      .function("setDepthFromWeights", &Sam2Chain::SetDepthFromWeights, async())
      .function("depthSize", &Sam2Chain::DepthSize)
      .function("readDepth", &Sam2Chain::ReadDepth, async())
      .function("imageSize", &Sam2Chain::ImageSize)
      .function("setMemorySize", &Sam2Chain::SetMemorySize)
      .function("setResultRetention", &Sam2Chain::SetResultRetention)
      .function("setEffect", &Sam2Chain::SetEffect)
      .function("clearObject", &Sam2Chain::ClearObject)
      .function("condFrame", &Sam2Chain::CondFrame)
      .function("setGeometry", &Sam2Chain::SetGeometry, async())
      .function("frameStride", &Sam2Chain::FrameStride)
      .function("frameBuffer", &Sam2Chain::FrameBuffer)
      .function("outputBuffer", &Sam2Chain::OutputBuffer)
      .function("maskBuffer", &Sam2Chain::MaskBuffer)
      .function("encode", &Sam2Chain::Encode, async())
      .function("setPipelineOptions", &Sam2Chain::SetPipelineOptions)
      .function("setFastOptions", &Sam2Chain::SetFastOptions)
      .function("encodeWithDepth", &Sam2Chain::EncodeWithDepth, async())
      .function("pack", &Sam2Chain::Pack, async())
      .function("setPackCamera", &Sam2Chain::SetPackCamera)
      .function("packedFloats", &Sam2Chain::PackedFloats)
      .function("packedBuffer", &Sam2Chain::PackedBuffer)
      .function("packedDepthFrame", &Sam2Chain::PackedDepthFrame)
      .function("readPacked", &Sam2Chain::ReadPacked, async())
      .function("reset", &Sam2Chain::Reset)
      .function("prompt", &Sam2Chain::Prompt, async())
      .function("track", &Sam2Chain::Track, async())
      .function("composite", &Sam2Chain::Composite, async())
      .function("trackedObjects", &Sam2Chain::TrackedObjects)
      .function("hasResult", &Sam2Chain::HasResult)
      .function("readMask", &Sam2Chain::ReadMask, async())
      .function("readMasks", &Sam2Chain::ReadMasks, async())
      .function("readScores", &Sam2Chain::ReadScores, async())
      .function("readPixels", &Sam2Chain::ReadPixels, async())
      .function("readOutput", &Sam2Chain::ReadOutput, async())
      .function("setTiledGemmMode", &Sam2Chain::SetTiledGemmMode)
      .function("setProfileMode", &Sam2Chain::SetProfileMode)
      .function("takeProfiles", &Sam2Chain::TakeProfiles)
      .function("takeOpProfiles", &Sam2Chain::TakeOpProfiles)
      .function("flush", &Sam2Chain::Flush)
      .function("waitQueueDone", &Sam2Chain::WaitQueueDone, async())
      .function("gpuBufferStats", &Sam2Chain::GpuBufferStats)
      .function("times", &Sam2Chain::Times)
      .function("lastError", &Sam2Chain::LastError);
  emscripten::function("maxObjects", +[] { return sam2_chain::kMaxObjects; });
}
