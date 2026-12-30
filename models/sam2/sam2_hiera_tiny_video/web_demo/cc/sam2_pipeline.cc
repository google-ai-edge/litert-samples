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

#include "sam2_pipeline.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "chain_graphs.h"
#include "host_plan.h"
#include "tensor/backends/tflite/tflite_flatbuffer_conversion.h"

namespace sam2_chain {
namespace {

using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point a) {
  return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

#define RETURN_IF_ERROR(expr)              \
  do {                                     \
    if (auto _st = (expr); !_st.ok()) return _st; \
  } while (0)
#define ASSIGN_OR_RETURN_IMPL(tmp, lhs, expr) \
  auto tmp = (expr);                          \
  if (!tmp.ok()) return tmp.status();         \
  lhs = std::move(*tmp)
// Free buffers kept per shape for reuse (3 objects x a few frames in flight).
constexpr size_t kMaxPooledPerShape = 32;

#define CONCAT_(a, b) a##b
#define CONCAT(a, b) CONCAT_(a, b)
#define ASSIGN_OR_RETURN(lhs, expr) \
  ASSIGN_OR_RETURN_IMPL(CONCAT(_so_, __LINE__), lhs, expr)

std::string DescKey(const HardwareBufferDescriptor& d) {
  return absl::StrCat(static_cast<int>(d.buffer_type), ":",
                      static_cast<int>(d.element_type), ":",
                      absl::StrJoin(d.shape, "x"), ":", d.PackedBytes());
}

}  // namespace

absl::Status WriteFloats(LitertBuffer& buffer, const std::vector<float>& data) {
  auto st = buffer.tensor_buffer().Write<float>(
      litert::Span<const float>(data.data(), data.size()));
  if (!st) return absl::InternalError(st.Error().Message());
  return absl::OkStatus();
}

absl::StatusOr<std::vector<float>> ReadFloats(LitertBuffer& buffer) {
  auto size = buffer.tensor_buffer().PackedSize();
  if (!size) return absl::InternalError(size.Error().Message());
  std::vector<float> out(*size / sizeof(float));
  auto st = buffer.tensor_buffer().Read<float>(
      litert::Span<float>(out.data(), out.size()));
  if (!st) return absl::InternalError(st.Error().Message());
  return out;
}

Sam2Pipeline::Sam2Pipeline(std::shared_ptr<litert::Environment> env,
                           std::shared_ptr<litert::CompiledModel> sam2,
                           HostConsts consts, ModelCompiler compile,
                           PipelineOptions options)
    : env_(std::move(env)),
      sam2_(std::move(sam2)),
      consts_(std::move(consts)),
      compile_(std::move(compile)),
      options_(std::move(options)),
      nmm_(options_.nmm) {}

absl::StatusOr<std::unique_ptr<Sam2Pipeline>> Sam2Pipeline::Create(
    std::shared_ptr<litert::Environment> env,
    std::shared_ptr<litert::CompiledModel> sam2_model, HostConsts consts,
    ModelCompiler compile, PipelineOptions options) {
  if (options.nmm != 1 && options.nmm != 2 && options.nmm != 7) {
    return absl::InvalidArgumentError("nmm must be 1, 2 or 7");
  }
  std::unique_ptr<Sam2Pipeline> p(new Sam2Pipeline(
      std::move(env), std::move(sam2_model), std::move(consts),
      std::move(compile), std::move(options)));
  RETURN_IF_ERROR(p->Init());
  return p;
}

absl::StatusOr<std::shared_ptr<SignatureStage>> Sam2Pipeline::Sam2Stage(
    const std::string& name, const std::string& signature) {
  return SignatureStage::Create(name, sam2_, signature);
}

absl::StatusOr<std::shared_ptr<SignatureStage>> Sam2Pipeline::FrameStage(
    const std::string& name, const std::string& signature) {
  return SignatureStage::Create(name, frame_model_, signature);
}

absl::Status Sam2Pipeline::Init() {
  ASSIGN_OR_RETURN(encode_, Sam2Stage("encode", "encode"));
  encode_->SetEnvironment(env_);
  ASSIGN_OR_RETURN(auto pixels, encode_->GetInputDescriptor("pixels"));
  size_ = pixels.shape[1];
  hw_ = (size_ / 16) * (size_ / 16);

  // Descriptors of the per-frame buffers the pipeline owns (all prompt / track
  // signatures share every step output shape; probe track{nmm_} first, falling
  // back to track7 / track2 / track1 so minimal models don't need track7).
  std::shared_ptr<SignatureStage> tprobe;
  for (int cand : {nmm_, 7, 2, 1}) {
    auto s = Sam2Stage("probe", TrackSignature(cand));
    if (s.ok()) {
      tprobe = std::move(*s);
      break;
    }
  }
  if (!tprobe) {
    return absl::NotFoundError("SAM 2 model has no track{1,2,7} signature");
  }
  auto& t7 = tprobe;
  ASSIGN_OR_RETURN(mem_desc_, t7->GetOutputDescriptor("mem"));
  ASSIGN_OR_RETURN(ptr_desc_, t7->GetOutputDescriptor("ptr"));
  ASSIGN_OR_RETURN(mask_desc_, t7->GetOutputDescriptor("low_mask"));
  ASSIGN_OR_RETURN(score_desc_, t7->GetOutputDescriptor("object_score"));
  ASSIGN_OR_RETURN(auto nomem_desc, t7->GetInputDescriptor("nomem"));
  ASSIGN_OR_RETURN(auto mem_in, t7->GetInputDescriptor(MemInput(0)));
  ASSIGN_OR_RETURN(auto ptr_in, t7->GetInputDescriptor(PtrInput(0)));
  // Tokens per memory slot, from the model: (S/16)^2 for SAM 2, the Spatial
  // Perceiver's 512 latents for EdgeTAM.
  hw_ = mem_in.shape[1];

  // Constants: nomem flags, finite fillers for unused memory slots.
  ASSIGN_OR_RETURN(one_, AllocateLike(env_, nomem_desc));
  ASSIGN_OR_RETURN(zero_, AllocateLike(env_, nomem_desc));
  RETURN_IF_ERROR(WriteFloats(*one_, {1.f}));
  RETURN_IF_ERROR(WriteFloats(*zero_, {0.f}));
  ASSIGN_OR_RETURN(zero_mem_, AllocateLike(env_, mem_in));
  ASSIGN_OR_RETURN(zero_ptr_, AllocateLike(env_, ptr_in));
  RETURN_IF_ERROR(WriteFloats(
      *zero_mem_, std::vector<float>(static_cast<size_t>(hw_) * kMemCh, 0.f)));
  RETURN_IF_ERROR(WriteFloats(*zero_ptr_, std::vector<float>(kHidden, 0.f)));

  for (auto& e : encoded_) {
    ASSIGN_OR_RETURN(e.pix_raw, AllocateLike(env_, *encode_->GetOutputDescriptor("pix_raw")));
    ASSIGN_OR_RETURN(e.feat_s1, AllocateLike(env_, *encode_->GetOutputDescriptor("feat_s1")));
    ASSIGN_OR_RETURN(e.feat_s0, AllocateLike(env_, *encode_->GetOutputDescriptor("feat_s0")));
  }
  return absl::OkStatus();
}

absl::Status Sam2Pipeline::SetDepthModel(
    std::shared_ptr<litert::CompiledModel> model) {
  ASSIGN_OR_RETURN(auto probe, SignatureStage::Create("depth_probe", model, "depth"));
  ASSIGN_OR_RETURN(auto in, probe->GetInputDescriptor("pixels"));
  if (in.shape.size() != 4 || in.shape[1] != size_) {
    return absl::InvalidArgumentError(absl::StrCat(
        "depth model reads ", in.shape.size() == 4 ? in.shape[1] : -1,
        " px pixels, the SAM 2 model writes ", size_));
  }
  ASSIGN_OR_RETURN(depth_desc_, probe->GetOutputDescriptor("depth"));
  depth_size_ = depth_desc_.shape[1];
  depth_model_ = std::move(model);
  ASSIGN_OR_RETURN(zero_depth_, AllocateLike(env_, depth_desc_));
  RETURN_IF_ERROR(WriteFloats(
      *zero_depth_,
      std::vector<float>(static_cast<size_t>(depth_size_) * depth_size_, 0.f)));
  return absl::OkStatus();
}

std::shared_ptr<LitertBuffer> Sam2Pipeline::Depth(int t) const {
  auto it = depth_.find(t);
  return it == depth_.end() ? nullptr : it->second;
}

absl::StatusOr<std::shared_ptr<LitertBuffer>> Sam2Pipeline::NewDepth(int t) {
  if (auto old = depth_.find(t); old != depth_.end()) {
    Release(std::move(old->second));
    depth_.erase(old);
  }
  ASSIGN_OR_RETURN(auto b, Alloc(depth_desc_));
  depth_[t] = b;
  return b;
}

void Sam2Pipeline::EvictDepth(int t) {
  if (retention_ < 0) return;
  for (auto it = depth_.begin(); it != depth_.end();) {
    if (it->first < t - retention_) {
      Release(std::move(it->second));
      it = depth_.erase(it);
    } else {
      ++it;
    }
  }
}

const char* Sam2Pipeline::CompositeSignature() const {
  switch (effect_) {
    case Effect::kOverlay:
      return "composite_overlay";
    case Effect::kSpotlight:
    case Effect::kCutout:
      return "composite_matte";
    case Effect::kDepth:
      return depth_model_ ? "composite_depth" : "composite_overlay";
    case Effect::kBokeh:
      return depth_model_ ? "composite_bokeh" : "composite_overlay";
  }
  return "composite";
}

absl::Status Sam2Pipeline::EnsurePreprocess(int t) {
  if (!preprocess_chain_) return absl::FailedPreconditionError("SetGeometry first");
  if (pixels_frame_ == t) return absl::OkStatus();
  RETURN_IF_ERROR(pre_only_->SetOutputBuffer("pixels", pixels_));
  RETURN_IF_ERROR(preprocess_chain_->Execute());
  pixels_frame_ = t;
  return absl::OkStatus();
}

absl::Status Sam2Pipeline::EnsureDepth(int t) {
  if (!depth_on_ || !depth_chain_ || depth_.count(t)) return absl::OkStatus();
  const auto t0 = Clock::now();
  RETURN_IF_ERROR(EnsurePreprocess(t));
  ASSIGN_OR_RETURN(auto b, NewDepth(t));
  RETURN_IF_ERROR(depth_only_->SetInputBuffer("pixels", pixels_));
  RETURN_IF_ERROR(depth_only_->SetOutputBuffer("depth", b));
  RETURN_IF_ERROR(depth_chain_->Execute());
  EvictDepth(t);
  times_.depth_ms = Ms(t0);
  return absl::OkStatus();
}

absl::StatusOr<Sam2Pipeline::Chain*> Sam2Pipeline::DisplayChain(
    const std::string& sig) {
  auto it = display_chains_.find(sig);
  if (it != display_chains_.end()) return it->second.get();
  auto c = std::make_unique<Chain>();
  ASSIGN_OR_RETURN(c->composite, FrameStage("composite", sig));
  ModelChain::Builder b;
  b.WithEnvironment(env_).AddStage(c->composite);
  ASSIGN_OR_RETURN(auto chain, b.Build());
  c->chain = std::make_unique<ModelChain>(std::move(chain));
  Chain* raw = c.get();
  display_chains_[sig] = std::move(c);
  return raw;
}

absl::Status Sam2Pipeline::SetGeometry(int width, int height) {
  if (width <= 0 || height <= 0) {
    return absl::InvalidArgumentError("empty frame geometry");
  }
  geo_ = FrameGeometry::For(width, height);

  // Author the frame model for this geometry with the Tensor API.
  FrameModelOptions fopts;
  fopts.specialized_composites = true;
  fopts.fast_composite = options_.fast_composite;
  fopts.pack_cam = options_.pack_cam;
  if (options_.compile_frame) {
    ASSIGN_OR_RETURN(
        frame_model_,
        options_.compile_frame(geo_, size_, depth_size_, fopts, options_.pack_maps,
                               options_.pack_feats, options_.rel_grid));
  } else {
    ModelFactory factory;
    RETURN_IF_ERROR(AddFrameSignatures(factory, geo_, size_, depth_size_, fopts));
    RETURN_IF_ERROR(AddPackSignature(factory, size_, depth_size_,
                                     options_.pack_maps, options_.pack_feats,
                                     options_.rel_grid, options_.pack_cam));
    const std::string path = absl::StrCat(options_.scratch_dir, "/sam2_frame_",
                                          width, "x", height, ".tflite");
    RETURN_IF_ERROR(factory.Save(path));
    ASSIGN_OR_RETURN(frame_model_, compile_(path));
  }

  // Reset state that depends on the geometry.
  step_chains_.clear();
  display_chains_.clear();
  for (int k = 0; k < kMaxObjects; ++k) ClearObject(k);
  for (auto& e : encoded_) e.t = -1;
  pixels_frame_ = -1;
  for (auto& [f, b] : depth_) Release(std::move(b));
  depth_.clear();

  // Standalone preprocess chain + shared pixels_ buffer (reused by encode,
  // depth_only so preprocess never runs twice on the same frame).
  ASSIGN_OR_RETURN(pre_only_, FrameStage("preprocess", "preprocess"));
  ASSIGN_OR_RETURN(auto frame_desc, pre_only_->GetInputDescriptor("frame"));
  ASSIGN_OR_RETURN(frame_, AllocateLike(env_, frame_desc));
  ASSIGN_OR_RETURN(auto pixels_desc, pre_only_->GetOutputDescriptor("pixels"));
  ASSIGN_OR_RETURN(pixels_, AllocateLike(env_, pixels_desc));
  {
    ModelChain::Builder b;
    b.WithEnvironment(env_).AddStage(pre_only_);
    ASSIGN_OR_RETURN(auto chain, b.Build());
    preprocess_chain_ = std::make_unique<ModelChain>(std::move(chain));
    RETURN_IF_ERROR(preprocess_chain_->SetInputBuffer("frame", frame_));
    RETURN_IF_ERROR(pre_only_->SetOutputBuffer("pixels", pixels_));
  }

  // Encoder chain: preprocess -> encode (sharing pixels_).
  ASSIGN_OR_RETURN(pre_enc_, FrameStage("preprocess", "preprocess"));
  {
    ModelChain::Builder b;
    b.WithEnvironment(env_).AddStage(pre_enc_).AddStage(encode_).Connect(
        "preprocess", "pixels", "encode", "pixels");
    ASSIGN_OR_RETURN(auto chain, b.Build());
    encoder_chain_ = std::make_unique<ModelChain>(std::move(chain));
    RETURN_IF_ERROR(encoder_chain_->SetInputBuffer("frame", frame_));
    RETURN_IF_ERROR(pre_enc_->SetOutputBuffer("pixels", pixels_));
    RETURN_IF_ERROR(encode_->SetInputBuffer("pixels", pixels_));
  }

  // Probe composite descriptors + allocate display buffers.
  ASSIGN_OR_RETURN(auto comp_probe, FrameStage("composite", "composite_overlay"));
  ASSIGN_OR_RETURN(auto out_desc, comp_probe->GetOutputDescriptor("rgb"));
  ASSIGN_OR_RETURN(output_, AllocateLike(env_, out_desc));
  ASSIGN_OR_RETURN(auto fx_desc, comp_probe->GetInputDescriptor("fx"));
  ASSIGN_OR_RETURN(fx_, AllocateLike(env_, fx_desc));
  ASSIGN_OR_RETURN(auto mask_in, comp_probe->GetInputDescriptor(MaskInput(0)));
  ASSIGN_OR_RETURN(empty_mask_, AllocateLike(env_, mask_in));
  RETURN_IF_ERROR(WriteFloats(
      *empty_mask_, std::vector<float>(mask_in.PackedBytes() / 4, -1024.f)));
  SetEffect(effect_, 3.f);

  if (depth_model_) {
    // preprocess -> {encode, depth}: one chain run, `pixels_` fanned out to
    // both consumers from one buffer.
    ASSIGN_OR_RETURN(pre_enc_d_, FrameStage("preprocess", "preprocess"));
    ASSIGN_OR_RETURN(encode_d_, Sam2Stage("encode", "encode"));
    ASSIGN_OR_RETURN(depth_d_, SignatureStage::Create("depth", depth_model_, "depth"));
    {
      ModelChain::Builder b;
      b.WithEnvironment(env_).AddStage(pre_enc_d_).AddStage(encode_d_).AddStage(depth_d_)
          .Connect("preprocess", "pixels", "encode", "pixels")
          .Connect("preprocess", "pixels", "depth", "pixels");
      ASSIGN_OR_RETURN(auto chain, b.Build());
      encoder_depth_chain_ = std::make_unique<ModelChain>(std::move(chain));
      RETURN_IF_ERROR(encoder_depth_chain_->SetInputBuffer("frame", frame_));
      RETURN_IF_ERROR(pre_enc_d_->SetOutputBuffer("pixels", pixels_));
      RETURN_IF_ERROR(encode_d_->SetInputBuffer("pixels", pixels_));
      RETURN_IF_ERROR(depth_d_->SetInputBuffer("pixels", pixels_));
    }
    // Depth-only stage: reads the shared `pixels_` buffer directly (zero
    // duplicate preprocess when Encode(t) already preprocessed frame t).
    ASSIGN_OR_RETURN(depth_only_, SignatureStage::Create("depth", depth_model_, "depth"));
    {
      ModelChain::Builder b;
      b.WithEnvironment(env_).AddStage(depth_only_);
      ASSIGN_OR_RETURN(auto chain, b.Build());
      depth_chain_ = std::make_unique<ModelChain>(std::move(chain));
      RETURN_IF_ERROR(depth_only_->SetInputBuffer("pixels", pixels_));
    }
  }

  {
    ASSIGN_OR_RETURN(pack_, FrameStage("pack", "pack"));
    ASSIGN_OR_RETURN(auto pd, pack_->GetOutputDescriptor("packed"));
    ASSIGN_OR_RETURN(packed_, AllocateLike(env_, pd));
    ASSIGN_OR_RETURN(absent_score_, AllocateLike(env_, score_desc_));
    ASSIGN_OR_RETURN(absent_iou_, AllocateLike(env_, score_desc_));
    RETURN_IF_ERROR(WriteFloats(*absent_score_, {-1024.f}));
    RETURN_IF_ERROR(WriteFloats(*absent_iou_, {0.f}));
    if (options_.pack_cam) {
      ASSIGN_OR_RETURN(auto cd, pack_->GetOutputDescriptor("cam_thumb"));
      const int t = CamThumbSize(size_);
      for (auto& b : cam_thumb_) {
        ASSIGN_OR_RETURN(b, AllocateLike(env_, cd));
        RETURN_IF_ERROR(WriteFloats(*b, std::vector<float>(t * t, 0.f)));
      }
      cam_idx_ = 0;
    }
    RETURN_IF_ERROR(pack_->SetOutputBuffer("packed", packed_));
    ModelChain::Builder b;
    b.WithEnvironment(env_).AddStage(pack_);
    ASSIGN_OR_RETURN(auto chain, b.Build());
    pack_chain_ = std::make_unique<ModelChain>(std::move(chain));
  }
  return absl::OkStatus();
}

void Sam2Pipeline::SetEffect(Effect effect, float stroke_px) {
  effect_ = effect;
  depth_on_ = UsesDepth(effect) && depth_model_ != nullptr;
  if (!fx_) return;
  auto fx = EffectParams(effect, stroke_px);
  (void)WriteFloats(*fx_, std::vector<float>(fx.begin(), fx.end()));
}

absl::StatusOr<std::shared_ptr<LitertBuffer>> Sam2Pipeline::pixels() const {
  if (!pixels_) return absl::NotFoundError("pixels not allocated");
  return pixels_;
}

const Sam2Pipeline::EncodedFrame* Sam2Pipeline::Encoded(int t) const {
  for (const auto& e : encoded_) {
    if (e.t == t) return &e;
  }
  return nullptr;
}

absl::Status Sam2Pipeline::Encode(int t, bool want_depth) {
  if (!encoder_chain_) return absl::FailedPreconditionError("SetGeometry first");
  if (Encoded(t)) return EnsureDepth(t);
  const auto t0 = Clock::now();
  EncodedFrame& e = encoded_[next_encoded_];
  next_encoded_ ^= 1;
  e.t = -1;
  // With a depth effect on (or want_depth) and frame t's depth not yet
  // computed, one chain run produces both the SAM 2 features and the depth.
  const bool with_depth = (depth_on_ || want_depth) && encoder_depth_chain_ &&
                          !depth_.count(t);
  SignatureStage& enc = with_depth ? *encode_d_ : *encode_;
  RETURN_IF_ERROR(enc.SetOutputBuffer("pix_raw", e.pix_raw));
  RETURN_IF_ERROR(enc.SetOutputBuffer("feat_s1", e.feat_s1));
  RETURN_IF_ERROR(enc.SetOutputBuffer("feat_s0", e.feat_s0));
  if (with_depth) {
    ASSIGN_OR_RETURN(auto d, NewDepth(t));
    RETURN_IF_ERROR(depth_d_->SetOutputBuffer("depth", d));
    RETURN_IF_ERROR(encoder_depth_chain_->Execute());
    EvictDepth(t);
  } else {
    RETURN_IF_ERROR(encoder_chain_->Execute());
  }
  pixels_frame_ = t;
  e.t = t;
  times_.encode_ms = Ms(t0);
  return absl::OkStatus();
}

absl::StatusOr<std::shared_ptr<LitertBuffer>> Sam2Pipeline::Alloc(
    const HardwareBufferDescriptor& desc) {
  auto& free = pool_[DescKey(desc)];
  if (!free.empty()) {
    auto b = std::move(free.back());
    free.pop_back();
    return b;
  }
  return AllocateLike(env_, desc);
}

void Sam2Pipeline::Release(std::shared_ptr<LitertBuffer> buffer) {
  if (!buffer) return;
  // Only recycle buffers nobody else holds (a chain may still be bound).
  if (buffer.use_count() > 1) return;
  auto type = buffer->BufferType();
  auto packed = buffer->PackedSize();
  auto tensor_type = buffer->tensor_buffer().TensorType();
  if (!type.ok() || !packed.ok() || !tensor_type) return;
  HardwareBufferDescriptor d;
  d.buffer_type = *type;
  d.element_type = tensor_type->ElementType();
  auto dims = tensor_type->Layout().Dimensions();
  d.shape.assign(dims.begin(), dims.end());
  d.size_bytes = *packed;
  // A small free list per shape covers steady-state reuse (tracking, camera);
  // beyond it the buffer is dropped, which frees it (e.g. a Reset of an
  // object with results for a whole clip).
  auto& free = pool_[DescKey(d)];
  if (free.size() < kMaxPooledPerShape) free.push_back(std::move(buffer));
}

void Sam2Pipeline::Reset() {
  for (int k = 0; k < kMaxObjects; ++k) ClearObject(k);
  for (auto& e : encoded_) e.t = -1;
  pixels_frame_ = -1;
  for (auto& [f, b] : depth_) Release(std::move(b));
  depth_.clear();
  packed_depth_frame_ = -1;
}

void Sam2Pipeline::ClearObject(int object) {
  ObjectState& o = objects_[object];
  for (auto& [f, b] : o.mem) Release(std::move(b));
  for (auto& [f, b] : o.ptr) Release(std::move(b));
  for (auto& [f, r] : o.results) {
    Release(std::move(r.low_mask));
    Release(std::move(r.object_score));
    Release(std::move(r.iou));
  }
  o = ObjectState{};
}

void Sam2Pipeline::Evict(ObjectState& o, int t) {
  // Memory: the conditioning frame + the last 6 frames (nmm 7), pointers:
  // the last 15 — whatever nmm the user switches to next.
  for (auto it = o.mem.begin(); it != o.mem.end();) {
    if (it->first != o.cond_frame && it->first < t - 6) {
      Release(std::move(it->second));
      it = o.mem.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = o.ptr.begin(); it != o.ptr.end();) {
    if (it->first != o.cond_frame && it->first < t - (kNumPtrFrames - 1)) {
      Release(std::move(it->second));
      it = o.ptr.erase(it);
    } else {
      ++it;
    }
  }
  if (retention_ >= 0) {
    for (auto it = o.results.begin(); it != o.results.end();) {
      if (it->first < t - retention_) {
        Release(std::move(it->second.low_mask));
        Release(std::move(it->second.object_score));
        Release(std::move(it->second.iou));
        it = o.results.erase(it);
      } else {
        ++it;
      }
    }
  }
}

absl::Status Sam2Pipeline::BindEncoded(SignatureStage& stage, int t) {
  const EncodedFrame* e = Encoded(t);
  if (!e) {
    return absl::FailedPreconditionError(
        absl::StrCat("frame ", t, " is not encoded"));
  }
  RETURN_IF_ERROR(stage.SetInputBuffer("pix_raw", e->pix_raw));
  RETURN_IF_ERROR(stage.SetInputBuffer("feat_s1", e->feat_s1));
  return stage.SetInputBuffer("feat_s0", e->feat_s0);
}

// Fresh per-frame outputs: memory + pointer join the object's bank, the
// mask / scores are the frame's result (and composite's input).
absl::Status Sam2Pipeline::BindOutputs(SignatureStage& stage, int object,
                                       int t, const std::string& sfx) {
  ObjectState& o = objects_[object];
  auto set = [&](std::map<int, std::shared_ptr<LitertBuffer>>& bank,
                 const HardwareBufferDescriptor& desc,
                 const char* port) -> absl::Status {
    auto old = bank.find(t);
    if (old != bank.end()) {
      Release(std::move(old->second));
      bank.erase(old);
    }
    ASSIGN_OR_RETURN(auto b, Alloc(desc));
    bank[t] = b;
    return stage.SetOutputBuffer(absl::StrCat(port, sfx), b);
  };
  RETURN_IF_ERROR(set(o.mem, mem_desc_, "mem"));
  RETURN_IF_ERROR(set(o.ptr, ptr_desc_, "ptr"));
  if (auto old = o.results.find(t); old != o.results.end()) {
    Release(std::move(old->second.low_mask));
    Release(std::move(old->second.object_score));
    Release(std::move(old->second.iou));
    o.results.erase(old);
  }
  FrameResult r;
  ASSIGN_OR_RETURN(r.low_mask, Alloc(mask_desc_));
  ASSIGN_OR_RETURN(r.object_score, Alloc(score_desc_));
  ASSIGN_OR_RETURN(r.iou, Alloc(score_desc_));
  RETURN_IF_ERROR(stage.SetOutputBuffer(absl::StrCat("low_mask", sfx), r.low_mask));
  RETURN_IF_ERROR(
      stage.SetOutputBuffer(absl::StrCat("object_score", sfx), r.object_score));
  RETURN_IF_ERROR(stage.SetOutputBuffer(absl::StrCat("iou", sfx), r.iou));
  o.results[t] = std::move(r);
  return absl::OkStatus();
}

absl::Status Sam2Pipeline::BindComposite(SignatureStage& composite, int t,
                                         const std::vector<int>& stepped) {
  RETURN_IF_ERROR(composite.SetInputBuffer("frame", frame_));
  RETURN_IF_ERROR(composite.SetInputBuffer("fx", fx_));
  RETURN_IF_ERROR(composite.SetOutputBuffer("rgb", output_));
  if (composite.signature_key() == "composite_depth" ||
      composite.signature_key() == "composite_bokeh") {
    auto d = Depth(t);
    RETURN_IF_ERROR(composite.SetInputBuffer("depth", d ? d : zero_depth_));
  }
  for (int k = 0; k < kMaxObjects; ++k) {
    // Objects stepped this run: their fresh low_mask (the chain edge).
    // Others: the stored result of this frame, or nothing.
    const FrameResult* r = Result(k, t);
    const bool stepped_k =
        std::find(stepped.begin(), stepped.end(), k) != stepped.end();
    (void)stepped_k;
    RETURN_IF_ERROR(composite.SetInputBuffer(
        MaskInput(k), r ? r->low_mask : empty_mask_));
  }
  return absl::OkStatus();
}

absl::StatusOr<Sam2Pipeline::Chain*> Sam2Pipeline::StepChain(
    const std::array<std::string, kMaxObjects>& steps) {
  const std::string key =
      absl::StrCat(CompositeSignature(), "|", absl::StrJoin(steps, ","));
  auto it = step_chains_.find(key);
  if (it != step_chains_.end()) return it->second.get();

  auto c = std::make_unique<Chain>();
  ModelChain::Builder b;
  b.WithEnvironment(env_);
  if (options_.composite) {
    ASSIGN_OR_RETURN(c->composite, FrameStage("composite", CompositeSignature()));
  }
  c->steps.resize(kMaxObjects);
  for (int k = 0; k < kMaxObjects; ++k) {
    if (steps[k].empty()) continue;
    const std::string name = absl::StrCat("obj", k, "_", steps[k]);
    ASSIGN_OR_RETURN(c->steps[k], Sam2Stage(name, steps[k]));
    b.AddStage(c->steps[k]);
    if (c->composite) b.Connect(name, "low_mask", "composite", MaskInput(k));
  }
  if (c->composite) {
    b.AddStage(c->composite);
    ASSIGN_OR_RETURN(auto chain, b.Build());
    c->chain = std::make_unique<ModelChain>(std::move(chain));
  } else {
    // Unconnected stages: one single-stage chain each (a multi-stage chain
    // without connections would try to auto-link them).
    for (auto& s : c->steps) {
      if (!s) continue;
      ModelChain::Builder sb;
      sb.WithEnvironment(env_).AddStage(s);
      ASSIGN_OR_RETURN(auto chain, sb.Build());
      c->solo.push_back(std::make_unique<ModelChain>(std::move(chain)));
    }
  }

  // Per-stage host-table inputs, written before each run.
  for (auto& s : c->steps) {
    if (!s) continue;
    for (const char* port : {"sparse", "slot_tpe", "ptr_pos", "key_mask"}) {
      auto desc = s->GetInputDescriptor(port);
      if (!desc.ok()) continue;  // prompt{k} has sparse, track{n} the rest
      ASSIGN_OR_RETURN(auto buf, AllocateLike(env_, *desc));
      RETURN_IF_ERROR(s->SetInputBuffer(port, buf));
    }
  }
  Chain* raw = c.get();
  step_chains_[key] = std::move(c);
  return raw;
}

absl::Status Sam2Pipeline::Prompt(int object, int t,
                                  const std::vector<Click>& clicks) {
  if (object < 0 || object >= kMaxObjects) {
    return absl::InvalidArgumentError("object index out of range");
  }
  if (clicks.empty() || clicks.size() > kMaxClicks) {
    return absl::InvalidArgumentError(
        absl::StrCat("1..", kMaxClicks, " clicks per prompt"));
  }
  const auto t0 = Clock::now();
  std::array<std::string, kMaxObjects> steps;
  steps[object] = PromptSignature(static_cast<int>(clicks.size()));
  ASSIGN_OR_RETURN(Chain * c, StepChain(steps));
  SignatureStage& s = *c->steps[object];

  ClearObject(object);  // this frame becomes the object's only prompt
  objects_[object].cond_frame = t;
  RETURN_IF_ERROR(BindEncoded(s, t));
  RETURN_IF_ERROR(s.SetInputBuffer("nomem", one_));
  RETURN_IF_ERROR(WriteFloats(*s.GetInputBuffer("sparse"),
                              PointsSparse(consts_, clicks, size_)));
  RETURN_IF_ERROR(BindOutputs(s, object, t));
  if (c->composite) {
    RETURN_IF_ERROR(EnsureDepth(t));
    RETURN_IF_ERROR(BindComposite(*c->composite, t, {object}));
  }
  RETURN_IF_ERROR(c->Execute());
  times_.step_ms = Ms(t0);
  return absl::OkStatus();
}

absl::Status Sam2Pipeline::BindMemPlan(
    SignatureStage& s, int object, int t,
    const std::function<std::string(int)>& mem_port,
    const std::function<std::string(int)>& ptr_port,
    std::vector<float>* slot_tpe, std::vector<float>* ptr_pos,
    std::vector<float>* key_mask) {
  ObjectState& o = objects_[object];
  const MemPlan plan = PlanMemory(
      consts_, o.cond_frame, t, nmm_, hw_,
      [&](int f) { return o.mem.count(f) > 0; },
      [&](int f) { return o.ptr.count(f) > 0; });
  for (int i = 0; i < nmm_; ++i) {
    RETURN_IF_ERROR(s.SetInputBuffer(
        mem_port(i), i < static_cast<int>(plan.slot_frames.size())
                         ? o.mem.at(plan.slot_frames[i])
                         : zero_mem_));
  }
  for (int i = 0; i < kNumPtrFrames; ++i) {
    RETURN_IF_ERROR(s.SetInputBuffer(
        ptr_port(i), i < static_cast<int>(plan.ptr_frames.size())
                         ? o.ptr.at(plan.ptr_frames[i])
                         : zero_ptr_));
  }
  slot_tpe->insert(slot_tpe->end(), plan.slot_tpe.begin(), plan.slot_tpe.end());
  ptr_pos->insert(ptr_pos->end(), plan.ptr_pos.begin(), plan.ptr_pos.end());
  key_mask->insert(key_mask->end(), plan.key_mask.begin(), plan.key_mask.end());
  return absl::OkStatus();
}

absl::StatusOr<Sam2Pipeline::Chain*> Sam2Pipeline::BatchChain(
    const std::vector<int>& objs, int batch) {
  const std::string key = absl::StrCat(
      options_.composite ? CompositeSignature() : "-", "|b", batch, "_", nmm_,
      "|", absl::StrJoin(objs, ","));
  auto it = step_chains_.find(key);
  if (it != step_chains_.end()) return it->second.get();

  auto c = std::make_unique<Chain>();
  ModelChain::Builder b;
  b.WithEnvironment(env_);
  const std::string sig = TrackBatchSignature(batch, nmm_);
  c->steps.resize(1);
  ASSIGN_OR_RETURN(c->steps[0], Sam2Stage(sig, sig));
  b.AddStage(c->steps[0]);
  if (options_.composite) {
    ASSIGN_OR_RETURN(c->composite, FrameStage("composite", CompositeSignature()));
    for (size_t i = 0; i < objs.size(); ++i) {
      b.Connect(sig, absl::StrCat("low_mask", i), "composite", MaskInput(objs[i]));
    }
    b.AddStage(c->composite);
  }
  ASSIGN_OR_RETURN(auto chain, b.Build());
  c->chain = std::make_unique<ModelChain>(std::move(chain));
  for (const char* port : {"slot_tpe", "ptr_pos", "key_mask"}) {
    ASSIGN_OR_RETURN(auto desc, c->steps[0]->GetInputDescriptor(port));
    ASSIGN_OR_RETURN(auto buf, AllocateLike(env_, desc));
    RETURN_IF_ERROR(c->steps[0]->SetInputBuffer(port, buf));
  }
  // Dummy slots: outputs go to scratch buffers (one set per slot index).
  while (static_cast<int>(dummy_out_.size()) < batch) {
    std::array<std::shared_ptr<LitertBuffer>, 5> d;
    ASSIGN_OR_RETURN(d[0], AllocateLike(env_, mem_desc_));
    ASSIGN_OR_RETURN(d[1], AllocateLike(env_, ptr_desc_));
    ASSIGN_OR_RETURN(d[2], AllocateLike(env_, mask_desc_));
    ASSIGN_OR_RETURN(d[3], AllocateLike(env_, score_desc_));
    ASSIGN_OR_RETURN(d[4], AllocateLike(env_, score_desc_));
    dummy_out_.push_back(std::move(d));
  }
  Chain* raw = c.get();
  step_chains_[key] = std::move(c);
  return raw;
}

absl::Status Sam2Pipeline::TrackBatched(int t, const std::vector<int>& objs,
                                        int batch) {
  const auto t0 = Clock::now();
  ASSIGN_OR_RETURN(Chain * c, BatchChain(objs, batch));
  SignatureStage& s = *c->steps[0];
  RETURN_IF_ERROR(BindEncoded(s, t));
  RETURN_IF_ERROR(s.SetInputBuffer("nomem", zero_));
  std::vector<float> slot_tpe, ptr_pos, key_mask;
  for (int i = 0; i < batch; ++i) {
    auto mem_port = [i](int k) { return BatchMemInput(i, k); };
    auto ptr_port = [i](int k) { return BatchPtrInput(i, k); };
    if (i < static_cast<int>(objs.size())) {
      RETURN_IF_ERROR(BindMemPlan(s, objs[i], t, mem_port, ptr_port, &slot_tpe,
                                  &ptr_pos, &key_mask));
      RETURN_IF_ERROR(BindOutputs(s, objs[i], t, absl::StrCat(i)));
      continue;
    }
    // Dummy: zero memory, every key attended (finite, discarded).
    for (int k = 0; k < nmm_; ++k) {
      RETURN_IF_ERROR(s.SetInputBuffer(mem_port(k), zero_mem_));
    }
    for (int k = 0; k < kNumPtrFrames; ++k) {
      RETURN_IF_ERROR(s.SetInputBuffer(ptr_port(k), zero_ptr_));
    }
    slot_tpe.resize(slot_tpe.size() + static_cast<size_t>(nmm_) * kMemCh, 0.f);
    ptr_pos.resize(ptr_pos.size() + kNumPtrFrames * kPtrSplit * kMemCh, 0.f);
    key_mask.resize(key_mask.size() + static_cast<size_t>(nmm_) * hw_ +
                        kNumPtrFrames * kPtrSplit,
                    0.f);
    const auto& d = dummy_out_[i];
    int j = 0;
    for (const char* port : {"mem", "ptr", "low_mask", "object_score", "iou"}) {
      RETURN_IF_ERROR(s.SetOutputBuffer(absl::StrCat(port, i), d[j++]));
    }
  }
  RETURN_IF_ERROR(WriteFloats(*s.GetInputBuffer("slot_tpe"), slot_tpe));
  RETURN_IF_ERROR(WriteFloats(*s.GetInputBuffer("ptr_pos"), ptr_pos));
  RETURN_IF_ERROR(WriteFloats(*s.GetInputBuffer("key_mask"), key_mask));
  if (c->composite) {
    RETURN_IF_ERROR(EnsureDepth(t));
    RETURN_IF_ERROR(BindComposite(*c->composite, t, objs));
  }
  RETURN_IF_ERROR(c->Execute());
  for (int k : objs) Evict(objects_[k], t);
  times_.step_ms = Ms(t0);
  return absl::OkStatus();
}

std::vector<int> Sam2Pipeline::TrackedObjects(int t) const {
  std::vector<int> out;
  for (int k = 0; k < kMaxObjects; ++k) {
    if (objects_[k].cond_frame >= 0 && objects_[k].cond_frame < t) {
      out.push_back(k);
    }
  }
  return out;
}

absl::Status Sam2Pipeline::Track(int t) {
  const std::vector<int> objs = TrackedObjects(t);
  if (objs.empty()) {
    return options_.composite ? Composite(t) : absl::OkStatus();
  }
  // Smallest batched signature that holds every object.
  int batch = 0;
  for (int b : options_.track_batches) {
    if (b >= 2 && b >= static_cast<int>(objs.size()) && (batch == 0 || b < batch)) {
      batch = b;
    }
  }
  if (batch > 0 && objs.size() >= 2) return TrackBatched(t, objs, batch);

  const auto t0 = Clock::now();
  std::array<std::string, kMaxObjects> steps;
  for (int k : objs) steps[k] = TrackSignature(nmm_);
  ASSIGN_OR_RETURN(Chain * c, StepChain(steps));

  for (int k : objs) {
    SignatureStage& s = *c->steps[k];
    RETURN_IF_ERROR(BindEncoded(s, t));
    RETURN_IF_ERROR(s.SetInputBuffer("nomem", zero_));
    std::vector<float> slot_tpe, ptr_pos, key_mask;
    RETURN_IF_ERROR(BindMemPlan(s, k, t, MemInput, PtrInput, &slot_tpe,
                                &ptr_pos, &key_mask));
    RETURN_IF_ERROR(WriteFloats(*s.GetInputBuffer("slot_tpe"), slot_tpe));
    RETURN_IF_ERROR(WriteFloats(*s.GetInputBuffer("ptr_pos"), ptr_pos));
    RETURN_IF_ERROR(WriteFloats(*s.GetInputBuffer("key_mask"), key_mask));
    RETURN_IF_ERROR(BindOutputs(s, k, t));
  }
  if (c->composite) {
    RETURN_IF_ERROR(EnsureDepth(t));
    RETURN_IF_ERROR(BindComposite(*c->composite, t, objs));
  }
  RETURN_IF_ERROR(c->Execute());
  for (int k : objs) Evict(objects_[k], t);
  times_.step_ms = Ms(t0);
  return absl::OkStatus();
}

absl::Status Sam2Pipeline::Composite(int t) {
  if (!frame_model_) return absl::FailedPreconditionError("SetGeometry first");
  const auto t0 = Clock::now();
  RETURN_IF_ERROR(EnsureDepth(t));
  ASSIGN_OR_RETURN(Chain * d, DisplayChain(CompositeSignature()));
  RETURN_IF_ERROR(BindComposite(*d->composite, t, {}));
  RETURN_IF_ERROR(d->chain->Execute());
  times_.composite_ms = Ms(t0);
  return absl::OkStatus();
}

absl::Status Sam2Pipeline::Pack(int t) {
  if (!pack_chain_) return absl::FailedPreconditionError("SetGeometry first");
  for (int k = 0; k < kMaxObjects; ++k) {
    const FrameResult* r = Result(k, t);
    RETURN_IF_ERROR(pack_->SetInputBuffer(MaskInput(k), r ? r->low_mask : empty_mask_));
    RETURN_IF_ERROR(pack_->SetInputBuffer(absl::StrCat("score_", k),
                                          r ? r->object_score : absent_score_));
    RETURN_IF_ERROR(pack_->SetInputBuffer(absl::StrCat("iou_", k),
                                          r ? r->iou : absent_iou_));
  }
  if (depth_size_ > 0) {
    // Newest depth at or before t (depth may run every few frames).
    packed_depth_frame_ = -1;
    std::shared_ptr<LitertBuffer> d = zero_depth_;
    for (const auto& [f, b] : depth_) {
      if (f <= t && f > packed_depth_frame_) {
        packed_depth_frame_ = f;
        d = b;
      }
    }
    RETURN_IF_ERROR(pack_->SetInputBuffer("depth", d));
  }
  if (options_.pack_cam) {
    // pixels_ holds the newest preprocessed frame (t); cam_prev the last Pack's thumbnail.
    RETURN_IF_ERROR(pack_->SetInputBuffer("pixels", pixels_));
    RETURN_IF_ERROR(pack_->SetInputBuffer("cam_prev", cam_thumb_[cam_idx_ ^ 1]));
    RETURN_IF_ERROR(pack_->SetOutputBuffer("cam_thumb", cam_thumb_[cam_idx_]));
  }
  // Bound per run: a chain's Build gives terminal outputs buffers of its own.
  RETURN_IF_ERROR(pack_->SetOutputBuffer("packed", packed_));
  RETURN_IF_ERROR(pack_chain_->Execute());
  if (options_.pack_cam) cam_idx_ ^= 1;
  return absl::OkStatus();
}

const FrameResult* Sam2Pipeline::Result(int object, int t) const {
  const auto& r = objects_[object].results;
  auto it = r.find(t);
  return it == r.end() ? nullptr : &it->second;
}

}  // namespace sam2_chain
