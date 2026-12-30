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

// SAM 2 video segmentation as LiteRT ModelChains over Tensor API models.
//
//   encoder chain   preprocess ──pixels──▶ encode          (per frame)
//   step chains     prompt{k} ─┐                           (click frame)
//                   track{n} ──┼─low_mask──▶ composite     (tracked frame,
//                   track{n} ──┘                            one per object)
//   display chain   composite                              (playback / fx)
//
// All stages share two compiled models: the SAM 2 model and a per-geometry
// frame model (preprocess + composite) that SetGeometry authors with the
// Tensor API and compiles on the fly. Data stays in LitertBuffers end to end:
// the encoder outputs are cached for two frames and bound into the step
// stages; each object's memory bank is the set of mem / ptr buffers earlier
// steps wrote, bound slot by slot into track{n} (no copies); composite reads
// the RGBA frame the preprocess read and writes the display image.
//
// The same code runs natively (LiteRT CompiledModel on CPU / Metal / ...) and
// in the browser, compiled to wasm against a LiteRT runtime that executes on
// WebGPU through LiteRT.js (see wasm/).

#ifndef SAM2_WEB_TENSORAPI_CC_SAM2_PIPELINE_H_
#define SAM2_WEB_TENSORAPI_CC_SAM2_PIPELINE_H_

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "chain_graphs.h"
#include "host_plan.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "signature_stage.h"
#include "tensor/runners/litert/litert_buffer.h"
#include "tensor/runners/model_chain.h"

namespace sam2_chain {

using ::litert::tensor::ModelChain;

// Compiles a serialized .tflite (written to `path`) into a shared model.
using ModelCompiler =
    std::function<absl::StatusOr<std::shared_ptr<litert::CompiledModel>>(
        const std::string& path)>;

// Optional direct frame-model compiler (e.g. direct Tensor API -> ML Drift
// with zero .tflite serialization). When set, SetGeometry invokes this instead
// of serializing to scratch_dir and calling ModelCompiler.
using FrameCompiler =
    std::function<absl::StatusOr<std::shared_ptr<litert::CompiledModel>>(
        const FrameGeometry& geo, int image_size, int depth_size,
        const FrameModelOptions& fopts, bool pack_maps, bool pack_feats, int rel_grid)>;

struct PipelineOptions {
  int nmm = 2;                  // memory slots: 2 or 7
  std::string scratch_dir = "/tmp";  // where the frame model is serialized
  // Batch sizes with a trackb{B}_{n} signature in the SAM 2 model. Track(t)
  // steps all objects in ONE graph run with the smallest B >= the number of
  // tracked objects (padding with dummy objects); none fits: one track{n}
  // stage per object.
  std::vector<int> track_batches;
  // false (analysis): Prompt / Track run no composite; read results with
  // Pack(t) instead.
  bool composite = true;
  // Pack(t) layout (AddPackSignature): pack_maps keeps the mask logit and
  // depth maps; pack_feats appends RelFeatures, computed on the accelerator,
  // so a host that only needs relations reads ~1k floats instead of ~56k.
  bool pack_maps = true;
  bool pack_feats = false;
  // Compute composite SDF at min(H, 2*mg) x min(W, 2*mg) for faster 60fps
  // display rendering (false = full-resolution reference math).
  bool fast_composite = false;
  // Optional downsampled grid for RelFeatures (0 = full mg; e.g. 48).
  int rel_grid = 0;
  // Pack(t) appends the GPU camera shift (dx, dy) against the previous Pack
  // (AddPackSignature `cam`): the host needs no frame pixels for motion.
  bool pack_cam = false;
  // Optional direct frame-model compiler bypassing .tflite serialization.
  FrameCompiler compile_frame;
};

// One object's outputs on one frame (buffers stay on the accelerator).
struct FrameResult {
  std::shared_ptr<LitertBuffer> low_mask;      // [1, S/4, S/4] logits
  std::shared_ptr<LitertBuffer> object_score;  // [1, 1]
  std::shared_ptr<LitertBuffer> iou;           // [1, 1]
};

struct StageTimes {
  double encode_ms = 0, step_ms = 0, composite_ms = 0;
  double depth_ms = 0;  // depth-only chain runs (frames not encoded with depth)
};

class Sam2Pipeline {
 public:
  static absl::StatusOr<std::unique_ptr<Sam2Pipeline>> Create(
      std::shared_ptr<litert::Environment> env,
      std::shared_ptr<litert::CompiledModel> sam2_model, HostConsts consts,
      ModelCompiler compile, PipelineOptions options = {});

  int image_size() const { return size_; }
  int nmm() const { return nmm_; }
  void SetMemorySize(int nmm) { nmm_ = nmm; }

  // Optional Depth Anything V2 model ("depth": pixels [1,S,S,3] -> depth
  // [1,D,D,1], da2_graph.h). Set before SetGeometry. While a depth effect is
  // on, the encoder chain becomes preprocess -> {encode, depth} (one run,
  // pixels shared by both consumers) and composite_depth binds the frame's
  // depth buffer; with other effects nothing depth-related runs.
  absl::Status SetDepthModel(std::shared_ptr<litert::CompiledModel> model);
  bool has_depth() const { return depth_model_ != nullptr; }
  int depth_size() const { return depth_size_; }
  bool depth_on() const { return depth_on_; }
  // Normalized depth [1,D,D,1] of frame t (null when not computed).
  std::shared_ptr<LitertBuffer> Depth(int t) const;

  // Authors + compiles the frame model for a width x height video and
  // rebuilds the chains. Clears all objects.
  absl::Status SetGeometry(int width, int height);
  const FrameGeometry& geometry() const { return geo_; }

  // RGBA frame [1, H, stride, 4] in [0,1], read by preprocess and composite.
  // Fill it before Encode / Track / Composite of that frame.
  std::shared_ptr<LitertBuffer> frame() const { return frame_; }
  // Display image [1, H, W, 3] written by composite.
  std::shared_ptr<LitertBuffer> output() const { return output_; }
  // The last preprocess output [1, S, S, 3] (verification).
  absl::StatusOr<std::shared_ptr<LitertBuffer>> pixels() const;

  // preprocess + encode for frame t (no-op when t is among the 2 cached).
  // with_depth: also compute frame t's depth in the same chain run (else
  // only while a depth effect is on).
  absl::Status Encode(int t, bool with_depth = false);

  // Packs frame t's masks / scores of every object slot and the newest depth at
  // or before t into packed() (AddPackSignature
  // layout): one buffer, one readback. SetGeometry authors it.
  absl::Status Pack(int t);
  std::shared_ptr<LitertBuffer> packed() const { return packed_; }
  // Frame of the depth Pack(t) used (-1: none).
  int packed_depth_frame() const { return packed_depth_frame_; }
  // Conditions `object` on frame t with 1..kMaxClicks clicks (model space),
  // replacing its memory, then composites frame t. Needs Encode(t).
  absl::Status Prompt(int object, int t, const std::vector<Click>& clicks);
  // One track{nmm} step for every object prompted before t (one chain run),
  // then composite. Needs Encode(t).
  absl::Status Track(int t);
  // Composite frame t from the stored results (playback, effect change).
  absl::Status Composite(int t);

  void SetEffect(Effect effect, float stroke_px);
  void ClearObject(int object);
  // Forget every object, cached encoding and depth (a new clip / restart at
  // frame 0 with the same geometry).
  void Reset();
  // Keep per-frame results for at most `frames` frames behind the newest
  // (live camera); < 0 keeps everything (file tracking, scrubbing).
  void SetResultRetention(int frames) { retention_ = frames; }

  int cond_frame(int object) const { return objects_[object].cond_frame; }
  // Objects Track(t) steps.
  std::vector<int> TrackedObjects(int t) const;
  const FrameResult* Result(int object, int t) const;
  const StageTimes& last_times() const { return times_; }

 private:
  struct EncodedFrame {
    int t = -1;
    std::shared_ptr<LitertBuffer> pix_raw, feat_s1, feat_s0;
  };
  struct ObjectState {
    int cond_frame = -1;
    std::map<int, std::shared_ptr<LitertBuffer>> mem, ptr;
    std::map<int, FrameResult> results;
  };
  struct Chain {
    std::unique_ptr<ModelChain> chain;
    std::vector<std::unique_ptr<ModelChain>> solo;  // no composite: per stage
    absl::Status Execute() {
      if (chain) return chain->Execute();
      for (auto& c : solo) {
        if (auto st = c->Execute(); !st.ok()) return st;
      }
      return absl::OkStatus();
    }
    std::shared_ptr<SignatureStage> composite;
    std::vector<std::shared_ptr<SignatureStage>> steps;  // per object slot
  };

  Sam2Pipeline(std::shared_ptr<litert::Environment> env,
               std::shared_ptr<litert::CompiledModel> sam2, HostConsts consts,
               ModelCompiler compile, PipelineOptions options);
  absl::Status Init();

  absl::StatusOr<std::shared_ptr<SignatureStage>> Sam2Stage(
      const std::string& name, const std::string& signature);
  absl::StatusOr<std::shared_ptr<SignatureStage>> FrameStage(
      const std::string& name, const std::string& signature);
  // Chain of `steps` (signature per object slot, "" = none) -> composite.
  absl::StatusOr<Chain*> StepChain(
      const std::array<std::string, kMaxObjects>& steps);
  // trackb{B}_{nmm} for `objs` (slot i of the batch = objs[i], the rest
  // dummies) -> composite. steps[0] is the batched stage.
  absl::StatusOr<Chain*> BatchChain(const std::vector<int>& objs, int batch);
  absl::Status TrackBatched(int t, const std::vector<int>& objs, int batch);
  // Binds object's memory bank for frame t into s (ports mem_port(i) /
  // ptr_port(i)) and appends its tables.
  absl::Status BindMemPlan(SignatureStage& s, int object, int t,
                           const std::function<std::string(int)>& mem_port,
                           const std::function<std::string(int)>& ptr_port,
                           std::vector<float>* slot_tpe,
                           std::vector<float>* ptr_pos,
                           std::vector<float>* key_mask);
  absl::Status BindComposite(SignatureStage& composite, int t,
                             const std::vector<int>& stepped);
  absl::Status BindEncoded(SignatureStage& stage, int t);
  absl::Status BindOutputs(SignatureStage& stage, int object, int t,
                           const std::string& suffix = "");
  absl::StatusOr<std::shared_ptr<LitertBuffer>> Alloc(
      const HardwareBufferDescriptor& desc);
  void Release(std::shared_ptr<LitertBuffer> buffer);
  void Evict(ObjectState& o, int t);
  const EncodedFrame* Encoded(int t) const;
  // Runs preprocess into the shared pixels_ buffer unless frame t is already
  // preprocessed (prevents duplicate preprocess across encode / depth).
  absl::Status EnsurePreprocess(int t);
  // Runs the depth-only chain for frame t (reading shared pixels_) unless its
  // depth is stored or no depth effect is on.
  absl::Status EnsureDepth(int t);
  absl::StatusOr<std::shared_ptr<LitertBuffer>> NewDepth(int t);
  void EvictDepth(int t);
  absl::StatusOr<Chain*> DisplayChain(const std::string& sig);
  const char* CompositeSignature() const;

  std::shared_ptr<litert::Environment> env_;
  std::shared_ptr<litert::CompiledModel> sam2_;
  std::shared_ptr<litert::CompiledModel> frame_model_;
  HostConsts consts_;
  ModelCompiler compile_;
  PipelineOptions options_;
  int size_ = 0, hw_ = 0, nmm_ = 2, retention_ = -1;
  Effect effect_ = Effect::kOverlay;
  FrameGeometry geo_;

  std::shared_ptr<SignatureStage> pre_only_, pre_enc_, pre_enc_d_, encode_;
  std::unique_ptr<ModelChain> preprocess_chain_, encoder_chain_;
  std::shared_ptr<LitertBuffer> pixels_;
  int pixels_frame_ = -1;
  absl::flat_hash_map<std::string, std::unique_ptr<Chain>> display_chains_;

  // Depth Anything.
  std::shared_ptr<litert::CompiledModel> depth_model_;
  int depth_size_ = 0;
  bool depth_on_ = false;
  std::shared_ptr<SignatureStage> encode_d_, depth_d_, depth_only_;
  std::unique_ptr<ModelChain> encoder_depth_chain_, depth_chain_;
  std::map<int, std::shared_ptr<LitertBuffer>> depth_;
  HardwareBufferDescriptor depth_desc_;
  std::shared_ptr<LitertBuffer> zero_depth_;
  absl::flat_hash_map<std::string, std::unique_ptr<Chain>> step_chains_;
  std::array<EncodedFrame, 2> encoded_;
  int next_encoded_ = 0;
  std::array<ObjectState, kMaxObjects> objects_;

  // Pack (analysis readback).
  std::shared_ptr<SignatureStage> pack_;
  std::unique_ptr<ModelChain> pack_chain_;
  std::shared_ptr<LitertBuffer> packed_, absent_score_, absent_iou_;
  int packed_depth_frame_ = -1;
  // pack_cam: thumbnails of the last two Packs (ping-pong: cam_prev / cam_thumb).
  std::shared_ptr<LitertBuffer> cam_thumb_[2];
  int cam_idx_ = 0;
  // Outputs of dummy batch slots (written, never read).
  std::vector<std::array<std::shared_ptr<LitertBuffer>, 5>> dummy_out_;

  std::shared_ptr<LitertBuffer> frame_, output_, fx_;
  std::shared_ptr<LitertBuffer> one_, zero_, zero_mem_, zero_ptr_, empty_mask_;
  // Port descriptors of the per-frame outputs we allocate ourselves.
  HardwareBufferDescriptor mem_desc_, ptr_desc_, mask_desc_, score_desc_;
  std::map<std::string, std::vector<std::shared_ptr<LitertBuffer>>> pool_;
  StageTimes times_;
};

// Buffer I/O helpers (host <-> accelerator).
absl::Status WriteFloats(LitertBuffer& buffer, const std::vector<float>& data);
absl::StatusOr<std::vector<float>> ReadFloats(LitertBuffer& buffer);

}  // namespace sam2_chain

#endif  // SAM2_WEB_TENSORAPI_CC_SAM2_PIPELINE_H_
