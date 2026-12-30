#!/usr/bin/env python3
"""EdgeTAM reference outputs for the Tensor API port (phase 1 of edgetam_assessment.md).

Runs Hugging Face `EdgeTamVideoModel` (yonigozlan/EdgeTAM-hf, the transformers port of
facebook/EdgeTAM, Apache-2.0) on the football sample clip at a square input size (default 512:
EdgeTAM's 2D Spatial Perceiver pools the image/16 memory map into a 16x16 window grid, so the
input must be a multiple of 256 px) with the same 6 prompts as app/test/e2e/bench_7obj.mjs, and
saves per-frame low-res mask logits, object scores and predicted IoUs as parity targets.

The frame is stretched to SxS and ImageNet-normalized exactly like the pipeline's pre-process
graph (ResizeBilinear(rgb, {S, S}), then (x - mean) / std).

Run (from a directory without a `calendar/` package that shadows the standard library):
  ~/edgetam_venv/bin/python edgetam_reference.py --video .../app/public/assets/football_ai_studio.mp4 \
      --size 512 --frames 48 --out /tmp/edgetam/ref_512.npz
"""
import argparse
import subprocess

import numpy as np
import torch

CKPT = "yonigozlan/EdgeTAM-hf"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# (frame, kind, coords normalized to the clip) - same targets as bench_7obj.mjs objects 0..5.
PROMPTS = [
    (0, "box", (0.30, 0.03, 0.57, 0.80)),          # main player (a torso click selects only the shirt)
    (0, "point", (0.484, 0.79)),                   # ball
    (0, "point", (0.231, 0.444)),                  # red player
    (0, "point", (0.625, 0.444)),                  # midfield blue player
    (0, "box", (0.745, 0.445, 0.787, 0.590)),      # goalkeeper
    (8, "box", (0.825, 0.235, 0.975, 0.685)),      # orange player entering at ~frame 8
]


def read_frames(path, size, n):
    """Decodes the first n frames with ffmpeg, stretched to size x size RGB (bilinear)."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-frames:v", str(n),
                          "-vf", f"scale={size}:{size}:flags=bilinear", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], check=True, capture_output=True,
                         stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size, size, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="")
    ap.add_argument("--pixels_dir", default="",
                    help="read the pipeline's preprocessed frames (sam2_chain_main --dump_dir pixels_f{t}.f32, "
                         "NHWC ImageNet-normalized) instead of decoding --video: an exact-input parity reference")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--nmm", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.size % 256 == 0, "EdgeTAM's 2D perceiver needs a multiple of 256 px"
    from transformers import EdgeTamVideoConfig, EdgeTamVideoInferenceSession, EdgeTamVideoModel

    g = a.size // 16
    # Same resizing as tensor_api/sam2_video/verify/export_weights_size.py: image size, backbone
    # feature sizes (strides 4/8/16) and the memory-attention RoPE grid follow the input size.
    cfg = EdgeTamVideoConfig.from_pretrained(CKPT)
    cfg.image_size = a.size
    cfg.prompt_encoder_config.image_size = a.size
    cfg.mask_decoder_config.image_size = a.size
    cfg.vision_config.backbone_feature_sizes = [[4 * g, 4 * g], [2 * g, 2 * g], [g, g]]
    cfg.memory_attention_rope_feat_sizes = [g, g]
    model = EdgeTamVideoModel.from_pretrained(CKPT, config=cfg).eval()
    model.num_maskmem = a.nmm
    if a.pixels_dir:
        import os
        frames = [np.fromfile(os.path.join(a.pixels_dir, f"pixels_f{t}.f32"), np.float32).reshape(a.size, a.size, 3)
                  for t in range(a.frames)]
    else:
        frames = read_frames(a.video, a.size, a.frames)
    sess = EdgeTamVideoInferenceSession(video_height=a.size, video_width=a.size, dtype=torch.float32)
    masks, scores, ious = [], [], []
    with torch.no_grad():
        for t in range(len(frames)):
            new = []
            for k, (f, kind, c) in enumerate(PROMPTS):
                if f != t:
                    continue
                if kind == "point":
                    pts, lab = [[c[0] * a.size, c[1] * a.size]], [1]
                else:   # SAM box = two corner points with labels 2 and 3
                    pts = [[c[0] * a.size, c[1] * a.size], [c[2] * a.size, c[3] * a.size]]
                    lab = [2, 3]
                # Register an object only when its first prompt arrives (an object with no
                # conditioning frame breaks memory gathering on earlier frames).
                sess.add_point_inputs(sess.obj_id_to_idx(k + 1), t, {"point_coords": torch.tensor([[pts]], dtype=torch.float32),
                                                  "point_labels": torch.tensor([[lab]])})
                new.append(k + 1)
            sess.obj_with_new_inputs = new
            f = frames[t]
            x = (f if f.dtype == np.float32 else (f.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
            out = model(inference_session=sess, frame=torch.from_numpy(x))
            m = out.pred_masks.numpy()           # [num_objects_so_far, 1, S/4, S/4] logits
            masks.append(np.pad(m[:, 0], ((0, len(PROMPTS) - m.shape[0]), (0, 0), (0, 0)),
                                constant_values=-1e4))
            s = out.object_score_logits.reshape(-1).numpy()
            scores.append(np.pad(s, (0, len(PROMPTS) - s.shape[0]), constant_values=np.nan))
            fg = [(int((mm > 0).sum())) for mm in m[:, 0]]
            print(f"frame {t:3d}: objects={m.shape[0]} fg_px={fg} score={np.round(s, 2).tolist()}", flush=True)
    np.savez_compressed(a.out, mask=np.stack(masks), score=np.stack(scores), size=a.size, nmm=a.nmm,
                        prompts=np.array([str(p) for p in PROMPTS]))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
