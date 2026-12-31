#!/usr/bin/env python3
"""Export EdgeTAM (yonigozlan/EdgeTAM-hf, the transformers port of facebook/EdgeTAM, Apache-2.0)
for the Tensor API video graphs, fp32, at a square input size (default 512).

EdgeTAM = SAM 2's prompt encoder, mask decoder and memory encoder + a RepViT-M1 image backbone,
a 2-layer memory attention whose cross-attention keys are perceiver latents, and a Spatial
Perceiver that compresses each frame's memory map to 512 tokens (256 global "1D" latents + 256
windowed "2D" latents). Everything SAM 2 already has is written under the SAME keys
tensor_api/sam2_video/verify/export_weights_1024.py writes (original SAM 2 checkpoint naming), so
the C++ graphs in ../sam2_video (BuildVideoDecoder / BuildStep / BuildMemCond / BuildMemorize)
consume this file unchanged. EdgeTAM-only keys:

  trunk.<timm name>              re-parameterized RepViT-M1 (timm `reparameterize_model`: every
                                 conv+BN and RepVggDw branch folded into one conv). Conv2D filters
                                 OHWI, depthwise [1,kh,kw,C]; 1x1 convs stay OHWI [O,1,1,I].
  spatial_perceiver.*            transformers names as-is (Linear weights [out,in], no biases).
  tables.rope_cos / rope_sin     [G*G,256] query RoPE (self- and cross-attention), deinterleaved.
  tables.rope_cos_k / rope_sin_k [512,256] per-slot key RoPE: identity (cos 1, sin 0) on the 256
                                 1D latents, the 16x16 key grid on the 256 2D latents.
  tables.mem_pos                 [512,64] per-slot memory position: zeros (1D latents) then the
                                 16x16 sine encoding of the 2D latents (the perceiver's pos out).
  tables.perceiver_pos           [G*G,64] memory-encoder sine encoding (added to the 1D path's
                                 keys and values).
  tables.vision_pos_scaled       [G*G,256] 0.1 * top-level vision sine encoding.
  tables.track_sparse            [2,256] tracking-frame sparse prompt (label -1 encoding).

Memory-attention q/k projections are stored PERM-permuted (rotate-half RoPE bake, see
export_weights_1024.py). EdgeTAM has no object-pointer temporal projection and no occlusion
embedding; those keys are absent and the graphs skip them.

With --parity, also writes a second safetensors file of HF reference inputs/outputs for the C++
parity binary (edgetam_parity_main): encoder on a real frame, memory encoder + perceiver on that
frame's features, and memory attention over a full 2-slot bank + 16 object pointers.

Run (edgetam_venv: torch + timm + transformers>=5.27 + safetensors):
  ~/edgetam_venv/bin/python export_edgetam_weights.py --size 512 \
      --out /tmp/edgetam/edgetam_512_video.safetensors \
      --parity /tmp/edgetam/edgetam_512_parity.safetensors --video .../football_ai_studio.mp4 \
      --host_consts /tmp/edgetam/edgetam_host_consts.safetensors
"""
import argparse
import subprocess

import numpy as np
import torch
from safetensors.numpy import save_file

CKPT = "yonigozlan/EdgeTAM-hf"
HD = 256
PERM = np.concatenate([np.arange(0, HD, 2), np.arange(1, HD, 2)])
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def ohwi(w):
    return w.permute(0, 2, 3, 1).contiguous()


def t_ohwi(w):
    return w.permute(1, 2, 3, 0).contiguous()


def dw_1hwc(w):
    return w.permute(1, 2, 3, 0).contiguous()


def deinterleave(c):
    half = c[:, 0::2]
    return torch.cat([half, half], dim=-1).contiguous()


def load_model(size):
    from transformers import EdgeTamVideoConfig, EdgeTamVideoModel
    g = size // 16
    cfg = EdgeTamVideoConfig.from_pretrained(CKPT)
    cfg.image_size = size
    cfg.prompt_encoder_config.image_size = size
    cfg.mask_decoder_config.image_size = size
    cfg.vision_config.backbone_feature_sizes = [[4 * g, 4 * g], [2 * g, 2 * g], [g, g]]
    cfg.memory_attention_rope_feat_sizes = [g, g]
    return EdgeTamVideoModel.from_pretrained(CKPT, config=cfg).eval()


def read_frame(path, size):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-frames:v", "1",
                          "-vf", f"scale={size}:{size}:flags=bilinear", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], check=True, capture_output=True,
                         stdin=subprocess.DEVNULL).stdout
    rgb = np.frombuffer(raw, np.uint8).reshape(size, size, 3)
    return ((rgb.astype(np.float32) / 255.0 - MEAN) / STD)[None]  # NHWC


def feedforward(out, hf, prefix, dst):
    out[f"{dst}.layers.0.weight"] = hf[f"{prefix}.proj_in.weight"]
    out[f"{dst}.layers.0.bias"] = hf[f"{prefix}.proj_in.bias"]
    out[f"{dst}.layers.1.weight"] = hf[f"{prefix}.layers.0.weight"]
    out[f"{dst}.layers.1.bias"] = hf[f"{prefix}.layers.0.bias"]
    out[f"{dst}.layers.2.weight"] = hf[f"{prefix}.proj_out.weight"]
    out[f"{dst}.layers.2.bias"] = hf[f"{prefix}.proj_out.bias"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parity", default="")
    ap.add_argument("--host_consts", default="",
                    help="also write the web pipeline's host tables (edgetam_host_consts.safetensors)")
    ap.add_argument("--video", default="")
    a = ap.parse_args()
    assert a.size % 256 == 0, "EdgeTAM's 2D perceiver needs a multiple of 256 px"
    g = a.size // 16
    from timm.utils.model import reparameterize_model

    model = load_model(a.size)
    hf = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out = {}

    # ------------------------------------------------------------ trunk (RepViT-M1, fused)
    bb = model.vision_encoder.backbone
    torch.manual_seed(0)
    x = torch.randn(1, 3, a.size, a.size)
    with torch.no_grad():
        ref = [f.clone() for f in bb.timm_model(x)]
        bb.timm_model = reparameterize_model(bb.timm_model)
        got = bb.timm_model(x)
    for i, (r, q) in enumerate(zip(ref, got)):
        d = (r - q).abs().max().item()
        assert d < 1e-3 * max(1.0, r.abs().max().item()), (i, d)
    n_dw = n_conv = 0
    for name, mod in bb.timm_model.named_modules():
        if not isinstance(mod, torch.nn.Conv2d):
            continue
        w = mod.weight.detach().float()
        if mod.groups > 1:
            assert mod.groups == mod.in_channels == mod.out_channels, name
            out[f"trunk.{name}.weight"] = dw_1hwc(w)
            n_dw += 1
        else:
            out[f"trunk.{name}.weight"] = ohwi(w)
            n_conv += 1
        assert mod.bias is not None, name
        out[f"trunk.{name}.bias"] = mod.bias.detach().float()
        # torch padding: k3 -> 1 (stride 1 == TFLite SAME; stride 2 needs explicit pad + VALID).
        assert mod.padding[0] == mod.kernel_size[0] // 2, name
    print(f"trunk: {n_conv} dense + {n_dw} depthwise convs (re-parameterized)")

    # ------------------------------------------------------------------ neck / prompt encoder
    for i in range(4):
        out[f"neck.convs.{i}.weight"] = ohwi(hf[f"vision_encoder.neck.convs.{i}.weight"])
        out[f"neck.convs.{i}.bias"] = hf[f"vision_encoder.neck.convs.{i}.bias"]
    out["no_mem_embed"] = hf["no_memory_embedding"]
    out["sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"] = hf[
        "shared_image_embedding.positional_embedding"]
    pe = hf["prompt_encoder.point_embed.weight"]
    for i in range(4):
        out[f"sam_prompt_encoder.point_embeddings.{i}.weight"] = pe[i:i + 1].contiguous()
    out["sam_prompt_encoder.not_a_point_embed.weight"] = hf["prompt_encoder.not_a_point_embed.weight"]
    out["sam_prompt_encoder.no_mask_embed.weight"] = hf["prompt_encoder.no_mask_embed.weight"]

    # ------------------------------------------------------------------------ mask decoder
    md, smd = "mask_decoder", "sam_mask_decoder"
    for s in ("conv_s0", "conv_s1"):
        out[f"{smd}.{s}.weight"] = ohwi(hf[f"{md}.{s}.weight"])
        out[f"{smd}.{s}.bias"] = hf[f"{md}.{s}.bias"]
    for tok in ("iou_token", "mask_tokens", "obj_score_token"):
        out[f"{smd}.{tok}.weight"] = hf[f"{md}.{tok}.weight"]
    for l in range(2):
        s, d = f"{md}.transformer.layers.{l}", f"{smd}.transformer.layers.{l}"
        for attn in ("self_attn", "cross_attn_token_to_image", "cross_attn_image_to_token"):
            for hp, p in (("q_proj", "q_proj"), ("k_proj", "k_proj"), ("v_proj", "v_proj"),
                          ("o_proj", "out_proj")):
                out[f"{d}.{attn}.{p}.weight"] = hf[f"{s}.{attn}.{hp}.weight"]
                out[f"{d}.{attn}.{p}.bias"] = hf[f"{s}.{attn}.{hp}.bias"]
        out[f"{d}.mlp.layers.0.weight"] = hf[f"{s}.mlp.proj_in.weight"]
        out[f"{d}.mlp.layers.0.bias"] = hf[f"{s}.mlp.proj_in.bias"]
        out[f"{d}.mlp.layers.1.weight"] = hf[f"{s}.mlp.proj_out.weight"]
        out[f"{d}.mlp.layers.1.bias"] = hf[f"{s}.mlp.proj_out.bias"]
        for n in range(1, 5):
            out[f"{d}.norm{n}.weight"] = hf[f"{s}.layer_norm{n}.weight"]
            out[f"{d}.norm{n}.bias"] = hf[f"{s}.layer_norm{n}.bias"]
    for hp, p in (("q_proj", "q_proj"), ("k_proj", "k_proj"), ("v_proj", "v_proj"),
                  ("o_proj", "out_proj")):
        out[f"{smd}.transformer.final_attn_token_to_image.{p}.weight"] = hf[
            f"{md}.transformer.final_attn_token_to_image.{hp}.weight"]
        out[f"{smd}.transformer.final_attn_token_to_image.{p}.bias"] = hf[
            f"{md}.transformer.final_attn_token_to_image.{hp}.bias"]
    out[f"{smd}.transformer.norm_final_attn.weight"] = hf[f"{md}.transformer.layer_norm_final_attn.weight"]
    out[f"{smd}.transformer.norm_final_attn.bias"] = hf[f"{md}.transformer.layer_norm_final_attn.bias"]
    out[f"{smd}.output_upscaling_0.weight"] = t_ohwi(hf[f"{md}.upscale_conv1.weight"])
    out[f"{smd}.output_upscaling_0.bias"] = hf[f"{md}.upscale_conv1.bias"]
    out[f"{smd}.output_upscaling_1.weight"] = hf[f"{md}.upscale_layer_norm.weight"]
    out[f"{smd}.output_upscaling_1.bias"] = hf[f"{md}.upscale_layer_norm.bias"]
    out[f"{smd}.output_upscaling_3.weight"] = t_ohwi(hf[f"{md}.upscale_conv2.weight"])
    out[f"{smd}.output_upscaling_3.bias"] = hf[f"{md}.upscale_conv2.bias"]
    for i in range(4):
        feedforward(out, hf, f"{md}.output_hypernetworks_mlps.{i}", f"{smd}.output_hypernetworks_mlps.{i}")
    feedforward(out, hf, f"{md}.iou_prediction_head", f"{smd}.iou_prediction_head")
    feedforward(out, hf, f"{md}.pred_obj_score_head", f"{smd}.pred_obj_score_head")

    # -------------------------------------------------------------------- memory attention
    n_ma = sum(1 for k in hf if k.startswith("memory_attention.layers.")
               and k.endswith(".self_attn.q_proj.weight"))
    perm_t = torch.from_numpy(PERM)
    for i in range(n_ma):
        s = f"memory_attention.layers.{i}"
        for attn in ("self_attn", "cross_attn_image"):
            for p in ("q_proj", "k_proj"):
                out[f"{s}.{attn}.{p}.weight"] = hf[f"{s}.{attn}.{p}.weight"][perm_t].contiguous()
                out[f"{s}.{attn}.{p}.bias"] = hf[f"{s}.{attn}.{p}.bias"][perm_t].contiguous()
            out[f"{s}.{attn}.v_proj.weight"] = hf[f"{s}.{attn}.v_proj.weight"]
            out[f"{s}.{attn}.v_proj.bias"] = hf[f"{s}.{attn}.v_proj.bias"]
            out[f"{s}.{attn}.out_proj.weight"] = hf[f"{s}.{attn}.o_proj.weight"]
            out[f"{s}.{attn}.out_proj.bias"] = hf[f"{s}.{attn}.o_proj.bias"]
        out[f"{s}.linear1.weight"] = hf[f"{s}.mlp.up_proj.weight"]
        out[f"{s}.linear1.bias"] = hf[f"{s}.mlp.up_proj.bias"]
        out[f"{s}.linear2.weight"] = hf[f"{s}.mlp.down_proj.weight"]
        out[f"{s}.linear2.bias"] = hf[f"{s}.mlp.down_proj.bias"]
        for n in range(1, 4):
            out[f"{s}.norm{n}.weight"] = hf[f"{s}.layer_norm{n}.weight"]
            out[f"{s}.norm{n}.bias"] = hf[f"{s}.layer_norm{n}.bias"]
    out["memory_attention.norm.weight"] = hf["memory_attention.layer_norm.weight"]
    out["memory_attention.norm.bias"] = hf["memory_attention.layer_norm.bias"]
    print(f"memory attention: {n_ma} layers")

    # ---------------------------------------------------------------------- memory encoder
    me = "memory_encoder"
    for i in range(4):
        out[f"{me}.mask_downsampler.conv{i}.weight"] = ohwi(hf[f"{me}.mask_downsampler.layers.{i}.conv.weight"])
        out[f"{me}.mask_downsampler.conv{i}.bias"] = hf[f"{me}.mask_downsampler.layers.{i}.conv.bias"]
        out[f"{me}.mask_downsampler.norm{i}.weight"] = hf[f"{me}.mask_downsampler.layers.{i}.layer_norm.weight"]
        out[f"{me}.mask_downsampler.norm{i}.bias"] = hf[f"{me}.mask_downsampler.layers.{i}.layer_norm.bias"]
    out[f"{me}.mask_downsampler.conv4.weight"] = ohwi(hf[f"{me}.mask_downsampler.final_conv.weight"])
    out[f"{me}.mask_downsampler.conv4.bias"] = hf[f"{me}.mask_downsampler.final_conv.bias"]
    out[f"{me}.pix_feat_proj.weight"] = ohwi(hf[f"{me}.feature_projection.weight"])
    out[f"{me}.pix_feat_proj.bias"] = hf[f"{me}.feature_projection.bias"]
    for i in range(2):
        s, d = f"{me}.memory_fuser.layers.{i}", f"{me}.fuser.{i}"
        out[f"{d}.dwconv.weight"] = dw_1hwc(hf[f"{s}.depthwise_conv.weight"])
        out[f"{d}.dwconv.bias"] = hf[f"{s}.depthwise_conv.bias"]
        out[f"{d}.norm.weight"] = hf[f"{s}.layer_norm.weight"]
        out[f"{d}.norm.bias"] = hf[f"{s}.layer_norm.bias"]
        out[f"{d}.pwconv1.weight"] = hf[f"{s}.pointwise_conv1.weight"]
        out[f"{d}.pwconv1.bias"] = hf[f"{s}.pointwise_conv1.bias"]
        out[f"{d}.pwconv2.weight"] = hf[f"{s}.pointwise_conv2.weight"]
        out[f"{d}.pwconv2.bias"] = hf[f"{s}.pointwise_conv2.bias"]
        out[f"{d}.gamma"] = hf[f"{s}.scale"]
    out[f"{me}.out_proj.weight"] = ohwi(hf[f"{me}.projection.weight"])
    out[f"{me}.out_proj.bias"] = hf[f"{me}.projection.bias"]

    # ------------------------------------------------------------------- perceiver + extras
    for k, v in hf.items():
        if k.startswith("spatial_perceiver."):
            out[k] = v
    out["maskmem_tpos_enc"] = hf["memory_temporal_positional_encoding"]
    out["no_obj_ptr"] = hf["no_object_pointer"]
    feedforward(out, hf, "object_pointer_proj", "obj_ptr_proj")
    assert "occlusion_spatial_embedding_parameter" not in hf
    assert not model.config.enable_temporal_pos_encoding_for_object_pointers

    # ------------------------------------------------------------------------------ tables
    ma = model.memory_attention
    dummy = torch.zeros(1, 1, HD)
    cos_q, sin_q = ma.rotary_emb(dummy, ma.position_ids)     # [1, G*G, 256] pairwise-equal
    cos_k, sin_k = ma.rotary_emb(dummy, ma.position_ids_k)   # [1, 256, 256]
    cos_q, sin_q, cos_k, sin_k = (t[0].detach().clone() for t in (cos_q, sin_q, cos_k, sin_k))
    assert cos_q.shape == (g * g, HD) and cos_k.shape == (256, HD), (cos_q.shape, cos_k.shape)
    assert torch.equal(cos_q[:, 0::2], cos_q[:, 1::2])
    out["tables.rope_cos"] = deinterleave(cos_q)
    out["tables.rope_sin"] = deinterleave(sin_q)
    n1d = model.config.perceiver_resampler_num_latents
    n2d = model.config.perceiver_resampler_num_latents_2d
    out["tables.rope_cos_k"] = torch.cat([torch.ones(n1d, HD), deinterleave(cos_k)], 0).contiguous()
    out["tables.rope_sin_k"] = torch.cat([torch.zeros(n1d, HD), deinterleave(sin_k)], 0).contiguous()

    sp = model.spatial_perceiver
    nw = int(round(n2d ** 0.5))
    with torch.no_grad():
        ve = model.vision_encoder(torch.zeros(1, 3, a.size, a.size), return_dict=True)
        vision_pos = ve.fpn_position_encoding[-1].detach().clone()              # (1,256,G,G)
        pos1d = model.memory_encoder.position_encoding((1, 64, g, g), torch.device("cpu"), torch.float32)
        pos2d = sp.positional_encoding((1, 64, nw, nw), torch.device("cpu"), torch.float32)
        ts, _ = model.prompt_encoder(input_points=torch.zeros(1, 1, 1, 2),
                                     input_labels=-torch.ones(1, 1, 1, dtype=torch.int32),
                                     input_boxes=None, input_masks=None)
    out["tables.vision_pos_scaled"] = (0.1 * vision_pos).reshape(HD, g * g).T.contiguous()
    out["tables.perceiver_pos"] = pos1d.reshape(64, g * g).T.contiguous()
    out["tables.mem_pos"] = torch.cat([torch.zeros(n1d, 64), pos2d.reshape(64, n2d).T], 0).contiguous()
    out["tables.track_sparse"] = ts.reshape(2, HD).contiguous()

    arrays = {k: np.ascontiguousarray(v.detach().float().numpy()) for k, v in out.items()}
    save_file(arrays, a.out)
    print(f"saved {a.out}: {len(arrays)} tensors ({sum(v.nbytes for v in arrays.values()) / 1e6:.1f} MB fp32)")

    if a.host_consts:
        # Same keys as the SAM 2 sam2_host_consts.safetensors (cc/host_plan.h HostConsts). EdgeTAM
        # has no pointer temporal projection: zero tpos_w / tpos_b make PtrPos() exactly zero.
        hc = {
            "gaussian": arrays["sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"],
            "mtpe": arrays["maskmem_tpos_enc"],
            "no_obj_ptr": arrays["no_obj_ptr"],
            "not_a_point": arrays["sam_prompt_encoder.not_a_point_embed.weight"],
            "track_sparse": arrays["tables.track_sparse"],
            "tpos_w": np.zeros((64, HD), np.float32),
            "tpos_b": np.zeros((64,), np.float32),
        }
        for i in range(4):
            hc[f"point_embed{i}"] = arrays[f"sam_prompt_encoder.point_embeddings.{i}.weight"]
        save_file({k: np.ascontiguousarray(v, np.float32) for k, v in hc.items()}, a.host_consts)
        print(f"saved {a.host_consts}")

    if a.parity:
        write_parity(model, a, g, n1d, n2d)


def write_parity(model, a, g, n1d, n2d):
    """HF reference inputs/outputs for edgetam_parity_main (all NHWC / token-major)."""
    assert a.video, "--parity needs --video"
    torch.manual_seed(1)
    pix = read_frame(a.video, a.size)
    p = {"pixels": pix}
    with torch.no_grad():
        feats = model.get_image_features(torch.from_numpy(pix).permute(0, 3, 1, 2))
        fpn = feats.fpn_hidden_states   # list of [HW, 1, C] seq-first (conv_s0/s1 applied)
        sizes = [4 * g, 2 * g, g]
        nhwc = [f.permute(1, 0, 2).reshape(1, s, s, -1) for f, s in zip(fpn, sizes)]
        p["feat_s0"], p["feat_s1"], p["pix_raw"] = (t.numpy() for t in nhwc)

        # Memory encoder + perceiver on two synthetic masks (sigmoid*20-10 domain, like the graph).
        yy, xx = np.mgrid[0:a.size, 0:a.size]
        def blob(cx, cy, r):
            m = ((xx - cx) ** 2 + (yy - cy) ** 2 < r * r).astype(np.float32)
            return (m * 20.0 - 10.0)[None, :, :, None]
        masks = [blob(0.45 * a.size, 0.40 * a.size, 0.12 * a.size),
                 blob(0.50 * a.size, 0.45 * a.size, 0.10 * a.size)]
        pix_feat = torch.from_numpy(p["pix_raw"]).permute(0, 3, 1, 2)
        mems = []
        for i, m in enumerate(masks):
            f, pos = model.memory_encoder(pix_feat, torch.from_numpy(m).permute(0, 3, 1, 2))
            lat, lpos = model.spatial_perceiver(f, pos)          # [1,512,64] each
            p[f"mask_for_mem{i}"] = m
            p[f"mem{i}"] = lat.numpy()
            mems.append((lat[0], lpos[0]))

        # Memory attention: slot 0 = conditioning frame (t_pos 0), slot 1 = previous frame (t_pos 1).
        nm = model.num_maskmem
        tpe = model.memory_temporal_positional_encoding  # (7,1,1,64)
        slot_tpe = torch.stack([tpe[nm - 0 - 1, 0, 0], tpe[nm - 1 - 1, 0, 0]], 0)  # (2,64)
        ptrs = torch.randn(16, 256) * 0.5
        ptr_tok = ptrs.reshape(16, 4, 64).reshape(64, 64)   # split each pointer into 4 tokens
        memory = torch.cat([mems[0][0], mems[1][0], ptr_tok], 0)[:, None]          # [N,1,64]
        mpos = torch.cat([mems[0][1] + slot_tpe[0], mems[1][1] + slot_tpe[1],
                          torch.zeros(64, 64)], 0)[:, None]
        cur = fpn[-1]                                                                # [HW,1,256]
        cur_pos = feats.fpn_position_encoding[-1]
        pf = model.memory_attention(current_vision_features=cur, memory=memory,
                                    current_vision_position_embeddings=cur_pos,
                                    memory_posision_embeddings=mpos,
                                    num_object_pointer_tokens=64, num_spatial_memory_tokens=2)
        p["mem_bank"] = torch.stack([mems[0][0], mems[1][0]], 0)[None].numpy()      # [1,2,512,64]
        p["slot_tpe"] = slot_tpe.reshape(1, 2, 1, 64).numpy()
        p["ptr_tok"] = ptr_tok.reshape(1, 1, 64, 64).numpy()
        p["ptr_pos"] = np.zeros((1, 1, 64, 64), np.float32)
        p["key_mask"] = np.zeros((1, 1, 1, 2 * (n1d + n2d) + 64), np.float32)
        p["pix_feat"] = pf.reshape(1, g, g, 256).numpy()  # [1,1,HW,256] -> NHWC
    arrays = {k: np.ascontiguousarray(np.asarray(v, np.float32)) for k, v in p.items()}
    save_file(arrays, a.parity)
    print(f"saved {a.parity}: " + ", ".join(f"{k}{list(v.shape)}" for k, v in arrays.items()))


if __name__ == "__main__":
    main()
