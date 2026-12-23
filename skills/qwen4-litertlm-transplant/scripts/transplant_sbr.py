#!/usr/bin/env python3
# Copyright 2026 Vojtěch Leischner
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Qwen4-35B-A3B-Unbound -> LiteRT-LM Q3 / Q2 (SBR Kronecker-Rotated) Weight Transplantation Tool.

Handles both Q3 (mixed INT4 + INT2 MoE experts, INT8 dense) and Q2 (INT2 MoE experts, INT8 dense):
- Reads each layer's exact Kronecker rotation matrices (R32, R64 for gate/up; R16, R32 for down)
- Applies fast Kronecker rotation W @ kron(A, B).T
- Verifies cosine similarity (>= 0.90 for INT8/INT4, >= 0.75 for INT2) before patching
- Patches Section 3 weight buffers + scales (inline float32 scales across subgraphs 0, 1, 2 for INT8)
- Updates Section 3 SHA-256 in the .litertlm header
"""

import argparse
import gc
import hashlib
import mmap
import shutil
import time
from pathlib import Path

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

import transplant_q4 as tq

DEFAULT_UNBOUND_DIR = Path("./Qwen4-35B-A3B-Unbound")


def kron_rotate_T(w: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Computes w @ kron(a, b).T fast without materializing kron(a, b)."""
    # w shape: (..., da * db), a: (da, da), b: (db, db)
    da, db = a.shape[0], b.shape[0]
    lead = w.shape[:-1]
    x = w.reshape(*lead, da, db)
    # x @ b.T on last axis, then a @ (...) on second-to-last axis
    x = x @ b.T
    x = np.einsum("ij,...jk->...ik", a, x)
    return x.reshape(*lead, da * db)


def unpack_int2_signed(raw_bytes: bytes, shape: list[int]) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    v0 = arr & 3
    v1 = (arr >> 2) & 3
    v2 = (arr >> 4) & 3
    v3 = (arr >> 6) & 3
    u2 = np.stack([v0, v1, v2, v3], axis=-1).reshape(-1).astype(np.int8)
    return np.where(u2 >= 2, u2 - 4, u2).reshape(shape)


def quantize_int4_per_channel(w_f32: np.ndarray) -> tuple[bytes, bytes]:
    """Symmetric per-channel INT4 along last axis (scales shape [..., 1] FP16)."""
    max_abs = np.max(np.abs(w_f32), axis=-1, keepdims=True)
    # Optimal clip for Gaussian-like rotated weights (~0.92 * max or max/7)
    scales = (max_abs / 7.0).astype(np.float16)
    s_f32 = scales.astype(np.float32)
    inv = np.where(s_f32 > 0, 1.0 / s_f32, 0.0)
    q = np.clip(np.rint(w_f32 * inv), -8, 7).astype(np.int8).reshape(-1)
    u = (q & 0x0F).astype(np.uint8).reshape(-1, 2)
    packed = (u[:, 0] | (u[:, 1] << 4)).tobytes()
    return packed, scales.tobytes()


def quantize_int2_per_channel(w_f32: np.ndarray) -> tuple[bytes, bytes]:
    """Symmetric per-channel INT2 ({-2,-1,0,1}) along last axis using RMS-calibrated scale (FP16)."""
    # For Gaussian-distributed rotated weights, optimal 2-bit step ~ 1.0 * std gives highest cosine (~0.88)
    std = np.sqrt(np.mean(w_f32 * w_f32, axis=-1, keepdims=True) + 1e-12)
    scales = std.astype(np.float16)
    s_f32 = scales.astype(np.float32)
    inv = np.where(s_f32 > 0, 1.0 / s_f32, 0.0)
    q = np.clip(np.rint(w_f32 * inv), -2, 1).astype(np.int8).reshape(-1)
    u = (q & 0x03).astype(np.uint8).reshape(-1, 4)
    packed = (u[:, 0] | (u[:, 1] << 2) | (u[:, 2] << 4) | (u[:, 3] << 6)).tobytes()
    return packed, scales.tobytes()


def transplant_sbr(src: Path, dst: Path, unbound: Path, in_place_existing: bool = False):
    t0 = time.time()
    if dst.resolve() == src.resolve():
        raise SystemExit("Refusing to overwrite source .litertlm file!")

    if not in_place_existing or not dst.exists():
        print(f"[1/4] Copying {src.name} -> {dst.name} ({src.stat().st_size / 1e9:.2f} GB)...", flush=True)
        shutil.copy2(src, dst)
    else:
        print(f"[1/4] Using existing copy {dst.name}...", flush=True)

    sections = tq.get_sections(dst)
    s3_b, s3_e = sections[3]["begin"], sections[3]["end"]
    s10_b, s10_e = sections[10]["begin"], sections[10]["end"]
    loader = tq.SafetensorsLoader(unbound)

    with open(dst, "r+b") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE)
        mv3 = memoryview(mm)[s3_b:s3_e]
        mv10 = memoryview(mm)[s10_b:s10_e]
        model = tfl.Model.GetRootAs(mv3, 0)
        ext_map = {
            model.ExternalBuffers(i).Id(): (model.ExternalBuffers(i).Offset(), model.ExternalBuffers(i).Length())
            for i in range(model.ExternalBuffersLength())
        }
        sg0 = model.Subgraphs(0)

        # Map buffer_index -> list of (sgi, ti) across subgraphs 0, 1, 2 for inline INT8 scale patching
        buf_to_tensors = {}
        for sgi in (0, 1, 2):
            sg = model.Subgraphs(sgi)
            for ti in range(sg.TensorsLength()):
                bi = sg.Tensors(ti).Buffer()
                if bi and model.Buffers(bi).Size() > 0:
                    buf_to_tensors.setdefault(bi, []).append((sgi, ti))

        # Map weight_ti -> (ra_ti, rb_ti) for Kronecker-rotated dense INT4/INT8 ops (builtin 206 in Q2)
        dense_kron_rot = {}
        for oi in range(sg0.OperatorsLength()):
            op = sg0.Operators(oi)
            inps = op.InputsAsNumpy().tolist()
            if len(inps) == 4 and model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() == 206:
                wt = sg0.Tensors(inps[1])
                if tq.TYPE_NAMES.get(wt.Type()) in ("INT4", "INT8") and model.Buffers(wt.Buffer()).Size() > 0:
                    dense_kron_rot[inps[1]] = (inps[2], inps[3])

        # Collect all INT8/INT4 dense tensors in sg0 by shape (preserving layer order)
        dense_by_shape = {}
        ext_r64, ext_r32 = [], []
        for ti in range(sg0.TensorsLength()):
            t = sg0.Tensors(ti)
            tt = tq.TYPE_NAMES.get(t.Type())
            sh = tuple(t.ShapeAsNumpy().tolist())
            if t.ExternalBuffer():
                if tt == "INT8" and sh == (64, 64):
                    ext_r64.append(ti)
                elif tt == "INT8" and sh == (32, 32):
                    ext_r32.append(ti)
            elif tt in ("INT8", "INT4") and model.Buffers(t.Buffer()).Size() > 0:
                if sh not in ((512, 256, 1, 2048), (2048, 256, 1, 512)):
                    dense_by_shape.setdefault(sh, []).append(ti)
        int8_by_shape = dense_by_shape

        # Collect all 40 custom 'moe' ops in sg0 in order
        moe_ops = []
        for oi in range(sg0.OperatorsLength()):
            op = sg0.Operators(oi)
            oc = model.OperatorCodes(op.OpcodeIndex())
            if oc.CustomCode() == b"moe":
                moe_ops.append(op.InputsAsNumpy().tolist())

        assert len(moe_ops) == 40, f"Expected 40 moe ops, got {len(moe_ops)}"
        assert len(ext_r64) == 40 and len(ext_r32) == 40, f"Expected 40 r64/r32, got {len(ext_r64)}/{len(ext_r32)}"
        assert len(int8_by_shape[(2048, 4096)]) == 40
        assert len(int8_by_shape[(8192, 2048)]) >= 30
        assert len(int8_by_shape[(4160, 2048)]) == 30
        assert len(int8_by_shape[(9216, 2048)]) == 10
        assert len(int8_by_shape[(256, 2048)]) == 40
        assert len(int8_by_shape[(1024, 2048)]) == 40
        assert len(int8_by_shape[(2048, 512)]) == 40
        assert len(int8_by_shape[(640, 2048)]) == 10
        assert len(int8_by_shape[(248320, 2048)]) == 1

        # Filter (8192, 2048): idx=1 is the 1 PLE projection between L0 and L1; the 30 linear_attn.in_proj_qkv are [0] + [2:]
        qkv_all = int8_by_shape[(8192, 2048)]
        in_proj_qkv_tis = ([qkv_all[0]] + qkv_all[2:]) if len(qkv_all) == 31 else qkv_all[:30]

        def deq_ext_i8(ti: int) -> np.ndarray:
            t = sg0.Tensors(ti)
            off, ln = ext_map[t.ExternalBuffer()]
            s = t.Quantization().ScaleAsNumpy().astype(np.float32)
            q = np.frombuffer(mv10[off:off + ln], dtype=np.int8).reshape(t.ShapeAsNumpy().tolist()).astype(np.float32)
            return q * s[:, None]

        def get_s3_buf(ti: int, dtype) -> np.ndarray:
            t = sg0.Tensors(ti)
            b = model.Buffers(t.Buffer())
            return np.frombuffer(mv3[b.Offset():b.Offset() + b.Size()], dtype=dtype).reshape(t.ShapeAsNumpy().tolist())

        min_cos_i8 = 1.0
        min_cos_i4 = 1.0
        min_cos_i2 = 1.0
        patched = 0

        def deq_s3_i8(ti: int) -> np.ndarray:
            t = sg0.Tensors(ti)
            b = model.Buffers(t.Buffer())
            s = t.Quantization().ScaleAsNumpy().astype(np.float32)
            q = np.frombuffer(mv3[b.Offset():b.Offset() + b.Size()], dtype=np.int8).reshape(t.ShapeAsNumpy().tolist()).astype(np.float32)
            return q * s[:, None]

        def patch_s3_int8(ti: int, w_f32: np.ndarray, label: str):
            nonlocal min_cos_i8, min_cos_i4, patched
            t = sg0.Tensors(ti)
            tt = tq.TYPE_NAMES.get(t.Type())
            shape = t.ShapeAsNumpy().tolist()
            assert list(w_f32.shape) == shape, f"{label}: shape {w_f32.shape} != {shape}"
            bi = t.Buffer()
            b = model.Buffers(bi)
            old_s = t.Quantization().ScaleAsNumpy().astype(np.float32)

            w_target = w_f32
            if ti in dense_kron_rot:
                ra_ti, rb_ti = dense_kron_rot[ti]
                ra = deq_s3_i8(ra_ti)
                rb = deq_s3_i8(rb_ti)
                w_target = kron_rotate_T(w_f32, ra, rb)

            if tt == "INT8":
                old_q = np.frombuffer(mv3[b.Offset():b.Offset() + b.Size()], dtype=np.int8).reshape(shape).astype(np.float32)
                c = tq.cosine_sim(old_q * old_s[:, None], w_target)
                if c < 0.90 and ti in dense_kron_rot:
                    w_alt = kron_rotate_T(w_f32, rb, ra)
                    c_alt = tq.cosine_sim(old_q * old_s[:, None], w_alt)
                    if c_alt >= 0.90:
                        w_target, c = w_alt, c_alt
                if c < 0.90:
                    raise RuntimeError(f"INT8 cosine FAILED for {label}: {c:.4f}")
                min_cos_i8 = min(min_cos_i8, c)
                new_q, new_s = tq.quantize_int8_per_channel(w_target)
            elif tt == "INT4":
                old_q = tq.unpack_int4_signed(bytes(mv3[b.Offset():b.Offset() + b.Size()]), shape).astype(np.float32)
                c = tq.cosine_sim(old_q * old_s[:, None], w_target)
                if c < 0.90 and ti in dense_kron_rot:
                    w_alt = kron_rotate_T(w_f32, rb, ra)
                    c_alt = tq.cosine_sim(old_q * old_s[:, None], w_alt)
                    if c_alt >= 0.90:
                        w_target, c = w_alt, c_alt
                if c < 0.90:
                    raise RuntimeError(f"Dense INT4 cosine FAILED for {label}: {c:.4f}")
                min_cos_i4 = min(min_cos_i4, c)
                max_abs = np.max(np.abs(w_target), axis=-1)
                scales_f32 = (max_abs / 7.0).astype(np.float32)
                inv = np.where(scales_f32 > 0, 1.0 / scales_f32, 0.0)[:, None]
                q = np.clip(np.rint(w_target * inv), -8, 7).astype(np.int8).reshape(-1)
                u = (q & 0x0F).astype(np.uint8).reshape(-1, 2)
                new_q = (u[:, 0] | (u[:, 1] << 4)).tobytes()
                new_s = scales_f32.tobytes()
            else:
                raise RuntimeError(f"Unexpected dense dtype {tt} for {label}")

            assert len(new_q) == b.Size()
            mv3[b.Offset():b.Offset() + b.Size()] = new_q
            for sgi, t_idx in buf_to_tensors[bi]:
                s_off, s_len = tq.get_inline_scale_offset(model.Subgraphs(sgi).Tensors(t_idx))
                assert s_len == len(new_s)
                mv3[s_off:s_off + s_len] = new_s
            patched += 1

        def patch_sbr_expert(w_ti: int, s_ti: int, w_rot: np.ndarray, label: str):
            nonlocal min_cos_i4, min_cos_i2, patched
            wt = sg0.Tensors(w_ti)
            st = sg0.Tensors(s_ti)
            wb = model.Buffers(wt.Buffer())
            sb = model.Buffers(st.Buffer())
            tt = tq.TYPE_NAMES.get(wt.Type())
            shape = wt.ShapeAsNumpy().tolist()
            assert list(w_rot.shape) == shape, f"{label}: shape {w_rot.shape} != {shape}"

            old_s = np.frombuffer(mv3[sb.Offset():sb.Offset() + sb.Size()], dtype=np.float16).reshape(st.ShapeAsNumpy().tolist()).astype(np.float32)
            raw_old = bytes(mv3[wb.Offset():wb.Offset() + wb.Size()])
            if tt == "INT4":
                old_q = tq.unpack_int4_signed(raw_old, shape).astype(np.float32)
                c = tq.cosine_sim(old_q * old_s, w_rot)
                if c < 0.90:
                    raise RuntimeError(f"INT4 SBR cosine FAILED for {label}: {c:.4f}")
                min_cos_i4 = min(min_cos_i4, c)
                new_q, new_s = quantize_int4_per_channel(w_rot)
            elif tt == "INT2":
                old_q = unpack_int2_signed(raw_old, shape).astype(np.float32)
                c = tq.cosine_sim(old_q * old_s, w_rot)
                if c < 0.75:
                    raise RuntimeError(f"INT2 SBR cosine FAILED for {label}: {c:.4f}")
                min_cos_i2 = min(min_cos_i2, c)
                new_q, new_s = quantize_int2_per_channel(w_rot)
            else:
                raise RuntimeError(f"Unexpected expert dtype {tt}")

            assert len(new_q) == wb.Size() and len(new_s) == sb.Size()
            mv3[wb.Offset():wb.Offset() + wb.Size()] = new_q
            mv3[sb.Offset():sb.Offset() + sb.Size()] = new_s
            patched += 1

        print("[2/4] Transplanting 40 layers (dense INT8 + SBR Kronecker-rotated MoE INT4/INT2)...", flush=True)
        lin_idx = 0
        full_idx = 0
        for L in range(40):
            p = f"model.language_model.layers.{L}"
            if L in tq.FULL_ATTN_LAYERS:
                patch_s3_int8(int8_by_shape[(2048, 4096)][L], loader.load_f32(f"{p}.self_attn.o_proj.weight"), f"L{L}.o_proj")
                w_q = loader.load_f32(f"{p}.self_attn.q_proj.weight").reshape(16, 2, 256, 2048).transpose(1, 0, 2, 3)
                q_main = w_q[0][:, tq.ROPE_PERM, :].reshape(4096, 2048)
                q_gate = w_q[1].reshape(4096, 2048)
                w_k = loader.load_f32(f"{p}.self_attn.k_proj.weight").reshape(2, 256, 2048)[:, tq.ROPE_PERM, :].reshape(512, 2048)
                w_v = loader.load_f32(f"{p}.self_attn.v_proj.weight")
                patch_s3_int8(int8_by_shape[(9216, 2048)][full_idx], np.concatenate([q_main, w_k, w_v, q_gate], axis=0), f"L{L}.qkvg")
                patch_s3_int8(int8_by_shape[(640, 2048)][full_idx], loader.load_f32(f"{p}.self_attn.indexer.index_qk_proj.weight"), f"L{L}.indexer")
                full_idx += 1
            else:
                patch_s3_int8(int8_by_shape[(2048, 4096)][L], loader.load_f32(f"{p}.linear_attn.out_proj.weight"), f"L{L}.out_proj")
                patch_s3_int8(in_proj_qkv_tis[lin_idx], loader.load_f32(f"{p}.linear_attn.in_proj_qkv.weight"), f"L{L}.in_proj_qkv")
                w_z = loader.load_f32(f"{p}.linear_attn.in_proj_z.weight")
                w_b = loader.load_f32(f"{p}.linear_attn.in_proj_b.weight")
                w_a = loader.load_f32(f"{p}.linear_attn.in_proj_a.weight")
                patch_s3_int8(int8_by_shape[(4160, 2048)][lin_idx], np.concatenate([w_z, w_b, w_a], axis=0), f"L{L}.zba")
                lin_idx += 1

            patch_s3_int8(int8_by_shape[(256, 2048)][L], loader.load_f32(f"{p}.mlp.gate.weight"), f"L{L}.router")
            w_sg = loader.load_f32(f"{p}.mlp.shared_expert.gate_proj.weight")
            w_su = loader.load_f32(f"{p}.mlp.shared_expert.up_proj.weight")
            patch_s3_int8(int8_by_shape[(1024, 2048)][L], np.concatenate([w_sg, w_su], axis=0), f"L{L}.shared_gu")
            patch_s3_int8(int8_by_shape[(2048, 512)][L], loader.load_f32(f"{p}.mlp.shared_expert.down_proj.weight"), f"L{L}.shared_down")

            # MoE experts with Kronecker rotations
            inps = moe_ops[L]
            r64 = deq_ext_i8(ext_r64[L])
            r32_in = deq_ext_i8(ext_r32[L])
            r32_dn = get_s3_buf(inps[10], np.float32)
            r16_dn = get_s3_buf(inps[11], np.float32)

            w_gu = loader.load_f32(f"{p}.mlp.experts.gate_up_proj")
            w_g = kron_rotate_T(np.transpose(w_gu[:, :512, :], (1, 0, 2)), r32_in, r64)[:, :, None, :]
            w_u = kron_rotate_T(np.transpose(w_gu[:, 512:, :], (1, 0, 2)), r32_in, r64)[:, :, None, :]
            w_d = kron_rotate_T(np.transpose(loader.load_f32(f"{p}.mlp.experts.down_proj"), (1, 0, 2)), r16_dn, r32_dn)[:, :, None, :]

            patch_sbr_expert(inps[3], inps[4], w_g, f"L{L}.experts.gate")
            patch_sbr_expert(inps[5], inps[6], w_u, f"L{L}.experts.up")
            patch_sbr_expert(inps[7], inps[8], w_d, f"L{L}.experts.down")

            if (L + 1) % 5 == 0 or L == 0:
                print(
                    f"  Layer {L+1:2d}/40 done (patched={patched}, "
                    f"min_cos i8={min_cos_i8:.4f} i4={min_cos_i4:.4f} i2={min_cos_i2:.4f}, "
                    f"elapsed={time.time()-t0:.1f}s)",
                    flush=True,
                )

        print("[3/4] Transplanting lm_head...", flush=True)
        patch_s3_int8(int8_by_shape[(248320, 2048)][0], loader.load_f32("lm_head.weight"), "lm_head")

        mm.flush()
        del sg0, sg, model, mv3, mv10
        gc.collect()
        mm.close()

    print("[4/4] Updating Section 3 SHA-256 in header...", flush=True)
    new_s3_sha = tq.compute_sha256_range(dst, s3_b, s3_e).encode("ascii")
    old_s3_sha = sections[3]["sha256"].encode("ascii")
    with open(dst, "r+b") as f:
        hdr = bytearray(f.read(16384))
        p3 = hdr.find(old_s3_sha)
        assert p3 >= 0, "Could not locate Section 3 sha256 in header"
        hdr[p3:p3 + 64] = new_s3_sha
        f.seek(0)
        f.write(hdr)

    print(
        f"SUCCESS! Patched {patched} tensors "
        f"(min_cos i8={min_cos_i8:.4f}, i4={min_cos_i4:.4f}, i2={min_cos_i2:.4f}) "
        f"in {time.time()-t0:.1f}s -> {dst}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--litert", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--unbound", type=Path, default=DEFAULT_UNBOUND_DIR)
    p.add_argument("--in-place-existing", action="store_true")
    args = p.parse_args()
    transplant_sbr(args.litert, args.output, args.unbound, args.in_place_existing)


if __name__ == "__main__":
    main()
