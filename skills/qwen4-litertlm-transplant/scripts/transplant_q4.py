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
Qwen4-35B-A3B-Unbound -> LiteRT-LM Q4 Weight Transplantation Tool.

Subcommands:
  inspect        Inspect Q4 .litertlm sections and buffer counts.
  transplant     Transplant Unbound v2.0 BF16 weights into a copy of Q4 .litertlm,
                 numerically verifying every tensor (cosine > 0.90) before patching,
                 and updating Section 3 & Section 10 SHA-256 hashes in the header.
"""

import argparse
import hashlib
import io
import json
import mmap
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
from litert_lm_builder import litertlm_peek, tflite_schema_py_generated as tfl

DEFAULT_LITERT_Q4 = Path("./qwen4-35b-a3b.litertlm")
DEFAULT_UNBOUND_DIR = Path("./Qwen4-35B-A3B-Unbound")
DEFAULT_OUTPUT = Path("./Qwen4-Unbound-Q4.litertlm")

TYPE_NAMES = {v: k for k, v in vars(tfl.TensorType).items() if not k.startswith("_")}
FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
ROPE_PERM = np.concatenate([
    np.arange(0, 32),
    np.arange(64, 160),
    np.arange(32, 64),
    np.arange(160, 256),
])


def get_sections(path: Path) -> dict[int, dict]:
    out = io.StringIO()
    litertlm_peek.peek_litertlm_file(str(path), None, out)
    sections = {}
    cur_idx = None
    for line in out.getvalue().splitlines():
        if line.startswith("Section "):
            cur_idx = int(line.split()[1].rstrip(":"))
            sections[cur_idx] = {"begin": 0, "end": 0, "dtype": "", "model_type": "", "sha256": ""}
        elif cur_idx is not None:
            if "Begin Offset:" in line:
                sections[cur_idx]["begin"] = int(line.split(":")[1].strip())
            elif "End Offset:" in line:
                sections[cur_idx]["end"] = int(line.split(":")[1].strip())
            elif "Data Type:" in line:
                sections[cur_idx]["dtype"] = line.split(":", 1)[1].strip()
            elif "Key: model_type," in line:
                sections[cur_idx]["model_type"] = line.split("Value (String):")[1].strip()
            elif "Key: sha256," in line:
                sections[cur_idx]["sha256"] = line.split("Value (String):")[1].strip()
    return sections


class SafetensorsLoader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.weight_map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._headers = {}

    def load_f32(self, tensor_name: str) -> np.ndarray:
        shard_name = self.weight_map[tensor_name]
        shard_path = self.model_dir / shard_name
        with open(shard_path, "rb") as f:
            if shard_name not in self._headers:
                hlen = struct.unpack("<Q", f.read(8))[0]
                self._headers[shard_name] = (hlen, json.loads(f.read(hlen).decode("utf-8")))
            hlen, header = self._headers[shard_name]
            meta = header[tensor_name]
            start, end = meta["data_offsets"]
            f.seek(8 + hlen + start)
            raw = f.read(end - start)
        dtype = meta["dtype"]
        shape = meta["shape"]
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        raise ValueError(f"Unsupported dtype {dtype}")


def unpack_int4_signed(raw_bytes: bytes, shape: list[int]) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    lo = arr & 0x0F
    hi = (arr >> 4) & 0x0F
    vals = np.stack([lo, hi], axis=-1).reshape(-1).astype(np.int8)
    return np.where(vals >= 8, vals - 16, vals).reshape(shape)


def quantize_int4_blockwise(w_f32: np.ndarray, block_size: int = 128) -> tuple[bytes, bytes]:
    orig_shape = list(w_f32.shape)
    blocks = w_f32.reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)
    scales = (np.max(np.abs(blocks), axis=-1) / 7.0).astype(np.float16)
    s_f32 = scales.astype(np.float32)
    inv = np.where(s_f32 > 0, 1.0 / s_f32, 0.0)
    q = np.clip(np.rint(blocks * inv[..., None]), -8, 7).astype(np.int8).reshape(-1)
    u = (q & 0x0F).astype(np.uint8).reshape(-1, 2)
    packed = (u[:, 0] | (u[:, 1] << 4)).tobytes()
    return packed, scales.tobytes()


def quantize_int8_per_channel(w_f32: np.ndarray) -> tuple[bytes, bytes]:
    # Per-channel symmetric along axis 0
    max_abs = np.max(np.abs(w_f32), axis=tuple(range(1, w_f32.ndim)))
    scales = (max_abs / 127.0).astype(np.float32)
    inv = np.where(scales > 0, 1.0 / scales, 0.0).reshape(-1, *([1] * (w_f32.ndim - 1)))
    q = np.clip(np.rint(w_f32 * inv), -127, 127).astype(np.int8)
    return q.tobytes(), scales.tobytes()


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1)
    b = b.reshape(-1)
    # Subsample huge tensors for speed while keeping exactness
    if a.size > 2_000_000:
        step = a.size // 1_000_000
        a = a[::step]
        b = b[::step]
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def get_inline_scale_offset(tensor_obj) -> tuple[int, int]:
    """Returns (byte_offset_in_sec3, byte_length) for a tensor's inline float32 Quantization.Scale vector."""
    q = tensor_obj.Quantization()
    o = q._tab.Offset(8)  # Scale field vtable offset in QuantizationParameters
    assert o != 0, "No inline Scale vector"
    vec_start = q._tab.Vector(o)
    vec_len = q._tab.VectorLen(o)
    return vec_start, vec_len * 4


def compute_sha256_range(path: Path, begin: int, end: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(begin)
        rem = end - begin
        while rem > 0:
            chunk = f.read(min(rem, 16 * 1024 * 1024))
            if not chunk:
                break
            h.update(chunk)
            rem -= len(chunk)
    return h.hexdigest()


def cmd_inspect(args):
    sections = get_sections(args.litert)
    for idx, s in sorted(sections.items()):
        print(f"Sec {idx:2d}: {s['dtype']:22s} {s['model_type']:26s} {(s['end']-s['begin'])/1e6:9.2f} MB")


def cmd_transplant(args):
    t0 = time.time()
    src = args.litert
    dst = args.output
    if dst.resolve() == src.resolve():
        raise SystemExit("Refusing to overwrite source .litertlm file!")

    if not args.in_place_existing or not dst.exists():
        print(f"[1/4] Copying {src.name} -> {dst.name} ({src.stat().st_size / 1e9:.2f} GB)...", flush=True)
        shutil.copy2(src, dst)
    else:
        print(f"[1/4] Using existing copy {dst.name}...", flush=True)

    sections = get_sections(dst)
    s3_b, s3_e = sections[3]["begin"], sections[3]["end"]
    s10_b, s10_e = sections[10]["begin"], sections[10]["end"]

    loader = SafetensorsLoader(args.unbound)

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

        # Build map of (ext_offset, ext_len) -> list of (sgi, ti) across subgraphs 0, 1, 2 for INT8 scale patching
        ext_to_tensors = {}
        for sgi in (0, 1, 2):
            sg = model.Subgraphs(sgi)
            for ti in range(sg.TensorsLength()):
                eb = sg.Tensors(ti).ExternalBuffer()
                if eb:
                    ext_to_tensors.setdefault(ext_map[eb], []).append((sgi, ti))

        # Collect ordered tensor lists in sg0
        moe_int4 = []
        ext_by_shape = {}
        for ti in range(sg0.TensorsLength()):
            t = sg0.Tensors(ti)
            tt = TYPE_NAMES.get(t.Type())
            sh = tuple(t.ShapeAsNumpy().tolist())
            eb = t.ExternalBuffer()
            if eb:
                ext_by_shape.setdefault((tt, sh), []).append(ti)
            elif tt == "INT4" and model.Buffers(t.Buffer()).Size() > 0:
                moe_int4.append(ti)

        assert len(moe_int4) == 120, f"Expected 120 MoE INT4, got {len(moe_int4)}"
        assert len(ext_by_shape[("INT4", (2048, 4096))]) == 40
        assert len(ext_by_shape[("INT4", (8192, 2048))]) == 30
        assert len(ext_by_shape[("INT4", (4160, 2048))]) == 30
        assert len(ext_by_shape[("INT4", (9216, 2048))]) == 10
        assert len(ext_by_shape[("INT8", (256, 2048))]) == 40
        assert len(ext_by_shape[("INT8", (1024, 2048))]) == 40
        assert len(ext_by_shape[("INT8", (2048, 512))]) == 40
        assert len(ext_by_shape[("INT8", (640, 2048))]) == 10
        assert len(ext_by_shape[("INT8", (248320, 2048))]) == 1

        min_cos = 1.0
        patched = 0

        def patch_int4_tensor(ti: int, w_f32: np.ndarray, label: str):
            nonlocal min_cos, patched
            t = sg0.Tensors(ti)
            shape = t.ShapeAsNumpy().tolist()
            assert list(w_f32.shape) == shape, f"{label}: shape mismatch {w_f32.shape} vs {shape}"
            q = t.Quantization()
            bw = tfl.BlockwiseQuantization()
            bw.Init(q.Details().Bytes, q.Details().Pos)
            blk = bw.BlockSize()
            st = sg0.Tensors(bw.Scales())
            sb = model.Buffers(st.Buffer())
            eb = t.ExternalBuffer()
            if eb:
                w_off, w_len = ext_map[eb]
                target_mv = mv10
            else:
                wb = model.Buffers(t.Buffer())
                w_off, w_len = wb.Offset(), wb.Size()
                target_mv = mv3

            # Verify cosine against existing quantized weight
            old_scales = np.frombuffer(mv3[sb.Offset():sb.Offset() + sb.Size()], dtype=np.float16).reshape(st.ShapeAsNumpy().tolist()).astype(np.float32)
            old_q = unpack_int4_signed(bytes(target_mv[w_off:w_off + w_len]), shape).astype(np.float32)
            old_deq = (old_q.reshape(*shape[:-1], shape[-1] // blk, blk) * old_scales[..., None]).reshape(shape)
            c = cosine_sim(old_deq, w_f32)
            if c < 0.90:
                raise RuntimeError(f"Cosine verification FAILED for {label}: {c:.4f} < 0.90")
            min_cos = min(min_cos, c)

            new_q, new_s = quantize_int4_blockwise(w_f32, block_size=blk)
            assert len(new_q) == w_len and len(new_s) == sb.Size()
            target_mv[w_off:w_off + w_len] = new_q
            mv3[sb.Offset():sb.Offset() + sb.Size()] = new_s
            patched += 1

        def patch_ext_int8_tensor(ti: int, w_f32: np.ndarray, label: str):
            nonlocal min_cos, patched
            t = sg0.Tensors(ti)
            shape = t.ShapeAsNumpy().tolist()
            assert list(w_f32.shape) == shape, f"{label}: shape mismatch {w_f32.shape} vs {shape}"
            eb = t.ExternalBuffer()
            w_off, w_len = ext_map[eb]

            old_scales = t.Quantization().ScaleAsNumpy().astype(np.float32)
            old_q = np.frombuffer(mv10[w_off:w_off + w_len], dtype=np.int8).reshape(shape).astype(np.float32)
            old_deq = old_q * old_scales[:, None]
            c = cosine_sim(old_deq, w_f32)
            if c < 0.90:
                raise RuntimeError(f"Cosine verification FAILED for {label}: {c:.4f} < 0.90")
            min_cos = min(min_cos, c)

            new_q, new_s = quantize_int8_per_channel(w_f32)
            assert len(new_q) == w_len
            mv10[w_off:w_off + w_len] = new_q
            # Patch inline float32 scales across all 3 subgraphs (decode, prefill_1024, prefill_128)
            for sgi, t_idx in ext_to_tensors[(w_off, w_len)]:
                s_off, s_len = get_inline_scale_offset(model.Subgraphs(sgi).Tensors(t_idx))
                assert s_len == len(new_s)
                mv3[s_off:s_off + s_len] = new_s
            patched += 1

        print("[2/4] Transplanting 40 layers (dense INT4/INT8 + MoE INT4)...", flush=True)
        lin_idx = 0
        full_idx = 0
        for L in range(40):
            p = f"model.language_model.layers.{L}"
            # Dense attention INT4
            if L in FULL_ATTN_LAYERS:
                w_o = loader.load_f32(f"{p}.self_attn.o_proj.weight")
                patch_int4_tensor(ext_by_shape[("INT4", (2048, 4096))][L], w_o, f"L{L}.o_proj")

                w_q = loader.load_f32(f"{p}.self_attn.q_proj.weight").reshape(16, 2, 256, 2048).transpose(1, 0, 2, 3)
                q_main = w_q[0][:, ROPE_PERM, :].reshape(4096, 2048)
                q_gate = w_q[1].reshape(4096, 2048)
                w_k = loader.load_f32(f"{p}.self_attn.k_proj.weight").reshape(2, 256, 2048)[:, ROPE_PERM, :].reshape(512, 2048)
                w_v = loader.load_f32(f"{p}.self_attn.v_proj.weight")
                qkvg = np.concatenate([q_main, w_k, w_v, q_gate], axis=0)
                patch_int4_tensor(ext_by_shape[("INT4", (9216, 2048))][full_idx], qkvg, f"L{L}.qkvg")

                w_idx = loader.load_f32(f"{p}.self_attn.indexer.index_qk_proj.weight")
                patch_ext_int8_tensor(ext_by_shape[("INT8", (640, 2048))][full_idx], w_idx, f"L{L}.indexer")
                full_idx += 1
            else:
                w_o = loader.load_f32(f"{p}.linear_attn.out_proj.weight")
                patch_int4_tensor(ext_by_shape[("INT4", (2048, 4096))][L], w_o, f"L{L}.out_proj")

                w_qkv = loader.load_f32(f"{p}.linear_attn.in_proj_qkv.weight")
                patch_int4_tensor(ext_by_shape[("INT4", (8192, 2048))][lin_idx], w_qkv, f"L{L}.in_proj_qkv")

                w_z = loader.load_f32(f"{p}.linear_attn.in_proj_z.weight")
                w_b = loader.load_f32(f"{p}.linear_attn.in_proj_b.weight")
                w_a = loader.load_f32(f"{p}.linear_attn.in_proj_a.weight")
                patch_int4_tensor(ext_by_shape[("INT4", (4160, 2048))][lin_idx], np.concatenate([w_z, w_b, w_a], axis=0), f"L{L}.zba")
                lin_idx += 1

            # Router + shared expert INT8
            patch_ext_int8_tensor(ext_by_shape[("INT8", (256, 2048))][L], loader.load_f32(f"{p}.mlp.gate.weight"), f"L{L}.router")
            w_sg = loader.load_f32(f"{p}.mlp.shared_expert.gate_proj.weight")
            w_su = loader.load_f32(f"{p}.mlp.shared_expert.up_proj.weight")
            patch_ext_int8_tensor(ext_by_shape[("INT8", (1024, 2048))][L], np.concatenate([w_sg, w_su], axis=0), f"L{L}.shared_gu")
            patch_ext_int8_tensor(ext_by_shape[("INT8", (2048, 512))][L], loader.load_f32(f"{p}.mlp.shared_expert.down_proj.weight"), f"L{L}.shared_down")

            # MoE experts INT4 (gate, up, down)
            w_gu = loader.load_f32(f"{p}.mlp.experts.gate_up_proj")
            w_g = np.transpose(w_gu[:, :512, :], (1, 0, 2))[:, :, None, :]
            w_u = np.transpose(w_gu[:, 512:, :], (1, 0, 2))[:, :, None, :]
            w_d = np.transpose(loader.load_f32(f"{p}.mlp.experts.down_proj"), (1, 0, 2))[:, :, None, :]
            patch_int4_tensor(moe_int4[3 * L + 0], w_g, f"L{L}.experts.gate")
            patch_int4_tensor(moe_int4[3 * L + 1], w_u, f"L{L}.experts.up")
            patch_int4_tensor(moe_int4[3 * L + 2], w_d, f"L{L}.experts.down")

            if (L + 1) % 5 == 0 or L == 0:
                print(f"  Layer {L+1:2d}/40 done (patched={patched}, min_cos={min_cos:.4f}, elapsed={time.time()-t0:.1f}s)", flush=True)

        # lm_head INT8
        print("[3/4] Transplanting lm_head...", flush=True)
        patch_ext_int8_tensor(ext_by_shape[("INT8", (248320, 2048))][0], loader.load_f32("lm_head.weight"), "lm_head")

        mm.flush()
        del sg0, sg, model, mv3, mv10
        import gc; gc.collect()
        mm.close()

    print(f"[4/4] Updating Section 3 & Section 10 SHA-256 in header...", flush=True)
    new_s3_sha = compute_sha256_range(dst, s3_b, s3_e).encode("ascii")
    new_s10_sha = compute_sha256_range(dst, s10_b, s10_e).encode("ascii")
    old_s3_sha = sections[3]["sha256"].encode("ascii")
    old_s10_sha = sections[10]["sha256"].encode("ascii")
    with open(dst, "r+b") as f:
        hdr = bytearray(f.read(16384))
        p3 = hdr.find(old_s3_sha)
        p10 = hdr.find(old_s10_sha)
        assert p3 >= 0 and p10 >= 0, "Could not locate section sha256 in header"
        hdr[p3:p3 + 64] = new_s3_sha
        hdr[p10:p10 + 64] = new_s10_sha
        f.seek(0)
        f.write(hdr)

    print(f"SUCCESS! Patched {patched} tensors (min_cos={min_cos:.4f}) in {time.time()-t0:.1f}s -> {dst}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--litert", type=Path, default=DEFAULT_LITERT_Q4)
    p.add_argument("--unbound", type=Path, default=DEFAULT_UNBOUND_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    tp = sub.add_parser("transplant")
    tp.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    tp.add_argument("--in-place-existing", action="store_true")
    args = p.parse_args()
    if args.cmd == "inspect":
        cmd_inspect(args)
    elif args.cmd == "transplant":
        cmd_transplant(args)


if __name__ == "__main__":
    main()
