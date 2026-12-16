#!/usr/bin/env python3
# Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Rewrites and AOT-compiles WeVisOne-VL-2B INT8 decoder for Qualcomm SM8650.

Why the graph rewrite is required (LiteRT 2.4.1/2.4.2 + QAIRT 2.52.0.261104):
  1. Multi-token prefill signatures (prefill_1024/256/64/16/4) fail QNN
     validation (error=3110) on all 280 DynamicUpdateSlice ops, splitting the
     model into 152 QNN partitions whose DSP PD0 memory estimate (15.12 GB)
     exceeds Hexagon v75's ~3.5 GiB PD0 virtual address cap.
  2. Even on the single-token `decode` signature, the Qualcomm compiler plugin's
     DynamicUpdateSlice -> ElementWiseSelect lowering hardcodes the slice axis
     to dims[1] (8 KV heads) instead of dims[2]/dims[3] (2048 sequence length),
     silently corrupting KV heads 0..7 and dropping all updates at pos >= 8.

This script:
  1. Prunes `wevisone_decoder_b_int8.tflite` to the `decode` signature only.
  2. Rewrites all 56 DynamicUpdateSlice ops (28 K caches [1,8,2048,128] and
     28 V caches [1,8,128,2048]) into explicit TFLite NOT_EQUAL + SELECT_V2 ops
     with [1,1,2048,1] and [1,1,1,2048] boolean masks.
  3. Optionally verifies bit-exact numerical equivalence against the original
     model on CPU at pos=42.
  4. Runs LiteRT's `apply_plugin_main` on Linux x86-64 to produce a 1-subgraph,
     1-partition SM8650 (Hexagon v75) AOT `.tflite` (~1.62 GiB).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import subprocess
import tempfile

import ai_edge_litert
from ai_edge_litert import _pywrap_litert_model as lm
import numpy as np

# LiteRT element types & TFLite op codes.
_ETYPE_INT32 = 2
_ETYPE_BOOL = 6
_OP_RESHAPE = 22
_OP_NOT_EQUAL = 72
_OP_SELECT_V2 = 123
_OP_DYNAMIC_UPDATE_SLICE = 151

_PREFILL_SIGNATURES = (
    "prefill_1024",
    "prefill_256",
    "prefill_64",
    "prefill_16",
    "prefill_4",
    "prefill_1",
)


def rewrite_decode_kv_updates(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
  """Prunes to `decode` and replaces 56 DynamicUpdateSlice ops with SelectV2."""
  model = lm.Model.load_from_file(str(src_path))
  for sig_key in _PREFILL_SIGNATURES:
    model.remove_signature(sig_key)
  model.prune_unreachable_subgraphs()

  sigs = model.signatures()
  if len(sigs) != 1 or sigs[0].key() != "decode":
    raise RuntimeError(f"Expected only 'decode' signature, got {[s.key() for s in sigs]}")
  sg = sigs[0].subgraph()

  pos_tensor = next(t for t in sg.inputs() if t.name() == "decode_input_pos")

  shape_4d = sg.add_tensor([4], _ETYPE_INT32, "kv_fix_pos_shape")
  shape_4d.set_weights(np.array([1, 1, 1, 1], dtype=np.int32))
  pos_4d = sg.add_tensor([1, 1, 1, 1], _ETYPE_INT32, "kv_fix_pos_4d")

  arange_k = sg.add_tensor([1, 1, 2048, 1], _ETYPE_INT32, "kv_fix_arange_k")
  arange_k.set_weights(np.arange(2048, dtype=np.int32).reshape(1, 1, 2048, 1))
  arange_v = sg.add_tensor([1, 1, 1, 2048], _ETYPE_INT32, "kv_fix_arange_v")
  arange_v.set_weights(np.arange(2048, dtype=np.int32).reshape(1, 1, 1, 2048))

  mask_k = sg.add_tensor([1, 1, 2048, 1], _ETYPE_BOOL, "kv_fix_mask_k")
  mask_v = sg.add_tensor([1, 1, 1, 2048], _ETYPE_BOOL, "kv_fix_mask_v")

  sg.add_op(_OP_RESHAPE, [pos_tensor, shape_4d], [pos_4d], 0, None, None)
  sg.add_op(_OP_NOT_EQUAL, [arange_k, pos_4d], [mask_k], 1, None, None)
  sg.add_op(_OP_NOT_EQUAL, [arange_v, pos_4d], [mask_v], 2, None, None)

  dus_ops = [(op.index(), op) for op in sg.ops() if op.code() == _OP_DYNAMIC_UPDATE_SLICE]
  if len(dus_ops) != 56:
    raise RuntimeError(f"Expected 56 DynamicUpdateSlice ops, found {len(dus_ops)}")

  for idx, op in reversed(dus_ops):
    in_cache, in_update, _in_indices = op.inputs()
    out_cache = op.outputs()[0]
    shape = list(in_cache.shape())
    if shape == [1, 8, 2048, 128]:
      cond = mask_k
    elif shape == [1, 8, 128, 2048]:
      cond = mask_v
    else:
      raise ValueError(f"Unexpected KV cache shape: {shape}")
    sg.remove_op(op)
    sg.add_op(_OP_SELECT_V2, [cond, in_cache, in_update], [out_cache], idx, None, None)

  sg.dce()
  model.validate()
  dst_path.parent.mkdir(parents=True, exist_ok=True)
  dst_path.write_bytes(model.serialize(64))
  print(f"Rewrote 56 DynamicUpdateSlice ops -> SelectV2 ({len(sg.ops())} ops): {dst_path}")


def verify_cpu_equivalence(orig_path: pathlib.Path, fixed_path: pathlib.Path) -> None:
  """Verifies bit-exact equivalence against the original decode subgraph at pos=42."""
  from ai_edge_litert.compiled_model import CompiledModel  # pylint: disable=g-import-not-at-top

  orig = CompiledModel.from_file(str(orig_path))
  fixed = CompiledModel.from_file(str(fixed_path))

  rng = np.random.default_rng(123)
  emb = rng.standard_normal((1, 1, 8196)).astype(np.float32) * 0.1
  pos = np.array([42], dtype=np.int32)
  mask = np.zeros((1, 1, 1, 2048), dtype=np.float32)
  mask[0, 0, 0, 43:] = -1e4
  k0 = rng.standard_normal((1, 8, 2048, 128)).astype(np.float32) * 0.05
  v0 = rng.standard_normal((1, 8, 128, 2048)).astype(np.float32) * 0.05
  zeros_k = np.zeros((1, 8, 2048, 128), dtype=np.float32)
  zeros_v = np.zeros((1, 8, 128, 2048), dtype=np.float32)

  in_names = (
      ["embeddings", "input_pos", "mask"]
      + [f"kv_cache_k_{i}" for i in range(28)]
      + [f"kv_cache_v_{i}" for i in range(28)]
  )
  out_names = (
      ["hidden", "logits"]
      + [f"kv_cache_k_{i}" for i in range(28)]
      + [f"kv_cache_v_{i}" for i in range(28)]
  )

  def run_one(cm: CompiledModel) -> dict[str, np.ndarray]:
    ins = {n: cm.create_input_buffer_by_name("decode", n) for n in in_names}
    outs = {n: cm.create_output_buffer_by_name("decode", n) for n in out_names}
    ins["embeddings"].write(emb)
    ins["input_pos"].write(pos)
    ins["mask"].write(mask)
    for i in range(28):
      ins[f"kv_cache_k_{i}"].write(k0 if i == 0 else zeros_k)
      ins[f"kv_cache_v_{i}"].write(v0 if i == 0 else zeros_v)
    cm.run_by_name("decode", ins, outs)
    return {
        "hidden": outs["hidden"].read(2048, np.float32),
        "logits": outs["logits"].read(152680, np.float32),
        "k0": outs["kv_cache_k_0"].read(8 * 2048 * 128, np.float32),
        "v0": outs["kv_cache_v_0"].read(8 * 128 * 2048, np.float32),
    }

  r_orig = run_one(orig)
  r_fix = run_one(fixed)
  for key in ("hidden", "logits", "k0", "v0"):
    diff = float(np.max(np.abs(r_orig[key] - r_fix[key])))
    print(f"CPU check max_abs_diff[{key}] at pos=42: {diff}")
    if diff != 0.0:
      raise AssertionError(f"Non-zero diff for {key}: {diff}")


def compile_for_sm8650(
    fixed_path: pathlib.Path,
    output_path: pathlib.Path,
    soc_model: str,
    opt_level: str,
    qnn_lib_dir: pathlib.Path | None,
    extra_ld_path: str | None,
) -> None:
  """Runs LiteRT apply_plugin_main to AOT-compile the rewritten model."""
  litert_root = pathlib.Path(ai_edge_litert.__file__).resolve().parent
  apply_bin = litert_root / "tools" / "apply_plugin_main"
  plugin_dir = litert_root / "vendors" / "qualcomm" / "compiler"

  if qnn_lib_dir is None:
    import ai_edge_litert_sdk_qualcomm as qcom_sdk  # pylint: disable=g-import-not-at-top

    qnn_lib_dir = pathlib.Path(qcom_sdk.path_to_sdk_libs())

  env = os.environ.copy()
  ld_parts = [str(plugin_dir), str(qnn_lib_dir)]
  if extra_ld_path:
    ld_parts.append(extra_ld_path)
  if env.get("LD_LIBRARY_PATH"):
    ld_parts.append(env["LD_LIBRARY_PATH"])
  env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

  output_path.parent.mkdir(parents=True, exist_ok=True)
  cmd = [
      str(apply_bin),
      "--cmd=apply",
      f"--model={fixed_path}",
      f"--o={output_path}",
      f"--libs={plugin_dir}",
      "--soc_manufacturer=Qualcomm",
      f"--soc_model={soc_model}",
      f"--qualcomm_qnn_lib_dir={qnn_lib_dir}",
      f"--qualcomm_optimization_level={opt_level}",
      "--err=--",
  ]
  print("Running:", " ".join(cmd))
  subprocess.run(cmd, env=env, check=True)


def sha256_file(path: pathlib.Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--input",
      type=pathlib.Path,
      required=True,
      help="Path to cutout/wevisone_decoder_b_int8.tflite",
  )
  parser.add_argument(
      "--output",
      type=pathlib.Path,
      default=pathlib.Path("wevisone_decoder_b_int8_decode_fixed_SM8650.tflite"),
      help="Output path for the compiled AOT .tflite",
  )
  parser.add_argument("--soc-model", default="SM8650", help="Qualcomm SoC model (default: SM8650)")
  parser.add_argument("--opt-level", default="O3", help="QNN HTP optimization level (default: O3)")
  parser.add_argument(
      "--qnn-lib-dir",
      type=pathlib.Path,
      default=None,
      help="Optional path to QAIRT lib/x86_64-linux-clang (defaults to ai-edge-litert-sdk-qualcomm)",
  )
  parser.add_argument(
      "--extra-ld-path",
      default=None,
      help="Optional extra LD_LIBRARY_PATH (e.g., staged libc++1-18/libc++abi1-18/libunwind-18)",
  )
  parser.add_argument(
      "--verify-cpu",
      action="store_true",
      help="Run bit-exact CPU verification at pos=42 before AOT compilation",
  )
  args = parser.parse_args()

  with tempfile.TemporaryDirectory(prefix="wevisone_aot_") as tmpdir:
    fixed_path = pathlib.Path(tmpdir) / "wevisone_decoder_b_int8_decode_fixed.tflite"
    rewrite_decode_kv_updates(args.input, fixed_path)
    if args.verify_cpu:
      verify_cpu_equivalence(args.input, fixed_path)
    compile_for_sm8650(
        fixed_path,
        args.output,
        soc_model=args.soc_model,
        opt_level=args.opt_level,
        qnn_lib_dir=args.qnn_lib_dir,
        extra_ld_path=args.extra_ld_path,
    )

  size = args.output.stat().st_size
  digest = sha256_file(args.output)
  print(f"Compiled AOT model: {args.output}")
  print(f"  bytes:  {size}")
  print(f"  sha256: {digest}")


if __name__ == "__main__":
  main()
