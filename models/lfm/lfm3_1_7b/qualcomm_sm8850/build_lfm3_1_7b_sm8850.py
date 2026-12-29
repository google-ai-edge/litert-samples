# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LiquidAI/LFM3-1.7B -> .litertlm bundles for the Qualcomm SM8850 NPU.

Self-contained six-stage pipeline supporting two quantization modes:
  * wi8_afp32 (default, recommended): weight-only int8 linear weights with
    float activations.
  * a16w4_oct (experimental): INT16xINT4 static-range quantized linear layers
    with OCTAV 4-bit weight refinement (lm_head and attention gate_proj kept at
    int8). Smaller and faster, but can loop in <think> without a final answer.

Stages, each re-runnable on its own:
  download  checkpoint at REVISION into WORK/LFM3-1.7B
  export    stock HF exporter with lfm3_sm8850_extension.py (split cache,
            prefill 128, cache 2,048, ring caches of 256 in sliding layers,
            fused odml.rms_norm composites, single-block attention)
            -> WORK/export/
  embedder  points EMBEDDING_LOOKUP directly at the int8 embedding table
            -> WORK/export/embedder_direct.tflite
  quantize  for --quantization=a16w4_oct, calibrates WORK/export/model.tflite
            and applies INT16xINT4 + OCTAV weight refinement
            -> WORK/export/model_a16w4_oct.tflite (no-op check for wi8_afp32)
  compile   rewires weight DEQUANTIZE ops in front of FULLY_CONNECTED (while
            preserving activation DEQUANTIZE ops), then compiles for SM8850
            with qualcomm_vtcm_size=0 (auto-max, 8 MB on SM8850); run with the
            Python of the environment where ai-edge-litert-sdk-qualcomm is
            installed
  bundle    assembles the six sections with litert-lm-builder and verifies
            every section against its source

Usage:
  python build_lfm3_1_7b_sm8850.py download export embedder --work out_sm8850
  <Qualcomm SDK python> build_lfm3_1_7b_sm8850.py compile --work out_sm8850
  python build_lfm3_1_7b_sm8850.py bundle --work out_sm8850
  # Experimental a16w4_oct mode:
  python build_lfm3_1_7b_sm8850.py quantize --quantization a16w4_oct --work out_sm8850
  <Qualcomm SDK python> build_lfm3_1_7b_sm8850.py compile --quantization a16w4_oct --work out_sm8850
  python build_lfm3_1_7b_sm8850.py bundle --quantization a16w4_oct --work out_sm8850
"""

import argparse
import hashlib
import io
import mmap
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

MODEL_ID = "LiquidAI/LFM3-1.7B"
REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"
SOURCE_FILES = [
    "config.json",
    "generation_config.json",
    "configuration_lfm3.py",
    "modeling_lfm3.py",
    "lfm3_conv.py",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
]
HERE = Path(__file__).resolve().parent
EXTENSION = HERE / "lfm3_sm8850_extension.py"
QUANTIZATIONS = ("wi8_afp32", "a16w4_oct")
BUNDLES = {
    "wi8_afp32": "LFM3-1.7B_Qualcomm_SM8850.litertlm",
    "a16w4_oct": "LFM3-1.7B_a16w4_oct_Qualcomm_SM8850.litertlm",
}
EXPORT_FLAGS = [
    "--trust_remote_code=True",
    "--split_cache=True",
    "--prefill_lengths=128",
    "--cache_length=2048",
    "--sliding_window_ring_buffer_size=256",
    "--quantization_recipe=weight_only_wi8_afp32",
    "--keep_temporary_files=True",
    "--bundle_litert_lm=True",
]
EXPORT_FILES = [
    "model.tflite",
    "model_quantized.tflite",
    "embedder_quantized.tflite",
    "auxiliary.tflite",
    "executor_metadata.pb",
    "llm_metadata.pb",
    "tokenizer.json",
]

# Static-range calibration prompts for a16w4_oct. The first prompt exceeds 128
# tokens so the second prefill_128 chunk calibrates populated kv_cache_* tensors.
CALIBRATION_PROMPTS = (
    (
        "Read the following technical passage carefully and summarize its three"
        " main points in concise bullet form. Modern mobile System-on-Chip"
        " architectures integrate heterogeneous compute engines including"
        " high-performance ARM CPU cores, programmable GPUs, and dedicated"
        " neural processing units with tightly coupled on-chip SRAM. When"
        " executing autoregressive large language models on edge hardware,"
        " prompt prefill is primarily compute-bound and benefits dramatically"
        " from integer matrix multiply acceleration and fused normalization"
        " kernels, whereas single-token decode is predominantly"
        " memory-bandwidth-bound and scales almost linearly with weight"
        " bit-width reduction from 8-bit to 4-bit quantization. Carefully"
        " matching activation precision to sensitive layers such as RMS"
        " normalization, attention softmax, and short convolutional state"
        " updates preserves model reasoning accuracy while unlocking full"
        " hardware throughput across both prefill and decode phases."
    ),
    "What is the capital of France? Answer in one short sentence.",
    "Explain how photosynthesis works in plants in three clear sentences.",
    (
        "If a train travels at 60 mph for 2.5 hours, how far does it travel?"
        " Show your steps."
    ),
    "Write a Python function that computes the Fibonacci sequence iteratively.",
    "Solve the equation 3x + 7 = 22 for x and verify your answer.",
)

_FC_A16W4 = {
    "activation_tensor_config": {
        "num_bits": 16,
        "symmetric": True,
        "granularity": "TENSORWISE",
        "dtype": "INT",
    },
    "weight_tensor_config": {
        "num_bits": 4,
        "symmetric": True,
        "granularity": "CHANNELWISE",
        "dtype": "INT",
    },
    "compute_precision": "INTEGER",
    "explicit_dequantize": False,
    "skip_checks": False,
    "min_weight_elements": 0,
}

_FC_W8 = {
    "weight_tensor_config": {
        "num_bits": 8,
        "symmetric": True,
        "granularity": "CHANNELWISE",
        "dtype": "INT",
    },
    "compute_precision": "FLOAT",
    "explicit_dequantize": True,
    "skip_checks": False,
    "min_weight_elements": 0,
}

# INT16xINT4 on all FULLY_CONNECTED ops except attention gate_proj and lm_head,
# which stay weight-only INT8 to preserve gating and logit precision.
RECIPE_A16W4_OCT = [
    {"regex": ".*", "operation": "*", "algorithm_key": "no_quantize"},
    {
        "regex": ".*",
        "operation": "FULLY_CONNECTED",
        "algorithm_key": "min_max_uniform_quantize",
        "op_config": _FC_A16W4,
    },
    {
        "regex": "Linear_gate_proj",
        "operation": "FULLY_CONNECTED",
        "algorithm_key": "min_max_uniform_quantize",
        "op_config": _FC_W8,
    },
    {
        "regex": "logits_output;?$",
        "operation": "FULLY_CONNECTED",
        "algorithm_key": "min_max_uniform_quantize",
        "op_config": _FC_W8,
    },
]


def sha256(path):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
      h.update(chunk)
  return h.hexdigest()


def show(*paths):
  for p in paths:
    print(f"{os.path.getsize(p):>15,} B  {sha256(p)}  {p}", flush=True)


def check_toolchain():
  """Stops early on a litert-torch that cannot run this export."""
  import torch  # pylint: disable=g-import-not-at-top
  from litert_torch.backend.torch_tfl import _ops  # pylint: disable=g-import-not-at-top,unused-import
  from litert_torch.generative.export_hf.core.split_cache import exportable_module  # pylint: disable=g-import-not-at-top

  missing = []
  if not hasattr(torch.ops.tfl, "sum"):
    missing.append("torch.ops.tfl.sum (#1510)")
  if not hasattr(exportable_module, "_has_conv_layer"):
    missing.append("the split-cache export of conv layers (#1505)")
  if missing:
    raise SystemExit(
        f"this litert-torch lacks {' and '.join(missing)};"
        " install the litert-torch of the README"
    )


def download(args):
  from huggingface_hub import snapshot_download  # pylint: disable=g-import-not-at-top

  if not args.model:
    snapshot_download(
        MODEL_ID,
        revision=REVISION,
        local_dir=args.model_dir,
        allow_patterns=SOURCE_FILES,
    )
  show(*(args.model_dir / f for f in SOURCE_FILES))


def export(args):
  check_toolchain()
  if args.export_dir.exists():
    raise SystemExit(f"{args.export_dir} exists; remove it to export again")
  # Pass the extension by module name so tensor names stay path-independent;
  # PYTHONHASHSEED=0 keeps the export deterministic; offline reads local files.
  env = dict(
      os.environ,
      PYTHONHASHSEED="0",
      HF_HUB_OFFLINE="1",
      PYTHONPATH=os.pathsep.join(
          filter(None, [str(HERE), os.environ.get("PYTHONPATH")])
      ),
  )
  subprocess.run(
      [
          sys.executable,
          "-m",
          "litert_torch.generative.export_hf",
          f"--model={args.model_dir}",
          f"--output_dir={args.export_dir}",
          f"--extension_modules={EXTENSION.stem}",
          *EXPORT_FLAGS,
      ],
      env=env,
      check=True,
  )
  show(*(args.export_dir / f for f in EXPORT_FILES))


def embedder(args):
  """Points EMBEDDING_LOOKUP at the int8 table, which it dequantizes per row."""
  from ai_edge_litert import schema_py_generated as schema  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.tools import flatbuffer_utils  # pylint: disable=g-import-not-at-top

  ops = schema.BuiltinOperator
  model = flatbuffer_utils.read_model(
      str(args.export_dir / "embedder_quantized.tflite")
  )
  code = lambda op: model.operatorCodes[op.opcodeIndex].builtinCode
  dropped = 0
  for sg in model.subgraphs:
    table = {
        op.outputs[0]: op.inputs[0]
        for op in sg.operators
        if code(op) == ops.DEQUANTIZE
    }
    for op in sg.operators:
      if code(op) == ops.EMBEDDING_LOOKUP and op.inputs[1] in table:
        op.inputs = [op.inputs[0], table[op.inputs[1]]]
    read = {
        t
        for op in sg.operators
        if code(op) != ops.DEQUANTIZE
        for t in op.inputs
    }
    kept = [
        op
        for op in sg.operators
        if code(op) != ops.DEQUANTIZE or op.outputs[0] in read
    ]
    dropped += len(sg.operators) - len(kept)
    sg.operators = kept
  if not dropped:
    raise SystemExit(
        "no DEQUANTIZE in front of EMBEDDING_LOOKUP; the exporter's embedder"
        " changed"
    )
  out = args.export_dir / "embedder_direct.tflite"
  flatbuffer_utils.write_model(model, str(out))
  print(f"embedder: {dropped} DEQUANTIZE dropped", flush=True)
  show(out)


def octav_int4(w_f32: np.ndarray, iters: int = 10):
  """Computes per-channel symmetric INT4 weights and scales via OCTAV clipping.

  Args:
    w_f32: 2D float32 weight array of shape [out_channels, in_channels].
    iters: Number of fixed-point clipping threshold iterations.

  Returns:
    Tuple of (packed_int4_bytes, scale_f32), where scale_f32 has shape
    [out_channels] and all entries are strictly positive.
  """
  from litert_quantizer.transformations.transformation_utils import pack_data  # pylint: disable=g-import-not-at-top

  w = np.asarray(w_f32, dtype=np.float32)
  if w.ndim != 2:
    raise ValueError(f"octav_int4 expects a 2D weight tensor, got shape {w.shape}")
  a = np.abs(w)
  s = np.maximum(a.max(axis=1), 1e-12)
  c = 1.0 / (3.0 * (4.0 ** 4))
  for _ in range(iters):
    mask = a > s[:, None]
    n_out = mask.sum(axis=1)
    n_in = a.shape[1] - n_out
    num = (a * mask).sum(axis=1)
    s = np.maximum(
        np.where(n_out > 0, num / (c * n_in + n_out), s * 0.95), 1e-12
    )
  scale = (s / 7.0).astype(np.float32)
  q = np.clip(np.round(w / scale[:, None]), -7, 7).astype(np.int8)
  return pack_data(4, q), scale


def apply_octav_int4(
    fp32_model_path: Path,
    quantized_model_path: Path,
    out_path: Path,
    iters: int = 10,
) -> int:
  """Refines every 2D INT4 weight tensor in quantized_model_path using OCTAV.

  Reads the original float32 weights from fp32_model_path by tensor name,
  re-quantizes each matching INT4 tensor with octav_int4, writes the updated
  packed buffers and per-channel scales to out_path, and returns the number of
  refined weight buffers.
  """
  from ai_edge_litert import schema_py_generated as schema  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.tools import flatbuffer_utils  # pylint: disable=g-import-not-at-top

  def _decode_name(name):
    return name.decode("utf-8") if isinstance(name, bytes) else (name or "")

  qm = flatbuffer_utils.read_model(str(quantized_model_path))
  int4_names = {
      _decode_name(t.name)
      for sg in qm.subgraphs
      for t in sg.tensors
      if t.type == schema.TensorType.INT4 and t.buffer > 0
  }

  fp32_m = flatbuffer_utils.read_model(str(fp32_model_path))
  octav_cache = {}
  for sg in fp32_m.subgraphs:
    for t in sg.tensors:
      if t.type == schema.TensorType.FLOAT32 and t.buffer > 0 and len(t.shape) == 2:
        name = _decode_name(t.name)
        if name in int4_names and name not in octav_cache:
          buf = fp32_m.buffers[t.buffer]
          if buf.data is not None and len(buf.data) > 0:
            w = np.frombuffer(bytes(buf.data), dtype=np.float32).reshape(
                tuple(t.shape)
            )
            octav_cache[name] = octav_int4(w, iters=iters)
  del fp32_m

  done_bufs = set()
  for sg in qm.subgraphs:
    for t in sg.tensors:
      if t.type == schema.TensorType.INT4 and t.buffer > 0:
        name = _decode_name(t.name)
        if name in octav_cache:
          packed, scale = octav_cache[name]
          if t.buffer not in done_bufs:
            qm.buffers[t.buffer].data = np.frombuffer(
                packed, dtype=np.uint8
            ).copy()
            done_bufs.add(t.buffer)
          t.quantization.scale = scale.tolist()

  flatbuffer_utils.write_model(qm, str(out_path))
  return len(done_bufs)


def _run_sig(runner, **kw):
  want = runner.get_input_details()
  return runner(
      **{
          k: np.asarray(v, dtype=want[k]["dtype"]).reshape(want[k]["shape"])
          for k, v in kw.items()
          if k in want
      }
  )


def collect_calibration_samples(
    export_dir: Path,
    model_dir: Path,
    prompts=CALIBRATION_PROMPTS,
    decode_steps: int = 6,
    num_threads: int = 8,
):
  """Collects prefill_128 and decode calibration feeds from the FP32 export."""
  from ai_edge_litert import interpreter as interp_lib  # pylint: disable=g-import-not-at-top
  from transformers import AutoTokenizer  # pylint: disable=g-import-not-at-top

  tok = AutoTokenizer.from_pretrained(
      str(model_dir), trust_remote_code=True, local_files_only=True
  )
  emb_itp = interp_lib.Interpreter(
      model_path=str(export_dir / "embedder_quantized.tflite"),
      num_threads=min(8, num_threads),
  )
  aux_itp = interp_lib.Interpreter(
      model_path=str(export_dir / "auxiliary.tflite"),
      num_threads=min(8, num_threads),
  )
  main_itp = interp_lib.Interpreter(
      model_path=str(export_dir / "model.tflite"),
      num_threads=num_threads,
  )
  prefill_r = main_itp.get_signature_runner("prefill_128")
  decode_r = main_itp.get_signature_runner("decode")

  calib_prefill, calib_decode = [], []
  t0 = time.monotonic()
  for prompt in prompts:
    txt = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok.encode(txt, add_special_tokens=False)
    cache = {
        k: np.zeros(v["shape"], v["dtype"])
        for k, v in prefill_r.get_input_details().items()
        if k.startswith("kv_cache")
    }
    body, nxt = ids[:-1], ids[-1]
    t_len = 128
    for s in range(0, len(body), t_len):
      chunk = body[s : s + t_len]
      n_tok = len(chunk)
      tokens = np.zeros(t_len, np.int32)
      positions = np.zeros(t_len, np.int32)
      tokens[:n_tok] = chunk
      positions[:n_tok] = np.arange(s, s + n_tok)
      valid = np.arange(t_len) < n_tok
      feeds = dict(cache)
      feeds.update(
          _run_sig(
              emb_itp.get_signature_runner("prefill_embedder_128"),
              token_ids=tokens[None],
          )
      )
      feeds.update(
          _run_sig(
              aux_itp.get_signature_runner("prefill_rope_128"),
              input_pos=positions,
          )
      )
      masks = _run_sig(
          aux_itp.get_signature_runner("prefill_mask_128"),
          input_tokens=tokens[None],
          time_step=np.int32(s),
          valid_mask=valid[None],
      )
      masks = {
          k: np.maximum(v, -100.0).astype(v.dtype) if "mask" in k else v
          for k, v in masks.items()
      }
      feeds.update(masks)
      want = prefill_r.get_input_details()
      clean_feeds = {
          k: np.asarray(v, dtype=want[k]["dtype"]).reshape(want[k]["shape"])
          for k, v in feeds.items()
          if k in want
      }
      calib_prefill.append(clean_feeds)
      outs = prefill_r(**clean_feeds)
      slices = {k: v for k, v in outs.items() if k.startswith("kv_slice")}
      cache.update(
          _run_sig(
              aux_itp.get_signature_runner("prefill_cache_update_128"),
              **cache,
              **slices,
              input_pos=positions,
              valid_mask=valid[None],
          )
      )

    pos, cur = len(body), nxt
    for _ in range(decode_steps):
      d_tok = np.array([cur], np.int32)
      d_pos = np.array([pos], np.int32)
      d_val = np.array([True], np.bool_)
      dfeeds = dict(cache)
      dfeeds.update(
          _run_sig(
              emb_itp.get_signature_runner("decode_embedder"),
              token_ids=d_tok[None],
          )
      )
      dfeeds.update(
          _run_sig(
              aux_itp.get_signature_runner("decode_rope"),
              input_pos=d_pos,
          )
      )
      dmasks = _run_sig(
          aux_itp.get_signature_runner("decode_mask"),
          input_tokens=d_tok[None],
          time_step=np.int32(pos),
          valid_mask=d_val[None],
      )
      dmasks = {
          k: np.maximum(v, -100.0).astype(v.dtype) if "mask" in k else v
          for k, v in dmasks.items()
      }
      dfeeds.update(dmasks)
      dwant = decode_r.get_input_details()
      dclean = {
          k: np.asarray(v, dtype=dwant[k]["dtype"]).reshape(dwant[k]["shape"])
          for k, v in dfeeds.items()
          if k in dwant
      }
      calib_decode.append(dclean)
      douts = decode_r(**dclean)
      dslices = {k: v for k, v in douts.items() if k.startswith("kv_slice")}
      cache.update(
          _run_sig(
              aux_itp.get_signature_runner("decode_cache_update"),
              **cache,
              **dslices,
              input_pos=d_pos,
              valid_mask=d_val[None],
          )
      )
      cur = int(np.argmax(douts["logits"][0, -1]))
      pos += 1
  del main_itp, emb_itp, aux_itp
  print(
      f"quantize: collected {len(calib_prefill)} prefill +"
      f" {len(calib_decode)} decode samples in {time.monotonic() - t0:.1f}s",
      flush=True,
  )
  return calib_prefill, calib_decode


def quantize(args):
  """Quantizes the exported FP32 decoder for the selected --quantization mode."""
  if args.quantization == "wi8_afp32":
    if not args.quantized_model.is_file():
      raise SystemExit(
          f"{args.quantized_model} does not exist; run the export stage first"
      )
    print(
        "quantize: wi8_afp32 is already written by the export stage", flush=True
    )
    show(args.quantized_model)
    return

  from ai_edge_litert import schema_py_generated as schema  # pylint: disable=g-import-not-at-top
  from litert_quantizer import quantizer as quantizer_lib  # pylint: disable=g-import-not-at-top

  fp32_path = args.export_dir / "model.tflite"
  for needed in (
      fp32_path,
      args.export_dir / "embedder_quantized.tflite",
      args.export_dir / "auxiliary.tflite",
  ):
    if not needed.is_file():
      raise SystemExit(f"{needed} does not exist; run the export stage first")

  calib_prefill, calib_decode = collect_calibration_samples(
      args.export_dir, args.model_dir, num_threads=args.num_threads
  )

  qt = quantizer_lib.Quantizer(str(fp32_path))
  qt.load_quantization_recipe(RECIPE_A16W4_OCT)
  t0 = time.monotonic()
  calib_res = qt.calibrate(
      {"prefill_128": calib_prefill, "decode": calib_decode},
      num_threads=args.num_threads,
  )
  print(f"quantize: calibrated in {time.monotonic() - t0:.1f}s", flush=True)
  res = qt.quantize(calib_res)

  with tempfile.TemporaryDirectory(
      prefix=".quantize.", dir=args.export_dir
  ) as td:
    raw_path = Path(td) / "raw.tflite"
    octav_path = Path(td) / "octav.tflite"
    res.export_model(str(raw_path), overwrite=True)
    n_refined = apply_octav_int4(fp32_path, raw_path, octav_path)
    with (
        open(octav_path, "rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm,
    ):
      m = schema.Model.GetRootAs(mm, 0)
      bad_outs = [
          sd.Outputs(j).Name().decode("utf-8", "replace")
          for sgi in range(m.SignatureDefsLength())
          for sd in (m.SignatureDefs(sgi),)
          for j in range(sd.OutputsLength())
          if b"_quantized" in (sd.Outputs(j).Name() or b"")
      ]
    if bad_outs:
      raise SystemExit(
          f"quantize: unexpected quantized signature outputs: {bad_outs[:5]}"
      )
    octav_path.replace(args.quantized_model)
  print(f"quantize: refined {n_refined} INT4 buffers with OCTAV", flush=True)
  show(args.quantized_model)


def fuse_weight_fc_dequantize(src: Path, dst: Path):
  """Copies src to dst, rewiring weight DEQUANTIZE ops ahead of FULLY_CONNECTED.

  Preserves DEQUANTIZE ops still read by other operators (such as INT16
  activation DEQUANTIZE ops in a16w4_oct). Edits the flatbuffer in place via
  mmap so models larger than the flatbuffer object API limit are handled cleanly.

  Returns:
    Tuple of (rewired_fcs, dropped_dequantizes, remaining_dequantizes).
  """
  from ai_edge_litert import schema_py_generated as schema  # pylint: disable=g-import-not-at-top

  shutil.copyfile(src, dst)
  ops = schema.BuiltinOperator
  rewired = dropped = remaining = 0

  def code(m, op):
    oc = m.OperatorCodes(op.OpcodeIndex())
    return max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())

  with open(dst, "r+b") as f, mmap.mmap(f.fileno(), 0) as mm:
    model = schema.Model.GetRootAs(mm, 0)
    for sgi in range(model.SubgraphsLength()):
      sg = model.Subgraphs(sgi)
      n = sg.OperatorsLength()
      table = {
          sg.Operators(k).Outputs(0): sg.Operators(k).Inputs(0)
          for k in range(n)
          if code(model, sg.Operators(k)) == ops.DEQUANTIZE
      }
      for k in range(n):
        op = sg.Operators(k)
        if (
            code(model, op) == ops.FULLY_CONNECTED
            and op.InputsLength() > 1
            and op.Inputs(1) in table
        ):
          # Operator field 1 (inputs) sits at vtable offset 6; slot 1 is weight.
          inputs = op._tab.Vector(op._tab.Offset(6))  # pylint: disable=protected-access
          struct.pack_into("<i", mm, inputs + 4, table[op.Inputs(1)])
          rewired += 1
      read = {sg.Outputs(j) for j in range(sg.OutputsLength())}
      for k in range(n):
        op = sg.Operators(k)
        if code(model, op) != ops.DEQUANTIZE:
          read.update(op.Inputs(j) for j in range(op.InputsLength()))
      # SubGraph field 3 (operators) sits at vtable offset 10.
      vec = sg._tab.Vector(sg._tab.Offset(10))  # pylint: disable=protected-access
      kept = []
      for k in range(n):
        op = sg.Operators(k)
        is_deq = code(model, op) == ops.DEQUANTIZE
        if not is_deq or op.Outputs(0) in read:
          slot = vec + 4 * k
          kept.append(slot + struct.unpack_from("<I", mm, slot)[0])
          remaining += is_deq
      dropped += n - len(kept)
      struct.pack_into("<I", mm, vec - 4, len(kept))
      for k, table_addr in enumerate(kept):
        struct.pack_into("<I", mm, vec + 4 * k, table_addr - (vec + 4 * k))
    mm.flush()
  print(
      f"compile: {rewired} FULLY_CONNECTED weights rewired, {dropped} weight"
      f" DEQUANTIZE dropped, {remaining} DEQUANTIZE kept",
      flush=True,
  )
  return rewired, dropped, remaining


def _offloaded_or_exit(stats, target):
  partial = [
      s
      for s in stats.subgraph_stats
      if s.num_ops_offloaded != s.num_total_ops
  ]
  if partial:
    raise SystemExit(f"not every op runs on the {target} NPU: {partial}")


def check_compiled_model(path: Path):
  """Refuses a missing, empty, invalid or partly-offloaded compiled .tflite."""
  from ai_edge_litert import schema_py_generated as schema  # pylint: disable=g-import-not-at-top

  path = Path(path)
  if not path.is_file():
    raise SystemExit(f"{path}: compiled model does not exist")
  size = path.stat().st_size
  if size == 0:
    raise SystemExit(f"{path}: compiled model is 0 bytes")
  with (
      open(path, "rb") as f,
      mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm,
  ):
    if size < 8 or mm[4:8] != b"TFL3":
      raise SystemExit(f"{path}: not a valid TFLite flatbuffer")
    try:
      model = schema.Model.GetRootAs(mm, 0)
      n_subgraphs = model.SubgraphsLength()
      n_sigs = model.SignatureDefsLength()
    except Exception as exc:
      raise SystemExit(f"{path}: unreadable TFLite flatbuffer: {exc}") from exc
    if n_subgraphs == 0:
      raise SystemExit(f"{path}: compiled model has no subgraphs")

    if n_sigs > 0:
      targets = []
      for i in range(n_sigs):
        sd = model.SignatureDefs(i)
        key = sd.SignatureKey()
        name = (
            key.decode("utf-8", "replace")
            if isinstance(key, (bytes, bytearray))
            else str(key)
        )
        targets.append((name, sd.SubgraphIndex()))
    else:
      targets = [(f"subgraph {i}", i) for i in range(n_subgraphs)]

    for label, sgi in targets:
      if sgi < 0 or sgi >= n_subgraphs:
        raise SystemExit(f"{path}: {label} points to invalid subgraph {sgi}")
      sg = model.Subgraphs(sgi)
      n_ops = sg.OperatorsLength()
      if n_ops != 1:
        raise SystemExit(
            f"{path}: {label} has {n_ops} operators, expected 1 DISPATCH_OP"
        )
      op = sg.Operators(0)
      oc = model.OperatorCodes(op.OpcodeIndex())
      custom = oc.CustomCode()
      if isinstance(custom, (bytes, bytearray)):
        custom = custom.decode("utf-8", errors="replace")
      if custom != "DISPATCH_OP":
        code = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
        raise SystemExit(
            f"{path}: {label} operator is {custom!r} (builtin {code}),"
            " expected 'DISPATCH_OP'"
        )


def compile_model(args):
  """Compiles the quantized decoder for Qualcomm SM8850 with VTCM auto-max."""
  import ai_edge_litert_sdk_qualcomm as sdk  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core import aot_types  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core import common  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core.apply_plugin import ApplyPlugin  # pylint: disable=g-import-not-at-top

  out_dir = args.compiled_dir
  if out_dir.exists():
    raise SystemExit(f"{out_dir} exists; remove it to compile again")
  src = args.quantized_model
  if not src.is_file():
    hint = (
        "export"
        if args.quantization == "wi8_afp32"
        else f"quantize --quantization {args.quantization}"
    )
    raise SystemExit(f"{src} does not exist; run {hint} first")

  out_dir.parent.mkdir(parents=True, exist_ok=True)
  tmp_dir = Path(
      tempfile.mkdtemp(prefix=f".{out_dir.name}.", dir=out_dir.parent)
  )
  try:
    out = tmp_dir / "model_compiled_SM8850.tflite"
    plugin = common.get_resource(
        Path("vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so")
    )
    with tempfile.TemporaryDirectory() as td:
      fused = Path(td) / "model_fc_fused.tflite"
      fuse_weight_fc_dequantize(src, fused)
      out_model = aot_types.Model.create_from_path(out)
      ApplyPlugin(experimental_capture_stderr=True)(
          input_model=aot_types.Model.create_from_path(fused),
          output_model=out_model,
          soc_manufacturer="Qualcomm",
          soc_model="SM8850",
          libs=str(plugin.parent),
          sdk_libs_path=str(sdk.path_to_sdk_libs()),
          qualcomm_optimization_level="O3",
          qualcomm_log_level="off",
          qualcomm_enable_weight_sharing="true",
          qualcomm_vtcm_size=0,
          qualcomm_htp_dlbc_weights="false",
      )
    _offloaded_or_exit(out_model.partition_stats, "SM8850")
    check_compiled_model(out)
    tmp_dir.rename(out_dir)
  except BaseException:
    shutil.rmtree(tmp_dir, ignore_errors=True)
    raise
  show(*sorted(out_dir.glob("*.tflite")))


def write_bundle(out: Path, export_dir: Path, models):
  """Assembles export metadata, tokenizer, and models into a .litertlm file."""
  from litert_lm_builder import litertlm_builder  # pylint: disable=g-import-not-at-top
  from litert_lm_builder import litertlm_peek  # pylint: disable=g-import-not-at-top
  from litert_lm_builder.runtime.proto import llm_metadata_pb2  # pylint: disable=g-import-not-at-top

  kind_enum = llm_metadata_pb2.LlmMetadata
  compiled_kinds = {
      kind_enum.TF_LITE_PREFILL_DECODE,
      kind_enum.TF_LITE_VISION_ENCODER,
      kind_enum.TF_LITE_AUDIO_ENCODER_HW,
  }
  for path, kind in models:
    if kind in compiled_kinds:
      check_compiled_model(path)
    elif not Path(path).is_file() or Path(path).stat().st_size == 0:
      raise SystemExit(f"{path} is missing or empty")

  sources = [
      export_dir / "llm_metadata.pb",
      export_dir / "executor_metadata.pb",
      export_dir / "tokenizer.json",
      *(path for path, _ in models),
  ]
  builder = litertlm_builder.LitertLmFileBuilder()
  builder.add_system_metadata(
      litertlm_builder.Metadata(
          key="Authors", value="ODML", dtype=litertlm_builder.DType.STRING
      )
  )
  builder.add_llm_metadata(str(sources[0]))
  builder.add_executor_metadata(str(sources[1]))
  builder.add_hf_tokenizer(str(sources[2]))
  for path, kind in models:
    builder.add_tflite_model(str(path), kind)
  with open(out, "wb") as f:
    builder.build(f, weights_in_model_graph=True)

  header = litertlm_peek.read_litertlm_header(str(out), io.StringIO())
  sections = header.SectionMetadata()
  if sections.ObjectsLength() != len(sources):
    raise SystemExit(
        f"{out}: {sections.ObjectsLength()} sections, expected {len(sources)}"
    )
  with open(out, "rb") as f:
    for i, source in enumerate(sources):
      section = sections.Objects(i)
      f.seek(section.BeginOffset())
      data = f.read(section.EndOffset() - section.BeginOffset())
      want = source.read_bytes()
      # The tokenizer section stores its 8-byte little-endian size then zlib.
      got = zlib.decompress(data[8:]) if source.suffix == ".json" else data
      if got != want:
        raise SystemExit(f"{out}: section {i} differs from {source}")
      print(
          f"[{i}] {len(data):>15,} B  {hashlib.sha256(data).hexdigest()}"
          f"  = {source.name}",
          flush=True,
      )
  show(out)


def bundle(args):
  from litert_lm_builder.runtime.proto import llm_metadata_pb2  # pylint: disable=g-import-not-at-top

  ex = args.export_dir
  kind = llm_metadata_pb2.LlmMetadata
  write_bundle(
      args.bundle_path,
      ex,
      [
          (
              args.compiled_dir / "model_compiled_SM8850.tflite",
              kind.TF_LITE_PREFILL_DECODE,
          ),
          (ex / "embedder_direct.tflite", kind.TF_LITE_EMBEDDER),
          (ex / "auxiliary.tflite", kind.TF_LITE_AUX),
      ],
  )


STAGES = {
    "download": download,
    "export": export,
    "embedder": embedder,
    "quantize": quantize,
    "compile": compile_model,
    "bundle": bundle,
}


def parse_args(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument(
      "stages",
      nargs="+",
      choices=list(STAGES),
      help="stages to run, in the order given",
  )
  ap.add_argument(
      "--quantization",
      choices=QUANTIZATIONS,
      default="wi8_afp32",
      help=(
          "quantization mode: wi8_afp32 (weight-only int8, default,"
          " recommended) or a16w4_oct (experimental INT16xINT4 with OCTAV"
          " 4-bit weight refinement)"
      ),
  )
  ap.add_argument(
      "--work",
      type=Path,
      default=Path("out_sm8850"),
      help="working directory",
  )
  ap.add_argument(
      "--model",
      type=Path,
      help=(
          "a local copy of the checkpoint at REVISION in a folder named"
          " LFM3-1.7B, which every tensor name carries (default:"
          " WORK/LFM3-1.7B, downloaded)"
      ),
  )
  ap.add_argument(
      "--num-threads",
      type=int,
      default=min(16, os.cpu_count() or 8),
      help="CPU threads for calibration in the quantize stage",
  )
  args = ap.parse_args(argv)
  args.work = args.work.resolve()
  args.model_dir = (args.model or args.work / "LFM3-1.7B").resolve()
  args.export_dir = args.work / "export"
  args.compiled_dir = args.work / (
      "compiled"
      if args.quantization == "wi8_afp32"
      else f"compiled_{args.quantization}"
  )
  args.quantized_model = args.export_dir / (
      "model_quantized.tflite"
      if args.quantization == "wi8_afp32"
      else f"model_{args.quantization}.tflite"
  )
  args.bundle_path = args.work / BUNDLES[args.quantization]
  return args


def main(argv=None):
  args = parse_args(argv)
  args.work.mkdir(parents=True, exist_ok=True)
  for stage in args.stages:
    print(f"== {stage} ({args.quantization})", flush=True)
    STAGES[stage](args)


if __name__ == "__main__":
  main()
