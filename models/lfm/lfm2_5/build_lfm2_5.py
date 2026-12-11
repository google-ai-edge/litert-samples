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

"""LiquidAI/LFM2.5 text models -> .litertlm bundles for the CPU, Tensor G6 and SM8850.

Stages, each re-runnable on its own. Each prints the size and sha256 of the
files it writes under --work:

  download  the checkpoint of --slug at its pinned revision into
            WORK/<repo name>, and for --target=tensor_g6 the option file Google
            published with its Gemma 3 1B bundle for Tensor G6 (a gated
            repository: accept the Gemma terms on Hugging Face and
            `hf auth login` first)
  export    --target=cpu: the stock exporter with lfm2_5_cpu_extension.py,
            int8 weights, six prefill lengths, cache 2,048
            -> WORK/<repo name>_int8_ekv2048.litertlm (no later stage);
            --target=tensor_g6 or qualcomm_sm8850: the stock exporter with
            lfm2_5_npu_extension.py, int8 weights, split cache, prefill 128,
            cache 2,048 -> WORK/export/ (the same files for both NPUs)
  embedder  the embedder's EMBEDDING_LOOKUP on the int8 table itself, without
            the DEQUANTIZE of the whole table in front of it
            -> WORK/export/embedder_direct.tflite
  compile   ahead-of-time compile for --target -> WORK/compiled_<target>/; run
            this stage with the Python of the environment where the vendor's
            SDK is installed. Stops unless every operator goes to the NPU
  bundle    the six sections with litert-lm-builder
            -> WORK/<repo name>_<SoC>.litertlm, read back and compared with
            their sources

Usage:
  python build_lfm2_5.py download export --slug lfm2_5_230m --target cpu --work out_230m_cpu
  python build_lfm2_5.py download export embedder --slug lfm2_5_230m --target tensor_g6 --work out_230m
  <SDK environment>/bin/python build_lfm2_5.py compile --slug lfm2_5_230m --target tensor_g6 --work out_230m
  python build_lfm2_5.py bundle --slug lfm2_5_230m --target tensor_g6 --work out_230m
"""

import argparse
import dataclasses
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
import zlib

HERE = Path(__file__).resolve().parent
NPU_EXTENSION = HERE / "lfm2_5_npu_extension.py"
CPU_EXTENSION = HERE / "lfm2_5_cpu_extension.py"

OPTIONS_REPO = "litert-community/Gemma3-1B-IT"
OPTIONS_REVISION = "a9bd85643f05cdb1e5cd5af7ba4e74b0e8210ca0"
OPTIONS_FILE = "Gemma3-1B-IT_Google_Tensor_G6.pb"
OPTIONS_SHA256 = "f5c3266111fd93e9c369cf150dc5422885ebb4c57a5a407295d4b39c44525335"


@dataclasses.dataclass(frozen=True)
class ModelSpec:
  slug: str
  repo_id: str
  revision: str
  is_base: bool = False  # a base model: verify adds plain continuations
  is_jp: bool = False  # verify adds the Japanese prompt
  split_compile: bool = False  # Tensor G6: compile each signature on its own

  @property
  def repo_name(self) -> str:
    return self.repo_id.split("/")[-1]


MODELS = {s.slug: s for s in (
    ModelSpec("lfm2_5_230m", "LiquidAI/LFM2.5-230M",
              "40cb2ad3b3044d5a41eee083a6103c8b523afa45"),
    ModelSpec("lfm2_5_230m_base", "LiquidAI/LFM2.5-230M-Base",
              "9d2be5519834990d30996f878b6771cccbd24f2c", is_base=True),
    ModelSpec("lfm2_5_350m", "LiquidAI/LFM2.5-350M",
              "9921cd4d82c0e3986887aa4b376f9446729ef8a3"),
    ModelSpec("lfm2_5_350m_base", "LiquidAI/LFM2.5-350M-Base",
              "9960764e30892e01f29a6dc23df2533fcd8bd5ae", is_base=True),
    ModelSpec("lfm2_5_1_2b_instruct", "LiquidAI/LFM2.5-1.2B-Instruct",
              "b9d816ab510f9a28dca37cb182e9da8b0226e13c"),
    ModelSpec("lfm2_5_1_2b_thinking", "LiquidAI/LFM2.5-1.2B-Thinking",
              "fa4681e33c27d2861d1eacc9d29ccb68840344a0"),
    ModelSpec("lfm2_5_1_2b_base", "LiquidAI/LFM2.5-1.2B-Base",
              "7453bca97ca1e67754c4035a4b4c584e1c9dd725", is_base=True),
    ModelSpec("lfm2_5_1_2b_jp", "LiquidAI/LFM2.5-1.2B-JP",
              "58ef35ca21bb2d3ef6e320a938765a9727aefc5d", is_jp=True),
    ModelSpec("lfm2_5_1_2b_jp_202606", "LiquidAI/LFM2.5-1.2B-JP-202606",
              "52b8b4475311a63bf839c6494f78f8ad59d13515", is_jp=True),
    ModelSpec("lfm2_5_2_6b", "LiquidAI/LFM2.5-2.6B",
              "7141b56cd4650af95c7c7b86983443aed050c96a", split_compile=True),
    ModelSpec("lfm2_5_2_6b_base", "LiquidAI/LFM2.5-2.6B-Base",
              "c57bdaed1ef166fe3095dda07f4a5e789ad5321e", is_base=True,
              split_compile=True),
)}

SOURCE_FILES = [
    "config.json", "generation_config.json", "model*.safetensors*",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "chat_template.jinja",
]
NPU_EXPORT_FLAGS = [
    "--split_cache=True", "--prefill_lengths=128", "--cache_length=2048",
    "--quantization_recipe=weight_only_wi8_afp32",
    "--keep_temporary_files=True", "--bundle_litert_lm=True",
]
CPU_EXPORT_FLAGS = [
    "--prefill_lengths=1024,256,64,16,4,1", "--cache_length=2048",
    "--quantization_recipe=dynamic_wi8_afp32", "--apply_gpu_composites=False",
    "--sampler_top_k=1", "--use_jinja_template=True",
    "--externalize_embedder=False", "--single_token_embedder=False",
    "--bundle_litert_lm=True",
]
EXPORT_FILES = [
    "model_quantized.tflite", "embedder_quantized.tflite", "auxiliary.tflite",
    "executor_metadata.pb", "llm_metadata.pb", "tokenizer.json",
]
BUNDLE_SUFFIX = {"tensor_g6": "Google_Tensor_G6",
                 "qualcomm_sm8850": "Qualcomm_SM8850"}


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
  """Stops early on a litert-torch that cannot run the NPU export."""
  import torch  # pylint: disable=g-import-not-at-top
  from litert_torch.backend.torch_tfl import _ops  # pylint: disable=g-import-not-at-top,unused-import
  from litert_torch.generative.export_hf.core.split_cache import exportable_module  # pylint: disable=g-import-not-at-top

  missing = []
  if not hasattr(torch.ops.tfl, "sum"):
    missing.append("torch.ops.tfl.sum (#1510)")
  # shortcut: keyed on a helper litert-torch #1505 adds; drop once a release has it.
  if not hasattr(exportable_module, "_has_conv_layer"):
    missing.append("the split-cache export of conv layers (#1505)")
  if missing:
    raise SystemExit(f"this litert-torch lacks {' and '.join(missing)};"
                     " install the litert-torch of the README")


def download(args):
  from huggingface_hub import hf_hub_download, snapshot_download  # pylint: disable=g-import-not-at-top

  if not args.model:
    snapshot_download(args.spec.repo_id, revision=args.spec.revision,
                      local_dir=args.model_dir, allow_patterns=SOURCE_FILES)
  files = sorted(p for p in args.model_dir.iterdir() if p.is_file())
  if args.target == "tensor_g6":
    if not args.options:
      hf_hub_download(OPTIONS_REPO, OPTIONS_FILE, revision=OPTIONS_REVISION,
                      local_dir=args.work)
    files.append(args.options_file)
  show(*files)


def export(args):
  # The extension goes in by module name, as tensor names carry it (a file
  # path would put a hash of the path in them); offline, as the checkpoint is
  # local.
  env = dict(os.environ, PYTHONHASHSEED="0", HF_HUB_OFFLINE="1",
             PYTHONPATH=os.pathsep.join(
                 filter(None, [str(HERE), os.environ.get("PYTHONPATH")])))
  base = [sys.executable, "-m", "litert_torch.generative.export_hf",
          f"--model={args.model_dir}",
          f"--tokenizer_path_override={args.model_dir / 'tokenizer.json'}"]
  if args.target == "cpu":
    tmp = args.work / "cpu_export.work"
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run([*base, f"--output_dir={tmp}",
                    f"--extension_modules={CPU_EXTENSION.stem}",
                    *CPU_EXPORT_FLAGS], env=env, check=True)
    out = args.work / f"{args.spec.repo_name}_int8_ekv2048.litertlm"
    (tmp / "model.litertlm").replace(out)
    shutil.rmtree(tmp)
    show(out)
    return

  check_toolchain()
  if args.export_dir.exists():
    raise SystemExit(f"{args.export_dir} exists; remove it to export again")
  subprocess.run([*base, f"--output_dir={args.export_dir}",
                  f"--extension_modules={NPU_EXTENSION.stem}",
                  *NPU_EXPORT_FLAGS], env=env, check=True)
  # The float graphs and the uncompiled bundle, which no later stage reads.
  for stale in ("model.tflite", "embedder.tflite", "model.litertlm"):
    (args.export_dir / stale).unlink(missing_ok=True)
  show(*(args.export_dir / f for f in EXPORT_FILES))


def embedder(args):
  """Points EMBEDDING_LOOKUP at the int8 table, which it dequantizes per row."""
  from ai_edge_litert import schema_py_generated as schema  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.tools import flatbuffer_utils  # pylint: disable=g-import-not-at-top

  ops = schema.BuiltinOperator
  model = flatbuffer_utils.read_model(
      str(args.export_dir / "embedder_quantized.tflite"))
  code = lambda op: model.operatorCodes[op.opcodeIndex].builtinCode
  dropped = 0
  for sg in model.subgraphs:
    table = {op.outputs[0]: op.inputs[0] for op in sg.operators
             if code(op) == ops.DEQUANTIZE}
    for op in sg.operators:
      if code(op) == ops.EMBEDDING_LOOKUP and op.inputs[1] in table:
        op.inputs = [op.inputs[0], table[op.inputs[1]]]
    read = {t for op in sg.operators if code(op) != ops.DEQUANTIZE
            for t in op.inputs}
    kept = [op for op in sg.operators
            if code(op) != ops.DEQUANTIZE or op.outputs[0] in read]
    dropped += len(sg.operators) - len(kept)
    sg.operators = kept
  if not dropped:
    raise SystemExit("no DEQUANTIZE in front of EMBEDDING_LOOKUP; the"
                     " exporter's embedder changed")
  out = args.export_dir / "embedder_direct.tflite"
  flatbuffer_utils.write_model(model, str(out))
  print(f"embedder: {dropped} DEQUANTIZE dropped")
  show(out)


def _offloaded_or_exit(stats, target):
  partial = [s for s in stats.subgraph_stats
             if s.num_ops_offloaded != s.num_total_ops]
  if partial:
    raise SystemExit(f"not every op runs on the {target} NPU: {partial}")


def check_compiled_model(path: Path):
  """Refuses a compiled model that is empty or not one DISPATCH_OP per signature."""
  from ai_edge_litert import schema_py_generated as schema  # pylint: disable=g-import-not-at-top

  path = Path(path)
  if not path.is_file():
    raise SystemExit(f"{path}: compiled model does not exist")
  size = path.stat().st_size
  if size == 0:
    raise SystemExit(f"{path}: compiled model is 0 bytes")
  with open(path, "rb") as f, mmap.mmap(f.fileno(), 0,
                                        access=mmap.ACCESS_READ) as mm:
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
        name = key.decode("utf-8") if isinstance(key, (bytes, bytearray)) else str(key)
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
        raise SystemExit(
            f"{path}: {label} operator is {custom!r} (builtin"
            f" {oc.BuiltinCode() or oc.DeprecatedBuiltinCode()}), expected"
            " 'DISPATCH_OP'"
        )


def _fuse_fc_dequantize(src, dst):
  """Copies src to dst with each FULLY_CONNECTED reading its int8 weight.

  The export puts a DEQUANTIZE in front of each int8 weight; the Qualcomm
  compiler takes the int8 weight itself. The file is edited in place through
  mmap: the 2.6B models are past what the flatbuffer object API can rewrite.
  """
  from ai_edge_litert import schema_py_generated as schema  # pylint: disable=g-import-not-at-top

  shutil.copyfile(src, dst)
  ops = schema.BuiltinOperator
  rewired = dropped = remaining = 0

  def code(m, op):
    oc = m.OperatorCodes(op.OpcodeIndex())
    return oc.BuiltinCode() or oc.DeprecatedBuiltinCode()

  with open(dst, "r+b") as f, mmap.mmap(f.fileno(), 0) as mm:
    model = schema.Model.GetRootAs(mm, 0)
    for sgi in range(model.SubgraphsLength()):
      sg = model.Subgraphs(sgi)
      n = sg.OperatorsLength()
      table = {sg.Operators(k).Outputs(0): sg.Operators(k).Inputs(0)
               for k in range(n) if code(model, sg.Operators(k)) == ops.DEQUANTIZE}
      for k in range(n):
        op = sg.Operators(k)
        if code(model, op) == ops.FULLY_CONNECTED and op.Inputs(1) in table:
          # Operator field 1 (inputs) sits at vtable offset 6; slot 1 of the
          # int32 vector is the weight.
          inputs = op._tab.Vector(op._tab.Offset(6))  # pylint: disable=protected-access
          struct.pack_into("<i", mm, inputs + 4, table[op.Inputs(1)])
          rewired += 1
      read = {sg.Outputs(j) for j in range(sg.OutputsLength())}
      for k in range(n):
        op = sg.Operators(k)
        if code(model, op) != ops.DEQUANTIZE:
          read.update(op.Inputs(j) for j in range(op.InputsLength()))
      # SubGraph field 3 (operators) sits at vtable offset 10: rewrite the
      # vector of offsets without the DEQUANTIZEs nothing reads.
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
  print(f"compile: {rewired} FULLY_CONNECTED rewired, {dropped} DEQUANTIZE"
        " dropped", flush=True)
  if remaining:
    raise SystemExit(f"{remaining} DEQUANTIZE still read by other ops")


def _enable_fast_buffer_pack():
  """Packs BufferT data as one byte copy; the stock Pack goes byte by byte."""
  from ai_edge_litert import schema_py_generated as schema  # pylint: disable=g-import-not-at-top

  def pack(self, builder):
    data = None
    if self.data is not None:
      raw = bytes(self.data)
      builder.StartVector(1, len(raw), 1)
      builder.head -= len(raw)
      builder.Bytes[builder.head:builder.head + len(raw)] = raw
      data = builder.EndVector()
    schema.BufferStart(builder)
    if data is not None:
      schema.BufferAddData(builder, data)
    if getattr(self, "offset", 0):
      schema.BufferAddOffset(builder, self.offset)
    if getattr(self, "size", 0):
      schema.BufferAddSize(builder, self.size)
    return schema.BufferEnd(builder)

  schema.BufferT.Pack = pack


def _merge_dispatched_subgraphs(orig_path, sg_paths, out_path):
  """Merges per-signature Tensor G6 compiles into one model.

  sg_paths[i] has subgraph i compiled into one DISPATCH_OP whose bytecode
  follows the flatbuffer at a 64-bit `bytecode_offset`. The merged file is one
  flatbuffer with every compiled subgraph, then each bytecode, aligned to 64
  bytes, with the offsets rewritten. Signature tensor indices are looked up
  again by tensor name, as compiling a subgraph renumbers its tensors.
  """
  from ai_edge_litert import schema_py_generated as schema  # pylint: disable=g-import-not-at-top
  import flatbuffers  # pylint: disable=g-import-not-at-top
  from flatbuffers import flexbuffers  # pylint: disable=g-import-not-at-top
  import numpy as np  # pylint: disable=g-import-not-at-top

  _enable_fast_buffer_pack()

  def s(v):
    return v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else (v or "")

  def pack(m):
    b = flatbuffers.Builder(65536)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    return bytes(b.Output())

  with open(orig_path, "rb") as f, mmap.mmap(f.fileno(), 0,
                                             access=mmap.ACCESS_READ) as omm:
    om = schema.Model.GetRootAs(omm, 0)
    names = {}  # (subgraph, signature) -> (input names, output names)
    for i in range(om.SignatureDefsLength()):
      sd = om.SignatureDefs(i)
      osg = om.Subgraphs(sd.SubgraphIndex())
      names[(sd.SubgraphIndex(), s(sd.SignatureKey()))] = (
          {s(sd.Inputs(j).Name()): s(osg.Tensors(sd.Inputs(j).TensorIndex()).Name())
           for j in range(sd.InputsLength())},
          {s(sd.Outputs(j).Name()): s(osg.Tensors(sd.Outputs(j).TensorIndex()).Name())
           for j in range(sd.OutputsLength())})

  files = [open(p, "rb") for p in sg_paths]
  mmaps = [mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) for f in files]
  try:
    models, options, offsets, sizes = [], [], [], []
    for sgi, mm in enumerate(mmaps):
      sg = schema.Model.GetRootAs(mm, 0).Subgraphs(sgi)
      if sg.OperatorsLength() != 1:
        raise RuntimeError(f"subgraph {sgi}: {sg.OperatorsLength()} ops, not"
                           " one DISPATCH_OP")
      co = sg.Operators(0).CustomOptionsAsNumpy().tobytes()
      parsed = flexbuffers.Loads(co)
      options.append(co)
      offsets.append(int(parsed["bytecode_offset"]))
      sizes.append(int(parsed["bytecode_size"]))
      models.append(schema.ModelT.InitFromObj(
          schema.Model.GetRootAs(bytes(mm[:offsets[-1]]), 0)))

    mt = models[0]
    for sgi in range(1, len(models)):
      mt.subgraphs[sgi] = models[sgi].subgraphs[sgi]
    dispatch = next((i for i, oc in enumerate(mt.operatorCodes or [])
                     if s(oc.customCode) == "DISPATCH_OP"), None)
    if dispatch is None:
      raise RuntimeError("no DISPATCH_OP operator code")
    for sgi in range(len(models)):
      mt.subgraphs[sgi].operators[0].opcodeIndex = dispatch

    for sd in mt.signatureDefs or []:
      ins, outs = names[(sd.subgraphIndex, s(sd.signatureKey))]
      sg = mt.subgraphs[sd.subgraphIndex]
      index = {s(t.name): i for i, t in enumerate(sg.tensors or [])}
      for tm in sd.inputs or []:
        tm.tensorIndex = index[ins[s(tm.name)]]
        if tm.tensorIndex not in list(sg.inputs):
          raise RuntimeError(f"{s(sd.signatureKey)}: input {s(tm.name)} is not"
                             " a subgraph input")
      for tm in sd.outputs or []:
        tm.tensorIndex = index[outs[s(tm.name)]]
        if tm.tensorIndex not in list(sg.outputs):
          raise RuntimeError(f"{s(sd.signatureKey)}: output {s(tm.name)} is"
                             " not a subgraph output")

    # One buffer list for all subgraphs, with the data inside the flatbuffer.
    buffers, remap = [schema.BufferT()], {}

    def buffer(src, bid):
      if bid == 0:
        return 0
      if (src, bid) not in remap:
        old, new = models[src].buffers[bid], schema.BufferT()
        if old.offset and old.size:
          new.data = np.frombuffer(
              mmaps[src][old.offset:old.offset + old.size], np.uint8).copy()
        else:
          new.data = old.data
        buffers.append(new)
        remap[(src, bid)] = len(buffers) - 1
      return remap[(src, bid)]

    for sgi in range(len(models)):
      for t in mt.subgraphs[sgi].tensors or []:
        t.buffer = buffer(sgi, t.buffer)
    for md in mt.metadata or []:
      md.buffer = buffer(0, md.buffer)
    if mt.metadata:
      mt.metadataBuffer = [md.buffer for md in mt.metadata]
    mt.buffers = buffers

    # Pack once to learn the flatbuffer's size, then write the bytecode
    # offsets into the same-width fields of each DISPATCH_OP's options.
    first = pack(mt)
    new_offsets, cur = [], (len(first) + 63) & ~63
    for size in sizes:
      new_offsets.append(cur)
      cur = (cur + size + 63) & ~63
    for sgi, (co, old, new) in enumerate(zip(options, offsets, new_offsets)):
      old_b, new_b = struct.pack("<Q", old), struct.pack("<Q", new)
      if co.count(old_b) != 1:
        raise RuntimeError(f"subgraph {sgi}: bytecode_offset is not one"
                           " 64-bit field")
      co = co.replace(old_b, new_b)
      check = flexbuffers.Loads(co)
      if (int(check["bytecode_offset"]), int(check["bytecode_size"])) != (
          new, sizes[sgi]):
        raise RuntimeError(f"subgraph {sgi}: rewritten options do not parse")
      mt.subgraphs[sgi].operators[0].customOptions = np.frombuffer(co, np.uint8)
    final = pack(mt)
    if len(final) != len(first):
      raise RuntimeError("the flatbuffer changed size between packs")

    with open(out_path, "wb") as out:
      out.write(final)
      for mm, old, new, size in zip(mmaps, offsets, new_offsets, sizes):
        out.write(b"\0" * (new - out.tell()))
        for start in range(old, old + size, 1 << 26):
          out.write(mm[start:min(start + (1 << 26), old + size)])
      out.write(b"\0" * 16)
  finally:
    for mm in mmaps:
      mm.close()
    for f in files:
      f.close()


def _compile_g6_per_signature(src, out, options_file):
  """Compiles each subgraph of src for Tensor G6 on its own and merges them.

  One compile of both signatures of a 2.6B model does not fit the 32-bit
  offsets of one flatbuffer; the merged file keeps each bytecode after the
  flatbuffer at a 64-bit offset.
  """
  import ai_edge_litert_sdk_google_tensor as sdk  # pylint: disable=g-import-not-at-top
  from ai_edge_litert import schema_py_generated as schema  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core import aot_types  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core import common  # pylint: disable=g-import-not-at-top
  from ai_edge_litert.aot.core import mlir_transforms  # pylint: disable=g-import-not-at-top

  exe = common.get_resource(Path("tools/apply_plugin_main"))
  plugin = common.get_resource(Path(
      "vendors/google_tensor/compiler/libLiteRtCompilerPlugin_google_tensor.so"))
  env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(filter(None, [
      str(sdk.path_to_sdk_libs()), str(plugin.parent),
      os.environ.get("LD_LIBRARY_PATH")])))
  with tempfile.TemporaryDirectory() as td:
    # aot_compile's own pass ahead of the plugin.
    mlir = Path(td) / "mlir_transformed.tflite"
    mlir_model = aot_types.Model.create_from_path(mlir)
    mlir_transforms.MlirTransforms()(
        aot_types.Model.create_from_path(src), mlir_model, [])
    if mlir_model.in_memory:
      mlir_model.save(mlir)
    with open(mlir, "rb") as f, mmap.mmap(f.fileno(), 0,
                                          access=mmap.ACCESS_READ) as mm:
      n = schema.Model.GetRootAs(mm, 0).SubgraphsLength()
    parts = []
    for sgi in range(n):
      part = Path(td) / f"subgraph_{sgi}.tflite"
      subprocess.run(
          [str(exe), "--cmd=apply", "--soc_manufacturer=Google",
           "--soc_model=Tensor_G6", f"--libs={plugin.parent}",
           "--google_tensor_truncation_type=half",
           f"--google_tensor_extra_options_path={options_file}",
           f"--model={mlir}", f"--o={part}", f"--subgraphs={sgi}", "--err=--"],
          env=env, check=True)
      parts.append(part)
    _merge_dispatched_subgraphs(mlir, parts, out)
  show(out)


def compile_model(args):
  if args.target == "cpu":
    raise SystemExit("--target=cpu has no compile stage")
  out_dir = args.compiled_dir
  if out_dir.exists():
    raise SystemExit(f"{out_dir} exists; remove it to compile again")
  src = args.export_dir / "model_quantized.tflite"

  if args.target == "tensor_g6":
    if sha256(args.options_file) != OPTIONS_SHA256:
      raise SystemExit(f"{args.options_file} is not {OPTIONS_FILE} of"
                       f" {OPTIONS_REPO} at {OPTIONS_REVISION}")

  out_dir.parent.mkdir(parents=True, exist_ok=True)
  tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.", dir=out_dir.parent))
  try:
    if args.target == "tensor_g6":
      if args.spec.split_compile:
        out = tmp_dir / "model_compiled_Tensor_G6.tflite"
        _compile_g6_per_signature(src, out, args.options_file)
        check_compiled_model(out)
      else:
        from ai_edge_litert.aot import aot_compile as aot_lib  # pylint: disable=g-import-not-at-top
        from ai_edge_litert.aot.vendors.google_tensor import target as gt_target  # pylint: disable=g-import-not-at-top

        # 16-bit floats, which the model changes of lfm2_5_npu_extension.py keep
        # in range, and the compiler options of Google's Gemma 3 1B G6 bundle.
        result = aot_lib.aot_compile(
            str(src), output_dir=tmp_dir,
            target=[gt_target.Target(gt_target.SocModel.TENSOR_G6)],
            keep_going=False, google_tensor_truncation_type="half",
            google_tensor_extra_options_path=str(args.options_file))
        print(result.compilation_report(), flush=True)
        (compiled,) = result.models
        _offloaded_or_exit(compiled.partition_stats, "Tensor G6")
        check_compiled_model(Path(compiled.path))
    else:
      import ai_edge_litert_sdk_qualcomm as sdk  # pylint: disable=g-import-not-at-top
      from ai_edge_litert.aot.core import aot_types  # pylint: disable=g-import-not-at-top
      from ai_edge_litert.aot.core import common  # pylint: disable=g-import-not-at-top
      from ai_edge_litert.aot.core.apply_plugin import ApplyPlugin  # pylint: disable=g-import-not-at-top

      out = tmp_dir / "model_compiled_SM8850.tflite"
      plugin = common.get_resource(
          Path("vendors/qualcomm/compiler/libLiteRtCompilerPlugin_Qualcomm.so"))
      with tempfile.TemporaryDirectory() as td:
        fused = Path(td) / "model_fc_int8.tflite"
        _fuse_fc_dequantize(src, fused)
        out_model = aot_types.Model.create_from_path(out)
        ApplyPlugin(experimental_capture_stderr=True)(
            input_model=aot_types.Model.create_from_path(fused),
            output_model=out_model, soc_manufacturer="Qualcomm",
            soc_model="SM8850", libs=str(plugin.parent),
            sdk_libs_path=str(sdk.path_to_sdk_libs()),
            qualcomm_optimization_level="O3", qualcomm_log_level="off",
            qualcomm_enable_weight_sharing="true", qualcomm_vtcm_size=4)
      _offloaded_or_exit(out_model.partition_stats, "SM8850")
      check_compiled_model(out)

    tmp_dir.rename(out_dir)
  except BaseException:
    shutil.rmtree(tmp_dir, ignore_errors=True)
    raise
  show(*sorted(out_dir.glob("*.tflite")))


def bundle(args):
  if args.target == "cpu":
    raise SystemExit("--target=cpu writes its bundle in the export stage")
  compiled_files = sorted(args.compiled_dir.glob("*.tflite"))
  if len(compiled_files) != 1:
    raise SystemExit(
        f"{args.compiled_dir}: expected 1 compiled .tflite, found"
        f" {len(compiled_files)}"
    )
  (compiled,) = compiled_files
  check_compiled_model(compiled)

  from litert_lm_builder import litertlm_builder  # pylint: disable=g-import-not-at-top
  from litert_lm_builder import litertlm_peek  # pylint: disable=g-import-not-at-top
  from litert_lm_builder.runtime.proto import llm_metadata_pb2  # pylint: disable=g-import-not-at-top

  ex = args.export_dir
  kind = llm_metadata_pb2.LlmMetadata
  sources = [ex / "llm_metadata.pb", ex / "executor_metadata.pb",
             ex / "tokenizer.json", compiled, ex / "embedder_direct.tflite",
             ex / "auxiliary.tflite"]
  # The sections and system metadata of the exporter's own bundle, with the
  # compiled model and the direct embedder in place of the uncompiled ones.
  builder = litertlm_builder.LitertLmFileBuilder()
  builder.add_system_metadata(litertlm_builder.Metadata(
      key="Authors", value="ODML", dtype=litertlm_builder.DType.STRING))
  builder.add_llm_metadata(str(sources[0]))
  builder.add_executor_metadata(str(sources[1]))
  builder.add_hf_tokenizer(str(sources[2]))
  builder.add_tflite_model(str(sources[3]), kind.TF_LITE_PREFILL_DECODE)
  builder.add_tflite_model(str(sources[4]), kind.TF_LITE_EMBEDDER)
  builder.add_tflite_model(str(sources[5]), kind.TF_LITE_AUX)
  out = args.work / f"{args.spec.repo_name}_{BUNDLE_SUFFIX[args.target]}.litertlm"
  with open(out, "wb") as f:
    builder.build(f, weights_in_model_graph=True)

  header = litertlm_peek.read_litertlm_header(str(out), io.StringIO())
  sections = header.SectionMetadata()
  if sections.ObjectsLength() != len(sources):
    raise SystemExit(f"{out}: {sections.ObjectsLength()} sections, expected"
                     f" {len(sources)}")
  with open(out, "rb") as f:
    for i, source in enumerate(sources):
      section = sections.Objects(i)
      f.seek(section.BeginOffset())
      data = f.read(section.EndOffset() - section.BeginOffset())
      want = source.read_bytes()
      # The tokenizer section is its size (8 bytes, little endian) and zlib.
      got = zlib.decompress(data[8:]) if source.suffix == ".json" else data
      if got != want:
        raise SystemExit(f"{out}: section {i} differs from {source}")
      print(f"[{i}] {len(data):>15,} B  {hashlib.sha256(data).hexdigest()}"
            f"  = {source.name}")
  show(out)


STAGES = {"download": download, "export": export, "embedder": embedder,
          "compile": compile_model, "bundle": bundle}


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("stages", nargs="+", choices=list(STAGES),
                  help="stages to run, in the order given")
  ap.add_argument("--slug", required=True, choices=list(MODELS),
                  help="the checkpoint")
  ap.add_argument("--target", required=True,
                  choices=["cpu", *BUNDLE_SUFFIX], help="what to build for")
  ap.add_argument("--work", type=Path, required=True,
                  help="working directory")
  ap.add_argument("--model", type=Path,
                  help="a local copy of the checkpoint at its pinned revision"
                       " (default: WORK/<repo name>, downloaded)")
  ap.add_argument("--options", type=Path,
                  help=f"a local copy of {OPTIONS_FILE} (default: WORK/,"
                       " downloaded)")
  args = ap.parse_args()
  args.spec = MODELS[args.slug]
  args.work = args.work.resolve()
  args.model_dir = (args.model or args.work / args.spec.repo_name).resolve()
  args.options_file = (args.options or args.work / OPTIONS_FILE).resolve()
  args.export_dir = args.work / "export"
  args.compiled_dir = args.work / f"compiled_{args.target}"
  args.work.mkdir(parents=True, exist_ok=True)
  for stage in args.stages:
    print(f"== {args.slug} {args.target} {stage}", flush=True)
    STAGES[stage](args)


if __name__ == "__main__":
  main()
