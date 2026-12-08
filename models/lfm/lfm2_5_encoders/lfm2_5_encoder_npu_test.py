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

"""Unit tests for lfm2_5_encoder_npu.py (CPU, no checkpoint download).

Run with ../lfm2_5 on PYTHONPATH.
"""

import pathlib
import tempfile
import types

from absl.testing import absltest
from ai_edge_litert import interpreter as interpreter_lib
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.tools import flatbuffer_utils
import litert_torch
from litert_quantizer import quantizer
from litert_quantizer import recipe
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers.models.lfm2 import configuration_lfm2

import build_lfm2_5 as text
import lfm2_5_encoder_npu as enc
import verify_lfm2_5_encoders as verify

T = enc.SEQ_LEN
H = 64


def _small_reference(task):
  """A ReferenceEncoder of `task` on a 4-layer LFM2 with random weights."""
  torch.manual_seed(0)
  ref = enc.ReferenceEncoder.__new__(enc.ReferenceEncoder)
  nn.Module.__init__(ref)
  ref.task = task
  ref.backbone = enc.ReferenceBidirectionalLfm2Model(
      configuration_lfm2.Lfm2Config(
          vocab_size=300, hidden_size=H, intermediate_size=128,
          num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
          conv_L_cache=3, conv_bias=False, block_auto_adjust_ff_dim=False,
          layer_types=["conv", "full_attention", "conv", "full_attention"]))
  if task == "colbert":
    ref.dense = nn.Linear(H, 16, bias=False)
  elif task == "mlm":
    ref.lm_head = nn.Linear(H, 300, bias=False)
  elif task == "pii":
    ref.classifier = nn.Linear(H, 9)
  elif task in ("policy_linter", "prompt_router"):
    ref.tok_proj, ref.rule_proj = nn.Linear(H, 32), nn.Linear(H, 32)
    ref.score_bias, ref.logit_scale = torch.tensor(-1.5), torch.tensor(2.5)
  elif task == "spellchecker":
    ref.vocab_size = 200
    ref.detect_head, ref.base_head = nn.Linear(H, 2), nn.Linear(H, 2)
    ref.replace_proj, ref.append_proj = nn.Linear(H, H), nn.Linear(H, H)
    ref.replace_bias, ref.append_bias = torch.randn(200), torch.randn(200)
  for p in ref.parameters():
    p.requires_grad_(False)
  return ref.eval()


def _inputs(task, n=90):
  """Token ids with `n` real tokens and the task's other inputs."""
  ids = torch.randint(1, 300, (1, T))
  ids[0, n:] = 0
  mask = torch.zeros(1, T)
  mask[0, :n] = 1.0
  extra = {}
  if task == "colbert":
    mask[0, 80:] = 0.0  # rows 80..89 as query expansion: read, not attended
    extra["conv_mask"] = (torch.arange(T) < n).float()[None]
  elif task == "policy_linter":
    extra["rule_pool"] = torch.zeros(1, enc.MAX_RULES, T)
    extra["rule_pool"][0, 0, 3:7] = 0.25
    extra["rule_pool"][0, 1, 10:12] = 0.5
  elif task == "prompt_router":
    extra["text_pool"] = torch.zeros(1, 1, T)
    extra["text_pool"][0, 0, 40:n] = 1.0 / (n - 40)
    extra["category_pool"] = torch.zeros(1, enc.MAX_RULES, T)
    extra["category_pool"][0, :3, 5:8] = 1.0 / 3
  return ids, mask, extra


def _ops(path):
  model = flatbuffer_utils.read_model(str(path))
  names = {v: k for k, v in vars(schema.BuiltinOperator).items()
           if isinstance(v, int)}
  sg = model.subgraphs[0]
  code = lambda op: model.operatorCodes[op.opcodeIndex].builtinCode
  return sg, [(names[code(op)], op) for op in sg.operators]


class EncoderTest(absltest.TestCase):

  def test_core_matches_reference_for_every_task(self):
    for task in ("embedding", "colbert", "mlm", "pii", "policy_linter",
                 "prompt_router", "spellchecker"):
      with self.subTest(task):
        ref = _small_reference(task)
        embedder, core = enc.build_npu_exportables(ref, head_scale=8.0)
        ids, mask, extra = _inputs(task)
        with torch.no_grad():
          want = ref(ids, mask, **extra)
          got = core(embeddings=embedder(ids.int())["embeddings"],
                     attention_mask=mask, **extra)
        self.assertEqual(set(got), set(want))
        for k in want:
          torch.testing.assert_close(got[k][:, :90] if got[k].dim() == 3
                                     else got[k],
                                     want[k][:, :90] if want[k].dim() == 3
                                     else want[k], rtol=1e-4, atol=1e-4)

  def test_padding_does_not_change_real_tokens(self):
    ref = _small_reference("mlm")
    ids, mask, _ = _inputs("mlm", n=50)
    with torch.no_grad():
      padded = ref(ids, mask)["logits"][:, :50]
      alone = ref(ids[:, :50], mask[:, :50])["logits"]
    torch.testing.assert_close(padded, alone, rtol=1e-4, atol=1e-4)

  def test_colbert_expansion_rows_differ_from_zeroed_rows(self):
    # Zeroing the expansion rows before the convolution, as for padding,
    # changes the query's vectors: conv_mask must stay a separate input.
    ref = _small_reference("colbert")
    ids, mask, extra = _inputs("colbert")
    with torch.no_grad():
      read = ref(ids, mask, **extra)["token_embeddings"][:, :90]
      zeroed = ref(ids, mask, conv_mask=mask)["token_embeddings"][:, :90]
    self.assertGreater(float((read - zeroed).abs().max()), 1e-3)

  def test_plain_l2_norm_matches_normalize_in_16_bit_range(self):
    for scale in (1e-4, 1.0, 500.0):
      x = torch.randn(2, 8, H) * scale
      torch.testing.assert_close(enc.PlainL2Norm()(x), F.normalize(x, dim=-1),
                                 rtol=1e-5, atol=1e-5)
      y = x.half() / (x.half().abs().amax(-1, keepdim=True) + 1e-4)
      self.assertTrue(torch.isfinite((y * y).sum(-1)).all())

  def test_exports_take_builtin_operators_and_int8_weights(self):
    for task in ("colbert", "policy_linter", "prompt_router", "spellchecker"):
      with self.subTest(task), tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        ref = _small_reference(task)
        _, core = enc.build_npu_exportables(ref, head_scale=8.0)
        sample = enc.sample_inputs(task, H)
        litert_torch.convert(core, sample_kwargs=sample).export(str(td / "f.tflite"))
        quantizer.Quantizer(str(td / "f.tflite"), recipe.weight_only_wi8_afp32(
        )).quantize().export_model(str(td / "q.tflite"))
        sg, ops = _ops(td / "q.tflite")
        names = {n for n, _ in ops}
        self.assertNoCommonElements(names, {"CUSTOM", "STABLEHLO_COMPOSITE"})
        weights = {op.inputs[1] for n, op in ops if n == "FULLY_CONNECTED"}
        for n, op in ops:
          if n == "DEQUANTIZE":
            self.assertIn(op.outputs[0], weights)
        for t in [*sg.inputs, *sg.outputs]:
          self.assertEqual(sg.tensors[t].type, schema.TensorType.FLOAT32)
        runner = interpreter_lib.Interpreter(
            model_path=str(td / "q.tflite")).get_signature_runner()
        ids, mask, extra = _inputs(task)
        feeds = {"embeddings": ref.backbone.lfm2.embed_tokens(ids).numpy(),
                 "attention_mask": mask.numpy(),
                 **{k: v.numpy() for k, v in extra.items()}}
        with torch.no_grad():
          want = core(**{k: torch.from_numpy(v) for k, v in feeds.items()})
        got = runner(**feeds)
        for k, v in want.items():
          r = np.corrcoef(got[k].ravel(), v.numpy().ravel())[0, 1]
          self.assertGreater(r, 0.995, k)

  def test_compare_reads_a_64_byte_padded_output_only_with_a_zero_tail(self):
    want = np.arange(1, 9, dtype=np.float32).reshape(1, 8)
    with tempfile.TemporaryDirectory() as td:
      path = pathlib.Path(td) / "logits.raw"
      for values in (want.ravel(), np.r_[want.ravel(), np.zeros(8, np.float32)]):
        values.astype("<f4").tofile(path)
        np.testing.assert_array_equal(verify.read_output(path, (1, 8)), want)
      for values in (np.r_[want.ravel(), np.zeros(7, np.float32), 1.0],
                     np.r_[want.ravel(), np.zeros(4, np.float32)],
                     np.r_[want.ravel(), np.zeros(24, np.float32)]):
        values.astype("<f4").tofile(path)
        with self.assertRaises(SystemExit):
          verify.read_output(path, (1, 8))

  def test_embedder_reads_its_int8_table(self):
    with tempfile.TemporaryDirectory() as td:
      td = pathlib.Path(td)
      embedder, _ = enc.build_npu_exportables(_small_reference("mlm"), 8.0)
      litert_torch.convert(embedder, sample_kwargs={
          "token_ids": torch.zeros(1, T, dtype=torch.int32)}).export(
              str(td / "f.tflite"))
      quantizer.Quantizer(str(td / "f.tflite"), recipe.weight_only_wi8_afp32(
      )).quantize().export_model(str(td / "embedder_quantized.tflite"))
      text.embedder(types.SimpleNamespace(export_dir=td))
      _, ops = _ops(td / "embedder_direct.tflite")
      self.assertNotIn("DEQUANTIZE", {n for n, _ in ops})
      ids = np.random.randint(0, 300, (1, T)).astype(np.int32)
      got = interpreter_lib.Interpreter(
          model_path=str(td / "embedder_direct.tflite")).get_signature_runner()(
              token_ids=ids)["embeddings"]
      want = embedder(torch.from_numpy(ids))["embeddings"].detach().numpy()
      np.testing.assert_allclose(got, want, atol=float(np.abs(want).max()) / 100)


if __name__ == "__main__":
  absltest.main()
