# Copyright 2026 The LiteRT Torch Authors.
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
# ==============================================================================
"""Unit tests for the Voxtral-Mini-4B-Realtime-2602 LiteRT-LM exporter."""

import os
import tempfile
from typing import Any

from absl.testing import absltest
import litert_torch
from litert_torch.generative.export_hf.core import checkpoint_utils
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext import omni_testing
import numpy as np
import safetensors.torch
import tokenizers
import torch
import transformers
from transformers.models.voxtral_realtime import configuration_voxtral_realtime as hf_cfg_lib
from transformers.models.voxtral_realtime import modeling_voxtral_realtime as hf_model_lib

from models.voxtral.voxtral_mini_4b_realtime.export import extension as _  # pylint: disable=unused-import
from models.voxtral.voxtral_mini_4b_realtime.export import modules
from models.voxtral.voxtral_mini_4b_realtime.export import test_fixtures
from models.voxtral.voxtral_mini_4b_realtime.export import voxtral_mini_4b_realtime as voxtral_lib
from models.voxtral.voxtral_mini_4b_realtime.runner import voxtral_mini_4b_realtime_pb2
from ai_edge_litert import compiled_model as compiled_model_lib
from litert_lm_builder.runtime.proto import speech2text_metadata_pb2
from ai_edge_litert import schema_py_generated as schema_fb


def _assert_no_1d_non_scalar_const_add(tflite_path: str) -> None:
  """Asserts no ADD op pairs a 1D non-scalar constant with a 1D output."""
  with open(tflite_path, "rb") as f:
    buf = f.read()
  model = schema_fb.Model.GetRootAsModel(buf, 0)
  opcodes = [
      max(
          (oc := model.OperatorCodes(i)).BuiltinCode(),
          oc.DeprecatedBuiltinCode(),
      )
      for i in range(model.OperatorCodesLength())
  ]
  for sg_idx in range(model.SubgraphsLength()):
    sg = model.Subgraphs(sg_idx)
    for op_idx in range(sg.OperatorsLength()):
      op = sg.Operators(op_idx)
      if opcodes[op.OpcodeIndex()] != schema_fb.BuiltinOperator.ADD:
        continue
      out_t = sg.Tensors(op.Outputs(0))
      if out_t.ShapeLength() != 1:
        continue
      for in_pos in range(op.InputsLength()):
        in_t = sg.Tensors(op.Inputs(in_pos))
        buf_idx = in_t.Buffer()
        is_const = (
            0 < buf_idx < model.BuffersLength()
            and model.Buffers(buf_idx).DataLength() > 0
        )
        if is_const and in_t.ShapeLength() == 1 and in_t.Shape(0) > 1:
          raise AssertionError(
              f"1D ADD with non-scalar 1D constant {in_t.Name()!r} "
              f"shape=[{in_t.Shape(0)}] in subgraph[{sg_idx}] of {tflite_path}."
          )


def _assert_fp16_safe_float_constants(tflite_path: str) -> None:
  """Asserts every FLOAT32 constant tensor fits within finite FP16 range."""
  with open(tflite_path, "rb") as f:
    buf = f.read()
  model = schema_fb.Model.GetRootAsModel(buf, 0)
  fp16_max = float(np.finfo(np.float16).max)
  for sg_idx in range(model.SubgraphsLength()):
    sg = model.Subgraphs(sg_idx)
    for t_idx in range(sg.TensorsLength()):
      tensor = sg.Tensors(t_idx)
      if tensor.Type() != schema_fb.TensorType.FLOAT32:
        continue
      buf_idx = tensor.Buffer()
      if not (0 < buf_idx < model.BuffersLength()):
        continue
      t_buf = model.Buffers(buf_idx)
      if t_buf.DataLength() == 0:
        continue
      vals = np.frombuffer(t_buf.DataAsNumpy().tobytes(), dtype=np.float32)
      if vals.size == 0:
        continue
      max_abs = float(np.max(np.abs(vals)))
      if not np.isfinite(max_abs) or max_abs > fp16_max:
        raise AssertionError(
            f"FLOAT32 constant {tensor.Name()!r} exceeds FP16 max "
            f"(max_abs={max_abs}) in subgraph[{sg_idx}] of {tflite_path}."
        )


def _load_hf_ref_model(
    checkpoint_dir: str, cfg_dict: dict[str, Any]
) -> hf_model_lib.VoxtralRealtimeForConditionalGeneration:
  """Loads an HF reference model from a tiny checkpoint directory."""
  hf_cfg = hf_cfg_lib.VoxtralRealtimeConfig(
      audio_config=hf_cfg_lib.VoxtralRealtimeEncoderConfig(
          **cfg_dict["audio_config"]
      ),
      text_config=hf_cfg_lib.VoxtralRealtimeTextConfig(
          **cfg_dict["text_config"]
      ),
      downsample_factor=cfg_dict["downsample_factor"],
      projector_hidden_act=cfg_dict["projector_hidden_act"],
  )
  hf_model = hf_model_lib.VoxtralRealtimeForConditionalGeneration(hf_cfg).eval()
  state = safetensors.torch.load_file(
      os.path.join(checkpoint_dir, "model.safetensors")
  )
  hf_model.load_state_dict(state, strict=False)
  hf_model.tie_weights()
  return hf_model


class VoxtralMini4BRealtimeExportTest(absltest.TestCase):
  """Unit tests for Voxtral-Mini-4B-Realtime-2602 export components."""

  def test_extension_auto_discovery_and_dry_run(self):
    """Verifies ModelExtension auto-discovery and dry-run export planning."""
    cfg_dict = test_fixtures.make_tiny_config_dict()
    inferred = extension_lib.infer_model_type_from_extensions(
        model_path="mistralai/Voxtral-Mini-4B-Realtime-2602",
        config_dict=cfg_dict,
    )
    self.assertEqual(inferred, "voxtral_realtime")
    ext = extension_lib.resolve_model_extension(inferred)
    self.assertIsNotNone(ext)
    self.assertIn("voxtral_realtime", ext.model_types)
    self.assertIsNone(ext.get_speech_model_cls("voxtral_realtime"))
    defaults = ext.get_export_defaults(cfg_dict)
    self.assertEqual(
        defaults.task, extension_lib.ExportTask.AUTOMATIC_SPEECH_RECOGNITION
    )
    self.assertEqual(
        defaults.export_kwargs["quantization_recipe"],
        voxtral_lib.DEFAULT_QUANTIZATION_RECIPE,
    )

    plan = voxtral_lib.export_voxtral_realtime(
        model="mistralai/Voxtral-Mini-4B-Realtime-2602",
        use_v2="false",
        dry_run="true",
    )
    self.assertFalse(plan["use_v2"])
    self.assertEqual(plan["prefill_lengths"], [39])
    self.assertEqual(plan["cache_length"], 2048)
    self.assertEqual(
        plan["quantization_recipe"], voxtral_lib.DEFAULT_QUANTIZATION_RECIPE
    )

  def test_verify_checkpoint_keys_ignores_consolidated_and_rejects_extra(self):
    """Checks key verification across prefixed, unprefixed, and extra keys."""
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg_dict = test_fixtures.write_tiny_voxtral_checkpoint(
          tmpdir, include_consolidated_distractor=True
      )
      summary = voxtral_lib.verify_checkpoint_keys(tmpdir, cfg_dict)
      self.assertGreater(summary["total_keys"], 0)
      self.assertEqual(summary["folded_ada_rms_keys"], 4)

      # Verify official HF Hub unprefixed layout (`audio_tower.*`,
      # `multi_modal_projector.*`, `language_model.model.*`).
      unprefixed_dir = os.path.join(tmpdir, "unprefixed")
      os.makedirs(unprefixed_dir, exist_ok=True)
      st_path = os.path.join(tmpdir, "model.safetensors")
      tensors = safetensors.torch.load_file(st_path)
      remapped = {}
      for k, v in tensors.items():
        if k.startswith("model.language_model."):
          remapped[
              "language_model.model." + k.removeprefix("model.language_model.")
          ] = v
        elif k.startswith("model."):
          remapped[k.removeprefix("model.")] = v
        else:
          remapped[k] = v
      safetensors.torch.save_file(
          remapped, os.path.join(unprefixed_dir, "model.safetensors")
      )
      unprefixed_summary = voxtral_lib.verify_checkpoint_keys(
          unprefixed_dir, cfg_dict
      )
      self.assertEqual(unprefixed_summary, summary)

      # Adding an unexpected key into model.safetensors must fail loudly.
      tensors["model.bogus.weight"] = torch.zeros((1,))
      safetensors.torch.save_file(tensors, st_path)
      with self.assertRaisesRegex(ValueError, "unexpected="):
        voxtral_lib.verify_checkpoint_keys(tmpdir, cfg_dict)

  def test_tekken_to_hf_tokenizer_roundtrip_ascii_utf8_and_specials(self):
    """Checks pure-Python Tekken -> HF tokenizer conversion roundtrip."""
    with tempfile.TemporaryDirectory() as tmpdir:
      tekken_path = os.path.join(tmpdir, "tekken.json")
      hf_path = os.path.join(tmpdir, "tokenizer.json")
      test_fixtures.write_tiny_tekken_json(
          tekken_path, vocab_size=64, num_special_tokens=4
      )
      modules.convert_tekken_to_hf_tokenizer_json(tekken_path, hf_path)

      tok = tokenizers.Tokenizer.from_file(hf_path)
      self.assertEqual(tok.get_vocab_size(with_added_tokens=True), 64)
      # Verify special tokens 0..3.
      self.assertEqual(tok.id_to_token(1), "<s>")
      self.assertEqual(tok.id_to_token(2), "</s>")
      self.assertEqual(tok.id_to_token(3), "[STREAMING_PAD]")
      # Verify ASCII + UTF-8 CJK encode/decode lossless roundtrip.
      for text in ("hello world!", "中文", "hello 中文!"):
        ids = tok.encode(text, add_special_tokens=False).ids
        self.assertTrue(all(i >= 4 for i in ids))
        self.assertEqual(tok.decode(ids, skip_special_tokens=True), text)

  def test_pytorch_streaming_audio_encoder_matches_hf_across_wraparound(self):
    """Verifies streaming encoder parity with HF across sliding wraparound."""
    with tempfile.TemporaryDirectory() as tmpdir:
      # Use sliding_window=8 and run 5 steps (20 50Hz frames > 8) to exercise
      # both initial ramp-up and post-wraparound sliding-window masking!
      cfg_dict = test_fixtures.write_tiny_voxtral_checkpoint(
          tmpdir, encoder_sliding_window=8
      )
      hf_model = _load_hf_ref_model(tmpdir, cfg_dict)
      enc_cfg = modules.VoxtralAudioEncoderConfig.from_hf_config(cfg_dict)
      export_enc = modules.VoxtralCausalAudioEncoder(enc_cfg).eval()
      with voxtral_lib.open_hf_weights_loader(
          tmpdir, extra_prefixes=("model.audio_tower.", "model.")
      ) as loader:
        checkpoint_utils.load_module_weights_on_cpu(export_enc, loader)

      torch.manual_seed(7)
      num_steps = 5
      total_mel = torch.randn(
          (1, enc_cfg.num_mel_bins, num_steps * enc_cfg.mel_frames_per_token),
          dtype=torch.float32,
      )
      with torch.no_grad():
        hf_out = hf_model.model.get_audio_features(
            input_features=total_mel, use_cache=False
        ).pooler_output  # [1, num_steps, llm_hidden_size]

      conv1_state = torch.zeros((1, enc_cfg.num_mel_bins, 2))
      conv2_state = torch.zeros((1, enc_cfg.hidden_size, 1))
      cache_k = torch.zeros((
          1,
          enc_cfg.num_hidden_layers * enc_cfg.num_key_value_heads,
          enc_cfg.sliding_window,
          enc_cfg.head_dim,
      ))
      cache_v = torch.zeros_like(cache_k)

      step_embeds = []
      with torch.no_grad():
        for step in range(num_steps):
          mel_chunk = total_mel[
              :,
              :,
              step
              * enc_cfg.mel_frames_per_token : (step + 1)
              * enc_cfg.mel_frames_per_token,
          ]
          pos = torch.tensor(
              [step * enc_cfg.downsample_factor], dtype=torch.int32
          )
          out = export_enc(
              mel_chunk, conv1_state, conv2_state, cache_k, cache_v, pos
          )
          step_embeds.append(out["audio_embeds"])
          conv1_state = out["conv1_state_out"]
          conv2_state = out["conv2_state_out"]
          cache_k = out["cache_k_out"]
          cache_v = out["cache_v_out"]

      streaming_embeds = torch.cat(step_embeds, dim=1)
      max_diff = (streaming_embeds - hf_out).abs().max().item()
      self.assertLess(
          max_diff,
          1e-4,
          msg=(
              "Streaming encoder drifted from HF reference:"
              f" max_diff={max_diff}"
          ),
      )

  def test_audio_encoder_rope_inv_freq_fp16_safe_for_default_config(self):
    """Checks RoPE inverse frequencies stay finite/positive in FP16."""
    cfg = modules.VoxtralAudioEncoderConfig(
        num_mel_bins=16,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        sliding_window=8,
        rope_theta=1_000_000.0,
        llm_hidden_size=64,
    )
    torch.manual_seed(3)
    enc = modules.VoxtralCausalAudioEncoder(cfg).eval()
    buffers = dict(enc.named_buffers())
    self.assertIn("_rope_inv_freq", buffers)
    self.assertNotIn("_rope_inv_freq", enc.state_dict())
    inv_freq = buffers["_rope_inv_freq"]
    self.assertEqual(tuple(inv_freq.shape), (1, 1, 32))
    self.assertLessEqual(float(inv_freq.max().item()), 1.0)
    self.assertGreater(float(inv_freq.min().item()), 0.0)
    inv_freq_fp16 = inv_freq.to(torch.float16)
    self.assertTrue(bool(torch.isfinite(inv_freq_fp16).all().item()))
    self.assertTrue(bool((inv_freq_fp16 > 0).all().item()))

    expected = 1.0 / (
        1_000_000.0 ** ((2.0 / 64.0) * torch.arange(32, dtype=torch.float32))
    )
    self.assertLess(
        float((inv_freq.reshape(-1) - expected).abs().max().item()), 1e-7
    )

    mel = torch.randn((1, cfg.num_mel_bins, cfg.mel_frames_per_token))
    conv1_state = torch.zeros((1, cfg.num_mel_bins, 2))
    conv2_state = torch.zeros((1, cfg.hidden_size, 1))
    cache_k = torch.zeros((
        1,
        cfg.num_hidden_layers * cfg.num_key_value_heads,
        cfg.sliding_window,
        cfg.head_dim,
    ))
    cache_v = torch.zeros_like(cache_k)
    pos = torch.tensor([1000], dtype=torch.int32)
    with torch.no_grad():
      out_fp32 = enc(mel, conv1_state, conv2_state, cache_k, cache_v, pos)[
          "audio_embeds"
      ]
      inv_freq.copy_(inv_freq_fp16.to(torch.float32))
      out_fp16_const = enc(
          mel, conv1_state, conv2_state, cache_k, cache_v, pos
      )["audio_embeds"]
    self.assertTrue(bool(torch.isfinite(out_fp16_const).all().item()))
    self.assertLess(float((out_fp32 - out_fp16_const).abs().max().item()), 1e-3)

  def test_pytorch_ada_rms_folded_mistral_matches_hf_llm(self):
    """Verifies AdaRMSNorm-folded MistralForCausalLM matches HF logits."""
    with tempfile.TemporaryDirectory() as tmpdir:
      cfg_dict = test_fixtures.write_tiny_voxtral_checkpoint(tmpdir)
      hf_model = _load_hf_ref_model(tmpdir, cfg_dict)
      delay_tokens = 6
      mistral_cfg = voxtral_lib.build_folded_mistral_config(
          cfg_dict, cache_length=64
      )
      folded_llm = transformers.MistralForCausalLM(mistral_cfg).eval()
      t_cond = modules.compute_time_embedding(
          delay_tokens, mistral_cfg.hidden_size
      )
      with voxtral_lib.open_hf_weights_loader(
          tmpdir,
          tie_word_embeddings=True,
          extra_prefixes=("model.language_model.",),
          tensor_resolver=voxtral_lib.make_ada_rms_folding_resolver(t_cond),
      ) as loader:
        checkpoint_utils.load_module_weights_on_cpu(folded_llm, loader)

      torch.manual_seed(11)
      summed_embeds = torch.randn((1, 6, mistral_cfg.hidden_size))
      with torch.no_grad():
        hf_t_cond = hf_model.model.time_embedding(
            torch.tensor([delay_tokens], dtype=torch.float32)
        )
        hf_hidden = hf_model.model.language_model(
            inputs_embeds=summed_embeds, t_cond=hf_t_cond, use_cache=False
        ).last_hidden_state
        hf_logits = hf_model.lm_head(hf_hidden)
        folded_logits = folded_llm(
            inputs_embeds=summed_embeds, use_cache=False
        ).logits

      max_diff = (folded_logits - hf_logits).abs().max().item()
      self.assertLess(
          max_diff,
          1e-4,
          msg=f"AdaRMSNorm-folded LLM drifted from HF: max_diff={max_diff}",
      )

  def test_export_litert_numerical_parity_and_bundle_peek(self):
    """Checks LiteRT CompiledModel numerical parity and .litertlm metadata."""
    with tempfile.TemporaryDirectory() as tmpdir:
      ckpt_dir = os.path.join(tmpdir, "ckpt")
      out_dir = os.path.join(tmpdir, "out")
      cfg_dict = test_fixtures.write_tiny_voxtral_checkpoint(
          ckpt_dir, encoder_sliding_window=8
      )
      hf_model = _load_hf_ref_model(ckpt_dir, cfg_dict)
      enc_cfg = modules.VoxtralAudioEncoderConfig.from_hf_config(cfg_dict)

      use_v2 = litert_torch.converter_v2.is_supported()
      exporter = voxtral_lib.VoxtralMini4BRealtime(
          checkpoint_dir=ckpt_dir, config_dict=cfg_dict
      )
      result = exporter.export(
          output_dir=out_dir,
          quantization_recipe="none",
          cache_length=32,
          delay_tokens=1,
          left_pad_tokens=2,
          right_pad_extra_tokens=2,
          use_v2=use_v2,
          bundle_litert_lm=True,
          keep_temporary_files=True,
      )
      self.assertIsNotNone(result.litert_lm_path)
      self.assertTrue(os.path.exists(result.litert_lm_path))

      # 0. Audit WebGPU op/rank compatibility across all 3 exported subgraphs.
      for sub_path in (
          result.audio_encoder_path,
          result.text_embedder_path,
          result.llm_backbone_path,
      ):
        omni_testing.assert_gpu_compatible_tflite(sub_path, max_rank=4)
      _assert_no_1d_non_scalar_const_add(result.audio_encoder_path)
      _assert_fp16_safe_float_constants(result.audio_encoder_path)

      # 1. Verify audio_encoder CompiledModel numerical parity with HF.
      enc_cm = compiled_model_lib.CompiledModel.from_file(
          result.audio_encoder_path
      )
      enc_sigs = enc_cm.get_signature_list()
      self.assertIn("encode", enc_sigs)
      torch.manual_seed(19)
      mel = torch.randn((1, enc_cfg.num_mel_bins, enc_cfg.mel_frames_per_token))
      with torch.no_grad():
        hf_audio = hf_model.model.get_audio_features(
            input_features=mel, use_cache=False
        ).pooler_output.numpy()
      enc_inputs = {
          "mel": mel.numpy().astype(np.float32),
          "conv1_state": np.zeros(
              (1, enc_cfg.num_mel_bins, 2), dtype=np.float32
          ),
          "conv2_state": np.zeros(
              (1, enc_cfg.hidden_size, 1), dtype=np.float32
          ),
          "cache_k": np.zeros(
              (
                  1,
                  enc_cfg.num_hidden_layers * enc_cfg.num_key_value_heads,
                  enc_cfg.sliding_window,
                  enc_cfg.head_dim,
              ),
              dtype=np.float32,
          ),
          "cache_v": np.zeros(
              (
                  1,
                  enc_cfg.num_hidden_layers * enc_cfg.num_key_value_heads,
                  enc_cfg.sliding_window,
                  enc_cfg.head_dim,
              ),
              dtype=np.float32,
          ),
          "pos": np.array([0], dtype=np.int32),
      }
      self.assertCountEqual(enc_sigs["encode"]["inputs"], enc_inputs.keys())
      lrt_audio = omni_testing.run_tflite_signature(
          enc_cm, enc_inputs, signature_name="encode"
      )["audio_embeds"]
      self.assertLess(float(np.max(np.abs(lrt_audio - hf_audio))), 1e-3)

      # 2. Verify text_embedder CompiledModel numerical parity with HF.
      tok_id = 5
      lrt_emb = omni_testing.run_tflite_signature(
          result.text_embedder_path,
          {"token_ids": np.array([[tok_id]], dtype=np.int32)},
          signature_name="embed",
      )["embeddings"]
      with torch.no_grad():
        hf_emb = (
            hf_model.model.language_model.embed_tokens(
                torch.tensor([[tok_id]], dtype=torch.long)
            )
            .numpy()
            .astype(np.float32)
        )
      self.assertLess(float(np.max(np.abs(lrt_emb - hf_emb))), 1e-4)

      # 3. Verify llm_backbone CompiledModel exposes prefill_4 and decode.
      llm_cm = compiled_model_lib.CompiledModel.from_file(
          result.llm_backbone_path
      )
      sig_keys = llm_cm.get_signature_list()
      self.assertIn("prefill_4", sig_keys)
      self.assertIn("decode", sig_keys)

      # 4. Inspect bundled .litertlm via litertlm_peek + proto unpack.
      peek_text = omni_testing.inspect_litertlm_bundle(result.litert_lm_path)
      self.assertIn("Speech2TextMetadataProto", peek_text)
      self.assertIn("HF_Tokenizer_Zlib", peek_text)
      self.assertIn("tf_lite_audio_encoder", peek_text)
      self.assertIn("tf_lite_text_embedder", peek_text)
      self.assertIn("tf_lite_llm_backbone", peek_text)

      with open(result.speech2text_metadata_path, "rb") as f:
        meta = speech2text_metadata_pb2.Speech2TextMetadata()
        meta.ParseFromString(f.read())
      self.assertEqual(meta.sample_rate_hz, 16000)
      self.assertEqual(meta.vocab_size, 64)
      self.assertEqual(meta.decode_stop_token_id, 2)
      unpacked = voxtral_mini_4b_realtime_pb2.VoxtralRealtime()
      self.assertTrue(meta.asr_model_type.custom_model.Unpack(unpacked))
      self.assertEqual(unpacked.encoder_sliding_window, 8)
      self.assertEqual(unpacked.delay_tokens, 1)
      self.assertEqual(unpacked.left_pad_tokens, 2)
      self.assertEqual(unpacked.streaming_pad_token_id, 3)
      self.assertEqual(unpacked.num_special_tokens, 4)
      self.assertEqual(unpacked.max_cache_length, 32)


if __name__ == "__main__":
  absltest.main()
