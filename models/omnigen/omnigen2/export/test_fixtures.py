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
"""Shared compact checkpoint and tokenizer fixtures for OmniGen2 tests."""

from __future__ import annotations

import json
import os

from litert_torch.generative.export_hf.model_ext import omni_testing
import safetensors.torch
import torch

from models.omnigen.omnigen2.export import modeling

_E2E_BASE_TOKENS: tuple[tuple[str, int], ...] = (
    ("<|endoftext|>", 0),
    ("<|im_start|>", 1),
    ("<|im_end|>", 2),
    ("\n", 3),
    ("system", 4),
    ("user", 5),
    ("You", 6),
    ("are", 7),
    ("a", 8),
    ("helpful", 9),
    ("assistant", 10),
    ("that", 11),
    ("generates", 12),
    ("high-quality", 13),
    ("images", 14),
    ("based", 15),
    ("on", 16),
    ("instructions.", 17),
    ("robot", 18),
    ("painting", 19),
    ("canvas", 20),
    ("cat", 21),
)

_E2E_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "\n",
)


def _init_small_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
  """Initializes a deterministic small-magnitude float32 state_dict."""
  sd: dict[str, torch.Tensor] = {}
  for key, val in module.state_dict().items():
    if key.endswith("norm.weight") or (
        "norm" in key and key.endswith(".weight")
    ):
      sd[key] = torch.ones_like(val, dtype=torch.float32)
    elif key.endswith(".bias"):
      sd[key] = torch.zeros_like(val, dtype=torch.float32)
    else:
      sd[key] = torch.randn_like(val, dtype=torch.float32) * 0.02
  return sd


def write_minimal_tokenizer_files(
    tok_dir: str,
    *,
    vocab_size: int = 64,
) -> None:
  """Writes minimal HuggingFace WordLevel tokenizer files into `tok_dir`."""
  os.makedirs(tok_dir, exist_ok=True)
  with open(
      os.path.join(tok_dir, "tokenizer_config.json"), "w", encoding="utf-8"
  ) as f:
    json.dump({"tokenizer_class": "PreTrainedTokenizerFast"}, f)
  omni_testing.write_tiny_wordlevel_tokenizer(
      tok_dir,
      vocab_size=vocab_size,
      base_tokens=dict(_E2E_BASE_TOKENS),
      special_tokens=_E2E_SPECIAL_TOKENS,
      unk_token="<|endoftext|>",
  )


def write_compact_checkpoint_configs(
    model_dir: str,
    *,
    tokenizer_layout: str = "processor",
    write_weights: bool = False,
    deterministic_e2e: bool = False,
) -> None:
  """Writes a compact OmniGen2 checkpoint directory with configs and weights."""
  mllm_dir = os.path.join(model_dir, "mllm")
  dit_dir = os.path.join(model_dir, "transformer")
  vae_dir = os.path.join(model_dir, "vae")
  sched_dir = os.path.join(model_dir, "scheduler")
  for subdir in (mllm_dir, dit_dir, vae_dir, sched_dir):
    os.makedirs(subdir, exist_ok=True)

  if tokenizer_layout == "processor":
    write_minimal_tokenizer_files(os.path.join(model_dir, "processor"))
  elif tokenizer_layout == "tokenizer":
    write_minimal_tokenizer_files(os.path.join(model_dir, "tokenizer"))
  elif tokenizer_layout == "root":
    write_minimal_tokenizer_files(model_dir)
  else:
    raise ValueError(f"Unsupported tokenizer_layout: {tokenizer_layout}")

  with open(
      os.path.join(model_dir, "model_index.json"), "w", encoding="utf-8"
  ) as f:
    json.dump({"_class_name": "OmniGen2Pipeline"}, f)
  with open(os.path.join(mllm_dir, "config.json"), "w", encoding="utf-8") as f:
    json.dump(
        {
            "model_type": "qwen2_5_vl",
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
        },
        f,
    )
  with open(os.path.join(dit_dir, "config.json"), "w", encoding="utf-8") as f:
    json.dump(
        {
            "_class_name": "OmniGen2Transformer2DModel",
            "patch_size": 2,
            "in_channels": 16,
            "out_channels": None,
            "hidden_size": 48,
            "num_layers": 6,
            "num_refiner_layers": 1,
            "num_attention_heads": 3,
            "num_kv_heads": 1,
            "multiple_of": 16,
            "norm_eps": 1e-5,
            "axes_dim_rope": [4, 6, 6],
            "axes_lens": [64, 64, 64],
            "text_feat_dim": 32,
            "timestep_scale": 1000.0,
        },
        f,
    )
  with open(os.path.join(vae_dir, "config.json"), "w", encoding="utf-8") as f:
    json.dump(
        {
            "in_channels": 3,
            "out_channels": 3,
            "down_block_types": [
                "DownEncoderBlock2D",
                "DownEncoderBlock2D",
                "DownEncoderBlock2D",
                "DownEncoderBlock2D",
            ],
            "up_block_types": [
                "UpDecoderBlock2D",
                "UpDecoderBlock2D",
                "UpDecoderBlock2D",
                "UpDecoderBlock2D",
            ],
            "block_out_channels": [8, 8, 8, 8],
            "layers_per_block": 1,
            "latent_channels": 16,
            "norm_num_groups": 4,
            "scaling_factor": 0.3611,
            "shift_factor": 0.1159,
            "use_quant_conv": False,
            "use_post_quant_conv": False,
            "mid_block_add_attention": True,
        },
        f,
    )
  with open(
      os.path.join(sched_dir, "scheduler_config.json"), "w", encoding="utf-8"
  ) as f:
    json.dump(
        {
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "dynamic_time_shift": True,
            "num_train_timesteps": 1000,
        },
        f,
    )

  if not write_weights:
    return

  torch.manual_seed(42 if deterministic_e2e else 0)
  te = modeling.OmniGen2TextEncoder(
      vocab_size=64,
      hidden_size=32,
      intermediate_size=64,
      num_hidden_layers=2,
      num_attention_heads=2,
      num_key_value_heads=1,
  )
  te_sd = (
      _init_small_state_dict(te) if deterministic_e2e else dict(te.state_dict())
  )
  te_sd["visual.blocks.0.attn.proj.weight"] = torch.zeros(4, 4)
  safetensors.torch.save_file(
      te_sd, os.path.join(mllm_dir, "model.safetensors")
  )

  dit = modeling.OmniGen2Transformer2DModel(
      patch_size=2,
      in_channels=16,
      hidden_size=48,
      num_layers=6,
      num_refiner_layers=1,
      num_attention_heads=3,
      num_kv_heads=1,
      multiple_of=16,
      axes_dim_rope=(4, 6, 6),
      axes_lens=(64, 64, 64),
      text_feat_dim=32,
  )
  dit_sd = (
      _init_small_state_dict(dit)
      if deterministic_e2e
      else dict(dit.state_dict())
  )
  safetensors.torch.save_file(
      dit_sd, os.path.join(dit_dir, "diffusion_pytorch_model.safetensors")
  )

  vae = modeling.OmniGen2AutoencoderKL(
      in_channels=3,
      out_channels=3,
      down_block_types=("DownEncoderBlock2D",) * 4,
      up_block_types=("UpDecoderBlock2D",) * 4,
      block_out_channels=(8, 8, 8, 8),
      layers_per_block=1,
      latent_channels=16,
      norm_num_groups=4,
  )
  vae_sd = (
      _init_small_state_dict(vae)
      if deterministic_e2e
      else dict(vae.state_dict())
  )
  safetensors.torch.save_file(
      vae_sd, os.path.join(vae_dir, "diffusion_pytorch_model.safetensors")
  )
