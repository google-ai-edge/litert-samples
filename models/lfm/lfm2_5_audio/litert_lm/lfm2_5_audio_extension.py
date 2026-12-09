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

"""Out-of-tree litert-torch `ModelExtension` for LFM2.5-Audio.

build_lfm2_5_audio.py hands it to the stock HF exporter (`--extension_modules`)
together with the text recipe's lfm2_5_npu_extension.py or
lfm2_5_cpu_extension.py, which handle the `lfm2` text decoder, its stop ids
and its template (run with ../../lfm2_5 on PYTHONPATH). litert-torch has no
LFM2.5-Audio model; this extension adds it for text out:

  * `match_checkpoint`, `load_config`, `get_hf_model_cls`: the checkpoint's
    config.json has no `model_type`. Its `lfm` block becomes the `lfm2` text
    config, so the stock resolver also composes the text recipe's extension.
  * `get_export_defaults`: the text recipe's defaults for the target with the
    multimodal task (the exporter asks only this extension, the one it found
    for the checkpoint).
  * `patch_context`: litert-torch's built-in `lfm2` class patches while the
    model is built; the exporter enters them by the config's model type, here
    `lfm2_audio`.
  * The audio encoder for raw 16 kHz PCM, [1, 2048, 160] (20.48 s) to
    [1, 256, 512]: NeMo's log-mel front end in the graph (pre-emphasis 0.97,
    a 400-sample Hann window in a 512-point DFT as matmuls, 128 Slaney mel
    bins, per-feature normalization over the clip's rows), 8x subsampling and
    the 17-layer FastConformer, with BatchNorm folded into the depthwise
    convolution, LayerNorm as plain operators and attention through `bmm_4d`.
    Only builtin operators, and no constant below 2^-14, the smallest normal
    16-bit float.
  * The adapter (LayerNorm, linear, GELU, linear), [1, 256, 512] to
    [1, 256, 2048].
  * `get_llm_model_type_proto`: `GenericModel` with the audio fields, so
    LiteRT-LM hands the encoder rows of 160 PCM samples and puts its vectors at
    `<|audio|>`.
  * `build_llm_metadata`: the text recipe's template with an audio part of a
    message rendered as `<|audio|>`.
"""

from collections.abc import Mapping
import copy
import dataclasses
import json
import math
import os
from typing import Any

from litert_lm_builder.runtime.proto import llm_model_type_pb2
from litert_torch.generative.custom_ops import bmm_4d
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.model_ext import extension
from litert_torch.generative.export_hf.model_ext.lfm2 import patch as lfm2_patch
import lfm2_5_npu_extension
import numpy as np
from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F
import transformers
from transformers import audio_utils
from transformers import modeling_outputs

SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP = 160
NUM_MEL_BINS = 128
PREEMPH = 0.97
WINDOW_ROWS = 2048  # 20.48 s of 160-sample rows -> 256 audio tokens
FP16_MIN_NORMAL = 2.0**-14
# NeMo adds 2^-24 to the mel power before the log. The low-amplitude branch
# below works on values 128 times larger, where that guard is (128 * 2^-12)^2.
LOG_GUARD_LO = 2.0**-5
BESSEL_SCALE = 16.0
BESSEL_SCALED_EPS = 1.6e-4  # 16 * NeMo's 1e-5, so no constant is below 2^-14
MASK_NEG = -10000.0

# LFM2.5-Audio ends a text reply with <|im_end|> (7) or <|text_end|> (130).
STOP_IDS = [7, 130]
AUDIO_TOKEN = '<|audio|>'

# The checkpoint's encoder settings the classes below implement.
_ENCODER_SETTINGS = {
    'subsampling': 'dw_striding',
    'subsampling_factor': 8,
    'self_attention_model': 'rel_pos',
    'xscaling': False,
    'causal_downsampling': False,
    'att_context_size': [-1, -1],
    'conv_norm_type': 'batch_norm',
    'untie_biases': True,
}
_IMAGE_ITEM = '{%- elif item is mapping and item["type"] == "image" -%}'
_AUDIO_ITEM = (
    '{%- elif item is mapping and item["type"] == "audio" -%}'
    '{%- set _ns.result = _ns.result + "' + AUDIO_TOKEN + '" -%}'
)


def audio_template(template: str) -> str:
  """The text recipe's template, with an audio part rendered as <|audio|>."""
  out = lfm2_5_npu_extension.history_stable_template(template)
  if out.count(_IMAGE_ITEM) != 1:
    raise ValueError(
        'lfm2_5_audio_extension: the text recipe no longer adds its'
        ' parse_content macro to this template'
    )
  return out.replace(_IMAGE_ITEM, _AUDIO_ITEM + _IMAGE_ITEM)


def _safetensors(model_dir: str, prefixes: tuple[str, ...]):
  """float32 tensors of model*.safetensors whose names start with a prefix."""
  out = {}
  for name in sorted(os.listdir(model_dir)):
    if not (name.startswith('model') and name.endswith('.safetensors')):
      continue
    with safe_open(os.path.join(model_dir, name), framework='pt') as f:
      for key in f.keys():
        if key.startswith(prefixes):
          out[key] = f.get_tensor(key).to(torch.float32)
  return out


@dataclasses.dataclass
class ConformerConfig:
  """The FastConformer sizes of the checkpoint's `encoder` block."""

  feat_in: int = NUM_MEL_BINS
  n_layers: int = 17
  d_model: int = 512
  subsampling_conv_channels: int = 256
  ff_expansion_factor: int = 4
  n_heads: int = 8
  conv_kernel_size: int = 9

  @classmethod
  def from_checkpoint(cls, encoder: Mapping[str, Any]) -> 'ConformerConfig':
    wrong = {k: encoder.get(k) for k, v in _ENCODER_SETTINGS.items()
             if encoder.get(k) != v}
    if wrong:
      raise ValueError(f'lfm2_5_audio_extension: encoder settings {wrong},'
                       f' expected {_ENCODER_SETTINGS}')
    return cls(**{f.name: encoder[f.name] for f in dataclasses.fields(cls)})


class PlainLayerNorm(nn.Module):
  """LayerNorm as plain operators that stay in range in 16-bit floats.

  With d = x - mean(x) and m = max|d|: d / sqrt(mean(d^2) + eps)
  = y / sqrt(mean(y^2) + eps / m^2) for y = d / m, and |y| <= 1.
  """

  def __init__(self, dim: int, eps: float = 1e-5):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.ones(dim))
    self.bias = nn.Parameter(torch.zeros(dim))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    centered = x - x.mean(dim=-1, keepdim=True)
    # + 1e-4: a constant row gives 0, not 0 / 0.
    s = centered.abs().amax(dim=-1, keepdim=True) + 1e-4
    y = centered / s
    eps_term = (math.sqrt(self.eps) / s).pow(2)
    normed = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + eps_term)
    return normed * self.weight + self.bias


def _clamp_sym_relu(x: torch.Tensor, limit: float) -> torch.Tensor:
  """x clamped to [-limit, limit] with RELU only."""
  return F.relu(x + limit) - F.relu(x - limit) - limit


class NemoLogMel(nn.Module):
  """NeMo's normalized log-mel of PCM rows: [1, T, 160] -> [1, 128, T], [1, T].

  Rows after the clip's last row with a non-zero sample are padding: the
  second output marks the clip's rows, and the normalization runs over them
  only. Each frame is scaled by its largest sample before the DFT and the log
  adds 2 log(scale) back, so no power leaves the range of 16-bit floats. Quiet
  frames go through a second branch 128 times larger (clamped), blended in
  below a mel power of 2^-7.
  """

  def __init__(self, rows: int = WINDOW_ROWS):
    super().__init__()
    self.rows = rows
    pad = (N_FFT - WIN_LENGTH) // 2
    n = (torch.arange(WIN_LENGTH, dtype=torch.float64) + pad).reshape(-1, 1)
    k = torch.arange(N_FFT // 2 + 1, dtype=torch.float64).reshape(1, -1)
    angle = 2.0 * math.pi * torch.remainder(n * k, N_FFT) / N_FFT
    window = torch.hann_window(
        WIN_LENGTH, periodic=False, dtype=torch.float64).reshape(-1, 1)
    # The DFT over 2 and the mel filters times 4 keep the power the same. |X|
    # is at most half the window's sum (99.75), so the power stays under
    # 10,000, while small bins stay above 2^-14: with the DFT over 16, those
    # that fell below gave most of Tensor G6's log-mel error.
    self.register_buffer(
        'dft_cos', (0.5 * window * torch.cos(angle)).float(),
        persistent=False)
    self.register_buffer(
        'dft_sin', (-0.5 * window * torch.sin(angle)).float(),
        persistent=False)
    mel = audio_utils.mel_filter_bank(
        num_frequency_bins=N_FFT // 2 + 1,
        num_mel_filters=NUM_MEL_BINS,
        min_frequency=0.0,
        max_frequency=SAMPLE_RATE / 2,
        sampling_rate=SAMPLE_RATE,
        norm='slaney',
        mel_scale='slaney',
    )
    self.register_buffer(
        'mel_filters_hi', torch.from_numpy((mel * 4.0).astype(np.float32)),
        persistent=False)
    # The quiet-frame branch's filters: its re and im are the DFT over 16,
    # clamped, times 128.
    self.register_buffer(
        'mel_filters', torch.from_numpy((mel * 256.0).astype(np.float32)),
        persistent=False)
    # Row i is valid when any row j >= i has a sample: one matmul with an
    # upper triangle, not a running max along the rows.
    self.register_buffer(
        'suffix_triu', torch.triu(torch.ones(rows, rows)), persistent=False)
    first_col = torch.zeros(rows, 1)
    first_col[0, 0] = 1.0
    self.register_buffer('first_col', first_col, persistent=False)

  def valid_rows(self, rows2d: torch.Tensor) -> torch.Tensor:
    """[T, 160] -> [1, T] of 1.0 up to the last row with a sample, else 0.0."""
    one = torch.ones((), dtype=rows2d.dtype)
    rmax = torch.amax(torch.abs(rows2d), dim=1, keepdim=True)
    # Any sample of 16-bit PCM is at least 2^-15: 2^16 times it reaches 1.
    nonzero = torch.minimum(torch.minimum(rmax * 256.0, one) * 256.0, one)
    valid = torch.maximum(
        torch.minimum(torch.matmul(self.suffix_triu, nonzero), one),
        self.first_col)
    return valid.reshape(1, self.rows)

  def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    z = audio.dtype
    rows = self.rows
    rows2d = audio.reshape(rows, HOP)
    v1 = self.valid_rows(rows2d)
    # Pre-emphasis x[n] - 0.97 x[n - 1] across row boundaries.
    prev_last = torch.cat(
        [torch.zeros(1, 1, dtype=z), rows2d[:-1, HOP - 1:HOP]], dim=0)
    prev = torch.cat([prev_last, rows2d[:, :HOP - 1]], dim=1)
    pre = (rows2d - PREEMPH * prev) * v1.reshape(rows, 1)
    # Centered frames of 400 samples at a hop of 160: 200 zeros before
    # pre[0, 0], which sits at blocks[2, 0] (40 + 160).
    blocks = torch.cat(
        [torch.zeros(2, HOP, dtype=z), pre, torch.zeros(1, HOP, dtype=z)],
        dim=0)
    frames = torch.cat(
        [
            blocks[0:rows, 120:160],
            blocks[1:rows + 1, 0:160],
            blocks[2:rows + 2, 0:160],
            blocks[3:rows + 3, 0:40],
        ],
        dim=1,
    )
    floor = torch.tensor(FP16_MIN_NORMAL, dtype=z)
    m = torch.maximum(torch.amax(torch.abs(frames), dim=1, keepdim=True), floor)
    xs = frames / m
    re = torch.matmul(xs, self.dft_cos)
    im = torch.matmul(xs, self.dft_sin)
    mel_hi = torch.matmul(re * re + im * im, self.mel_filters_hi)
    re_lo = _clamp_sym_relu(re, 0.25) * 16.0
    im_lo = _clamp_sym_relu(im, 0.25) * 16.0
    mel_lo = torch.matmul(re_lo * re_lo + im_lo * im_lo, self.mel_filters)
    g_lo = torch.minimum(LOG_GUARD_LO / m, torch.tensor(128.0, dtype=z))
    g_hi = g_lo * (1.0 / 128.0)
    log_hi = torch.log(torch.maximum(mel_hi + g_hi * g_hi, floor))
    log_lo = (torch.log(torch.maximum(mel_lo + g_lo * g_lo, floor))
              - math.log(16384.0))
    mel_cap = torch.minimum(mel_hi, torch.tensor(0.0078125, dtype=z))
    u = (mel_cap - FP16_MIN_NORMAL) * 8192.0
    alpha = F.relu(u) - F.relu(u - 1.0)
    log_mel = alpha * log_hi + (1.0 - alpha) * log_lo + 2.0 * torch.log(m)
    log_mel = log_mel.transpose(0, 1).unsqueeze(0)  # [1, 128, rows]

    # Per-feature mean and unbiased std over the valid rows, with MEAN and
    # RSQRT only.
    f_rows = float(rows)
    v_mask = v1.unsqueeze(1)
    count = torch.maximum(v_mask.mean(dim=-1, keepdim=True) * f_rows,
                          torch.tensor(2.0, dtype=z))
    mean = (log_mel * v_mask).mean(dim=-1, keepdim=True) * (f_rows / count)
    diff = (log_mel - mean) * v_mask
    s = torch.maximum(diff.abs().amax(dim=-1, keepdim=True),
                      torch.tensor(1e-4, dtype=z))
    # Squares of diff / s (at most 1), the 1 / (count - 1) after the mean:
    # scaled by it first, most squares fell below 2^-14, and on Tensor G6 in
    # 16-bit floats the std came out far too small.
    var = torch.maximum(
        (diff / s).pow(2).mean(dim=-1, keepdim=True) * (f_rows / (count - 1.0)),
        floor)
    std = s * (var * torch.rsqrt(var))
    norm_mel = ((BESSEL_SCALE * diff)
                / (BESSEL_SCALE * std + BESSEL_SCALED_EPS)) * v_mask
    return norm_mel, v1


class ConvSubsampling(nn.Module):
  """NeMo's `dw_striding` 8x subsampling, padding rows zeroed at each step."""

  def __init__(self, cfg: ConformerConfig, rows: int):
    super().__init__()
    self.rows = rows
    c = cfg.subsampling_conv_channels
    self.conv0 = nn.Conv2d(1, c, kernel_size=3, stride=2, padding=1)
    self.conv2 = nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1, groups=c)
    self.conv3 = nn.Conv2d(c, c, kernel_size=1)
    self.conv5 = nn.Conv2d(c, c, kernel_size=3, stride=2, padding=1, groups=c)
    self.conv6 = nn.Conv2d(c, c, kernel_size=1)
    self.out = nn.Linear(c * (cfg.feat_in // 8), cfg.d_model)

  def forward(self, mel_t: torch.Tensor, v1: torch.Tensor):
    t = self.rows

    def every(n):
      return v1.reshape(1, t // n, n, 1)[:, :, 0:1, :].reshape(1, 1, t // n, 1)

    x = mel_t.unsqueeze(1) * v1.reshape(1, 1, t, 1)
    x = F.relu(self.conv0(x)) * every(2)
    x = F.relu(self.conv3(self.conv2(x))) * every(4)
    x = F.relu(self.conv6(self.conv5(x))) * every(8)
    b, c, t_sub, f = x.shape
    x = x.transpose(1, 2).reshape(b, t_sub, c * f)
    return self.out(x), every(8).reshape(1, t // 8)


class RelPosAttention(nn.Module):
  """NeMo's relative-position attention with `bmm_4d` and an additive mask."""

  def __init__(self, n_head: int, d_model: int):
    super().__init__()
    self.h = n_head
    self.d_k = d_model // n_head
    self.scale = self.d_k**-0.5
    self.linear_q = nn.Linear(d_model, d_model)
    self.linear_k = nn.Linear(d_model, d_model)
    self.linear_v = nn.Linear(d_model, d_model)
    self.linear_out = nn.Linear(d_model, d_model)
    self.linear_pos = nn.Linear(d_model, d_model, bias=False)
    self.pos_bias_u = nn.Parameter(torch.zeros(self.h, self.d_k))
    self.pos_bias_v = nn.Parameter(torch.zeros(self.h, self.d_k))

  @staticmethod
  def _rel_shift(x: torch.Tensor) -> torch.Tensor:
    b, h, qlen, pos_len = x.shape
    x = F.pad(x, (1, 0)).reshape(b, h, pos_len + 1, qlen)
    return x[:, :, 1:, :].reshape(b, h, qlen, pos_len)

  def forward(self, x, pos_emb, att_bias, q_valid):
    t = x.shape[1]
    p_len = pos_emb.shape[1]
    q = self.linear_q(x).reshape(1, t, self.h, self.d_k)
    k = self.linear_k(x).reshape(1, t, self.h, self.d_k).transpose(1, 2)
    v = self.linear_v(x).reshape(1, t, self.h, self.d_k).permute(0, 2, 3, 1)
    p = self.linear_pos(pos_emb).reshape(1, p_len, self.h, self.d_k)
    p = p.transpose(1, 2)
    matrix_ac = bmm_4d.bmm_4d((q + self.pos_bias_u).transpose(1, 2), k)
    matrix_bd = bmm_4d.bmm_4d((q + self.pos_bias_v).transpose(1, 2), p)
    matrix_bd = self._rel_shift(matrix_bd)[:, :, :, :t]
    scores = (matrix_ac + matrix_bd) * self.scale + att_bias
    attn = torch.softmax(scores, dim=-1) * q_valid
    out = bmm_4d.bmm_4d(attn, v).transpose(1, 2).reshape(1, t, self.h * self.d_k)
    return self.linear_out(out)


class ConformerConv(nn.Module):
  """Conformer convolution with its BatchNorm folded into `dw`."""

  def __init__(self, d_model: int, kernel_size: int):
    super().__init__()
    self.pw1 = nn.Linear(d_model, 2 * d_model)
    self.dw = nn.Conv1d(d_model, d_model, kernel_size=kernel_size,
                        padding=(kernel_size - 1) // 2, groups=d_model)
    self.pw2 = nn.Linear(d_model, d_model)

  def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    a, b = self.pw1(x).chunk(2, dim=-1)
    gated = (a * torch.sigmoid(b)) * valid
    y = self.dw(gated.transpose(1, 2)).transpose(1, 2)
    return self.pw2(F.silu(y))


class ConformerFFN(nn.Module):
  """linear2(silu(linear1(x))), linear2's weight times `_FFN_OUT_SCALE`."""

  def __init__(self, d_model: int, d_ff: int):
    super().__init__()
    self.linear1 = nn.Linear(d_model, d_ff)
    self.linear2 = nn.Linear(d_ff, d_model)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.linear2(F.silu(self.linear1(x)) * (1.0 / _FFN_OUT_SCALE))


class ConformerLayer(nn.Module):

  def __init__(self, cfg: ConformerConfig):
    super().__init__()
    d, d_ff = cfg.d_model, cfg.d_model * cfg.ff_expansion_factor
    self.norm_feed_forward1 = PlainLayerNorm(d)
    self.feed_forward1 = ConformerFFN(d, d_ff)
    self.norm_self_att = PlainLayerNorm(d)
    self.self_attn = RelPosAttention(cfg.n_heads, d)
    self.norm_conv = PlainLayerNorm(d)
    self.conv = ConformerConv(d, cfg.conv_kernel_size)
    self.norm_feed_forward2 = PlainLayerNorm(d)
    self.feed_forward2 = ConformerFFN(d, d_ff)
    self.norm_out = PlainLayerNorm(d)

  def forward(self, x, pos_emb, valid, att_bias, q_valid):
    x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
    x = x + self.self_attn(self.norm_self_att(x), pos_emb, att_bias, q_valid)
    x = x + self.conv(self.norm_conv(x), valid)
    x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
    return self.norm_out(x)


def _rel_pos_emb(t: int, d_model: int) -> torch.Tensor:
  """NeMo's relative positional encoding for positions t - 1 down to 1 - t."""
  positions = torch.arange(t - 1, -t, -1, dtype=torch.float32).unsqueeze(1)
  div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                       * -(math.log(10000.0) / d_model))
  pe = torch.zeros(2 * t - 1, d_model)
  pe[:, 0::2] = torch.sin(positions * div_term)
  pe[:, 1::2] = torch.cos(positions * div_term)
  return pe.unsqueeze(0)


class AudioEncoder(nn.Module):
  """PCM rows [1, 2048, 160] -> features [1, 256, 512]."""

  def __init__(self, cfg: ConformerConfig, rows: int = WINDOW_ROWS):
    super().__init__()
    self.cfg = cfg
    self.rows = rows
    self.t_sub = rows // 8
    self.logmel = NemoLogMel(rows)
    self.pre_encode = ConvSubsampling(cfg, rows)
    self.register_buffer('pos_emb', _rel_pos_emb(self.t_sub, cfg.d_model),
                         persistent=False)
    self.layers = nn.ModuleList(
        ConformerLayer(cfg) for _ in range(cfg.n_layers))

  def forward(self, audio: torch.Tensor) -> torch.Tensor:
    norm_mel, v1 = self.logmel(audio)
    x, v8 = self.pre_encode(norm_mel.transpose(1, 2), v1)
    att_bias = (1.0 - v8.reshape(1, 1, 1, self.t_sub)) * MASK_NEG
    q_valid = v8.reshape(1, 1, self.t_sub, 1)
    for layer in self.layers:
      x = layer(x, self.pos_emb, v8.unsqueeze(-1), att_bias, q_valid)
    return x


class AudioAdapter(nn.Module):
  """The checkpoint's `audio_adapter`: [1, 256, 512] -> [1, 256, 2048]."""

  def __init__(self, in_dim: int, out_dim: int):
    super().__init__()
    self.layer_norm = nn.LayerNorm(in_dim)
    self.linear_1 = nn.Linear(in_dim, out_dim)
    self.linear_2 = nn.Linear(out_dim, out_dim)

  def forward(self, features: torch.Tensor) -> torch.Tensor:
    return self.linear_2(F.gelu(self.linear_1(self.layer_norm(features))))


# The NPU sums an int8 fully connected layer in 16-bit floats before its
# per-row scale. Powers of two moved between a layer and the RELU or
# activation in front keep the float32 result the same: conv6 over 16 and
# pre_encode.out times 16, each FFN's linear2 times 4 and its input over 4.
_SUB_OUT_SCALE = 16.0
_FFN_OUT_SCALE = 4.0


def load_encoder_weights(encoder: AudioEncoder, sd: Mapping[str, torch.Tensor]):
  """The checkpoint's `conformer.*` weights, BatchNorm folded, scales above."""
  mapped = {}
  for src, dst in ((0, 'conv0'), (2, 'conv2'), (3, 'conv3'), (5, 'conv5'),
                   (6, 'conv6')):
    scale = _SUB_OUT_SCALE if dst == 'conv6' else 1.0
    for kind in ('weight', 'bias'):
      mapped[f'pre_encode.{dst}.{kind}'] = (
          sd[f'conformer.pre_encode.conv.{src}.{kind}'] / scale)
  mapped['pre_encode.out.weight'] = (
      sd['conformer.pre_encode.out.weight'] * _SUB_OUT_SCALE)
  mapped['pre_encode.out.bias'] = sd['conformer.pre_encode.out.bias']

  for i in range(encoder.cfg.n_layers):
    src, dst = f'conformer.layers.{i}.', f'layers.{i}.'
    for norm in ('norm_feed_forward1', 'norm_self_att', 'norm_conv',
                 'norm_feed_forward2', 'norm_out'):
      for kind in ('weight', 'bias'):
        mapped[f'{dst}{norm}.{kind}'] = sd[f'{src}{norm}.{kind}']
    for ffn in ('feed_forward1', 'feed_forward2'):
      for kind in ('weight', 'bias'):
        mapped[f'{dst}{ffn}.linear1.{kind}'] = sd[f'{src}{ffn}.linear1.{kind}']
      mapped[f'{dst}{ffn}.linear2.weight'] = (
          sd[f'{src}{ffn}.linear2.weight'] * _FFN_OUT_SCALE)
      mapped[f'{dst}{ffn}.linear2.bias'] = sd[f'{src}{ffn}.linear2.bias']
    for name in ('linear_q', 'linear_k', 'linear_v', 'linear_out'):
      for kind in ('weight', 'bias'):
        mapped[f'{dst}self_attn.{name}.{kind}'] = (
            sd[f'{src}self_attn.{name}.{kind}'])
    for name in ('linear_pos.weight', 'pos_bias_u', 'pos_bias_v'):
      mapped[f'{dst}self_attn.{name}'] = sd[f'{src}self_attn.{name}']
    for name, src_name in (('pw1', 'pointwise_conv1'),
                           ('pw2', 'pointwise_conv2')):
      mapped[f'{dst}conv.{name}.weight'] = (
          sd[f'{src}conv.{src_name}.weight'].squeeze(-1))
      mapped[f'{dst}conv.{name}.bias'] = sd[f'{src}conv.{src_name}.bias']
    bn = f'{src}conv.batch_norm.'
    bn_scale = sd[bn + 'weight'] * torch.rsqrt(sd[bn + 'running_var'] + 1e-5)
    mapped[f'{dst}conv.dw.weight'] = (
        sd[f'{src}conv.depthwise_conv.weight'] * bn_scale.reshape(-1, 1, 1))
    mapped[f'{dst}conv.dw.bias'] = (
        (sd[f'{src}conv.depthwise_conv.bias'] - sd[bn + 'running_mean'])
        * bn_scale + sd[bn + 'bias'])
  encoder.load_state_dict(mapped, strict=True)
  return encoder.eval()


def load_adapter_weights(adapter: AudioAdapter,
                         sd: Mapping[str, torch.Tensor]):
  """The checkpoint's `audio_adapter.model.{0,1,3}`."""
  adapter.load_state_dict({
      'layer_norm.weight': sd['audio_adapter.model.0.weight'],
      'layer_norm.bias': sd['audio_adapter.model.0.bias'],
      'linear_1.weight': sd['audio_adapter.model.1.weight'],
      'linear_1.bias': sd['audio_adapter.model.1.bias'],
      'linear_2.weight': sd['audio_adapter.model.3.weight'],
      'linear_2.bias': sd['audio_adapter.model.3.bias'],
  }, strict=True)
  return adapter.eval()


def load_lfm2_audio_config(model_path: str) -> transformers.PretrainedConfig:
  """config.json as a `lfm2_audio` config with an `lfm2` text config."""
  with open(os.path.join(model_path, 'config.json'), encoding='utf-8') as f:
    raw = json.load(f)
  text = dict(raw['lfm'])
  text['eos_token_id'] = list(STOP_IDS)
  text_config = transformers.Lfm2Config(**text)
  config = transformers.PretrainedConfig(
      model_type='lfm2_audio', bos_token_id=text_config.bos_token_id,
      eos_token_id=list(STOP_IDS), pad_token_id=text_config.pad_token_id)
  config.text_config = text_config
  config.encoder_config = dict(raw['encoder'])
  return config


class _InnerModel(nn.Module):
  """`.model` with the attribute names of transformers' multimodal models."""

  def __init__(self, config, language_model, audio_encoder, audio_adapter):
    super().__init__()
    self.config = config
    self.language_model = language_model
    self.audio_encoder = audio_encoder
    self.audio_adapter = audio_adapter


class Lfm2AudioModel(nn.Module):
  """The LFM2 decoder with the audio encoder and adapter, for text out."""

  def __init__(self, config: transformers.PretrainedConfig):
    super().__init__()
    self.config = config
    text_config = copy.deepcopy(config.text_config)
    language_model = transformers.Lfm2Model(text_config)
    enc_cfg = ConformerConfig.from_checkpoint(config.encoder_config)
    hidden = text_config.hidden_size
    self.model = _InnerModel(config, language_model, AudioEncoder(enc_cfg),
                             AudioAdapter(enc_cfg.d_model, hidden))
    self.lm_head = nn.Linear(hidden, text_config.vocab_size, bias=False)
    self.generation_config = transformers.GenerationConfig(
        bos_token_id=text_config.bos_token_id, eos_token_id=list(STOP_IDS),
        do_sample=False)

  @property
  def device(self) -> torch.device:
    return next(self.parameters()).device

  def get_input_embeddings(self) -> nn.Module:
    return self.model.language_model.embed_tokens

  def get_output_embeddings(self) -> nn.Module:
    return self.lm_head

  def set_attn_implementation(self, attn_impl: str) -> None:
    for cfg in (self.config, self.config.text_config,
                self.model.language_model.config):
      cfg._attn_implementation = attn_impl  # pylint: disable=protected-access

  def forward(self, input_ids=None, attention_mask=None, position_ids=None,
              past_key_values=None, inputs_embeds=None, use_cache=None,
              logits_to_keep=0, **kwargs):
    out = self.model.language_model(
        input_ids=input_ids, attention_mask=attention_mask,
        position_ids=position_ids, past_key_values=past_key_values,
        inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
    keep = (slice(-logits_to_keep, None) if isinstance(logits_to_keep, int)
            and logits_to_keep > 0 else slice(None))
    return modeling_outputs.CausalLMOutputWithPast(
        logits=self.lm_head(out.last_hidden_state[:, keep, :]),
        past_key_values=out.past_key_values)

  @classmethod
  def from_pretrained(cls, model_path, config=None, torch_dtype=torch.float32,
                      **kwargs):
    del kwargs
    model = cls(config or load_lfm2_audio_config(model_path))
    text = {k[len('lfm.'):]: v
            for k, v in _safetensors(model_path, ('lfm.',)).items()}
    lm_head = text.pop('lm_head.weight', text['embed_tokens.weight'])
    model.model.language_model.load_state_dict(text, strict=True)
    with torch.no_grad():
      model.lm_head.weight.copy_(lm_head)
    audio = _safetensors(model_path, ('conformer.', 'audio_adapter.'))
    load_encoder_weights(model.model.audio_encoder, audio)
    load_adapter_weights(model.model.audio_adapter, audio)
    return model.to(torch_dtype).eval()


class AudioEncoderExportable(exportable_module.ExportableModuleBase):
  """TF_LITE_AUDIO_ENCODER_HW: `audio` [1, 2048, 160] -> `features`."""

  def __init__(self, model: Lfm2AudioModel, export_config):
    super().__init__(export_config)
    self.encoder = model.model.audio_encoder

  def forward(self, audio):
    return {'features': self.encoder(audio)}

  def get_sample_inputs(self, model_config, **kwargs):
    del model_config, kwargs
    return {'encode': ({'audio': torch.zeros(1, self.encoder.rows, HOP)}, {})}


class AudioAdapterExportable(exportable_module.ExportableModuleBase):
  """TF_LITE_AUDIO_ADAPTER: `features` -> `projected_features`."""

  def __init__(self, model: Lfm2AudioModel, export_config, tokenizer):
    super().__init__(export_config)
    del tokenizer
    self.adapter = model.model.audio_adapter
    encoder = model.model.audio_encoder
    self.shape = (1, encoder.t_sub, encoder.cfg.d_model)

  def forward(self, features):
    return {'projected_features': self.adapter(features)}

  def get_sample_inputs(self, model_config, **kwargs):
    del model_config, kwargs
    return {'audio_adapter': ({'features': torch.zeros(self.shape)}, {})}


@extension.register_model_extension()
class Lfm25AudioExtension(extension.ModelExtension):
  """LFM2.5-Audio: the model, its audio sections and LiteRT-LM's audio input."""

  model_types = ('lfm2_audio',)

  @classmethod
  def match_checkpoint(cls, model_path, task=None, config_dict=None):
    del model_path, task
    archs = (config_dict or {}).get('architectures') or ()
    return 'Lfm2AudioForConditionalGeneration' in archs

  def load_config(self, model_path, export_config, trust_remote_code=False):
    del export_config, trust_remote_code
    return load_lfm2_audio_config(model_path)

  def get_hf_model_cls(self, task, model_config, export_config):
    del task, model_config, export_config
    return Lfm2AudioModel

  def get_export_defaults(self, config_dict, task=None, target='cpu_gpu'):
    text_ext = extension.get_model_extension('lfm2')
    defaults = text_ext.get_export_defaults(config_dict, task, target)
    return defaults._replace(task=extension.ExportTask.MULTIMODAL_LM)

  def patch_context(self):
    return lfm2_patch.lfm2_litert_patch()

  def get_audio_exportables(self, model_config, export_config=None):
    del model_config, export_config
    return extension.AudioExportablesSpec(
        encoder_cls=AudioEncoderExportable,
        adapter_cls=AudioAdapterExportable,
        eoa_cls=None,
    )

  def get_llm_model_type_proto(self, model_config, export_config):
    del model_config
    if not export_config.export_audio_encoder:
      return llm_model_type_pb2.LlmModelType(
          generic_model=llm_model_type_pb2.GenericModel())
    return llm_model_type_pb2.LlmModelType(
        generic_model=llm_model_type_pb2.GenericModel(
            audio_enabled=True,
            delimiter_regex=r'(<\|audio\|>)',
            audio_token_regex=r'<\|audio\|>',
            skip_mel_spectrogram_extraction=True,
            audio_sample_rate_hz=SAMPLE_RATE,
            audio_num_channels=1,
            audio_frame_length=HOP,
            audio_hop_length=HOP,
            audio_input_scale=1.0,
            add_audio_end=False,
        ))

  def build_llm_metadata(self, source_model_artifacts, export_config,
                         exported_model_artifacts, llm_metadata):
    del source_model_artifacts, export_config, exported_model_artifacts
    llm_metadata.jinja_prompt_template = audio_template(
        llm_metadata.jinja_prompt_template)
    return llm_metadata
