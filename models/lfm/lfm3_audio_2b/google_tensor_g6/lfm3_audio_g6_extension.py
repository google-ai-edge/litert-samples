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

"""Out-of-tree litert-torch `ModelExtension` for LFM3-Audio-2B on Google Tensor G6.

build_lfm3_audio_2b_g6.py hands it to the stock HF exporter together with the
LFM3-1.7B G6 recipe's `lfm3_g6_extension.py`, which patches the LFM3 text
decoder for the split cache (the exporter composes the extension of the
checkpoint's `lfm3_audio` with the one of its `text_config`'s `lfm3`). Both are
imported by module name, with ../converted and
../../lfm3_1_7b/google_tensor_g6 on PYTHONPATH.

It subclasses the CPU/GPU recipe's `Lfm3AudioExtension`
(../converted/lfm3_audio_extension.py) and keeps its model type (raw 16 kHz
PCM in, `<|audio|>` in the prompt) and its template check. It changes:

  * `get_export_defaults`: the G6 decoder's, which the exporter would not
    find (the checkpoint's config.json names the decoder's config `lfm`);
  * the decoder: the stock split-cache prefill and decode, which
    `lfm3_g6_extension.py` patches, in place of that recipe's decoder with a
    second `hidden` output for speech out;
  * the audio section, split as LiteRT-LM's NPU executor runs it: the encoder
    (PCM rows [1, 3000, 160] to features [1, 375, 768]), compiled for the TPU,
    and the checkpoint's projector as the adapter ([1, 375, 768] to
    [1, 375, 2048]), run on the CPU. Neither has that recipe's `mask` output:
    LiteRT-LM counts one audio token per 8 rows of the clip;
  * the encoder, in place after that recipe builds it, for `SocModel.TENSOR_G6`
    AOT compilation:
    - each frame's validity from float operators only (no `NOT_EQUAL`, no
      `CAST`), and the mel power floored at 1e-12 before the log, which the
      final floor of -12 makes exact (no log of 0);
    - every RMSNorm as the G6 decoder recipe's `PlainRMSNorm` on x / max|x|
      (no `odml.rms_norm` composite);
    - attention through `bmm_4d` and `rotate_half` as the G6 decoder recipe's
      signed-permutation matmul (builtin `BATCH_MATMUL`, no half-width slices).
"""

import functools

import torch

import lfm3_audio_extension as audio_ext
import lfm3_g6_extension as g6
from litert_torch.generative.custom_ops import bmm_4d as bmm_lib
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.model_ext import extension

_MEL_FLOOR = 1e-12  # log10 of it is the feature extractor's floor of -12.


def frame_validity(pcm, rows, first):
  """`frame_validity` of ../converted from float operators only.

  A sample of 16-bit PCM is 0 or at least 2^-15 in magnitude, so
  min(min(|x| * 256, 1) * 256, 1) is exactly 0 or 1.
  """
  z = pcm.dtype
  one = torch.ones((), dtype=z)
  peak = torch.amax(torch.abs(pcm).reshape(1, rows, 2, audio_ext.HOP // 2),
                    dim=3, keepdim=True)
  halves = torch.minimum(torch.minimum(peak * 256.0, one) * 256.0, one)
  block = torch.amax(halves, dim=2, keepdim=True)
  suffix = block
  shift = 1
  while shift < rows:  # suffix[j] = max(block[j:])
    suffix = torch.maximum(
        suffix,
        torch.cat([suffix[:, shift:], torch.zeros(1, shift, 1, 1, dtype=z)],
                  dim=1))
    shift *= 2
  nxt = torch.cat([halves[:, 1:, 1:2, :], torch.zeros(1, 1, 1, 1, dtype=z)],
                  dim=1)
  nxt2 = torch.cat([suffix[:, 2:], torch.zeros(1, 2, 1, 1, dtype=z)], dim=1)
  return torch.maximum(torch.maximum(nxt, nxt2), first)


def _log_mel_forward(self, pcm):
  """`LogMel.forward` of ../converted with the two changes above."""
  rows = self.rows
  blocks = torch.cat([pcm.reshape(rows, audio_ext.HOP),
                      torch.zeros(2, audio_ext.HOP, dtype=pcm.dtype)], dim=0)
  tail = audio_ext.N_FFT - 2 * audio_ext.HOP
  frames = torch.cat([blocks[0:rows], blocks[1:rows + 1],
                      blocks[2:rows + 2, 0:tail]], dim=1)
  m = torch.clamp(torch.amax(torch.abs(frames), dim=1, keepdim=True),
                  min=audio_ext.PCM_STEP)
  xs = frames / m
  re = torch.matmul(xs, self.dft_cos)
  im = torch.matmul(xs, self.dft_sin)
  mel = torch.matmul(re * re + im * im, self.mel_filters)
  log_mel = (torch.log10(torch.clamp(mel, min=_MEL_FLOOR))
             + 2.0 * torch.log10(m))
  log_mel = torch.clamp(log_mel, min=audio_ext.LOG_FLOOR)
  log_mel = (log_mel + audio_ext.NORM_OFFSET) / audio_ext.NORM_DIVISOR
  return (log_mel.transpose(0, 1).unsqueeze(0),
          frame_validity(pcm, rows, self.first))


def _attention_forward(self, x, cos, sin, mask):
  """`EncoderAttention.forward` of ../converted with `bmm_4d` and a matmul
  rotate."""
  n = x.shape[1]

  def rope(t):
    return t * cos + g6.rotate_half_by_matmul(t) * sin

  q = self.q_layernorm(self.q_proj(x).reshape(1, n, self.nh, self.hd))
  k = self.k_layernorm(self.k_proj(x).reshape(1, n, self.nkv, self.hd))
  q, k = rope(q.transpose(1, 2)), rope(k.transpose(1, 2))
  v = self.v_proj(x).reshape(1, n, self.nkv, self.hd)
  # Query head j * rep + r reads kv head j.
  q = q.reshape(1, self.nkv, self.nh // self.nkv * n, self.hd)
  # bmm_4d(a, b) is a @ b^T: keys as they are, values transposed.
  scores = bmm_lib.bmm_4d(q, k) * (self.hd ** -0.5) + mask
  o = bmm_lib.bmm_4d(torch.softmax(scores, dim=-1), v.permute(0, 2, 3, 1))
  o = o.reshape(1, self.nh, n, self.hd)
  return self.out_proj(o.transpose(1, 2).reshape(1, n, self.nh * self.hd))


def _encoder_forward(self, pcm):
  """`AudioSection.forward` of ../converted up to the encoder's output."""
  mel, v1 = self.logmel(pcm)
  h, _ = self.downsample(mel, v1)
  return self.lfm(h, v1[:, 0:1])


def patch_audio_section(section):
  """Applies the changes above to a ../converted `AudioSection`, in place."""
  for parent in list(section.modules()):
    for name, child in list(parent.named_children()):
      if isinstance(child, audio_ext.RMSNorm):
        setattr(parent, name, g6.PlainRMSNorm(child.weight, child.eps))
  for module in section.modules():
    if isinstance(module, audio_ext.EncoderAttention):
      module.forward = functools.partial(_attention_forward, module)
  section.logmel.forward = functools.partial(_log_mel_forward, section.logmel)
  section.forward = functools.partial(_encoder_forward, section)
  del section.projector  # The adapter.
  return section


class Lfm3AudioG6EncoderExportable(audio_ext.Lfm3AudioEncoderExportable):
  """TF_LITE_AUDIO_ENCODER_HW: `audio` [1, 3000, 160] -> `features`."""

  def __init__(self, model, export_config):
    super().__init__(model, export_config)
    patch_audio_section(self.section)

  def forward(self, audio):
    return {'features': self.section(audio)}


class Lfm3AudioG6AdapterExportable(exportable_module.ExportableModuleBase):
  """TF_LITE_AUDIO_ADAPTER: the checkpoint's projector on `features`."""

  def __init__(self, model, export_config, tokenizer):
    super().__init__(export_config)
    del tokenizer
    self.projector = model.model.audio_projector
    self.shape = (1, audio_ext.WINDOW_ROWS // 8,
                  model.config.audio_encoder_config.hidden_size)

  def forward(self, features):
    return {'projected_features': self.projector(features)}

  def get_sample_inputs(self, model_config, **kwargs):
    del model_config, kwargs
    return {'audio_adapter': ({'features': torch.zeros(self.shape)}, {})}


@extension.register_model_extension()
class Lfm3AudioG6Extension(audio_ext.Lfm3AudioExtension):
  """LFM3-Audio: the CPU/GPU recipe's extension with the G6 audio section."""

  def get_export_defaults(self, config_dict, task=None, target='cpu_gpu'):
    # config.json names the decoder's config `lfm`, not `text_config`, so the
    # exporter asks no `lfm3` extension for defaults: these are the G6
    # decoder's (the Jinja template, the NPU executor's handwritten parts).
    return g6.Lfm3G6Extension().get_export_defaults(config_dict, task, target)

  def get_prefill_decode_exportables(self, model_config, export_config):
    # The stock split-cache exportables; lfm3_g6_extension.py stops any other
    # export.
    del model_config, export_config
    return None

  def get_audio_exportables(self, model_config, export_config=None):
    del model_config, export_config
    return extension.AudioExportablesSpec(
        encoder_cls=Lfm3AudioG6EncoderExportable,
        adapter_cls=Lfm3AudioG6AdapterExportable,
        eoa_cls=None,
    )
