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

"""Out-of-tree litert-torch `ModelExtension` for LFM3-VL-2B on Google Tensor G6.

build_lfm3_vl_2b_g6.py hands it to the stock HF exporter together with the
LFM3-1.7B G6 recipe's `lfm3_g6_extension.py`, which patches the LFM3 text
decoder for the split cache (the exporter composes the extension of the
checkpoint's `lfm3_vl` with the one of its `text_config`'s `lfm3`). Both are
imported by module name, with ../converted and
../../lfm3_1_7b/google_tensor_g6 on PYTHONPATH.

It subclasses the CPU/GPU recipe's `Lfm3VlExtension`
(../converted/lfm3_vl_extension.py) and keeps its adapter and its metadata
hook (image parts of the template as `<image_soft_token>`, no sampler), while
switching the model type from `fast_vlm` to `generic_model` (one 512 x 512
image on `<image_soft_token>`) so LiteRT-LM's `GenericDataProcessor` enables
XML `tool_call_config` function calling alongside vision. It changes the vision
encoder only, in place after that recipe builds it, for `SocModel.TENSOR_G6`
AOT compilation:

  * the input step as 2 * images - 1, which equals that recipe's
    (floor(images * 255 + 0.5) - 127.5) / 127.5 on the runtime's u8 / 255 up
    to float rounding, without `FLOOR`, which the TPU does not take;
  * every RMSNorm as the G6 decoder recipe's `PlainRMSNorm` on x / max|x|
    (no `odml.rms_norm` composite, no 16-bit float underflow on the squares
    of small activations);
  * each MLP's `w3` weight over 8 and `w2` weight times 8 (exact in float32):
    the TPU sums an int8 fully connected layer in 16-bit floats before its
    per-row scale, and `w2` is where the encoder's sums come closest to
    65,504;
  * attention through `bmm_4d` and `rotate_half` as the G6 decoder recipe's
    signed-permutation matmul (builtin `BATCH_MATMUL`, no half-width slices).
"""

import functools

import torch

import lfm3_g6_extension as g6
import lfm3_vl_extension as vl
from litert_lm_builder.runtime.proto import llm_model_type_pb2
from litert_torch.generative.custom_ops import bmm_4d as bmm_lib
from litert_torch.generative.export_hf.model_ext import extension

_W2_SCALE = 8.0
IMAGE_TOKEN_REGEX = r'<image_soft_token>'
DELIMITER_REGEX = r'(<image_soft_token>)'


def _attention_forward(self, x):
  """`_Attention.forward` of ../converted with `bmm_4d` and a matmul rotate."""
  n, hd = self.n, self.head_dim

  def rope(t):
    return t * self.cos + g6.rotate_half_by_matmul(t) * self.sin

  q = rope(self.q_layernorm(self.q_proj(x).reshape(1, n, self.heads, hd)))
  k = rope(self.k_layernorm(self.k_proj(x).reshape(1, n, self.kv_heads, hd)))
  v = self.v_proj(x).reshape(1, n, self.kv_heads, hd)
  q = q.permute(0, 2, 1, 3).reshape(1, self.kv_heads, self.group * n, hd)
  # bmm_4d(a, b) is a @ b^T: keys as [1, kv_heads, n, hd], values transposed.
  scores = bmm_lib.bmm_4d(q, k.permute(0, 2, 1, 3)).softmax(dim=-1)
  o = bmm_lib.bmm_4d(scores, v.permute(0, 2, 3, 1))
  o = o.reshape(1, self.heads, n, hd)
  return self.out_proj(o.permute(0, 2, 1, 3).reshape(1, n, self.heads * hd))


def _encoder_forward(self, images):
  """`VisionEncoder.forward` of ../converted with a linear input step."""
  x = (images * 2.0 - 1.0).permute(0, 3, 1, 2)
  x = self.patch_conv(x).permute(0, 2, 3, 1)
  x = self.embedding_norm(x.reshape(1, self.grid * self.grid, self.dim))
  for layer in self.layers:
    x = layer(x)
  return x


def patch_vision_encoder(encoder):
  """Applies the changes above to a ../converted `VisionEncoder`, in place."""
  for parent in list(encoder.modules()):
    for name, child in list(parent.named_children()):
      if isinstance(child, vl._RMSNorm):  # pylint: disable=protected-access
        setattr(parent, name, g6.PlainRMSNorm(child.weight, child.eps))
  for module in encoder.modules():
    if isinstance(module, vl._MLP):  # pylint: disable=protected-access
      with torch.no_grad():
        module.w3.weight.div_(_W2_SCALE)
        module.w2.weight.mul_(_W2_SCALE)
    elif isinstance(module, vl._Attention):  # pylint: disable=protected-access
      module.forward = functools.partial(_attention_forward, module)
  encoder.forward = functools.partial(_encoder_forward, encoder)
  return encoder


class Lfm3VlG6VisionEncoderExportable(vl.Lfm3VlVisionEncoderExportable):
  """The CPU/GPU recipe's vision encoder with the changes above."""

  def __init__(self, model, export_config):
    super().__init__(model, export_config)
    patch_vision_encoder(self.encoder)


@extension.register_model_extension()
class Lfm3VlG6Extension(vl.Lfm3VlExtension):
  """LFM3-VL: the CPU/GPU recipe's extension with the G6 vision encoder."""

  def get_vision_exportables(self, model_config, export_config=None):
    del model_config, export_config
    return extension.VisionExportablesSpec(
        encoder_cls=Lfm3VlG6VisionEncoderExportable,
        adapter_cls=vl.Lfm3VlVisionAdapterExportable,
        eoi_cls=None,
    )

  def get_llm_model_type_proto(self, model_config, export_config):
    del model_config, export_config
    return llm_model_type_pb2.LlmModelType(
        generic_model=llm_model_type_pb2.GenericModel(
            image_enabled=True,
            delimiter_regex=DELIMITER_REGEX,
            image_token_regex=IMAGE_TOKEN_REGEX,
            image_tensor_height=vl.IMAGE_SIZE,
            image_tensor_width=vl.IMAGE_SIZE,
            add_image_end=False,
        )
    )
