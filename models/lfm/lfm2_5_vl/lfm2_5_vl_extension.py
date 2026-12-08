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

"""Out-of-tree litert-torch `ModelExtension` for the LFM2.5-VL vision tower.

build_lfm2_5_vl.py hands it to the stock HF exporter (`--extension_modules`)
together with the text recipe's lfm2_5_npu_extension.py or
lfm2_5_cpu_extension.py, which handle the `lfm2` text decoder, its metadata
and its template. This one replaces litert-torch's built-in `lfm2_vl`
extension for the SigLIP2 vision encoder and the projector:

  * The encoder ends with the projector's 2x2 merge of neighboring patches,
    so it gives 256 rows of 4 * D values for a 512 x 512 image, and the
    adapter maps 256 rows to 256 tokens. Stock LiteRT-LM copies
    `tokens * encoder_output_dim` values from the encoder to the adapter
    (google-ai-edge/LiteRT-LM#3246); with 1,024 rows of D values out of the
    encoder, the adapter would see the top quarter of the image.
  * Every LayerNorm as plain operators on x - mean(x) over its max |.|, so no
    square leaves the range of 16-bit floats.
  * Power-of-two weight scales, moved into the norm or activation in front,
    that keep the 16-bit sums of the int8 fully connected layers further from
    65,504; the float32 result is the same.
  * The positional embedding resized for 32 x 32 patches ahead of time, and
    attention through `bmm_4d` with the 1 / sqrt(head_dim) in `q_proj`: only
    builtin operators, so the NPU compilers take the whole encoder.
  * `LlmModelType.lfm2` for LiteRT-LM's image preprocessing: one 512 x 512
    tile of 16 x 16 patches, normalized to [-1, 1].
"""

from litert_lm_builder.runtime.proto import llm_model_type_pb2
from litert_lm_builder.runtime.proto import token_pb2
from litert_torch.generative.custom_ops import bmm_4d
from litert_torch.generative.export_hf.core import exportable_module
from litert_torch.generative.export_hf.model_ext import extension
import torch
from torch import nn
from transformers import activations
from transformers.models.siglip2 import modeling_siglip2

IMAGE_SIZE = 512
PATCH_SIZE = 16
GRID = IMAGE_SIZE // PATCH_SIZE  # 32 x 32 patches
MERGE = 2  # the projector's 2 x 2 merge (`downsample_factor`)
IMAGE_TOKENS = (GRID // MERGE) ** 2  # 256

# Weight scales: each layer's weight times the scale, the norm or activation
# in front of it over the scale.
_PATCH_SCALE = 4.0
_ATTN_SCALE = 4.0  # q_proj, k_proj, v_proj
_FC1_SCALE = 32.0
_FC2_SCALE = 32.0
_PROJ_IN_SCALE = 4.0  # projector linear_1, over the encoder's post_layernorm
_PROJ_OUT_SCALE = 8.0  # projector linear_2


class PlainLayerNorm(nn.Module):
  """LayerNorm as plain operators that stay in range in 16-bit floats.

  With d = x - mean(x) and m = max|d|: d / sqrt(mean(d^2) + eps)
  = y / sqrt(mean(y^2) + eps / m^2) for y = d / m, and |y| <= 1.
  """

  def __init__(self, weight: torch.Tensor, bias: torch.Tensor, eps: float):
    super().__init__()
    self.weight = nn.Parameter(weight, requires_grad=False)
    self.bias = nn.Parameter(bias, requires_grad=False)
    self.sqrt_eps = eps**0.5

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    d = x - x.mean(-1, keepdim=True)
    # + 1e-4: a constant row gives 0, not 0 / 0.
    m = d.abs().amax(-1, keepdim=True) + 1e-4
    y = d / m
    eps = (self.sqrt_eps / m).pow(2)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return y * self.weight + self.bias


def _layer_norm(src: nn.LayerNorm, scale: float = 1.0) -> PlainLayerNorm:
  return PlainLayerNorm(
      src.weight.detach().float() / scale,
      src.bias.detach().float() / scale,
      src.eps,
  )


def _linear(
    src: nn.Linear, weight_scale: float = 1.0, bias_scale: float = 1.0
) -> nn.Linear:
  dst = nn.Linear(src.in_features, src.out_features, bias=src.bias is not None)
  dst.weight = nn.Parameter(
      src.weight.detach().float() * weight_scale, requires_grad=False
  )
  if src.bias is not None:
    dst.bias = nn.Parameter(
        src.bias.detach().float() * bias_scale, requires_grad=False
    )
  return dst


class _EncoderLayer(nn.Module):
  """One SigLIP2 encoder layer with the scales above."""

  def __init__(self, src: nn.Module, hidden_act: str):
    super().__init__()
    attn = src.self_attn
    self.heads = attn.num_heads
    self.head_dim = attn.head_dim
    q_scale = self.head_dim**-0.5
    self.layer_norm1 = _layer_norm(src.layer_norm1, _ATTN_SCALE)
    self.q_proj = _linear(attn.q_proj, _ATTN_SCALE * q_scale, q_scale)
    self.k_proj = _linear(attn.k_proj, _ATTN_SCALE)
    self.v_proj = _linear(attn.v_proj, _ATTN_SCALE)
    self.out_proj = _linear(attn.out_proj)
    self.layer_norm2 = _layer_norm(src.layer_norm2, _FC1_SCALE)
    self.fc1 = _linear(src.mlp.fc1, _FC1_SCALE)
    self.act = activations.ACT2FN[hidden_act]
    self.fc2 = _linear(src.mlp.fc2, _FC2_SCALE)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    n = x.shape[1]
    h = self.layer_norm1(x)
    heads = lambda t: t.reshape(1, n, self.heads, self.head_dim)
    q = heads(self.q_proj(h)).permute(0, 2, 1, 3)
    k = heads(self.k_proj(h)).permute(0, 2, 1, 3)
    v = heads(self.v_proj(h)).permute(0, 2, 3, 1)
    probs = bmm_4d.bmm_4d(q, k).softmax(dim=-1)
    out = bmm_4d.bmm_4d(probs, v).permute(0, 2, 1, 3).reshape(1, n, -1)
    x = x + self.out_proj(out)
    h = self.act(self.fc1(self.layer_norm2(x))) * (1.0 / _FC2_SCALE)
    return x + self.fc2(h)


def check_config(config) -> None:
  """Stops on an `lfm2_vl` checkpoint unlike the five LFM2.5-VL ones."""
  v = config.vision_config
  checks = {
      'vision_config.patch_size': (v.patch_size, PATCH_SIZE),
      'vision_config.num_channels': (v.num_channels, 3),
      'vision_config.vision_use_head': (v.vision_use_head, False),
      'downsample_factor': (config.downsample_factor, MERGE),
      'projector_use_layernorm': (config.projector_use_layernorm, False),
  }
  wrong = {k: got for k, (got, want) in checks.items() if got != want}
  if wrong:
    raise ValueError(f'lfm2_5_vl_extension: unsupported config {wrong}')


class VisionEncoder(nn.Module):
  """SigLIP2 at 512 x 512 and the 2x2 merge: [1, 1024, 768] -> [1, 256, 4D]."""

  def __init__(self, model: nn.Module):
    super().__init__()
    config = model.config
    check_config(config)
    tower = model.model.vision_tower
    emb = tower.embeddings
    self.dim = config.vision_config.hidden_size
    self.patch_embedding = _linear(emb.patch_embedding, _PATCH_SCALE)
    side = int(emb.num_patches**0.5)
    table = emb.position_embedding.weight.detach().float()
    self.register_buffer(
        'pos_embed',
        modeling_siglip2.Siglip2VisionEmbeddings.resize_positional_embeddings(
            table.reshape(side, side, -1),
            torch.tensor([[GRID, GRID]]),
            max_length=GRID * GRID,
        ),
    )
    self.layers = nn.ModuleList(
        _EncoderLayer(layer, config.vision_config.hidden_act)
        for layer in tower.encoder.layers
    )
    self.post_layernorm = _layer_norm(tower.post_layernorm, _PROJ_IN_SCALE)

  def forward(self, images: torch.Tensor) -> torch.Tensor:
    h = self.patch_embedding(images * (1.0 / _PATCH_SCALE)) + self.pos_embed
    for layer in self.layers:
      h = layer(h)
    h = self.post_layernorm(h)
    # Lfm2VlMultiModalProjector.pixel_unshuffle on the [1, 32, 32, D] grid.
    h = h.reshape(1, GRID, GRID // MERGE, self.dim * MERGE)
    h = h.permute(0, 2, 1, 3).reshape(
        1, GRID // MERGE, GRID // MERGE, self.dim * MERGE * MERGE
    )
    return h.permute(0, 2, 1, 3).reshape(1, IMAGE_TOKENS, -1)


class VisionAdapter(nn.Module):
  """The projector's two layers on the merged rows: 256 rows -> 256 tokens."""

  def __init__(self, model: nn.Module):
    super().__init__()
    check_config(model.config)
    src = model.model.multi_modal_projector
    self.linear_1 = _linear(src.linear_1, _PROJ_IN_SCALE)
    self.act = activations.ACT2FN[model.config.projector_hidden_act]
    self.linear_2 = _linear(src.linear_2, _PROJ_OUT_SCALE)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.linear_2(self.act(self.linear_1(x)) * (1.0 / _PROJ_OUT_SCALE))


class VisionEncoderExportable(exportable_module.ExportableModuleBase):
  """TF_LITE_VISION_ENCODER: `images` [1, 1024, 768] -> `features`."""

  def __init__(self, model: nn.Module, export_config):
    super().__init__(export_config)
    self.encoder = VisionEncoder(model).eval()

  def forward(self, images):
    return {'features': self.encoder(images)}

  def get_sample_inputs(self, model_config, **kwargs):
    del model_config, kwargs
    patch = 3 * PATCH_SIZE * PATCH_SIZE
    images = torch.zeros(1, GRID * GRID, patch)
    return {f'vision_{patch}': ({'images': images}, {})}


class VisionAdapterExportable(exportable_module.ExportableModuleBase):
  """TF_LITE_VISION_ADAPTER: `soft_tokens` -> `mm_embedding`."""

  def __init__(self, model: nn.Module, export_config, tokenizer):
    super().__init__(export_config)
    del tokenizer
    self.adapter = VisionAdapter(model).eval()

  def forward(self, soft_tokens):
    return {'mm_embedding': self.adapter(soft_tokens)}

  def get_sample_inputs(self, model_config, **kwargs):
    del model_config, kwargs
    rows = torch.zeros(1, IMAGE_TOKENS, self.adapter.linear_1.in_features)
    return {'vision_adapter': ({'soft_tokens': rows}, {})}


@extension.register_model_extension()
class Lfm25VlExtension(extension.ModelExtension):
  """LFM2.5-VL vision encoder and adapter, and LiteRT-LM's image settings."""

  model_types = ('lfm2_vl',)

  def get_vision_exportables(self, model_config, export_config=None):
    del model_config, export_config
    return extension.VisionExportablesSpec(
        encoder_cls=VisionEncoderExportable,
        adapter_cls=VisionAdapterExportable,
        eoi_cls=None,
    )

  def get_llm_model_type_proto(self, model_config, export_config):
    del export_config
    check_config(model_config)
    return llm_model_type_pb2.LlmModelType(
        lfm2=llm_model_type_pb2.Lfm2(
            start_of_image_token=token_pb2.TokenUnion(
                token_str='<|image_start|>'
            ),
            end_of_image_token=token_pb2.TokenUnion(token_str='<|image_end|>'),
            patch_width=PATCH_SIZE,
            patch_height=PATCH_SIZE,
            max_num_patches=GRID * GRID,
            pooling_kernel_size=MERGE,
            image_tensor_height=IMAGE_SIZE,
            image_tensor_width=IMAGE_SIZE,
            normalization_mean=[0.5, 0.5, 0.5],
            normalization_std=[0.5, 0.5, 0.5],
            normalization_rescale_factor=1.0 / 255.0,
        )
    )
