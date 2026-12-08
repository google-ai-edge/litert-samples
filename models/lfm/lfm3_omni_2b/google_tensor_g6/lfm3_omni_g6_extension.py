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

"""Out-of-tree litert-torch `ModelExtension` for LFM3-Omni-2B on Google Tensor G6.

LFM3-Omni-2B is LFM3-VL-2B's vision tower and LFM3-Audio-2B's speech encoder
on one LFM3 decoder, with the same weight names. build_lfm3_omni_2b_g6.py
hands this file to the stock HF exporter together with the LFM3-1.7B G6
recipe's `lfm3_g6_extension.py`, which patches the LFM3 text decoder for the
split cache (the exporter composes the extension of the checkpoint's
`lfm3_omni` with the one of its `text_config`'s `lfm3`). It adds no TPU change
of its own and takes, imported by module name:

  * from the LFM3-VL-2B G6 recipe (`lfm3_vl_g6_extension.py`, subclassed):
    the vision encoder for the TPU, the CPU/GPU recipe's adapter, and its
    metadata hook (image parts of the template as `<image_soft_token>`, no
    sampler);
  * from the LFM3-Audio-2B G6 recipe (`lfm3_audio_g6_extension.py`): the
    audio encoder for the TPU and the checkpoint's projector as the adapter.

Its one hook of its own is the model type: `GenericModel` with LFM3-Audio's
audio fields and one 512 x 512 image, as `fast_vlm` has no audio. The
template renders an audio part as `<|vision_start|><|audio|><|vision_end|>`;
LiteRT-LM splits the prompt on `<|audio|>` and the two markers stay text.
Speech out (the depth decoder and the codec) is not part of the bundle.
"""

import lfm3_audio_g6_extension as audio_g6
import lfm3_vl_extension as vl
import lfm3_vl_g6_extension as vl_g6
from litert_lm_builder.runtime.proto import llm_model_type_pb2
from litert_torch.generative.export_hf.model_ext import extension

IMAGE_TOKEN_REGEX = r'<image_soft_token>'
DELIMITER_REGEX = r'(<image_soft_token>|<\|audio\|>)'


@extension.register_model_extension()
class Lfm3OmniG6Extension(vl_g6.Lfm3VlG6Extension):
  """LFM3-Omni: the G6 vision and audio recipes' encoders on one decoder."""

  model_types = ('lfm3_omni',)

  def get_audio_exportables(self, model_config, export_config=None):
    del model_config, export_config
    return extension.AudioExportablesSpec(
        encoder_cls=audio_g6.Lfm3AudioG6EncoderExportable,
        adapter_cls=audio_g6.Lfm3AudioG6AdapterExportable,
        eoa_cls=None,
    )

  def get_llm_model_type_proto(self, model_config, export_config):
    model_type = audio_g6.Lfm3AudioG6Extension().get_llm_model_type_proto(
        model_config, export_config)
    model_type.generic_model.MergeFrom(llm_model_type_pb2.GenericModel(
        image_enabled=True, delimiter_regex=DELIMITER_REGEX,
        image_token_regex=IMAGE_TOKEN_REGEX,
        image_tensor_height=vl.IMAGE_SIZE, image_tensor_width=vl.IMAGE_SIZE,
        add_image_end=False))
    return model_type
