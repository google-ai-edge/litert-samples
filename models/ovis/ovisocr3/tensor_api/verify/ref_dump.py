# Copyright 2026 Google LLC.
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

"""Generate OCR inputs and float32 Transformer references on CPU."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


def fixtures(out):
    for name, size, font, lines in [
        ("page", (768, 512), 34, [
            "The library opens at nine.",
            "Return books at the front desk.",
            "Please keep the reading room quiet.",
            "New maps are on the top shelf.",
            "Thank you for visiting."]),
        ("receipt", (512, 640), 32, [
            "Market", "Apples           3.50", "Bread            2.00",
            "Milk             4.25", "Total            9.75"]),
        ("resized", (1000, 700), 46, [
            "River Street Library", "Open Monday to Friday",
            "Books are due in two weeks.", "Please return them upstairs."]),
        ("large", (2400, 1800), 120, [
            "City Park", "Open every day", "Sunrise to sunset",
            "Please stay on the paths."]),
    ]:
        image = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(image)
        face = ImageFont.truetype("DejaVuSansMono.ttf", font)
        for i, line in enumerate(lines):
            draw.text((size[0] // 14, (i + 1) * size[1] // 7), line,
                      fill="black", font=face)
        image.save(out / (name + (".jpg" if name == "large" else ".png")))


@torch.inference_mode()
def main(model_dir, out):
    out.mkdir(exist_ok=True, parents=True)
    fixtures(out)
    proc = AutoProcessor.from_pretrained(model_dir)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32).eval()
    vision = model.model.visual
    print("vision rope", vision.rotary_emb.config.rope_parameters,
          "rescale", proc.image_processor.rescale_factor)
    prompt = (model_dir / "prompts/plain_ocr.txt").read_text()
    chat = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"},
                                     {"type": "text", "text": prompt}]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print("chat", repr(chat))
    for name in ("page", "receipt", "resized"):
        dest = out / name
        dest.mkdir(exist_ok=True)

        def save(key, val):
            print(key, tuple(val.shape))
            np.save(dest / key, val.detach().cpu().numpy())

        inputs = proc(images=Image.open(out / (name + ".png")),
                      text=chat, return_tensors="pt")
        for key, val in inputs.items():
            save(key, val)
        positions, delta = model.model.get_rope_index(**inputs)
        save("position_ids", positions)
        save("rope_deltas", delta)
        ids = inputs.input_ids[0]
        pads = (ids == model.config.image_token_id).nonzero().flatten()
        print("pads", pads[0].item(), "..", pads[-1].item(), "count", len(pads),
              "delta", delta.item(), "prefix", ids[:pads[0]].tolist(),
              "suffix", ids[pads[-1]+1:].tolist())
        assert torch.equal(inputs.mm_token_type_ids[0].bool(),
                           ids == model.config.image_token_id)
        hooks = [
            vision.blocks[0].register_forward_pre_hook(
                lambda m, args: save("position_add", args[0])),
            vision.blocks[0].register_forward_hook(
                lambda m, args, y: save("block0", y)),
            vision.merger.register_forward_hook(
                lambda m, args, y: save("vision", y)),
        ]
        logits = model(**inputs, logits_to_keep=1).logits[0, -1]
        save("logits", logits)
        for hook in hooks:
            hook.remove()
        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=128)
        continuation = tokens[0, len(ids):]
        save("generated", continuation)
        text = proc.decode(continuation, skip_special_tokens=True)
        print(name, logits.argmax().item(), repr(text))
        (dest / "text.txt").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.model_dir, args.out)
