# LFM3-Omni-2B for the Google Tensor G6 NPU

Scripts that build [LiquidAI/LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) (revision `8a1db8d1`) into one `.litertlm` bundle for the NPU of Google Tensor G6 (`SocModel.TENSOR_G6`), run by [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)'s NPU executor, with text, one image and speech in and text out. LFM3-Omni-2B is LFM3-VL-2B's vision tower and LFM3-Audio-2B's speech encoder on one LFM3 decoder, so these scripts put together three Tensor G6 recipes and add no change of their own for the TPU:

- the text decoder, its export settings and its compile come from the LFM3-1.7B recipe, [`../../lfm3_1_7b/google_tensor_g6/`](../../lfm3_1_7b/google_tensor_g6/): int8 weights, prefill calls of 128 tokens, a 2,048-token cache with ring caches of 256 in the sliding-window layers, compiled with 16-bit float activations;
- the vision encoder and adapter come from the LFM3-VL-2B recipe, [`../../lfm3_vl_2b/google_tensor_g6/`](../../lfm3_vl_2b/google_tensor_g6/): one 512 x 512 image of 256 tokens, an encoder with int8 weights compiled with bfloat16 activations, the adapter on the CPU with 16-bit float weights;
- the audio encoder and adapter come from the LFM3-Audio-2B recipe, [`../../lfm3_audio_2b/google_tensor_g6/`](../../lfm3_audio_2b/google_tensor_g6/): raw 16 kHz PCM in windows of 3,000 rows of 160 samples (30 s), one audio token per 8 rows, an encoder with float32 weights compiled with bfloat16 activations, the projector on the CPU with 16-bit float weights;
- this folder gives the bundle a model type with both inputs ([below](#what-the-extension-does)) and checks it with images, a clip and both in one prompt.

Speech out (the checkpoint's depth decoder and codec) is not part of the bundle.

The recipe is scripts only: no compiled model and no file of the Tensor SDK. You compile with your own Tensor SDK access and check your bundle against the CPU ([below](#check-a-bundle-on-a-compatible-tensor-g6-device)).

## Before you start

Everything the [LFM3-1.7B Tensor G6 recipe](../../lfm3_1_7b/google_tensor_g6/README.md#before-you-start) lists: the Tensor SDK for the compile stage, the Gemma terms for its option file, and litert-torch with [#1505](https://github.com/google-ai-edge/litert-torch/pull/1505) and [#1510](https://github.com/google-ai-edge/litert-torch/pull/1510), which the decoder needs.

## Environment

The [LFM3-1.7B Tensor G6 recipe's environment](../../lfm3_1_7b/google_tensor_g6/README.md#environment), and the packages the LFM3-VL-2B and LFM3-Audio-2B recipes add:

```bash
uv pip install torchvision==0.29.2 pillow==13.0.0 pyarrow==26.0.1 soundfile==0.14.0
```

## Build

Run from this folder, with the three recipes and the two CPU/GPU recipes they import on the path: their scripts and extensions are imported by name.

```bash
export PYTHONPATH=$PWD/../../lfm3_1_7b/google_tensor_g6:$PWD/../../lfm3_vl_2b/google_tensor_g6:$PWD/../../lfm3_vl_2b/converted:$PWD/../../lfm3_audio_2b/google_tensor_g6:$PWD/../../lfm3_audio_2b/converted
python lfm3_omni_g6_extension_test.py                                           # 8 tests, CPU, no weights
python build_lfm3_omni_2b_g6.py download export embedder --work out_omni_g6
<Tensor SDK environment>/bin/python build_lfm3_omni_2b_g6.py compile --work out_omni_g6
python build_lfm3_omni_2b_g6.py bundle --work out_omni_g6                       # out_omni_g6/LFM3-Omni-2B_Google_Tensor_G6.litertlm
python verify_lfm3_omni_2b_g6.py reference --work out_omni_g6                   # out_omni_g6/reference.json
python verify_lfm3_omni_2b_g6.py parity --work out_omni_g6                      # out_omni_g6/pytorch_vs_tflite_parity.json
```

| Stage | What it does | Writes |
|---|---|---|
| `download` | The checkpoint's 21 files that the export reads, the image processor's and feature extractor's code included, and the LFM3-1.7B recipe's option file | `out_omni_g6/LFM3-Omni-2B/`, `out_omni_g6/Gemma3-1B-IT_Google_Tensor_G6.pb` |
| `export` | litert-torch's stock exporter with the LFM3-1.7B recipe's `lfm3_g6_extension.py` and its flags, `lfm3_omni_g6_extension.py`, `--task=multimodal_lm --vision_encoder_quantization_recipe=weight_only_wi8_afp32` and the checkpoint's `tokenizer.json`, with `PYTHONHASHSEED=0`. It answers yes to transformers' questions whether to run the image processor's and the feature extractor's code, which the exporter loads without `trust_remote_code` | `out_omni_g6/export/` |
| `embedder` | The LFM3-1.7B recipe's embedder stage; the two float adapters with their fully connected weights cast to 16-bit floats by `../../lfm3_vl_2b/converted/recipe_vision.json` and `../../lfm3_audio_2b/converted/recipe_audio.json` | `out_omni_g6/export/embedder_direct.tflite`, `out_omni_g6/export/vision_adapter_fp16.tflite`, `out_omni_g6/export/audio_adapter_fp16.tflite` |
| `compile` | The decoder as the LFM3-1.7B recipe compiles it; the vision encoder as the LFM3-VL-2B recipe compiles it (`google_tensor_truncation_type="bfloat16"` and the option file); the float32 audio encoder (`audio_encoder.tflite`) as the LFM3-Audio-2B recipe compiles it (`google_tensor_truncation_type="bfloat16"`, no option file). Stops unless every operator of each goes to the TPU | `out_omni_g6/compiled/`, `out_omni_g6/compiled_vision_encoder/`, `out_omni_g6/compiled_audio_encoder/` |
| `bundle` | litert-lm-builder: the LlmMetadata, ExecutorMetadata, tokenizer, compiled decoder, embedder, compiled vision encoder, 16-bit vision adapter, compiled audio encoder, 16-bit audio adapter and auxiliary model, weights inside the graphs; reads the file back and compares every section with its source | `out_omni_g6/LFM3-Omni-2B_Google_Tensor_G6.litertlm` |

`--model DIR` and `--options FILE` use local copies instead of downloads. The checkpoint's folder must be named `LFM3-Omni-2B`, and the extensions go in by module name, for the reasons the LFM3-1.7B recipe gives.

The exporter also writes an int8 copy of the audio encoder (`audio_encoder_quantized.tflite`) with its default audio recipe; the bundle does not use it.

In this environment, on macOS arm64, the export and embedder stages give these bytes for the files the compile and bundle stages read:

| File | Bytes | sha256 |
|---|---:|---|
| `model_quantized.tflite` | 1,752,704,336 | `45ba18c6db203148584dc7ed5ba9083b1483faf1cbeee39695f1c6e243cb1c92` |
| `vision_encoder_quantized.tflite` | 166,212,960 | `b09c499e0ce29b811374402496037e353033a058a8a4fbe57aa5e9103b2f9d80` |
| `vision_adapter_fp16.tflite` | 50,369,712 | `a6fb7090c67cfe4b64f0f2dde0617eb69dabcbf1fd24f763f09c31f4af9e3971` |
| `audio_encoder.tflite` | 440,892,352 | `16e6de501bee20dbc235c15a673798e25758a2ed3d8ad5ee28e275e6c65aed50` |
| `audio_adapter_fp16.tflite` | 11,559,104 | `581679ea68f1bd717525f274eeed9c4fc881987e3340564b2305c2405cefabb1` |
| `embedder_direct.tflite` | 265,220,136 | `9de9ecb188076884e5aee0e1d25b24778759a41e9fb5439507fa4ac3a11c0531` |
| `auxiliary.tflite` | 115,600 | `e7c085122b6e7e5c8571dd6e2459aba9468ed0d2236ef6e0ce4752aa43fefce5` |
| `executor_metadata.pb` | 2,346 | `3bdeb79e6866d4d67b60fdc2ecf4561f7ad7f6605f20bbff6d1bf1fd4f92ac69` |
| `llm_metadata.pb` | 13,535 | `930a02b96e2a68942b6c7259b891b462c53d9f14569f096ee07ebfdace334d6f` |

Check a bundle by its replies, not by its hash.

## Check a bundle on a compatible Tensor G6 device

As in the [LFM3-1.7B recipe](../../lfm3_1_7b/google_tensor_g6/README.md#check-a-bundle-on-a-compatible-tensor-g6-device), with `--vision_backend=npu --audio_backend=npu`, the test images and the test clip: `reference` writes `out_omni_g6/prompts/<name>.txt` for the LFM3-VL-2B recipe's three images, the LFM3-Audio-2B recipe's transcription and question, one prompt with the bars image and the clip, and the LFM3-1.7B recipe's two prompts, with `[image:test_images/<file>]` and `[audio:test_audio/<file>]` in front of the request.

```bash
adb shell mkdir -p /data/local/tmp/lfm3_omni
adb push litert_lm_advanced_main libLiteRtDispatch_GoogleTensor.so \
    out_omni_g6/LFM3-Omni-2B_Google_Tensor_G6.litertlm \
    out_omni_g6/prompts out_omni_g6/test_images out_omni_g6/test_audio /data/local/tmp/lfm3_omni/
mkdir -p replies
for p in vl_quadrants_2x2 vl_grid_4x4 vl_bars_rgb audio_transcribe audio_question omni_bars_and_clip arithmetic passage; do
  adb shell "cd /data/local/tmp/lfm3_omni && LD_LIBRARY_PATH=. ./litert_lm_advanced_main --backend=npu \
      --vision_backend=npu --audio_backend=npu --model_path=LFM3-Omni-2B_Google_Tensor_G6.litertlm \
      --litert_dispatch_lib_dir=. --input_prompt_file=prompts/$p.txt --max_output_tokens=256" > replies/$p.txt
done
python verify_lfm3_omni_2b_g6.py compare --work out_omni_g6 --replies replies
```

`compare` is the LFM3-1.7B recipe's: it takes out the line the Pixel's `libedgetpu_litert.so` prints to stdout ahead of each reply, on a difference it prints both texts there and how far apart the CPU's two best tokens were at that step, and a missing reply counts as a difference. On a Pixel 11 Pro, seven of the eight replies equal the CPU's; the passage reply differs at a step where the CPU's two best tokens are 0.01 apart ([Checked](#checked)).

`reference` runs each prompt through the uncompiled export on the CPU as the LFM3-1.7B recipe's reference does. An image goes through `vision_encoder_quantized.tflite` and `vision_adapter_fp16.tflite` on `float(u8) / 255`, the clip through `audio_encoder.tflite`, the float32 graph the compile stage reads, and `audio_adapter_fp16.tflite` in one window of 3,000 rows, as LiteRT-LM hands them over; their rows take the place of the positions that `<image_soft_token>` and `<|audio|>` stand for, in prompt order. `parity` decodes the image, audio and combined prompts and the arithmetic prompt greedily with the float32 checkpoint in PyTorch, its own image processor and feature extractor in front, and compares the first 32 tokens with `reference.json`.

## What the extension does

`lfm3_omni_g6_extension.py` subclasses the LFM3-VL-2B G6 recipe's `Lfm3VlG6Extension` for `lfm3_omni` and keeps its vision encoder, its adapter and its `build_llm_metadata` (image parts of the template as `<image_soft_token>`, no sampler). It adds:

| Change | Why |
|---|---|
| The LFM3-Audio-2B G6 recipe's audio encoder and adapter | The checkpoint's speech encoder and projector carry the same weight names as LFM3-Audio-2B's |
| `GenericModel` with LFM3-Audio-2B's audio fields and a 512 x 512 image, split on `<image_soft_token>` and `<|audio|>` | `fast_vlm`, the LFM3-VL-2B recipe's model type, has no audio. The template renders an audio part as `<|vision_start|><|audio|><|vision_end|>`; the two markers around `<|audio|>` stay text, as the checkpoint's processor keeps them |

The decoder's changes are the LFM3-1.7B recipe's ([what it changes](../../lfm3_1_7b/google_tensor_g6/README.md#what-the-extension-changes-and-why)); its `lfm3_g6_extension.py` patches the Omni model's language model and leaves both encoders as they are.

## Limits

- Text out only.
- One image per prompt, stretched by LiteRT-LM to 512 x 512 (256 tokens), as in the LFM3-VL-2B recipe; one window of the audio encoder is 30 s, and the check uses one clip whose length is a multiple of 1,280 samples, as in the LFM3-Audio-2B recipe.
- The LFM3-1.7B recipe's limits: 2,048 tokens in all, images and audio included; greedy decoding only; single turns in the check; Tensor G6 only.

## Checked

- `lfm3_omni_g6_extension_test.py`: 8 of 8 on macOS arm64 (both encoders and adapters against transformers' tower, encoder and projectors, fed by the checkpoint's image processor and feature extractor, within 1.94e-7 on outputs up to 0.36 for the image's 256 tokens and within 5.96e-8 on outputs up to 0.29 for a 2.37 s clip's 30 tokens; the G6 decoder extension composed, patching the Omni model's language model and leaving both encoders unchanged). In the same environment `../../lfm3_1_7b/google_tensor_g6/lfm3_g6_extension_test.py` passes 21 of 21, `../../lfm3_vl_2b/google_tensor_g6/lfm3_vl_g6_extension_test.py` 8 of 8 and `../../lfm3_audio_2b/google_tensor_g6/lfm3_audio_g6_extension_test.py` 9 of 9.
- On macOS arm64 in the environment above:
  - The download, export and embedder stages give the nine hashes above.
  - `reference`: all eight prompts end with a stop id. The quadrants get "Red, green, blue, yellow", the 4 x 4 grid its four corner colors, the bars "Red", the transcription "Near the fire and the ornaments Fred brought home from India on the mantelboard.", the question "India", the image and the clip together "Red, India", the arithmetic prompt "2 + 2 = 4", and the passage its founder, year, mayor and breakwater year. The passage reply has two steps where the CPU's two best tokens are under 0.3 apart (the closest 0.01); in the other replies they are at least 0.43 apart.
  - `parity`: the greedy tokens of the float32 checkpoint equal `reference.json` up to the stop id for the three images, the two audio prompts, the combined prompt and the arithmetic prompt (7 of 7). The checkpoint's feature extractor gives the clip 70 audio tokens, the count the reference and LiteRT-LM use.
- On Linux x86_64, from that export: the compile stage puts every operator on the TPU in one partition per signature (the decoder's 3,676 in `prefill_128` and 2,460 in `decode`, the vision encoder's 1,010, the audio encoder's 1,285 in `encode`), and each signature of the three compiled graphs is one `DISPATCH_OP`; the bundle stage reads the ten sections back equal to their sources.
- That bundle on a Pixel 11 Pro by the steps in [Check a bundle](#check-a-bundle-on-a-compatible-tensor-g6-device), with stock LiteRT-LM (main at `aec2e807`, built for `android_arm64`) and LiteRT 2.4.0's `libLiteRtDispatch_GoogleTensor.so`: `compare` finds 7 of 8 replies equal to `reference.json`: the three images, the transcription, the question, the image and the clip together, and the arithmetic prompt. The passage reply differs at step 19, where the CPU's two best tokens are 0.01 apart: the phone writes the founding year without bold; the rest of the reply names the same founder, year, mayor and breakwater year.

## Files

| File | What |
|---|---|
| `lfm3_omni_g6_extension.py` | The out-of-tree `ModelExtension` for `lfm3_omni`: the LFM3-VL-2B G6 recipe's with the LFM3-Audio-2B G6 recipe's audio encoder and adapter and a model type with both |
| `lfm3_omni_g6_extension_test.py` | `ModelExtensionTestMixin` contract tests and three cases on a tiny random LFM3-Omni from the checkpoint's code: both encoders and adapters against transformers' with the checkpoint's image processor and feature extractor, the decoder extension on the Omni model, the model type |
| `build_lfm3_omni_2b_g6.py` | The five stages |
| `verify_lfm3_omni_2b_g6.py` | `reference` (test images, test clip and CPU references), `parity` (the references against the float32 checkpoint) and `compare` (the phone's replies against the references) |
