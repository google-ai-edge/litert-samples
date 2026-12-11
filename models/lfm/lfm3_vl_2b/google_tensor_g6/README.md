# LFM3-VL-2B for the Google Tensor G6 NPU

Scripts that build [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) (revision `2c4698d3`) into one `.litertlm` bundle for the NPU of Google Tensor G6 (`SocModel.TENSOR_G6`), run by [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)'s NPU executor, with text and one image in and text out. They put together two recipes and add only the vision encoder's changes for the TPU:

- the text decoder, its export settings and its compile come from the LFM3-1.7B Tensor G6 recipe, [`../../lfm3_1_7b/google_tensor_g6/`](../../lfm3_1_7b/google_tensor_g6/): int8 weights, prefill calls of 128 tokens, a 2,048-token cache with ring caches of 256 in the 5 sliding-window layers, compiled with 16-bit float activations;
- the vision encoder, the adapter and the template's image part come from the CPU/GPU recipe, [`../converted/`](../converted/): one 512 x 512 image of 256 tokens; the model type is `generic_model` (splitting on `<image_soft_token>`) so LiteRT-LM's `GenericDataProcessor` supports XML `tool_call_config` function calling alongside vision;
- this folder changes that vision encoder so that the TPU compiles it ([below](#what-the-extension-changes-and-why)); it gets int8 weights and is compiled with bfloat16 activations. The adapter runs on the CPU with its weights in 16-bit floats.

The bundle runs on stock LiteRT-LM. LiteRT-LM's vision executor runs the encoder on the image tensor and hands the adapter the encoder's whole output (`EncodeImageTensor` in `runtime/executor/vision_litert_compiled_model_executor.cc`), so the adapter sees all 1,024 patches and gives 256 tokens.

The recipe is scripts only: no compiled model and no file of the Tensor SDK. You compile with your own Tensor SDK access and check your bundle against the CPU ([below](#check-a-bundle-on-a-compatible-tensor-g6-device)).

## Before you start

Everything the [LFM3-1.7B Tensor G6 recipe](../../lfm3_1_7b/google_tensor_g6/README.md#before-you-start) lists: the Tensor SDK for the compile stage, the Gemma terms for its option file, and litert-torch with [#1505](https://github.com/google-ai-edge/litert-torch/pull/1505) and [#1510](https://github.com/google-ai-edge/litert-torch/pull/1510), which the decoder needs. The vision encoder needs neither change.

## Environment

The [LFM3-1.7B Tensor G6 recipe's environment](../../lfm3_1_7b/google_tensor_g6/README.md#environment), and two more packages:

```bash
uv pip install torchvision==0.29.2 pillow==13.0.0
```

The exporter loads the checkpoint's image processor, which needs torchvision; `verify_lfm3_vl_2b_g6.py` draws its test images with Pillow. The export peaked at about 29 GB of memory on macOS arm64.

## Build

Run from this folder, with the two recipes on the path: their scripts and extensions are imported by name.

```bash
export PYTHONPATH=$PWD/../converted:$PWD/../../lfm3_1_7b/google_tensor_g6
python lfm3_vl_g6_extension_test.py                                         # 8 tests, CPU, no weights
python build_lfm3_vl_2b_g6.py download export embedder --work out_vl_g6
<Tensor SDK environment>/bin/python build_lfm3_vl_2b_g6.py compile --work out_vl_g6
python build_lfm3_vl_2b_g6.py bundle --work out_vl_g6                       # out_vl_g6/LFM3-VL-2B_Google_Tensor_G6.litertlm
python verify_lfm3_vl_2b_g6.py reference --work out_vl_g6                   # out_vl_g6/reference.json
python verify_lfm3_vl_2b_g6.py parity --work out_vl_g6                      # out_vl_g6/pytorch_vs_tflite_parity.json
```

| Stage | What it does | Writes |
|---|---|---|
| `download` | The checkpoint's 15 files that the export reads, `processor_config.json` and the image processor's code included, and the LFM3-1.7B recipe's option file | `out_vl_g6/LFM3-VL-2B/`, `out_vl_g6/Gemma3-1B-IT_Google_Tensor_G6.pb` |
| `export` | litert-torch's stock exporter with that recipe's `lfm3_g6_extension.py` and its flags, `lfm3_vl_g6_extension.py`, `--task=image_text_to_text --vision_encoder_quantization_recipe=weight_only_wi8_afp32` and the checkpoint's `tokenizer.json`, with `PYTHONHASHSEED=0`. It answers yes to transformers' question whether to run the image processor's code, which the exporter loads without `trust_remote_code` | `out_vl_g6/export/` |
| `embedder` | That recipe's embedder stage; the float adapter with its two fully connected weights cast to 16-bit floats by `../converted/recipe_vision.json` | `out_vl_g6/export/embedder_direct.tflite`, `out_vl_g6/export/vision_adapter_fp16.tflite` |
| `compile` | The decoder as that recipe compiles it (`google_tensor_truncation_type="half"`); the vision encoder with `aot_compile` for `TENSOR_G6`, `google_tensor_truncation_type="bfloat16"` and the same option file. Stops unless every operator goes to the TPU | `out_vl_g6/compiled/`, `out_vl_g6/compiled_vision_encoder/` |
| `bundle` | litert-lm-builder: the LlmMetadata, ExecutorMetadata, tokenizer, compiled decoder, embedder, compiled vision encoder, 16-bit adapter and auxiliary model, weights inside the graphs; reads the file back and compares every section with its source | `out_vl_g6/LFM3-VL-2B_Google_Tensor_G6.litertlm` |

`--model DIR` and `--options FILE` use local copies instead of downloads. The checkpoint's folder must be named `LFM3-VL-2B`, and the extensions go in by module name, for the reasons the LFM3-1.7B recipe gives.

In this environment, on macOS arm64, the export and embedder stages give these bytes:

| File | Bytes | sha256 |
|---|---:|---|
| `model_quantized.tflite` | 1,752,543,136 | `b6d8c378a396405c9de2afe12a84bfa4d5e5c5060e2a28c752979c8ee65ba069` |
| `vision_encoder_quantized.tflite` | 166,212,960 | `2a7329e595c2a6272bab396bdb6cc51b2592b1c08f93c9d854fe3517012418af` |
| `vision_adapter_fp16.tflite` | 50,374,144 | `528732d7ed68ce35c3193814e013c2df84e69b1bf5ad8f914e9674974d14b997` |
| `embedder_direct.tflite` | 265,220,136 | `d92412b747a306b152fdc13466939433d58208b44199e128691d330b95c00723` |
| `auxiliary.tflite` | 115,552 | `5c13d4f9703b6054abfc2ba5f90d7023e0f33deb195d0f82b8680ffd820686f4` |
| `executor_metadata.pb` | 2,346 | `3bdeb79e6866d4d67b60fdc2ecf4561f7ad7f6605f20bbff6d1bf1fd4f92ac69` |
| `llm_metadata.pb` | 12,053 | `e1cd2db7e773df9f75a173ceb7a6cc5ece079cbf38a23aaa254951d7ac075dea` |

Check a bundle by its replies, not by its hash.

## Check a bundle on a compatible Tensor G6 device

As in the [LFM3-1.7B recipe](../../lfm3_1_7b/google_tensor_g6/README.md#check-a-bundle-on-a-compatible-tensor-g6-device), with `--vision_backend=npu` and the test images: `reference` writes `out_vl_g6/prompts/<name>.txt` for the three images, with `[image:test_images/<file>]` in front of the question, and for that recipe's two prompts.

```bash
adb shell mkdir -p /data/local/tmp/lfm3_vl
adb push litert_lm_advanced_main libLiteRtDispatch_GoogleTensor.so \
    out_vl_g6/LFM3-VL-2B_Google_Tensor_G6.litertlm \
    out_vl_g6/prompts out_vl_g6/test_images /data/local/tmp/lfm3_vl/
mkdir -p replies
for p in vl_quadrants_2x2 vl_grid_4x4 vl_bars_rgb arithmetic passage; do
  adb shell "cd /data/local/tmp/lfm3_vl && LD_LIBRARY_PATH=. ./litert_lm_advanced_main --backend=npu \
      --vision_backend=npu --model_path=LFM3-VL-2B_Google_Tensor_G6.litertlm \
      --litert_dispatch_lib_dir=. --input_prompt_file=prompts/$p.txt --max_output_tokens=256" > replies/$p.txt
done
python verify_lfm3_vl_2b_g6.py compare --work out_vl_g6 --replies replies
```

`compare` is the LFM3-1.7B recipe's: on a difference it prints both texts there and how far apart the CPU's two best tokens were at that step.

`reference` runs each prompt through the uncompiled export on the CPU as that recipe's reference does. An image goes through `vision_encoder_quantized.tflite` and `vision_adapter_fp16.tflite` on `float(u8) / 255`, as LiteRT-LM hands it over, and its 256 rows take the place of the 256 image positions that the template's `<image_soft_token>` stands for. `parity` decodes the three images and the arithmetic prompt greedily with the float32 checkpoint in PyTorch, its own image processor in front, and compares the first 32 tokens with `reference.json`.

## What the extension changes, and why

`lfm3_vl_g6_extension.py` subclasses `../converted/lfm3_vl_extension.py`'s `Lfm3VlExtension`, keeps its adapter, its model type and its `build_llm_metadata` (image parts of the template as `<image_soft_token>`, no sampler), and changes the vision encoder after that file builds it. The decoder's changes are the LFM3-1.7B recipe's ([what it changes](../../lfm3_1_7b/google_tensor_g6/README.md#what-the-extension-changes-and-why)); its `lfm3_g6_extension.py` patches the VL model's language model as it patches LFM3-1.7B, and its `get_export_defaults` turns on the Jinja template and the NPU executor's handwritten sampler, masks and cache update.

| Change | Why |
|---|---|
| The input step as 2 x images - 1 instead of `floor(images * 255 + 0.5)`, then (u8 - 127.5) / 127.5 | The TPU does not take `FLOOR`. On LiteRT-LM's u8 / 255 both give the same values up to float rounding |
| Each RMSNorm as the decoder recipe's plain operators on x / max\|x\| | In 16-bit floats the squares of small activations underflow to 0; no `odml.rms_norm` composite |
| Each MLP's `w3` weight over 8 and its `w2` weight times 8 | The TPU sums an int8 fully connected layer in 16-bit floats before its per-row scale, and `w2` is where the encoder's sums come closest to 65,504. The float32 result is the same |
| Attention through `bmm_4d`, and `rotate_half` as the decoder recipe's matmul with a signed permutation | Builtin `BATCH_MATMUL`, no half-width slices of each head |
| The vision encoder compiled with `google_tensor_truncation_type="bfloat16"` | bfloat16 keeps float32's exponent range for the encoder's activations |

## Limits

- One image per prompt, stretched by LiteRT-LM to 512 x 512 (256 tokens). The checkpoint's own processor reads an image at its own size.
- The LFM3-1.7B recipe's limits: 2,048 tokens in all, images included; greedy decoding only; single turns in the check; Tensor G6 only.

## Checked

- `lfm3_vl_g6_extension_test.py`: 8 of 8 on macOS arm64 (the encoder and adapter against transformers' tower within 2.2e-7 on outputs up to 0.30; builtin operators only, no `FLOOR`; the G6 decoder extension composed and patching the VL model's language model). In the same environment `../converted/lfm3_vl_extension_test.py` passes 14 of 14, `../../lfm3_1_7b/google_tensor_g6/lfm3_g6_extension_test.py` 21 of 21 and `../../lfm3_1_7b/converted/lfm3_extension_test.py` 16 of 16.
- On macOS arm64 in the environment above:
  - The download, export and embedder stages give the seven hashes above, the same from two copies of the recipe in different folders.
  - `reference`: the quadrants, bars and arithmetic prompts end with the stop id and the replies name the four quadrant colors, the red bar and 4; the 4 x 4 grid and the passage stop at the 256-token limit, after the thought names the four corner colors and the passage's founder, year, mayor and breakwater year.
  - `parity`: the 32 greedy tokens of the float32 checkpoint equal `reference.json` for the quadrants, bars and arithmetic prompts; for the 4 x 4 grid they differ at step 7, where the CPU's two best tokens are 0.063 apart.
  - The bundle stage, with the uncompiled decoder and vision encoder in place of the compiled ones, writes the eight sections and reads each back equal to its source.
- On Linux x86_64, from that export: the compile stage puts every operator on the TPU in one partition per signature (the decoder's 3,676 in `prefill_128` and 2,460 in `decode`, the vision encoder's 1,010), and the bundle stage reads the eight sections back equal to their sources.
- That bundle on a Pixel 11 Pro by the steps in [Check a bundle](#check-a-bundle-on-a-compatible-tensor-g6-device), with stock LiteRT-LM (main at `aec2e807`, built for `android_arm64`) and LiteRT 2.4.0's `libLiteRtDispatch_GoogleTensor.so`: `compare` finds 4 of 5 replies equal to `reference.json`. The 4 x 4 grid reply differs at step 29, where the CPU's two best tokens are 0.451 apart, and names the four corner colors correctly. With the vision encoder uncompiled and run on the CPU (`--vision_backend=cpu`), the grid reply is the same, byte for byte.

## Files

| File | What |
|---|---|
| `lfm3_vl_g6_extension.py` | The out-of-tree `ModelExtension` for `lfm3_vl`: the CPU/GPU recipe's with the vision encoder changes above |
| `lfm3_vl_g6_extension_test.py` | `ModelExtensionTestMixin` contract tests and three cases on the CPU/GPU recipe's tiny random LFM3-VL: the encoder and adapter against transformers' tower, builtin operators only, the decoder extension on the VL model |
| `build_lfm3_vl_2b_g6.py` | The five stages |
| `verify_lfm3_vl_2b_g6.py` | `reference` (test images and CPU references), `parity` (the references against the float32 checkpoint) and `compare` (the phone's replies against the references) |
