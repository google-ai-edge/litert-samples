# LFM2.5-VL vision-language models for the CPU, the Google Tensor G6 NPU and the Qualcomm SM8850 NPU

Scripts that build the 5 public LFM2.5-VL checkpoints of [Liquid AI](https://huggingface.co/LiquidAI) (`model_type` `lfm2_vl`: a SigLIP2 vision encoder, a two-layer projector and an LFM2.5 text decoder) into `.litertlm` bundles run by [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM), with text and images in and text out. They build on the text recipe in [`../lfm2_5/`](../lfm2_5/), which exports the decoder, writes its metadata and compiles it; this folder adds the vision encoder and the adapter:

- **CPU**: int8 weights with int8 activations (`dynamic_wi8_afp32`) for the decoder and the vision encoder, prefill signatures of 1,024, 256, 64, 16, 4 and 1 tokens, a 2,048-token cache, greedy sampling by default.
- **NPU**, for LiteRT-LM's NPU executor: the text recipe's decoder (int8 weights, a split cache, prefill calls of 128 tokens, a 2,048-token cache) and the vision encoder with int8 weights, both compiled ahead of time for Google Tensor G6 (Pixel 11) or Qualcomm SM8850; the adapter runs on the CPU with its weights in 16-bit floats. One export serves both SoCs; only the compile stage differs.

The recipe is scripts only: no compiled model and no file of a vendor SDK. You compile with your own access to the vendor's SDK and check your bundle against the CPU ([below](#check-a-bundle-on-a-phone)).

The bundles need no change to LiteRT-LM. Stock LiteRT-LM copies `tokens * row width` values from the vision encoder into the adapter, with tokens = 1,024 patches / (2 x 2) = 256 ([#3246](https://github.com/google-ai-edge/LiteRT-LM/issues/3246)): with litert-torch's built-in `lfm2_vl` encoder, which gives 1,024 rows, the adapter sees the top quarter of the image. Here the encoder ends with the projector's 2 x 2 merge and gives 256 rows of 4 x D values (D: the encoder width), so the copy takes all of them. With [google-ai-edge/LiteRT-LM#4752](https://github.com/google-ai-edge/LiteRT-LM/pull/4752), which feeds an adapter all encoder rows of each token, the copy is the same: 256 rows in, 256 tokens out, one row per token.

## Before you start

Everything the [text recipe](../lfm2_5/README.md#before-you-start) lists: litert-torch with [#1505](https://github.com/google-ai-edge/litert-torch/pull/1505) and [#1510](https://github.com/google-ai-edge/litert-torch/pull/1510) for the NPU export, and for the compile stage the vendor's compiler (`ai-edge-litert-sdk-qualcomm` 2.4.0 carries QAIRT 2.52.0.261104 and needs `libc++1` from `apt` on Ubuntu x86_64) and, for Tensor G6, the option file. The vision encoder needs neither litert-torch change; the decoder needs both.

## Environment

The [text recipe's environment](../lfm2_5/README.md#environment), and two more packages:

```bash
uv pip install torchvision==0.29.2 pillow==13.0.0
```

The exporter loads the checkpoint's image processor, which needs torchvision; `verify_lfm2_5_vl.py` draws its test images with Pillow's default font, so other Pillow versions can give other pixels.

## Build

Run from this folder, with the text recipe on the path: its scripts and extensions are imported by name.

```bash
export PYTHONPATH=$PWD/../lfm2_5
python lfm2_5_vl_extension_test.py                                          # 7 tests, CPU, no download

# CPU
python build_lfm2_5_vl.py download export --slug lfm2_5_vl_450m --target cpu --work out_vl_450m_cpu

# NPU: the export, then the compile for one SoC
python build_lfm2_5_vl.py download export embedder --slug lfm2_5_vl_450m --target tensor_g6 --work out_vl_450m
<Tensor SDK environment>/bin/python build_lfm2_5_vl.py compile --slug lfm2_5_vl_450m --target tensor_g6 --work out_vl_450m
python build_lfm2_5_vl.py bundle --slug lfm2_5_vl_450m --target tensor_g6 --work out_vl_450m   # out_vl_450m/LFM2.5-VL-450M_Google_Tensor_G6.litertlm
python verify_lfm2_5_vl.py reference --slug lfm2_5_vl_450m --work out_vl_450m                  # out_vl_450m/reference.json
python verify_lfm2_5_vl.py parity --slug lfm2_5_vl_450m --work out_vl_450m                     # out_vl_450m/pytorch_vs_tflite_parity.json
```

For SM8850 run `compile` and `bundle` with `--target qualcomm_sm8850` in the same working directory, `compile` with the Python of the Qualcomm environment; the bundle is `LFM2.5-VL-450M_Qualcomm_SM8850.litertlm`.

| Stage | What it does | Writes |
|---|---|---|
| `download` | The checkpoint's files that the export reads, `processor_config.json` included, at the pinned revision; for `tensor_g6`, the text recipe's option file | `WORK/<repo name>/`, `WORK/Gemma3-1B-IT_Google_Tensor_G6.pb` |
| `export`, `cpu` | litert-torch's stock exporter with `lfm2_5_vl_extension.py` and the text recipe's `lfm2_5_cpu_extension.py`: `--task=image_text_to_text --prefill_lengths=1024,256,64,16,4,1 --cache_length=2048 --quantization_recipe=dynamic_wi8_afp32 --vision_encoder_quantization_recipe=dynamic_wi8_afp32 --apply_gpu_composites=False --sampler_top_k=1 --use_jinja_template=True --externalize_weights=True --bundle_litert_lm=True` and the checkpoint's `tokenizer.json`, with `PYTHONHASHSEED=0` | `WORK/<repo name>_int8_ekv2048.litertlm` |
| `export`, NPU | The same with the text recipe's `lfm2_5_npu_extension.py` and its NPU flags, and `--task=image_text_to_text --vision_encoder_quantization_recipe=weight_only_wi8_afp32` | `WORK/export/` |
| `embedder` | The text recipe's embedder stage; the float adapter with its fully connected weights cast to 16-bit floats (litert-quantizer's `float_casting`) | `WORK/export/embedder_direct.tflite`, `WORK/export/vision_adapter_fp16.tflite` |
| `compile`, `tensor_g6` | The decoder as in the text recipe (`google_tensor_truncation_type="half"`, the 3B per signature); the vision encoder with `aot_compile` for `TENSOR_G6`, `google_tensor_truncation_type="bfloat16"` and the same option file. Stops unless every operator goes to the NPU | `WORK/compiled_tensor_g6/{decoder,vision_encoder}/` |
| `compile`, `qualcomm_sm8850` | The decoder and the vision encoder each as the text recipe's decoder: each `FULLY_CONNECTED` pointed at its int8 weight, then the Qualcomm compiler plugin for `SM8850` with the text recipe's options. Stops unless every operator goes to the NPU | `WORK/compiled_qualcomm_sm8850/{decoder,vision_encoder}/` |
| `bundle` | litert-lm-builder: the LlmMetadata, ExecutorMetadata, tokenizer, compiled decoder, embedder, compiled vision encoder, 16-bit adapter and auxiliary model, weights inside the graphs; reads the file back and compares every section with its source | `WORK/<repo name>_<SoC>.litertlm` |

`--model DIR` and `--options FILE` use local copies instead of downloads.

### Checkpoints

| `--slug` | Checkpoint | Revision | Vision encoder layers (width) | Text decoder layers (conv + attention) |
|---|---|---|---|---|
| `lfm2_5_vl_450m` | [LiquidAI/LFM2.5-VL-450M](https://huggingface.co/LiquidAI/LFM2.5-VL-450M) | `fc6221ca` | 12 (768) | 16 (10 + 6) |
| `lfm2_5_vl_450m_extract` | [LiquidAI/LFM2.5-VL-450M-Extract](https://huggingface.co/LiquidAI/LFM2.5-VL-450M-Extract) | `7d5a831d` | 12 (768) | 16 (10 + 6) |
| `lfm2_5_vl_1_6b` | [LiquidAI/LFM2.5-VL-1.6B](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B) | `919fde3d` | 27 (1,152) | 16 (10 + 6) |
| `lfm2_5_vl_1_6b_extract` | [LiquidAI/LFM2.5-VL-1.6B-Extract](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-Extract) | `21073aa6` | 27 (1,152) | 16 (10 + 6) |
| `lfm2_5_vl_3b` | [LiquidAI/LFM2.5-VL-3B](https://huggingface.co/LiquidAI/LFM2.5-VL-3B) | `35a118d9` | 27 (1,152) | 30 (22 + 8) |

For `lfm2_5_vl_450m` the NPU export and embedder stages give these files in the environment above:

| File | Bytes | sha256 |
|---|---:|---|
| `model_quantized.tflite` | 363,574,832 | `a063024f70327f37312f8b0d575bdf6134d879a7789a6f451fc379b9d0b80482` |
| `vision_encoder_quantized.tflite` | 90,459,328 | `c0bcaac5f4d4f5ed9ef994b173dbdaf0cc416f09f594c4a6092bafc6847587fa` |
| `vision_adapter_fp16.tflite` | 16,792,128 | `fec7f2178650c32ef1be097c47de27eecf251aac75a996a1d9a7d70c9594f015` |
| `embedder_direct.tflite` | 68,685,864 | `0ba545f83920ff3afca1fbb985fedd41e35885ab2aa81853c20a02fb74f1f777` |

Check a bundle by its replies, not by its hash.

## Check a bundle on a phone

As in the [text recipe](../lfm2_5/README.md#check-a-bundle-on-a-phone) (for SM8850, take the phone's Hexagon v81 HTP libraries from the same QAIRT release that compiled the model, `2.52.0.261104` for `ai-edge-litert-sdk-qualcomm` 2.4.0), with `--vision_backend=npu` and the test images: `reference` writes `WORK/prompts/<name>.txt` for the three images, with `[image:test_images/<file>]` in front of the question, and for the text recipe's two prompts.

```bash
adb shell mkdir -p /data/local/tmp/lfm2_5_vl
adb push litert_lm_advanced_main <dispatch libraries> \
    out_vl_450m/LFM2.5-VL-450M_Google_Tensor_G6.litertlm \
    out_vl_450m/prompts out_vl_450m/test_images /data/local/tmp/lfm2_5_vl/
mkdir -p replies
for p in vl_numbers_4x4 vl_quadrants_2x2 vl_bars_rgb arithmetic passage; do
  adb shell "cd /data/local/tmp/lfm2_5_vl && LD_LIBRARY_PATH=. ./litert_lm_advanced_main --backend=npu \
      --vision_backend=npu --model_path=LFM2.5-VL-450M_Google_Tensor_G6.litertlm \
      --litert_dispatch_lib_dir=. --input_prompt_file=prompts/$p.txt --max_output_tokens=256" > replies/$p.txt
done
python verify_lfm2_5_vl.py compare --slug lfm2_5_vl_450m --work out_vl_450m --replies replies
```

`compare` is the text recipe's: on a difference it prints both texts there and how far apart the CPU's two best tokens were at that step.

## What the extension changes, and why

The decoder, its metadata and its template are the text recipe's ([what it changes](../lfm2_5/README.md#what-the-extensions-change-and-why)). `lfm2_5_vl_extension.py` replaces litert-torch's built-in `lfm2_vl` extension for the vision encoder and the adapter:

| Change | Why |
|---|---|
| The projector's 2 x 2 merge of neighboring patches (`pixel_unshuffle`) at the end of the vision encoder: `images` [1, 1024, 768] to `features` [1, 256, 4 D]; the adapter is the projector's two layers on those 256 rows | Stock LiteRT-LM copies 256 rows of the encoder's row width into the adapter (see the top of this page) |
| Each LayerNorm as plain operators on d = x - mean(x) over max\|d\| | The squares of d leave the range of 16-bit floats; the composite-free form also compiles for both NPUs |
| The patch embedding, `q_proj`, `k_proj`, `v_proj`, `fc1`, `fc2` and the projector's two layers with their weights times 4, 4, 4, 4, 32, 32, 4 and 8, and the norm or activation in front of each over the same power of two | Power-of-two weight rescaling keeps fp16 intermediates well within 16-bit float range; the float32 result is the same |
| The positional embedding resized to 32 x 32 patches ahead of time; attention through `bmm_4d`, with 1 / sqrt(head_dim) in `q_proj` | Only builtin operators: no `RESIZE_BILINEAR` of a constant, no composite |
| `LlmModelType.lfm2`: `<\|image_start\|>` and `<\|image_end\|>`, 16 x 16 patches, at most 1,024, pooling 2, one 512 x 512 image tensor, mean and std 0.5 | LiteRT-LM's image preprocessing and image tokens for LFM2-VL |

## Limits

- Each image is one 512 x 512 input of 256 tokens. The checkpoints' own processor in transformers splits large images into tiles of 512 x 512 and a thumbnail (`do_image_splitting` in `processor_config.json`); these bundles do not.
- The text recipe's limits: 2,048 tokens in all, images included; on the NPU, greedy decoding only; a bundle compiled for one SoC does not run on another.
- `verify_lfm2_5_vl.py` checks single turns with at most one image.

## Checked

- `lfm2_5_vl_extension_test.py`: 7 of 7 on macOS arm64; the text recipe's `lfm2_5_npu_extension_test.py`: 22 of 22.
- LFM2.5-VL-450M on macOS arm64 in the environment above:
  - The NPU export and embedder stages give the four hashes above.
  - `reference`: all five prompts end with the stop id; the reply to the 4 x 4 grid reads all 16 numbers. `parity`: for the three images and the arithmetic prompt the 32 greedy tokens equal those of the float32 checkpoint in PyTorch, and the first step's logits correlate at 0.9988 to 0.9998.
  - The CPU bundle through `litert-lm run` of the `litert-lm` 0.20.1 wheel on the CPU (`--attachment` for the image, `--vision-backend cpu`): `compare` finds 4 of 5 replies equal to `reference.json`; the passage reply differs at a step where the reference's two best tokens are 0.231 apart.
- LFM2.5-VL-450M on Linux x86_64, from that export: the Tensor G6 and SM8850 compile stages put every operator of the decoder and the vision encoder on the NPU, and the bundle stage reads both bundles back section by section.
- Both bundles by the steps above, with `litert_lm_advanced_main` of stock LiteRT-LM (main at `aec2e807`, built for `android_arm64`): on a Pixel 11 Pro (Tensor G6, LiteRT 2.4.0's `libLiteRtDispatch_GoogleTensor.so`) and on a Galaxy S26 Ultra (SM8850, LiteRT's Qualcomm dispatch library with the QNN HTP libraries), `compare` finds all five replies equal to `reference.json` (5 of 5 on each phone).

Not run from this folder yet: the other four checkpoints.

## Files

| File | What |
|---|---|
| `lfm2_5_vl_extension.py` | The out-of-tree `ModelExtension` for `lfm2_vl`: the vision encoder and adapter above and `LlmModelType.lfm2` |
| `lfm2_5_vl_extension_test.py` | Cases on a small LFM2-VL: the encoder and adapter against transformers' `get_image_features`, the plain LayerNorm in 16-bit floats, builtin operators only, the text recipe's patch on the VL model, the model type, the three template forms; CPU, no download |
| `build_lfm2_5_vl.py` | The five stages |
| `verify_lfm2_5_vl.py` | `reference` (test images and CPU references), `parity` (the export against the float32 checkpoint) and `compare` (the phone's replies against the references) |
