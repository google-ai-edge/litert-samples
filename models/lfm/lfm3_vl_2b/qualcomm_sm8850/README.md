# LFM3-VL-2B for the Qualcomm SM8850 NPU

A script that builds [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) (revision `2c4698d3`) into one `.litertlm` bundle for the NPU of Qualcomm SM8850 (Hexagon v81), run by [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)'s NPU and vision executors. The export and embedder stages are the Tensor G6 recipe's, [`../google_tensor_g6/`](../google_tensor_g6/): the same extensions, export flags, direct int8 embedder, and fp16 vision adapter. Only the compile differs, using the int8 `FULLY_CONNECTED` weight wiring and Qualcomm compiler plugin invocation from [`../../lfm2_5/`](../../lfm2_5/) on both the text decoder and the vision encoder. Both are imported, not copied.

The recipe is scripts only: no compiled model and no file of Qualcomm's SDK. It needs neither the Tensor SDK nor the Gemma terms.

## Before you start

- **litert-torch with #1505 and #1510**, for the export: the [G6 recipe's environment](../google_tensor_g6/README.md#environment) (`torchvision==0.29.2`, `pillow==13.0.0`).
- **Qualcomm's compiler**, for the compile stage: a Linux x86_64 environment with `ai-edge-litert` and `ai-edge-litert-sdk-qualcomm` (checked with 2.4.0 of both, which carries QAIRT `2.52.0.261104`, on Python 3.11) and the Qualcomm AI Runtime SDK it uses; on Ubuntu x86_64 the compiler plugin also needs `libc++1` from `apt`.
- **A Linux x86_64 host** with at least ~32 GB of RAM for export and reference generation.

## Build

```bash
export PYTHONPATH=$PWD/../google_tensor_g6:$PWD/../converted:$PWD/../../lfm3_1_7b/google_tensor_g6:$PWD/../../lfm2_5
python build_lfm3_vl_2b_sm8850.py download export embedder --work out_vl_sm8850
QUALCOMM_SDK_PYTHON=/path/to/qualcomm_sdk_venv/bin/python
"$QUALCOMM_SDK_PYTHON" build_lfm3_vl_2b_sm8850.py compile --work out_vl_sm8850
python build_lfm3_vl_2b_sm8850.py bundle --work out_vl_sm8850    # out_vl_sm8850/LFM3-VL-2B_Qualcomm_SM8850.litertlm
python ../google_tensor_g6/verify_lfm3_vl_2b_g6.py reference --work out_vl_sm8850
```

| Stage | What it does | Writes |
|---|---|---|
| `download` | The checkpoint's 15 files that the export reads (no Tensor option file) | `out_vl_sm8850/LFM3-VL-2B/` |
| `export`, `embedder` | The G6 recipe's stages, unchanged: int8 decoder, int8 vision encoder, direct int8 embedder, fp16 vision adapter, auxiliary graph | `out_vl_sm8850/export/` |
| `compile` | Points each `FULLY_CONNECTED` at its int8 weight (dropping the `DEQUANTIZE` in front of it) and runs the Qualcomm compiler plugin for `SM8850` (`O3`, `qualcomm_enable_weight_sharing="true"`, `qualcomm_vtcm_size=0` for auto-max VTCM / 8 MB on SM8850) on both the decoder and vision encoder. Stops unless every operator goes to the NPU | `out_vl_sm8850/compiled/model_compiled_SM8850.tflite`, `out_vl_sm8850/compiled_vision_encoder/vision_encoder_compiled_SM8850.tflite` |
| `bundle` | The G6 recipe's `write_bundle`: LlmMetadata, ExecutorMetadata, tokenizer, compiled decoder, direct int8 embedder, compiled vision encoder, CPU fp16 vision adapter, and auxiliary model, read back and compared with their sources | `out_vl_sm8850/LFM3-VL-2B_Qualcomm_SM8850.litertlm` |

`--model DIR` uses a local copy of the checkpoint in a folder named `LFM3-VL-2B`. With an export already made by the G6 recipe, point `out_vl_sm8850/export` at it and run `compile` and `bundle` only.

## Check a bundle on a compatible SM8850 device

Build `litert_lm_advanced_main` for Android arm64 from [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) (`bazel build --config=android_arm64 //runtime/engine:litert_lm_advanced_main`), and push it alongside `libLiteRtDispatch_Qualcomm.so` and the QNN HTP v81 libraries from **QAIRT `2.52.0.261104` or newer** (`aarch64-android/libQnnHtp.so`, `libQnnSystem.so`, `libQnnHtpV81Stub.so`, and standard Android `hexagon-v81/unsigned/libQnnHtpV81Skel.so`):

```bash
adb shell mkdir -p /data/local/tmp/lfm3_vl/qnn
adb push bazel-bin/runtime/engine/litert_lm_advanced_main \
    out_vl_sm8850/LFM3-VL-2B_Qualcomm_SM8850.litertlm \
    out_vl_sm8850/images /data/local/tmp/lfm3_vl/
adb push libLiteRtDispatch_Qualcomm.so \
    "$QNN_SDK_ROOT/lib/aarch64-android/libQnnHtp.so" \
    "$QNN_SDK_ROOT/lib/aarch64-android/libQnnSystem.so" \
    "$QNN_SDK_ROOT/lib/aarch64-android/libQnnHtpV81Stub.so" \
    "$QNN_SDK_ROOT/lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so" \
    /data/local/tmp/lfm3_vl/qnn/
adb shell "chmod +x /data/local/tmp/lfm3_vl/litert_lm_advanced_main && \
    LD_LIBRARY_PATH=/data/local/tmp/lfm3_vl/qnn \
    ADSP_LIBRARY_PATH='/data/local/tmp/lfm3_vl/qnn;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp' \
    /data/local/tmp/lfm3_vl/litert_lm_advanced_main \
    --backend=npu --vision_backend=npu \
    --litert_dispatch_lib_dir=/data/local/tmp/lfm3_vl/qnn \
    --model_path=/data/local/tmp/lfm3_vl/LFM3-VL-2B_Qualcomm_SM8850.litertlm \
    --max_num_tokens=2048 \
    --input_prompt='[image:/data/local/tmp/lfm3_vl/images/color_grid.png]Describe the colors in this image.'"
```

## Limits

The G6 recipe's [limits](../google_tensor_g6/README.md#limits), for SM8850: 2,048 tokens in all, one 512 x 512 image per prompt, CPU fp16 vision adapter, and a bundle compiled for `SM8850` only.

## Files

| File | What |
|---|---|
| `build_lfm3_vl_2b_sm8850.py` | The five stages: G6 `export`/`embedder`/`write_bundle` paired with LFM2.5 SM8850 int8 `FULLY_CONNECTED` compilation for decoder and vision encoder |
| `build_lfm3_vl_2b_sm8850_test.py` | Offline unit tests for stage wiring, atomic dual-subgraph compilation, and 5-subgraph bundle assembly |
