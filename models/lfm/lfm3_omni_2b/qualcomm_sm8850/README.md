# LFM3-Omni-2B for the Qualcomm SM8850 NPU

A script that builds [LiquidAI/LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) (revision `8a1db8d1`) into one `.litertlm` bundle for the NPU of Qualcomm SM8850 (Hexagon v81), run by [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)'s NPU, vision, and audio executors (plus optional standalone speech output `.tflite` subgraphs via [`../../lfm3_audio_2b/speech/`](../../lfm3_audio_2b/speech/)). The export and embedder stages come from [`../google_tensor_g6/`](../google_tensor_g6/), and the SM8850 int8 `FULLY_CONNECTED` weight wiring and Qualcomm compiler plugin invocation come from [`../../lfm2_5/`](../../lfm2_5/).

The recipe is scripts only: no compiled model and no file of Qualcomm's SDK. It needs neither the Tensor SDK nor the Gemma terms.

## Before you start

- **litert-torch with #1505 and #1510**, for the export: the [G6 recipe's environment](../google_tensor_g6/README.md#environment).
- **Qualcomm's compiler**, for the compile stage: a Linux x86_64 environment with `ai-edge-litert` and `ai-edge-litert-sdk-qualcomm` (checked with 2.4.0 of both, which carries QAIRT `2.52.0.261104`, on Python 3.11) and the Qualcomm AI Runtime SDK it uses; on Ubuntu x86_64 the compiler plugin also needs `libc++1` from `apt`.
- **A Linux x86_64 host** with at least ~32 GB of RAM for export and reference generation.

## Build

```bash
export PYTHONPATH=$PWD/../google_tensor_g6:$PWD/../../lfm3_1_7b/google_tensor_g6:$PWD/../../lfm3_vl_2b/google_tensor_g6:$PWD/../../lfm3_vl_2b/converted:$PWD/../../lfm3_audio_2b/google_tensor_g6:$PWD/../../lfm3_audio_2b/converted:$PWD/../../lfm3_audio_2b/speech:$PWD/../../lfm2_5
python build_lfm3_omni_2b_sm8850.py download export embedder --work out_omni_sm8850
# Optional: pass --with-speech to download, then run the speech stage to also build standalone speech/*.tflite subgraphs
# python build_lfm3_omni_2b_sm8850.py speech --work out_omni_sm8850
QUALCOMM_SDK_PYTHON=/path/to/qualcomm_sdk_venv/bin/python
"$QUALCOMM_SDK_PYTHON" build_lfm3_omni_2b_sm8850.py compile --work out_omni_sm8850
python build_lfm3_omni_2b_sm8850.py bundle --work out_omni_sm8850    # out_omni_sm8850/LFM3-Omni-2B_Qualcomm_SM8850.litertlm
python ../google_tensor_g6/verify_lfm3_omni_2b_g6.py reference --work out_omni_sm8850
```

| Stage | What it does | Writes |
|---|---|---|
| `download` | The checkpoint files that the export reads (add `--with-speech` to also fetch `audio_tokenizer/model.safetensors`; no Tensor option file) | `out_omni_sm8850/LFM3-Omni-2B/` |
| `export`, `embedder` | The G6 recipe's stages, unchanged: int8 decoder, int8 vision encoder, float32 audio encoder, direct int8 embedder, fp16 vision and audio adapters, auxiliary graph | `out_omni_sm8850/export/` |
| `speech` | Optional: exports NPU-clean speech output subgraphs (`lfm3_omni_*` + `codec_window_f32.npy`) via [`../../lfm3_audio_2b/speech/lfm3_speech_npu_export.py`](../../lfm3_audio_2b/speech/lfm3_speech_npu_export.py) | `out_omni_sm8850/speech/` |
| `compile` | Compiles `model_quantized.tflite` and `vision_encoder_quantized.tflite` (with int8 `FULLY_CONNECTED` wiring) and `audio_encoder.tflite` (native HTP fp16) for `SM8850` (`O3`, `qualcomm_enable_weight_sharing="true"`, `qualcomm_vtcm_size=0` for auto-max VTCM / 8 MB on SM8850), plus any exported `speech/*_quantized.tflite` subgraphs. Stops unless every operator goes to the NPU | `out_omni_sm8850/compiled/`, `out_omni_sm8850/compiled_vision_encoder/`, `out_omni_sm8850/compiled_audio_encoder/`, optional `out_omni_sm8850/compiled_speech/` |
| `bundle` | The G6 recipe's `write_bundle`: LlmMetadata, ExecutorMetadata, tokenizer, compiled decoder, direct int8 embedder, compiled vision encoder, CPU fp16 vision adapter, compiled audio encoder, CPU fp16 audio adapter, and auxiliary model | `out_omni_sm8850/LFM3-Omni-2B_Qualcomm_SM8850.litertlm` |

## Check a bundle on a compatible SM8850 device

Build `litert_lm_advanced_main` for Android arm64 from [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) (`bazel build --config=android_arm64 //runtime/engine:litert_lm_advanced_main`), and push it alongside `libLiteRtDispatch_Qualcomm.so` and the QNN HTP v81 libraries from **QAIRT `2.52.0.261104` or newer** (`aarch64-android/libQnnHtp.so`, `libQnnSystem.so`, `libQnnHtpV81Stub.so`, and standard Android `hexagon-v81/unsigned/libQnnHtpV81Skel.so`):

```bash
adb shell mkdir -p /data/local/tmp/lfm3_omni/qnn
adb push bazel-bin/runtime/engine/litert_lm_advanced_main \
    out_omni_sm8850/LFM3-Omni-2B_Qualcomm_SM8850.litertlm \
    sample.png question_16k.wav /data/local/tmp/lfm3_omni/
adb push libLiteRtDispatch_Qualcomm.so \
    "$QNN_SDK_ROOT/lib/aarch64-android/libQnnHtp.so" \
    "$QNN_SDK_ROOT/lib/aarch64-android/libQnnSystem.so" \
    "$QNN_SDK_ROOT/lib/aarch64-android/libQnnHtpV81Stub.so" \
    "$QNN_SDK_ROOT/lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so" \
    /data/local/tmp/lfm3_omni/qnn/
adb shell "chmod +x /data/local/tmp/lfm3_omni/litert_lm_advanced_main && \
    LD_LIBRARY_PATH=/data/local/tmp/lfm3_omni/qnn \
    ADSP_LIBRARY_PATH='/data/local/tmp/lfm3_omni/qnn;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp' \
    /data/local/tmp/lfm3_omni/litert_lm_advanced_main \
    --backend=npu --vision_backend=npu --audio_backend=npu \
    --litert_dispatch_lib_dir=/data/local/tmp/lfm3_omni/qnn \
    --model_path=/data/local/tmp/lfm3_omni/LFM3-Omni-2B_Qualcomm_SM8850.litertlm \
    --max_num_tokens=512 \
    --input_prompt='[image:/data/local/tmp/lfm3_omni/sample.png][audio:/data/local/tmp/lfm3_omni/question_16k.wav]Answer the spoken question using the image.'"
```

## Limits

The G6 recipe's [limits](../google_tensor_g6/README.md#limits), for SM8850: 2,048 tokens in all, one 512 x 512 image and 16 kHz mono 16-bit PCM WAV input, CPU fp16 vision and audio adapters, and a bundle compiled for `SM8850` only.

## Files

| File | What |
|---|---|
| `build_lfm3_omni_2b_sm8850.py` | Six stages: G6 `export`/`embedder`/`write_bundle`, optional `speech`, and SM8850 compilation for decoder, vision encoder, audio encoder, and speech subgraphs |
| `build_lfm3_omni_2b_sm8850_test.py` | Offline unit tests for stage wiring, `fuse_fc` flags (True for decoder and vision encoder, False for float32 audio encoder), and 7-subgraph bundle assembly |
