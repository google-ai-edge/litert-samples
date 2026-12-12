# LFM3 Speech Output NPU Subgraphs

Exports the standalone speech output subgraphs shared by [LiquidAI/LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) and [LiquidAI/LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B) into static-shape, fp16-safe `.tflite` graphs using pure builtin LiteRT ops (no `odml.rms_norm` composites, `BOOL`/`SELECT_V2`, `TRANSPOSE_CONV`, or `-1e9` masks), ready for CPU (`dynamic_wi8_afp32`), Google Tensor G6 (`bfloat16`), and Qualcomm SM8850 (`O3`, `vtcm_size=0`, auto-max VTCM / 8 MB on SM8850):

- `<prefix>_frame_embed_fp32.tflite`: `codes [1, 12] -> embeds [1, 1, 2048]`
- `<prefix>_depth_proj_{fp32,quantized,int8}.tflite`: `hidden [1, 2048] -> depth_in [1, 12, 1024]`
- `<prefix>_depth_pass_{fp32,quantized,int8}.tflite`: `depth_in [1, 12, 1024], codes [1, 12], masked [1, 12] -> logits [1, 12, 2017]`
- `<prefix>_codec_decoder_f12_{fp32,quantized,int8}.tflite`: 12-frame (0.96 s at 24 kHz) streaming codec chunk decoder
- `codec_window_f32.npy`: `[1280]` float32 Hann synthesis window (`hop=320`)

## Usage

```bash
# Export speech subgraphs (requires model.safetensors and audio_tokenizer/model.safetensors)
python lfm3_speech_npu_export.py export --model out_audio_sm8850/LFM3-Audio-2B --work out_audio_sm8850/speech

# Compile for Qualcomm SM8850 (requires ../../lfm2_5 on PYTHONPATH)
export PYTHONPATH=$PWD/../../lfm2_5
QUALCOMM_SDK_PYTHON=/path/to/qualcomm_sdk_venv/bin/python
"$QUALCOMM_SDK_PYTHON" lfm3_speech_npu_export.py compile --work out_audio_sm8850/speech --target qualcomm_sm8850

# Or compile for Google Tensor G6
TENSOR_SDK_PYTHON=/path/to/tensor_sdk_venv/bin/python
"$TENSOR_SDK_PYTHON" lfm3_speech_npu_export.py compile --work out_audio_sm8850/speech --target tensor_g6
```

For `LFM3-Omni-2B`, pass `--prefix lfm3_omni --model-name LFM3-Omni-2B`.
