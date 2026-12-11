# LFM2.5-Audio as LiteRT-LM bundles for the CPU, the Google Tensor G6 NPU and the Qualcomm SM8850 NPU

Scripts that build the 2 public LFM2.5-Audio checkpoints of [Liquid AI](https://huggingface.co/LiquidAI) (a 17-layer FastConformer audio encoder, a two-layer adapter and an LFM2 text decoder) into `.litertlm` bundles for the executors of [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM), with text and speech in and text out. They build on the text recipe in [`../../lfm2_5/`](../../lfm2_5/), which exports the decoder, writes its metadata and compiles it; this folder adds the audio encoder and the adapter:

- **CPU**: int8 weights with int8 activations (`dynamic_wi8_afp32`) for the decoder, the audio encoder's fully connected weights in 16-bit floats, prefill signatures of 1,024, 256, 64, 16, 4 and 1 tokens, a 2,048-token cache, greedy sampling by default.
- **NPU**, for LiteRT-LM's NPU executor: the text recipe's decoder (int8 weights, a split cache, prefill calls of 128 tokens, a 2,048-token cache) and the float32 audio encoder, both compiled ahead of time for Google Tensor G6 (Pixel 11) or Qualcomm SM8850; the adapter runs on the CPU with its weights in 16-bit floats. One export serves both SoCs; only the compile stage differs.

The rest of [`../`](../) is a different sample for the same model: a LiteRT Omni C++ runner with speech output, whose audio encoder takes a log-mel that the runner computes. The bundles here need no runner of their own: the audio encoder takes the clip itself.

The recipe is scripts only: no compiled model and no file of a vendor SDK. You compile with your own access to the vendor's SDK and check your bundle against the CPU ([below](#check-a-bundle-on-a-phone)).

The bundles use LiteRT-LM's generic audio input (`GenericModel` with `skip_mel_spectrogram_extraction`): LiteRT-LM hands the audio encoder the clip as rows of 160 samples at 16 kHz in windows of 2,048 rows (20.48 s), and puts the adapter's vectors at `<|audio|>` in the prompt, one per 8 rows. The encoder computes NeMo's log-mel in its graph.

## Before you start

Everything the [text recipe](../../lfm2_5/README.md#before-you-start) lists: litert-torch with [#1505](https://github.com/google-ai-edge/litert-torch/pull/1505) and [#1510](https://github.com/google-ai-edge/litert-torch/pull/1510) for the NPU export, and for the compile stage the vendor's compiler (`ai-edge-litert-sdk-qualcomm` 2.4.0 carries QAIRT 2.52.0.261104 and needs `libc++1` from `apt` on Ubuntu x86_64) and, for Tensor G6, the option file. The audio encoder needs neither litert-torch change; the decoder needs both.

## Environment

The [text recipe's environment](../../lfm2_5/README.md#environment), and two more packages:

```bash
uv pip install pyarrow==26.0.1 soundfile==0.14.0
```

`verify_lfm2_5_audio.py` reads its test clip from the Parquet file of [hf-internal-testing/librispeech_asr_dummy](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) (revision `5be91486`), where it is stored as FLAC: utterance `1272-128104-0010` of LibriSpeech dev-clean, 5.6 s, "near the fire and the ornaments fred brought home from india on the mantel board". That repository states no license; LibriSpeech is [CC BY 4.0](https://www.openslr.org/12/).

## Build

Run from this folder, with the text recipe on the path: its scripts and extensions are imported by name.

```bash
export PYTHONPATH=$PWD/../../lfm2_5
python lfm2_5_audio_extension_test.py                                             # 4 tests, CPU, no download

# CPU
python build_lfm2_5_audio.py download export --slug lfm2_5_audio_1_5b --target cpu --work out_audio_cpu

# NPU: the export, then the compile for one SoC
python build_lfm2_5_audio.py download export embedder --slug lfm2_5_audio_1_5b --target tensor_g6 --work out_audio
<Tensor SDK environment>/bin/python build_lfm2_5_audio.py compile --slug lfm2_5_audio_1_5b --target tensor_g6 --work out_audio
python build_lfm2_5_audio.py bundle --slug lfm2_5_audio_1_5b --target tensor_g6 --work out_audio   # out_audio/LFM2.5-Audio-1.5B_Google_Tensor_G6.litertlm
python verify_lfm2_5_audio.py reference --slug lfm2_5_audio_1_5b --work out_audio                  # out_audio/reference.json
python verify_lfm2_5_audio.py parity --slug lfm2_5_audio_1_5b --work out_audio                     # out_audio/pytorch_vs_tflite_parity.json
```

For SM8850 run `compile` and `bundle` with `--target qualcomm_sm8850` in the same working directory, `compile` with the Python of the Qualcomm environment; the bundle is `LFM2.5-Audio-1.5B_Qualcomm_SM8850.litertlm`.

| Stage | What it does | Writes |
|---|---|---|
| `download` | The text recipe's download stage | `WORK/<repo name>/`, `WORK/Gemma3-1B-IT_Google_Tensor_G6.pb` |
| `export`, `cpu` | litert-torch's stock exporter with `lfm2_5_audio_extension.py` and the text recipe's `lfm2_5_cpu_extension.py`: `--task=multimodal_lm --export_vision_encoder=False --prefill_lengths=1024,256,64,16,4,1 --cache_length=2048 --quantization_recipe=dynamic_wi8_afp32 --audio_encoder_quantization_recipe=recipe_fp16.json --apply_gpu_composites=False --sampler_top_k=1 --use_jinja_template=True --externalize_weights=True --bundle_litert_lm=True` and the checkpoint's `tokenizer.json`, with `PYTHONHASHSEED=0` | `WORK/<repo name>_int8_ekv2048.litertlm` |
| `export`, NPU | The same with the text recipe's `lfm2_5_npu_extension.py` and its NPU flags, and `--task=multimodal_lm --export_vision_encoder=False` | `WORK/export/` |
| `embedder` | The text recipe's embedder stage; the float adapter with its fully connected weights cast to 16-bit floats (`recipe_fp16.json`, litert-quantizer's `float_casting`) | `WORK/export/embedder_direct.tflite`, `WORK/export/audio_adapter_fp16.tflite` |
| `compile`, `tensor_g6` | The decoder as in the text recipe (`google_tensor_truncation_type="half"` and the option file); the float32 audio encoder with `aot_compile` for `TENSOR_G6` and `google_tensor_truncation_type="half"`, without the option file. Stops unless every operator goes to the NPU | `WORK/compiled_tensor_g6/{decoder,audio_encoder}/` |
| `compile`, `qualcomm_sm8850` | The decoder as in the text recipe (each `FULLY_CONNECTED` pointed at its int8 weight); the float32 audio encoder as it is; both with the Qualcomm compiler plugin for `SM8850` and the text recipe's options. Stops unless every operator goes to the NPU | `WORK/compiled_qualcomm_sm8850/{decoder,audio_encoder}/` |
| `bundle` | litert-lm-builder: the LlmMetadata, ExecutorMetadata, tokenizer, compiled decoder, embedder, compiled audio encoder, 16-bit adapter and auxiliary model, weights inside the graphs; reads the file back and compares every section with its source | `WORK/<repo name>_<SoC>.litertlm` |

`--model DIR` and `--options FILE` use local copies instead of downloads.

The exporter loads a feature extractor for an audio export, and the checkpoints ship none (no `preprocessor_config.json`). The export stage runs litert-torch's command line with a placeholder in its place; nothing reads it, as the encoder computes its log-mel in the graph.

### Checkpoints

| `--slug` | Checkpoint | Revision |
|---|---|---|
| `lfm2_5_audio_1_5b` | [LiquidAI/LFM2.5-Audio-1.5B](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B) | `95d7e5a0` |
| `lfm2_5_audio_1_5b_jp` | [LiquidAI/LFM2.5-Audio-1.5B-JP](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B-JP) | `6c34b4d5` |

Both have the same sizes and chat template: the encoder (128 mel bins, 8x subsampling with 256 channels, 17 layers of width 512, 8 heads), the adapter (512 to 2,048) and a 1.2B LFM2 decoder (16 layers: 10 conv + 6 attention, width 2,048).

For `lfm2_5_audio_1_5b` the NPU export and embedder stages give these files in the environment above:

| File | Bytes | sha256 |
|---|---:|---|
| `model_quantized.tflite` | 1,183,552,816 | `52342ee7e0b5908a5970da75282c5d057acd155de8c9fe9687da135b2448d3c2` |
| `audio_encoder.tflite` | 457,142,768 | `3dc366e92e44be2583f1757fe7648c29974fe051f2b065aeaf9afa5bbdd3b013` |
| `audio_adapter_fp16.tflite` | 10,508,672 | `fb43d040bcf73626a52dc8b3d3df1fccbed71d108a5331cc5263f5c805ef5bf8` |
| `embedder_direct.tflite` | 135,794,728 | `0212f4cb4731b2496de67de524186b170052c14d037cb83b43480e90f5274aac` |

Check a bundle by its replies, not by its hash.

## Check a bundle on a phone

As in the [text recipe](../../lfm2_5/README.md#check-a-bundle-on-a-phone) (for SM8850, take the phone's Hexagon v81 HTP libraries from the same QAIRT release that compiled the model, `2.52.0.261104` for `ai-edge-litert-sdk-qualcomm` 2.4.0), with `--audio_backend=npu` and the test clip: `reference` writes `WORK/test_audio/librispeech_1272-128104-0010.wav` and `WORK/prompts/<name>.txt` for a transcription and a question about the clip, with `[audio:test_audio/<file>]` in front of the request, and for the text recipe's prompts.

```bash
adb shell mkdir -p /data/local/tmp/lfm2_5_audio
adb push litert_lm_advanced_main <dispatch libraries> \
    out_audio/LFM2.5-Audio-1.5B_Google_Tensor_G6.litertlm \
    out_audio/prompts out_audio/test_audio /data/local/tmp/lfm2_5_audio/
mkdir -p replies
for p in audio_transcribe audio_question arithmetic passage; do
  adb shell "cd /data/local/tmp/lfm2_5_audio && LD_LIBRARY_PATH=. ./litert_lm_advanced_main --backend=npu \
      --audio_backend=npu --model_path=LFM2.5-Audio-1.5B_Google_Tensor_G6.litertlm \
      --litert_dispatch_lib_dir=. --input_prompt_file=prompts/$p.txt --max_output_tokens=256" > replies/$p.txt
done
python verify_lfm2_5_audio.py compare --slug lfm2_5_audio_1_5b --work out_audio --replies replies
```

For `lfm2_5_audio_1_5b_jp` also capture `jp_qa`. `compare` is the text recipe's: on a difference it prints both texts there and how far apart the CPU's two best tokens were at that step.

## What the extension changes, and why

The decoder, its metadata and its template are the text recipe's ([what it changes](../../lfm2_5/README.md#what-the-extensions-change-and-why)). litert-torch has no LFM2.5-Audio model; `lfm2_5_audio_extension.py` adds one for text out:

| Change | Why |
|---|---|
| `match_checkpoint` on the architecture `Lfm2AudioForConditionalGeneration`; `load_config` turns config.json's `lfm` block into an `lfm2` text config, with `<\|im_end\|>` (7) and `<\|text_end\|>` (130) as EOS ids | The config has no `model_type`. With the `lfm2` text config the stock resolver also composes the text recipe's extension, whose stops are the EOS ids |
| `get_export_defaults`: the text recipe's defaults with the task `multimodal_lm`; `patch_context`: the built-in `lfm2` class patches | The exporter asks only the extension it found for the checkpoint, and enters the class patches by the config's model type, here `lfm2_audio` |
| The encoder takes PCM rows, [1, 2048, 160], and computes NeMo's front end in the graph: pre-emphasis 0.97, a 400-sample Hann window in a 512-point DFT as two matmuls, 128 Slaney mel bins, the log, and per-feature mean and unbiased std over the clip's rows (the rows up to the last non-zero sample) | LiteRT-LM hands the encoder the raw clip (`skip_mel_spectrogram_extraction`); padding rows stay out of the statistics and the attention |
| Each frame scaled by its largest sample before the DFT, with the log adding it back; the DFT over 2 and the mel filters times 4; quiet frames through a second branch 128 times larger; no constant below 2^-14 | The power stays in the range of 16-bit floats: under 10,000, with its small bins above 2^-14 (with the DFT over 16, the bins that fell below gave most of Tensor G6's log-mel error), and no constant becomes 0 in them |
| The std from the squares of d / max\|d\| over each feature's rows, times rows / (count - 1) after their mean | Scaled by 1 / sqrt(count - 1) before squaring, most squares were below 2^-14, the smallest normal 16-bit float: compiled for Tensor G6 with 16-bit floats, that log-mel reached 128 where the float32 one stays under 4, and the encoder's output had nothing of the clip |
| BatchNorm folded into the depthwise convolution; each LayerNorm as plain operators on d = x - mean(x) over max\|d\|; attention through `bmm_4d` with an additive mask | Only builtin operators, so the NPU compilers take the whole encoder; the squares of d stay in range in 16-bit floats |
| `conv6` of the subsampling over 16 and the linear after it times 16; each feed-forward's second linear times 4 and its input over 4 | Power-of-two weight rescaling keeps fp16 intermediates well within 16-bit float range; the float32 result is the same |
| `GenericModel`: audio on, `<\|audio\|>` as delimiter, 16 kHz mono, frames and hop of 160 samples, scale 1.0 | LiteRT-LM's generic audio input for this encoder |
| `build_llm_metadata`: the text recipe's template rewrite, with an audio part of a message rendered as `<\|audio\|>` | The checkpoint's template turns non-string content into JSON |

## Limits

- Text out only: the checkpoints' speech output (their audio decoder and detokenizer) is not in the bundles; the Omni runner in [`../`](../) has it.
- One window of the encoder is 20.48 s; `verify_lfm2_5_audio.py` checks single turns with one clip shorter than that, whose length is a multiple of 1,280 samples (one audio token).
- The text recipe's limits: 2,048 tokens in all, audio included; on the NPU, greedy decoding only; a bundle compiled for one SoC does not run on another.

## Checked

- `lfm2_5_audio_extension_test.py`: 4 of 4 on macOS arm64.
- LFM2.5-Audio-1.5B on macOS arm64 in the environment above:
  - The NPU export and embedder stages give the four hashes above.
  - `reference`: all four prompts end with a stop id. The transcription reads "Near the fire, and the ornaments fred brought home from india on the mantle board." (the closest margin between the two best tokens 0.039, at step 3); the question gets "India" (closest margin 3.972). `parity`: for the transcription, the question and the arithmetic prompt the greedy tokens equal those of the float32 model in PyTorch, and the first step's logits correlate at 0.9995 to 0.9997.
  - The CPU bundle through `litert-lm run` of the `litert-lm` 0.20.1 wheel on the CPU (`--attachment` for the clip, `--audio-backend cpu`): `compare` finds the question's reply equal to `reference.json`. The transcription differs at step 3, a comma where the reference's two best tokens are 0.039 apart; the two text prompts differ at step 0, where they are 0.157 and 0.017 apart. The reference is the NPU export with float activations; the CPU bundle has int8 activations, and LiteRT-LM ran its decoder with 16-bit float activations (its CPU default).

- The compile and bundle stages for LFM2.5-Audio-1.5B on Linux x86_64 from that NPU export, with the vendors' SDKs:
  - Tensor G6: every operator on the NPU (the decoder's 2,128 and 1,123, the encoder's 2,535); each signature of the compiled graphs is one `DISPATCH_OP`.
  - SM8850: the decoder's 253 `FULLY_CONNECTED` read their int8 weight; each signature of the compiled graphs is one `DISPATCH_OP`.
  - `bundle`: both bundles read back with their eight sections equal to the sources.
- Both bundles by the steps above, with `litert_lm_advanced_main` of stock LiteRT-LM (main at `aec2e807`, built for `android_arm64`):
  - On a Galaxy S26 Ultra (SM8850, LiteRT's Qualcomm dispatch library with the QNN HTP libraries), `compare` finds all four replies equal to `reference.json` (4 of 4).
  - On a Pixel 11 Pro (Tensor G6, LiteRT 2.4.0's `libLiteRtDispatch_GoogleTensor.so`), `compare` finds 3 of 4 replies equal to `reference.json`: the transcription, the question and the arithmetic prompt. The passage reply differs at step 0, where the reference's two best tokens are 0.017 apart.
- The compiled encoders alone, through LiteRT 2.4.0's `run_model` with the test clip, against the float32 export on the CPU over the clip's 70 audio rows: relative error 0.0033 on Tensor G6 and 0.0032 on SM8850 (the worst row's cosine similarity 0.99997 on both). An earlier encoder compiled for Tensor G6 with `google_tensor_truncation_type="bfloat16"` gave 0.0241 (0.99618), and that output alone, through the adapter and decoder on the CPU, wrote "Fred" and "India".

- LFM2.5-Audio-1.5B-JP, the same stages and checks with `jp_qa` as a fifth prompt:
  - `reference`: all five prompts end with a stop id. This checkpoint answers the transcription request on the English clip with a description of it, through 29 steps where the two best tokens are under 0.3 apart (the closest 0.003); the question gets "India", `jp_qa` "日本の首都は東京です。17 + 25 = 32。". `parity`: the greedy tokens of the transcription, the question and the arithmetic prompt equal those of the float32 model in PyTorch, first-step logits correlating at 0.9994 to 0.9995.
  - The CPU bundle through `litert-lm run`: 3 of 5 equal to `reference.json` (the question, the passage and `jp_qa`); the transcription differs at step 11 and the arithmetic prompt at step 7, where the reference's two best tokens are 0.056 and 0.145 apart.
  - The compile stages: as for LFM2.5-Audio-1.5B, every operator on the NPU (Tensor G6: 2,128, 1,123 and 2,535; SM8850: 253 `FULLY_CONNECTED` on their int8 weight), both bundles read back equal to their sources.
  - On the Galaxy S26 Ultra 5 of 5; on the Pixel 11 Pro 4 of 5: the transcription follows the reference for 54 steps and differs at step 55, where its two best tokens are 0.009 apart.

## Files

| File | What |
|---|---|
| `lfm2_5_audio_extension.py` | The out-of-tree `ModelExtension` for LFM2.5-Audio: the model, the audio encoder and adapter above, the audio input settings and the template |
| `lfm2_5_audio_extension_test.py` | The log-mel against NeMo's front end on a padded clip, builtin operators only and no constant below 2^-14 in a small encoder and adapter, the encoder settings check, and the metadata through the stock resolver with the text recipe's extension; CPU, no download |
| `build_lfm2_5_audio.py` | The five stages |
| `verify_lfm2_5_audio.py` | `reference` (the test clip and CPU references), `parity` (the export against the float32 model in PyTorch) and `compare` (the phone's replies against the references) |
| `recipe_fp16.json` | litert-quantizer's `float_casting` of fully connected weights to 16-bit floats |
