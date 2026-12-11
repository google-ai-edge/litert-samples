# LFM3-Audio-2B for the Google Tensor G6 NPU

Scripts that build [LiquidAI/LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) (revision `9d49701c`, the CPU/GPU recipe's) into one `.litertlm` bundle for the NPU of Google Tensor G6 (`SocModel.TENSOR_G6`), run by [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)'s NPU executor, with text and speech in and text out. They put together two recipes and add only the audio section's changes for the TPU:

- the text decoder, its export settings and its compile come from the LFM3-1.7B Tensor G6 recipe, [`../../lfm3_1_7b/google_tensor_g6/`](../../lfm3_1_7b/google_tensor_g6/): int8 weights, prefill calls of 128 tokens, a 2,048-token cache with ring caches of 256 in the 5 sliding-window layers, compiled with 16-bit float activations;
- the audio section, the model type and the template check come from the CPU/GPU recipe, [`../converted/`](../converted/): raw 16 kHz PCM in windows of 3,000 rows of 160 samples (30 s), the log-mel in the graph, one audio token per 8 rows;
- this folder splits that audio section in two, as LiteRT-LM's NPU executor runs it, and changes the encoder so that the TPU compiles it ([below](#what-the-extension-changes-and-why)): the encoder keeps float32 weights and is compiled with bfloat16 activations; the projector runs on the CPU as the adapter, with its weights in 16-bit floats.

Speech out (the CPU/GPU recipe's [`../converted/speech/`](../converted/speech/)) is not part of the bundle.

The recipe is scripts only: no compiled model and no file of the Tensor SDK. You compile with your own Tensor SDK access and check your bundle against the CPU ([below](#check-a-bundle-on-a-compatible-tensor-g6-device)).

## Before you start

Everything the [LFM3-1.7B Tensor G6 recipe](../../lfm3_1_7b/google_tensor_g6/README.md#before-you-start) lists: the Tensor SDK for the compile stage, the Gemma terms for its option file, and litert-torch with [#1505](https://github.com/google-ai-edge/litert-torch/pull/1505) and [#1510](https://github.com/google-ai-edge/litert-torch/pull/1510), which the decoder needs. The audio encoder and the adapter need neither change.

## Environment

The [LFM3-1.7B Tensor G6 recipe's environment](../../lfm3_1_7b/google_tensor_g6/README.md#environment), and two more packages:

```bash
uv pip install pyarrow==26.0.1 soundfile==0.14.0
```

`verify_lfm3_audio_2b_g6.py` reads its test clip from the Parquet file of [hf-internal-testing/librispeech_asr_dummy](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) (revision `5be91486`), where it is stored as FLAC: utterance `1272-128104-0010` of LibriSpeech dev-clean, 5.6 s, "near the fire and the ornaments fred brought home from india on the mantel board". That repository states no license; LibriSpeech is [CC BY 4.0](https://www.openslr.org/12/).

## Build

Run from this folder, with the two recipes on the path: their scripts and extensions are imported by name.

```bash
export PYTHONPATH=$PWD/../converted:$PWD/../../lfm3_1_7b/google_tensor_g6
python lfm3_audio_g6_extension_test.py                                          # 9 tests, CPU, no weights
python build_lfm3_audio_2b_g6.py download export embedder --work out_audio_g6
<Tensor SDK environment>/bin/python build_lfm3_audio_2b_g6.py compile --work out_audio_g6
python build_lfm3_audio_2b_g6.py bundle --work out_audio_g6                     # out_audio_g6/LFM3-Audio-2B_Google_Tensor_G6.litertlm
python verify_lfm3_audio_2b_g6.py reference --work out_audio_g6                 # out_audio_g6/reference.json
python verify_lfm3_audio_2b_g6.py parity --work out_audio_g6                    # out_audio_g6/pytorch_vs_tflite_parity.json
```

| Stage | What it does | Writes |
|---|---|---|
| `download` | The checkpoint's 18 files that the CPU/GPU recipe downloads, the feature extractor's code included, and the LFM3-1.7B recipe's option file | `out_audio_g6/LFM3-Audio-2B/`, `out_audio_g6/Gemma3-1B-IT_Google_Tensor_G6.pb` |
| `export` | litert-torch's stock exporter with that recipe's `lfm3_g6_extension.py` and its flags, `lfm3_audio_g6_extension.py`, `--task=multimodal_lm --export_vision_encoder=False` and the checkpoint's `tokenizer.json`, with `PYTHONHASHSEED=0`. It answers yes to transformers' question whether to run the feature extractor's code, which the exporter loads without `trust_remote_code` | `out_audio_g6/export/` |
| `embedder` | That recipe's embedder stage; the float adapter with its two fully connected weights cast to 16-bit floats by `../converted/recipe_audio.json` | `out_audio_g6/export/embedder_direct.tflite`, `out_audio_g6/export/audio_adapter_fp16.tflite` |
| `compile` | The decoder as that recipe compiles it (`google_tensor_truncation_type="half"` and the option file); the float32 audio encoder (`audio_encoder.tflite`) with `aot_compile` for `TENSOR_G6` and `google_tensor_truncation_type="bfloat16"`, without the option file. Stops unless every operator goes to the TPU | `out_audio_g6/compiled/`, `out_audio_g6/compiled_audio_encoder/` |
| `bundle` | litert-lm-builder: the LlmMetadata, ExecutorMetadata, tokenizer, compiled decoder, embedder, compiled audio encoder, 16-bit adapter and auxiliary model, weights inside the graphs; reads the file back and compares every section with its source | `out_audio_g6/LFM3-Audio-2B_Google_Tensor_G6.litertlm` |

`--model DIR` and `--options FILE` use local copies instead of downloads. The checkpoint's folder must be named `LFM3-Audio-2B`, and the extensions go in by module name, for the reasons the LFM3-1.7B recipe gives.

The exporter also writes int8 copies of the audio encoder and the adapter (`audio_encoder_quantized.tflite`, `audio_adapter_quantized.tflite`) with its default audio recipe, `dynamic_wi8_afp32`; the bundle does not use them.

In this environment, on macOS arm64, the export and embedder stages give these bytes:

| File | Bytes | sha256 |
|---|---:|---|
| `model_quantized.tflite` | 1,752,783,616 | `ebafd6c57251cf2f5c9e757375f8df8df01bda2e4837514816430453c913427a` |
| `audio_encoder.tflite` | 440,892,352 | `9a9240cf93a02d833e9edaf92d3bb1c903d808f535f362c6314f5ff23ae690bc` |
| `audio_adapter_fp16.tflite` | 11,559,200 | `932725c7f618a576901cf67d157d296091481a74f59aae2fcb363b8abb474f80` |
| `embedder_direct.tflite` | 265,220,136 | `3a0a2cd74687df680451c4cdb0c8f2619da207983d3e46e565bbc7b0e008e214` |
| `auxiliary.tflite` | 115,632 | `88413a1b7bab45e16053e42e327bc4a0ac8b6f2f9a97231a752e94cbcae39ef1` |
| `executor_metadata.pb` | 2,346 | `d2bf447c4a5c0e02fd6b454b2725d107059a9c678f8cc42e0b09b580a15d4637` |
| `llm_metadata.pb` | 9,346 | `3bf1d0edee497c43555b26e8f758c0417f15c537972f9116b5dbff8ba03a15cd` |

Check a bundle by its replies, not by its hash.

## Check a bundle on a compatible Tensor G6 device

As in the [LFM3-1.7B recipe](../../lfm3_1_7b/google_tensor_g6/README.md#check-a-bundle-on-a-compatible-tensor-g6-device), with `--audio_backend=npu` and the test clip: `reference` writes `out_audio_g6/test_audio/librispeech_1272-128104-0010.wav` and `out_audio_g6/prompts/<name>.txt` for a transcription and a question about the clip, with `[audio:test_audio/<file>]` in front of the request, and for that recipe's two prompts.

```bash
adb shell mkdir -p /data/local/tmp/lfm3_audio
adb push litert_lm_advanced_main libLiteRtDispatch_GoogleTensor.so \
    out_audio_g6/LFM3-Audio-2B_Google_Tensor_G6.litertlm \
    out_audio_g6/prompts out_audio_g6/test_audio /data/local/tmp/lfm3_audio/
mkdir -p replies
for p in audio_transcribe audio_question arithmetic passage; do
  adb shell "cd /data/local/tmp/lfm3_audio && LD_LIBRARY_PATH=. ./litert_lm_advanced_main --backend=npu \
      --audio_backend=npu --model_path=LFM3-Audio-2B_Google_Tensor_G6.litertlm \
      --litert_dispatch_lib_dir=. --input_prompt_file=prompts/$p.txt --max_output_tokens=256" > replies/$p.txt
done
python verify_lfm3_audio_2b_g6.py compare --work out_audio_g6 --replies replies
```

`compare` is the LFM3-1.7B recipe's: on a difference it prints both texts there and how far apart the CPU's two best tokens were at that step. It takes out the CLI's `[thought]` markers, so a reply with a finished thought compares as the CPU's text with `<think>` and `</think>` taken out; the transcription and passage replies from the phone have one.

`reference` runs each prompt through the uncompiled export on the CPU as that recipe's reference does. The clip goes through `audio_encoder.tflite`, the float32 graph the compile stage reads, and `audio_adapter_fp16.tflite` in one window of 3,000 rows, as LiteRT-LM hands it over, and its 70 rows take the place of the 70 audio positions that the template's `<|audio|>` stands for. `parity` decodes the two audio prompts and the arithmetic prompt greedily with the float32 checkpoint in PyTorch, its own feature extractor in front, and compares the first 32 tokens with `reference.json`.

## What the extension changes, and why

`lfm3_audio_g6_extension.py` subclasses `../converted/lfm3_audio_extension.py`'s `Lfm3AudioExtension`, keeps its model type (`GenericModel` with raw 16 kHz PCM in and `<|audio|>` as the delimiter) and its check that the template writes an audio part as `<|audio|>`, and builds that recipe's audio section, then changes it. The decoder's changes are the LFM3-1.7B recipe's ([what it changes](../../lfm3_1_7b/google_tensor_g6/README.md#what-the-extension-changes-and-why)); its `lfm3_g6_extension.py` patches the audio model's language model as it patches LFM3-1.7B.

| Change | Why |
|---|---|
| `get_export_defaults` returns the decoder recipe's: the Jinja template and the NPU executor's handwritten sampler, masks and cache update | The exporter takes its defaults from the extensions of `model_type` and of `text_config` in config.json, and this checkpoint's config.json names the decoder's config `lfm`, so only this extension is asked |
| The stock split-cache prefill and decode, without that recipe's second output `hidden` | The NPU executor runs the split cache, which the decoder recipe patches; `hidden` feeds speech out, which the bundle does not have |
| The audio section as two graphs: the encoder (`audio` [1, 3000, 160] to `features` [1, 375, 768]) and the checkpoint's projector (`features` to `projected_features` [1, 375, 2048]), without the `mask` output | LiteRT-LM's audio executor runs the bundle's audio encoder and adapter, and without a `mask` output counts one audio token per 8 rows of the clip, rounded up |
| Each frame's validity from `ABS`, `MAXIMUM`, `MINIMUM` and multiplications: a sample of 16-bit PCM is 0 or at least 2^-15, so min(min(\|x\| x 256, 1) x 256, 1) is 0 or 1 | No `NOT_EQUAL` and no `CAST` |
| The mel power floored at 1e-12 before the log | No log of 0 on a silent frame; the log-mel's floor of -12 gives the same values |
| Each RMSNorm as the decoder recipe's plain operators on x / max\|x\| | No `odml.rms_norm` composite |
| Attention through `bmm_4d`, and `rotate_half` as the decoder recipe's matmul with a signed permutation | Builtin `BATCH_MATMUL`, no half-width slices of each head |
| The audio encoder compiled from its float32 graph with `google_tensor_truncation_type="bfloat16"` | bfloat16 keeps float32's exponent range for the log-mel and the encoder's activations |

The decoder recipe's patch replaces only the norms of the LFM3 decoder: the audio encoder's LFM2 layers keep theirs, so the audio section is built the same inside and outside that patch.

## Limits

- Text out only.
- One window of the encoder is 30 s; `verify_lfm3_audio_2b_g6.py` checks single turns with one clip shorter than that, whose length is a multiple of 1,280 samples (one audio token).
- The LFM3-1.7B recipe's limits: 2,048 tokens in all, audio included; greedy decoding only; single turns in the check; Tensor G6 only.

## Checked

- `lfm3_audio_g6_extension_test.py`: 9 of 9 on macOS arm64 (the encoder and adapter against the checkpoint's feature extractor, encoder and projector within 5.96e-8 on outputs up to 0.37, for clips of 13, 30 and 49 tokens; builtin operators only, no `NOT_EQUAL` or `CAST`; the G6 decoder extension composed and patching only the audio model's language model). In the same environment `../converted/lfm3_audio_extension_test.py` passes 15 of 15 and `../../lfm3_1_7b/google_tensor_g6/lfm3_g6_extension_test.py` 21 of 21.
- On macOS arm64 in the environment above:
  - The export and embedder stages give the seven hashes above, the same from two runs in different working directories.
  - `reference`: the transcription, the question and the arithmetic prompt end with a stop id. The transcription reads "Near the fire, and the ornaments Fred brought home from India on the mantelboard." after a short thought (the closest margin between the two best tokens 0.144); the question gets "India" (closest margin 5.996); the arithmetic prompt "2 + 2 = 4". The passage stops at the 256-token limit inside a thought that names the passage's founder, year and mayor.
  - `parity`: the greedy tokens of the float32 checkpoint equal `reference.json` for the transcription (32 tokens), the question (2) and the arithmetic prompt (8). The checkpoint takes the clip as 70 audio tokens, the count the reference and LiteRT-LM use.
- On Linux x86_64, from that export: the compile stage puts every operator on the TPU in one partition per signature (the decoder's 3,676 in `prefill_128` and 2,460 in `decode`, the audio encoder's 1,285 in `encode`), and each signature of the compiled graphs is one `DISPATCH_OP`; the bundle stage reads the eight sections back equal to their sources.
- That bundle on a Pixel 11 Pro by the steps in [Check a bundle](#check-a-bundle-on-a-compatible-tensor-g6-device), with stock LiteRT-LM (main at `aec2e807`, built for `android_arm64`) and LiteRT 2.4.0's `libLiteRtDispatch_GoogleTensor.so`: `compare` finds all four replies equal to `reference.json` (4 of 4): the transcription after a finished thought, the question, the arithmetic prompt, and the passage up to the 256-token limit inside its thought.

## Files

| File | What |
|---|---|
| `lfm3_audio_g6_extension.py` | The out-of-tree `ModelExtension` for `lfm3_audio`: the CPU/GPU recipe's with the audio section changes above |
| `lfm3_audio_g6_extension_test.py` | `ModelExtensionTestMixin` contract tests and four cases on the CPU/GPU recipe's tiny random LFM3-Audio: the encoder and adapter against the checkpoint's feature extractor, encoder and projector, builtin operators only, the export defaults, the decoder extension on the audio model |
| `build_lfm3_audio_2b_g6.py` | The five stages |
| `verify_lfm3_audio_2b_g6.py` | `reference` (the test clip and CPU references), `parity` (the references against the float32 checkpoint) and `compare` (the phone's replies against the references) |
