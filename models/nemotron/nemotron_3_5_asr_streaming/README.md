# NVIDIA Nemotron-3.5-ASR-Streaming-0.6B (LiteRT Omni)

On-device LiteRT-LM exporter, C++ streaming runtime, and standalone CLI runner
for
[nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b),
a cache-aware streaming FastConformer-RNNT **Speech-to-Text (ASR)** model
supporting low-latency chunked transcription across 32+ languages with automatic
language identification (`"auto"`, prompt ID `101`) or explicit BCP-47 language
conditioning.

## Architecture & `.litertlm` Bundle Sections

An exported `.litertlm` bundle contains **3 sections**:

<!-- mdformat off(prevent table wrapping) -->

| Section / Key | Bundle Section Type | Description |
| :--- | :--- | :--- |
| `Speech2TextMetadataProto` | Metadata protobuf | `Speech2TextMetadata` with `litert.lm.proto.Nemotron35AsrStreaming` packed into `asr_model_type.custom_model` (field `100`). |
| `HF_Tokenizer_Zlib` | Tokenizer | Compressed Hugging Face `tokenizer.json` (Metaspace BPE vocabulary plus language tags `<xx-XX>`). |
| `tf_lite_encoder_decoder` | `TFLiteModel` | Multi-signature TFLite model exposing `encode`, `predict`, and `joint` subgraphs. |

<!-- mdformat on -->

### Subgraph Signature & Tensor Contracts

All runtime stages resolve signature inputs and outputs strictly by tensor name
(with no positional fallback). For lookahead `r = num_lookahead_tokens` (default
`r = 3`, `C = r + 1 = 4` subsampled encoder frames = `320 ms` per chunk;
subsampling factor `S = 8`):

<!-- mdformat off(prevent table wrapping) -->

| Signature | Direction | Tensor Name | Shape (Default `r = 3`) | Type | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `encode` | Input | `mel_chunk` | `[1, 8 * C, 128]` (`[1, 32, 128]`) | `float32` | Streaming Slaney log-mel chunk (`7` leading zeros prepended on Chunk 0). |
| `encode` | Input | `is_first_chunk` | `[1]` | `float32` | `1.0` on Chunk 0, `0.0` on subsequent chunks. |
| `encode` | Input | `cache_k` | `[24, 8, 56, 128]` | `float32` | Left-context self-attention key cache (`W = 56`). |
| `encode` | Input | `cache_v` | `[24, 8, 56, 128]` | `float32` | Left-context self-attention value cache (`W = 56`). |
| `encode` | Input | `cache_conv` | `[24, 1, 1024, 8]` | `float32` | Causal depthwise Conv1d state (`kernel_size - 1 = 8`). |
| `encode` | Input | `sub_cache_0` | `[1, 1, 1, 131]` | `float32` | Stage-0 causal 2D subsampling cache. |
| `encode` | Input | `sub_cache_1` | `[1, 256, 1, 68]` | `float32` | Stage-1 causal 2D subsampling cache. |
| `encode` | Input | `sub_cache_2` | `[1, 256, 1, 36]` | `float32` | Stage-2 causal 2D subsampling cache. |
| `encode` | Input | `cache_len` | `[1]` | `int32` | Valid cached encoder frames in `[0, 56]`, clamped at `56`. |
| `encode` | Input | `prompt_one_hot` | `[1, 128]` | `float32` | One-hot language prompt vector (`1.0` at `prompt_id`, default `101` `"auto"`). |
| `encode` | Output | `enc_out` | `[1, C, 640]` (`[1, 4, 640]`) | `float32` | Prompt-conditioned projected encoder frames. |
| `encode` | Output | `cache_k_out`, `cache_v_out`, `cache_conv_out`, `sub_cache_{0,1,2}_out` | Same as corresponding inputs | `float32` | Updated streaming caches ping-ponged into the next chunk. |
| `predict` | Input | `token_id` | `[1, 1]` | `int32` | Previous non-blank token ID (primed once per stream with `blank_token_id = 13087`). |
| `predict` | Input | `h_in`, `c_in` | `[2, 1, 640]` | `float32` | 2-layer LSTM hidden and cell states. |
| `predict` | Output | `dec_out` | `[1, 640]` | `float32` | Projected prediction network state. |
| `predict` | Output | `h_out`, `c_out` | `[2, 1, 640]` | `float32` | Updated LSTM hidden and cell states. |
| `joint` | Input | `enc_frame`, `dec_out` | `[1, 640]` | `float32` | Single-frame encoder state and cached prediction state. |
| `joint` | Output | `logits` | `[1, 13088]` | `float32` | RNN-T joint vocabulary logits (`13087` BPE tokens + `blank_token_id = 13087`). |

<!-- mdformat on -->

### Key Audio & Decoding Parameters

*   **Audio frontend**: 16 kHz mono PCM (auto-resampled when
    `AudioInputMetadata` specifies another sample rate), continuous 1-sample
    pre-emphasis (`0.97`), centered symmetric Hann window (`periodic = false`,
    `win_length = 400`, `hop_length = 160`, `n_fft = 512`), 128-bin
    Slaney-normalized mel filterbank (`0..8000 Hz`), `log(mel + 2^-24)`, and
    **zero mel normalization** via `AudioPreprocessorMiniAudio`.
*   **Streaming framing**: Chunk 0 prepends `7` zero mel frames to `1 + 8 * r`
    real mel frames; subsequent chunks consume `8 * (r + 1)` real mel frames;
    end of stream pads post-preemphasis tail zeros (up to `40` samples to
    complete the final valid STFT window) and forwards `valid_enc_frames` so
    `RnntDecoderStage` does not decode padded tail frames. Note that `encode`
    runs fixed static chunk size `C = r + 1` with zero-padded trailing mel
    frames on the final partial chunk, so valid frames in that final chunk can
    attend to zero-padded frames within the same chunk.
*   **Hardware split**: When `--backend=gpu`, `encode` compiles on GPU while
    single-step `predict` and `joint` compile on CPU (XNNPACK) to avoid
    per-token GPU dispatch overhead.
*   **Language conditioning**: `Speech2TextSessionConfig.language` resolves
    codes through the 121-entry `prompt_dictionary` (matching upstream
    `DEFAULT_PROMPT_DICTIONARY`, defaulting to `"auto"` = `101` when unset).
    BCP-47 locales (such as `"en-US"`, `"zh-CN"`, `"ja-JP"`, `"ko-KR"`,
    `"th-TH"`, `"vi-VN"`) and the 21 upstream bare codes (such as `"en"`,
    `"es"`, `"de"`, `"fr"`, `"ko"`) are supported; languages without bare
    entries upstream (such as `"zh-CN"`, `"ja-JP"`, `"th-TH"`, `"vi-VN"`,
    `"he-IL"`, `"id-ID"`) require full BCP-47 tags.
*   **Streaming detokenization**: Subword pieces are held until ASCII whitespace
    boundaries or CJK sentence-ending punctuation (`。`, `！`, `？`); unpunctuated
    CJK text is buffered until sentence punctuation or stream flush (`Flush()`).

## Directory Layout

```text
models/nemotron/nemotron_3_5_asr_streaming/
├── README.md                                          # This file
├── export/
│   ├── requirements.txt                               # Standalone pip/venv dependencies (litert-torch-nightly)
│   ├── modules.py                                     # Exportable FastConformer encode, unrolled LSTMCell predict, joint
│   ├── nemotron_3_5_asr_streaming.py                  # AsrModel wrapper, 655-key check, TFLite export & .litertlm bundling
│   ├── extension.py                                   # Out-of-tree export_hf ModelExtension registration & Python export() API
│   ├── export_main.py                                 # CLI entrypoint for exporting checkpoints to .litertlm
│   ├── test_nemotron_3_5_asr_streaming.py             # HF Transformers parity (r in {0,3,6,13}), CompiledModel & peek tests
│   └── export_and_run_test.py                         # Cross-language E2E test (requires Bazel runfiles; see below)
└── runner/
    ├── BUILD                                          # Proto, per-stage cc_library, runner, and cc_test targets
    ├── nemotron_3_5_asr_streaming.proto               # Nemotron35AsrStreaming protobuf schema (custom_model = 100)
    ├── nemotron_3_5_asr_streaming_model_config.{h,cc} # Constants, 121-entry prompt dictionary, config validation
    ├── io_types.h                                     # Inter-stage MelChunk, EncoderChunk, DecodedTokensChunk structs
    ├── streaming_mel_frontend_stage.{h,cc,_test.cc}   # Continuous pre-emphasis + Slaney log-mel chunking stage
    ├── streaming_conformer_stage.{h,cc,_test.cc}      # Stateful FastConformer encode + cache ping-pong stage
    ├── rnnt_decoder_stage.{h,cc,_test.cc}             # Greedy RNN-T predict/joint decoding stage
    ├── streaming_detokenizer_stage.{h,cc,_test.cc}    # Word/CJK-boundary streaming BPE detokenizer stage
    ├── nemotron_3_5_asr_streaming_factory.{h,cc}      # Split encoder/decoder compilation and pipeline wiring
    ├── nemotron_3_5_asr_streaming.cc                  # Metadata unpack, CAS session lease, OmniRegistry registration
    ├── nemotron_3_5_asr_streaming_test_utils.{h,cc}   # Synthetic multi-signature .litertlm and WAV test builders
    ├── nemotron_3_5_asr_streaming_test.cc             # OmniRegistry, OmniEngine sync/async, and lease tests
    └── nemotron_3_5_asr_streaming_runner_test.cc      # In-process runner and posix_spawn CLI binary tests
```

## Export to `.litertlm`

Export `nvidia/nemotron-3.5-asr-streaming-0.6b` directly from Hugging Face (or a
local checkpoint directory) into a 3-section `.litertlm` bundle. No
`nemo_toolkit` installation is required.

Create a virtual environment, install `export/requirements.txt` (requires
`litert-torch-nightly`, which pulls matching `litert-lm-builder-nightly`
and `ai-edge-litert-nightly`, plus `transformers>=5.0.0` with
`nemotron3_5_asr` support),
generate the `nemotron_3_5_asr_streaming_pb2.py` protobuf bindings from the repository root, and
run the exporter module:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r models/nemotron/nemotron_3_5_asr_streaming/export/requirements.txt

protoc --python_out=. models/nemotron/nemotron_3_5_asr_streaming/runner/nemotron_3_5_asr_streaming.proto

# Default INT8 weight-quantized export (dynamic_wi8_afp32, ~640 MB, r = 3 -> 320 ms chunks)
HF_HOME=/tmp/hf_cache python3 -m models.nemotron.nemotron_3_5_asr_streaming.export.export_main \
  --model=nvidia/nemotron-3.5-asr-streaming-0.6b \
  --output_dir=/tmp/nemotron_3_5_asr_streaming_out \
  --num_lookahead_tokens=3 \
  --quantization_recipe=dynamic_wi8_afp32
```

Supported `--num_lookahead_tokens` values (`C = r + 1` encoder frames per
chunk): `0` (`80 ms`), `3` (`320 ms`, default), `6` (`560 ms`), and `13`
(`1120 ms`). Pass `--dry_run=True` to inspect the resolved export plan without
loading weights, or `--quantization_recipe=none` for an unquantized FP32 export.

## Run Inference

Registered `--model_name` values: `nemotron-3.5-asr-streaming-0.6b` (canonical),
`nvidia/nemotron-3.5-asr-streaming-0.6b`, `nemotron_3_5_asr_streaming`,
`nemotron-asr-streaming`.

> **Tip (filename auto-detection):** If the `.litertlm` filename contains a
> registered alias (for example, `nemotron-3.5-asr-streaming-0.6b.litertlm` or
> `nemotron_3_5_asr_streaming.litertlm`), you can omit `--model_name`.

```bash
bazel run --config=omni -c opt \
  //models/nemotron/nemotron_3_5_asr_streaming/runner:nemotron_3_5_asr_streaming_runner -- \
  --model_path=/tmp/nemotron_3_5_asr_streaming_out/model.litertlm \
  --model_name=nemotron-3.5-asr-streaming-0.6b \
  --audio_path=/tmp/input_16k.wav \
  --backend=cpu \
  --num_threads=4 \
  --output_path=/tmp/transcript.txt
```

Common runtime flags include `--backend` (`cpu`, `gpu`, or `npu`; default
`cpu`), `--num_threads` (default `4`), and `--cache_dir` (pass `:nocache` to
disable on-disk backend caching). C++ callers using `OmniEngine::Create` can
also pass `litert::lm::proto::Speech2TextSessionConfig` with `language` set to a
target locale (for example, `"en-US"`, `"zh-CN"`, or `"auto"`).

## Hermetic Tests

```bash
# C++ per-stage, OmniEngine/OmniRegistry integration, and CLI runner tests
bazel test --config=omni //models/nemotron/nemotron_3_5_asr_streaming/runner:all

# Python exporter unit tests (inside the venv with requirements.txt installed
# and nemotron_3_5_asr_streaming_pb2.py generated via protoc)
python3 -m models.nemotron.nemotron_3_5_asr_streaming.export.test_nemotron_3_5_asr_streaming
```

> **Note:** `export/export_and_run_test.py` looks up compiled `export_main` and
> `nemotron_3_5_asr_streaming_runner` binaries via Bazel runfiles (`TEST_SRCDIR`) and is not
> runnable directly under the standalone `pip`/`venv` workflow yet. For manual
> end-to-end verification, run `export_main` in the `venv` and invoke
> `bazel run --config=omni //models/nemotron/nemotron_3_5_asr_streaming/runner:nemotron_3_5_asr_streaming_runner`
> on the resulting `.litertlm` bundle.
