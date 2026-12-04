# Mistral Voxtral-Mini-4B-Realtime-2602 (LiteRT Omni)

Out-of-tree LiteRT-LM Omni streaming speech-to-text (`Speech2Text`) runtime for
[`mistralai/Voxtral-Mini-4B-Realtime-2602`](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602).

## Overview

`Voxtral-Mini-4B-Realtime-2602` is a ~4.4B-parameter causal streaming ASR model
combining a 0.97B causal sliding-window Whisper-style audio encoder with a 3.4B
Mistral delayed-streams autoregressive language model decoder (`480 ms` = 6
audio tokens of lookahead at 12.5 Hz) across 13 languages (`ar`, `de`, `en`,
`es`, `fr`, `hi`, `it`, `ja`, `ko`, `nl`, `pt`, `ru`, `zh`).

Registered `OmniEngine` model names (`session_config_type_id = "Speech2Text"`):

*   `voxtral-mini-4b-realtime-2602` (canonical)
*   `voxtral_mini_4b_realtime`
*   `voxtral-realtime`
*   `mistralai/Voxtral-Mini-4B-Realtime-2602`

## Pipeline Architecture

```mermaid
flowchart LR
  PCM["16 kHz Mono PCM Stream"] --> MEL["StreamingMelStage\n128-bin Slaney Log-Mel\n[1, 128, 8] / 80 ms"]
  MEL --> ENC["CausalAudioEncoderStage\ntf_lite_audio_encoder\n[1, 1, 3072] / 80 ms"]
  ENC --> DEC["DelayedStreamsDecoderStage\ntf_lite_text_embedder +\ntf_lite_llm_backbone"]
  DEC --> TXT["Word-Aligned TextOutput"]
```

1.  **`StreamingMelStage`**: Resamples mono PCM to 16 kHz, prepends
    `left_pad_tokens * 1280` (`40,960`) silence samples before chunk 0, computes
    a centered 400-point periodic Hann power STFT (`hop_length = 160`, dropping
    the trailing frame) over 128 Slaney mel filters, applies Voxtral's fixed
    `global_log_mel_max = 1.5` normalization (`log10(max(mel, 1e-10))`,
    `max(log_spec, -6.5)`, `(x + 4.0) / 4.0`), and emits `[1, 128, 8]` mel
    chunks. On stream end or flush, aligns the real PCM sample count to `1280`
    and appends `(delay_tokens + 1 + right_pad_extra_tokens) * 1280` (`21,760`)
    silence samples.
2.  **`CausalAudioEncoderStage`**: Runs `tf_lite_audio_encoder` (`"encode"`
    signature) with strict named tensor resolution and zero-copy ping-pong
    double buffering over the two causal `Conv1d` history buffers and the
    750-frame sliding-window KV cache, advancing `pos` by `4` (50 Hz frames) per
    80 ms audio token.
3.  **`DelayedStreamsDecoderStage`**: Buffers the initial
    `left_pad_tokens + delay_tokens + 1` (`39`) audio token embeddings, sums
    them element-wise with `text_embed([1] + [32] * 38)` (`<s>` followed by 38
    `[STREAMING_PAD]` tokens), executes `Prefill` plus an initial greedy
    `Decode` step, and then decodes 1 greedy token per incoming 80 ms
    `audio_embed` using `audio_embed[t] + text_embed(prev_token)`. Filters all
    control/special tokens (`< num_special_tokens`, default `1000`, including
    `[STREAMING_PAD]` = `32` and `[STREAMING_WORD]` = `33`), stops on `</s>`
    (`2`), and emits word-boundary-aligned `TextOutput` chunks.

## Runtime Limits & Behavior

*   **One utterance per `Reset()`**: `EndOfInput` / `EndOfInputTurn` finalizes
    the active utterance; call `OmniSession::Reset()` before feeding a new
    utterance.
*   **Maximum stream duration**: At the default `max_cache_length = 2048` (12.5
    Hz tokens), decoding caps at ~164 s of total stream (including 2.56 s of
    left padding) and drops any remaining audio with a warning.
*   **Early EOS**: If the decoder emits `</s>` before stream end, remaining
    audio is dropped with a warning.
*   **CJK chunk buffering**: Chinese and Japanese transcripts are held until
    fullwidth sentence punctuation (`。`, `！`, `？`) or stream flush so downstream
    space-joining does not split adjacent CJK characters.

## `.litertlm` Bundle Contract

The `.litertlm` bundle carries `Speech2TextMetadataProto` (with
`sample_rate_hz`, `vocab_size`, `decode_stop_token_id`, and
`asr_model_type.custom_model` packing `litert.lm.proto.VoxtralRealtime`),
`HF_Tokenizer_Zlib` (Mistral Tekken 131,072-token BPE `tokenizer.json`), and
three `TFLiteModel` sections (with optional external `TFLiteWeights`):

<!-- mdformat off(prevent table wrapping) -->

| Section `model_type` | Signature(s) | Inputs | Outputs |
| :--- | :--- | :--- | :--- |
| `tf_lite_audio_encoder` | `encode` | `mel` `Float32 [1, 128, 8]`, `conv1_state` `Float32 [1, 128, 2]`, `conv2_state` `Float32 [1, 1280, 1]`, `cache_k` `Float32 [1, 1024, 750, 64]`, `cache_v` `Float32 [1, 1024, 750, 64]`, `pos` `Int32 [1]` | `audio_embeds` `Float32 [1, 1, 3072]`, `conv1_state_out` `Float32 [1, 128, 2]`, `conv2_state_out` `Float32 [1, 1280, 1]`, `cache_k_out` `Float32 [1, 1024, 750, 64]`, `cache_v_out` `Float32 [1, 1024, 750, 64]` |
| `tf_lite_text_embedder` | `embed` | `token_ids` `Int32 [1, 1]` | `embeddings` `Float32 [1, 1, 3072]` |
| `tf_lite_llm_backbone` | `prefill_*`, `decode` | `embeddings` `Float32 [1, T, 3072]`, `input_pos` `Int32 [T]`, `mask`, KV cache tensors (adaptive RMSNorm conditioning pre-baked at `delay_tokens = 6`) | `logits` `Float32 [1, 1, 131072]` (on `decode`), updated KV cache tensors |

<!-- mdformat on -->

## Directory Layout

```text
models/voxtral/voxtral_mini_4b_realtime/
├── README.md                                        # Overview, bundle contract, export, and CLI usage
├── export/
│   ├── requirements.txt                             # Standalone pip/venv dependencies (litert-torch-nightly)
│   ├── modules.py                                   # Causal streaming audio encoder, AdaRMSNorm fold, Tekken converter
│   ├── voxtral_mini_4b_realtime.py                  # 3-subgraph Converter V2/V1 exporter & .litertlm bundler
│   ├── extension.py                                 # Out-of-tree ModelExtension auto-discovery registration
│   ├── export_main.py                               # Fire CLI entrypoint for exporting .litertlm bundles
│   ├── test_voxtral_mini_4b_realtime.py             # HF parity, Tekken roundtrip, CompiledModel, & peek tests
│   └── export_and_run_test.py                       # Cross-language E2E test (requires Bazel runfiles; see below)
└── runner/
    ├── BUILD                                        # Proto, per-stage cc_library, runner, and cc_test targets
    ├── voxtral_mini_4b_realtime.proto               # VoxtralRealtime protobuf schema (custom_model = 100)
    ├── voxtral_mini_4b_realtime_model_config.{h,cc} # Architectural constants, config struct, and validation
    ├── io_types.h                                   # Inter-stage mel chunk and audio token structs
    ├── streaming_mel_stage.{h,cc,_test.cc}          # 16 kHz Slaney log-mel streaming frontend stage
    ├── causal_audio_encoder_stage.{h,cc,_test.cc}   # Stateful causal sliding-window audio encoder stage
    ├── delayed_streams_decoder_stage.{h,cc,_test.cc} # Delayed-streams autoregressive LLM decoder stage
    ├── voxtral_mini_4b_realtime_factory.{h,cc}      # ModelResources compilation and 3-stage pipeline wiring
    ├── voxtral_mini_4b_realtime.cc                  # Metadata unpack, session lease, OmniRegistry registration
    ├── voxtral_mini_4b_realtime_test_utils.{h,cc}   # Synthetic .litertlm and WAV builders for hermetic tests
    ├── voxtral_mini_4b_realtime_test.cc             # Factory and OmniEngine/OmniRegistry integration tests
    └── voxtral_mini_4b_realtime_runner_test.cc      # In-process runner and posix_spawn CLI binary tests
```

## Export

The exporter converts a HuggingFace `mistralai/Voxtral-Mini-4B-Realtime-2602`
checkpoint (preferring `model.safetensors` over Mistral's legacy
`consolidated.safetensors`), folds the fixed `delay_tokens = 6` adaptive RMSNorm
conditioning into `post_attention_layernorm.weight`, converts `tekken.json` to
HuggingFace ByteLevel BPE `tokenizer.json` without requiring `mistral-common`,
and bundles `tf_lite_audio_encoder`, `tf_lite_text_embedder`,
`tf_lite_llm_backbone`, `HF_Tokenizer_Zlib`, and `Speech2TextMetadataProto` into
a single `.litertlm` file.

Create a virtual environment, install `export/requirements.txt` (requires
`litert-torch-nightly`, which pulls matching `litert-lm-builder-nightly`
and `ai-edge-litert-nightly`, plus `transformers>=5.0.0`),
generate the `voxtral_mini_4b_realtime_pb2.py` protobuf bindings from the repository root, and
run the exporter module:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r models/voxtral/voxtral_mini_4b_realtime/export/requirements.txt

protoc --python_out=. models/voxtral/voxtral_mini_4b_realtime/runner/voxtral_mini_4b_realtime.proto

HF_HOME=/tmp/hf_cache python3 -m models.voxtral.voxtral_mini_4b_realtime.export.export_main \
  --model=mistralai/Voxtral-Mini-4B-Realtime-2602 \
  --output_dir=/tmp/voxtral_export \
  --output_name=voxtral_mini_4b_realtime.litertlm \
  --quantization_recipe=dynamic_wi4b32_afp32 \
  --cache_length=2048 \
  --delay_tokens=6 \
  --use_v2=True
```

Key exporter flags:

*   `--quantization_recipe`: Default `dynamic_wi4b32_afp32` (4-bit blockwise-32
    weights, FP32 activations). Pass `none` for FP32.
*   `--audio_encoder_quantization_recipe` / `--embedder_quantization_recipe`:
    Optional per-subgraph recipe overrides.
*   `--cache_length`: Maximum LLM KV cache length (default `2048`, ~164 s).
*   `--delay_tokens`: Fixed delayed-streams lookahead baked into AdaRMSNorm
    (default `6` = 480 ms).
*   `--externalize_weights=True`: Moves TFLite buffers into `TFLiteWeights`
    sections and deduplicates shared weights across subgraphs (recommended for
    unquantized or >2 GiB exports).
*   `--dry_run=True`: Prints the resolved export plan without running
    conversion.

## Run Inference

> **Tip (filename auto-detection):** If the `.litertlm` filename contains a
> registered alias (for example, `voxtral-mini-4b-realtime-2602.litertlm` or
> `voxtral_mini_4b_realtime.litertlm`), `--model_name` can be omitted.

```bash
bazel run --config=omni -c opt \
  //models/voxtral/voxtral_mini_4b_realtime/runner:voxtral_mini_4b_realtime_runner -- \
  --model_name=voxtral-mini-4b-realtime-2602 \
  --model_path=/tmp/voxtral_export/voxtral_mini_4b_realtime.litertlm \
  --audio_path=/path/to/audio_16khz.wav \
  --language=auto \
  --backend=cpu \
  --output_path=/tmp/transcript.txt
```

## Hermetic Tests

```bash
# C++ runtime tests (Linux and macOS)
bazel test --config=omni //models/voxtral/voxtral_mini_4b_realtime/runner:all

# Python exporter unit tests (inside the venv with requirements.txt installed
# and voxtral_mini_4b_realtime_pb2.py generated via protoc)
python3 -m models.voxtral.voxtral_mini_4b_realtime.export.test_voxtral_mini_4b_realtime
```

> **Note:** `export/export_and_run_test.py` looks up compiled `export_main` and
> `voxtral_mini_4b_realtime_runner` binaries via Bazel runfiles (`TEST_SRCDIR`) and is not
> runnable directly under the standalone `pip`/`venv` workflow yet. For manual
> end-to-end verification, run `export_main` in the `venv` and invoke
> `bazel run --config=omni //models/voxtral/voxtral_mini_4b_realtime/runner:voxtral_mini_4b_realtime_runner`
> on the resulting `.litertlm` bundle.
