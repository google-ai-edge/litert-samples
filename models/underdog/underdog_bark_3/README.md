# Underdog Bark 3.0 (LiteRT Omni)

C++ runtime and standalone CLI runner for
[LoyalAI/Underdog-Bark-3.0](https://huggingface.co/LoyalAI/Underdog-Bark-3.0), a
0.6B English FastConformer-TDT **Speech-to-Text (ASR)** model with punctuation
and capitalization. The Plus and Pro variants share the same architecture and run
with the same binary.

## Architecture & `.litertlm` Bundle Sections

A `.litertlm` bundle contains **3 sections**:

<!-- mdformat off(prevent table wrapping) -->

| Section / Key | Bundle Section Type | Description |
| :--- | :--- | :--- |
| `Speech2TextMetadataProto` | Metadata protobuf | `Speech2TextMetadata` with `litert.lm.proto.UnderdogBark3` packed into `asr_model_type.custom_model` (field `100`). |
| `HF_Tokenizer_Zlib` | Tokenizer | Compressed Hugging Face `tokenizer.json` (Metaspace BPE). |
| `tf_lite_encoder_decoder` | `TFLiteModel` | Multi-signature TFLite model with the audio frontend, the encoder, and the decoder. |

<!-- mdformat on -->

### Subgraph Signature & Tensor Contracts

All runtime stages resolve signature inputs and outputs strictly by tensor name.
The frontend and the encoder have one signature per window size. `T` is the
number of mel frames in the window: `1000` (10 s) or `3000` (30 s).

<!-- mdformat off(prevent table wrapping) -->

| Signature | Direction | Tensor Name | Shape | Type | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `features_{T}` | Input | `audio` | `[1, 160 * T]` | `float32` | 16 kHz mono PCM, zero-padded at the end. |
| `features_{T}` | Input | `n_valid` | `[1]` | `int32` | Number of valid samples. |
| `features_{T}` | Output | `features` | `[1, 128, T]` | `float32` | Normalized log-mel features. |
| `features_{T}` | Output | `mel_mask` | `[1, T]` | `float32` | `1.0` for valid mel frames, `0.0` for padding. |
| `encode_{T}` | Input | `features`, `mel_mask` | As above | `float32` | Outputs of `features_{T}`. |
| `encode_{T}` | Output | `enc` | `[1, T / 8, 640]` | `float32` | Projected encoder frames (80 ms each). |
| `predict` | Input | `token` | `[1, 1]` | `int32` | Previous token ID (`blank_token_id = 8192` at the start of a window). |
| `predict` | Input | `h`, `c` | `[2, 1, 640]` | `float32` | LSTM hidden and cell states. |
| `predict` | Output | `dec_out` | `[1, 640]` | `float32` | Projected prediction network state. |
| `predict` | Output | `h_out`, `c_out` | `[2, 1, 640]` | `float32` | Updated LSTM states. |
| `joint` | Input | `enc_frame`, `dec_out` | `[1, 640]` | `float32` | One encoder frame and the prediction state. |
| `joint` | Output | `logits` | `[1, 8198]` | `float32` | `8193` token logits followed by `5` duration logits. |

<!-- mdformat on -->

### Key Audio & Decoding Parameters

*   **Audio frontend**: pre-emphasis, STFT, mel filterbank, and per-feature
    normalization are part of the `features_{T}` graphs, so the runtime only
    passes 16 kHz mono samples.
*   **Windows**: audio is cut into consecutive windows of up to `479840` samples
    and each window is transcribed on its own. A window uses the smallest
    signature that holds it, so short clips run the 10 s encoder. Text is
    emitted once per window.
*   **Decoding**: greedy Token-and-Duration Transducer (TDT) search. Each joint
    step predicts a token and how many encoder frames to advance. At most `10`
    tokens are emitted on one frame.
*   **Hardware split**: with `--backend=gpu`, only the encoder runs on the GPU.
    The frontend and the single-step `predict` and `joint` graphs run on the CPU.
    The GPU encoder defaults to FP32 because its activations exceed the FP16
    range.

## Directory Layout

```text
models/underdog/underdog_bark_3/
├── README.md                             # This file
└── runner/
    ├── BUILD                             # Proto, per-stage cc_library, runner, and cc_test targets
    ├── underdog_bark_3.proto             # UnderdogBark3 protobuf schema (custom_model = 100)
    ├── underdog_bark_3_model_config.{h,cc}  # Constants, tensor names, and config validation
    ├── io_types.h                        # Inter-stage structs
    ├── mel_frontend_stage.{h,cc,_test.cc}   # Audio windowing and features_{T}
    ├── encoder_stage.{h,cc,_test.cc}     # encode_{T}
    ├── tdt_decoder_stage.{h,cc,_test.cc} # Greedy TDT search with predict and joint
    ├── detokenizer_stage.{h,cc,_test.cc} # Token IDs to text
    ├── underdog_bark_3_factory.{h,cc}    # Model compilation and pipeline wiring
    ├── underdog_bark_3.cc                # OmniRegistry registration
    ├── underdog_bark_3_test_utils.{h,cc} # Synthetic bundles and fake runners
    ├── underdog_bark_3_test.cc           # OmniRegistry, OmniEngine, and metadata tests
    └── underdog_bark_3_runner_test.cc    # In-process and CLI binary tests
```

## Run Inference

Registered `--model_name` values: `underdog-bark-3.0` (canonical),
`LoyalAI/Underdog-Bark-3.0`, `underdog_bark_3`, `underdog-bark`.

> **Tip (filename auto-detection):** If the `.litertlm` filename contains a
> registered name (for example, `underdog-bark-3.0.litertlm`), you can omit
> `--model_name`.

```bash
bazel run --config=omni -c opt \
  //models/underdog/underdog_bark_3/runner:underdog_bark_3_runner -- \
  --model_path=/tmp/underdog_bark_3_out/model.litertlm \
  --model_name=underdog-bark-3.0 \
  --audio_path=/tmp/input_16k.wav \
  --backend=cpu \
  --num_threads=4 \
  --output_path=/tmp/transcript.txt
```

Common runtime flags include `--backend` (`cpu` or `gpu`; default `cpu`),
`--num_threads` (default `4`), and `--cache_dir` (pass `:nocache` to disable
on-disk backend caching).

## Hermetic Tests

```bash
bazel test --config=omni //models/underdog/underdog_bark_3/runner:all
```
