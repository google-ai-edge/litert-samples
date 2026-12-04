# OpenBMB VoxCPM1.5 (LiteRT Omni)

On-device C++ runtime for
[openbmb/VoxCPM1.5](https://huggingface.co/openbmb/VoxCPM1.5), a tokenizer-free
continuous-latent **Text-to-Speech (TTS)** model generating 44.1 kHz studio
audio in English (`en-US`) and Chinese (`zh-CN`).

## Architecture & `.litertlm` Bundle Sections

An exported `.litertlm` bundle contains **8 sections** (`1` metadata proto, `1`
tokenizer, and `6` TFLite subgraphs mapped onto standard
`Text2SpeechMetadata::TfLiteModelType` sections):

<!-- mdformat off(prevent table wrapping) -->

| Section / Key | Bundle Section Type | Signatures & Tensor Contract |
| :--- | :--- | :--- |
| `Text2SpeechMetadataProto` | Metadata protobuf | `Text2SpeechMetadata` with `litert.lm.proto.VoxCpm` packed into `tts_model_type.custom_model` (field `100`). |
| `HF_Tokenizer_Zlib` | Tokenizer | Compressed Hugging Face `tokenizer.json` (BPE vocabulary with CJK multi-character masking applied in `TextFrontendStage`). |
| `text_embedder` | `tf_lite_text_embedding` | Default (CPU): `token_ids [1, 1]` (`int32`) → `embeddings [1, 1, H]` (`float32`), with `scale_emb` folded into the embedding lookup. |
| `tslm` | `tf_lite_talker` | `prefill` (`inputs_embeds [1, T_prefill, H]`, `positions [1, T_prefill]`, `apply_fsq [1, T_prefill]`, `k_cache`, `v_cache`) & `decode` (`inputs_embeds [1, 1, H]`, `position [1]`, `apply_fsq [1]`, `k_cache`, `v_cache`) → `lm_hidden`, `dit_cond`, `stop_logits`, `k_cache_out`, `v_cache_out`. |
| `ralm` | `tf_lite_mtp_drafter` | `prefill` (`inputs_embeds [1, T_prefill, H]`, `positions [1, T_prefill]`, `k_cache`, `v_cache`) & `decode` (`inputs_embeds [1, 1, H]`, `position [1]`, `k_cache`, `v_cache`) → `dit_cond`, `k_cache_out`, `v_cache_out`. |
| `loc_enc` | `tf_lite_codec_embedding` | Default: `feat [1, P, D]` (`float32`) → `curr_embed [1, 1, H]` (`float32`). |
| `loc_dit` | `tf_lite_acoustic` | Default (batched CFG `B = 2`): `x [2, D, P]`, `mu [2, H]`, `t [2]`, `cond [2, D, P]` → `velocity [2, D, P]`. |
| `audio_vae_decoder` | `tf_lite_vocoder` | `decode_chunk` (`latents [1, D, L_chunk]` → `waveform [1, 1, L_chunk * hop]`, CPU) & optional `decode_short` (`latents [1, D, L_short]` → `waveform [1, 1, L_short * hop]`, CPU). |

<!-- mdformat on -->

### Subgraph Tensor Contract (Exporter Parity)

`voxcpm_factory.cc` resolves all multi-input/multi-output tensors strictly by
signature tensor name (no positional fallback). Exported subgraphs must obey:

*   **KV cache layout**: `k_cache`, `v_cache`, `k_cache_out`, `v_cache_out` are
    rank-4 `float32` tensors with shape
    `[1, num_layers * num_kv_heads, max_cache_length, head_dim]`, shared across
    `prefill` and `decode` via ping-pong buffer swaps.
*   **FSQ gating (`tslm`)**: `apply_fsq` is `float32` with shape
    `[1, T_prefill]` (`prefill`) or `[1]` (`decode`), set to `0.0` on text
    prompt tokens (including `<|audio_start|>`) and `1.0` on autoregressive
    audio steps. Both `lm_hidden` and `stop_logits` must be computed *after* the
    FSQ gate
    (`lm_hidden = apply_fsq * fsq(enc_out) + (1 - apply_fsq) * enc_out`,
    `stop_logits = stop_head(lm_hidden)`).
*   **DiT conditioning projections**: `tslm` emits
    `dit_cond = lm_to_dit_proj(lm_hidden)` and `ralm` emits
    `dit_cond = res_to_dit_proj(residual_hidden)`; C++ sums them into `mu` row 0
    (with row 1 zeroed for unconditional CFG).
*   **Embedding scaling**: `text_embedder` folds `scale_emb` directly into its
    returned `embeddings` tensor.
*   **Latent layout**: `loc_dit` and `audio_vae_decoder` use channel-first
    `[B, D, L]` latents; `loc_enc` expects frame-first `[1, P, D]` latents
    (transposed in `LatentGeneratorStage::RunLocEnc`).

### Key Audio & Diffusion Parameters (`openbmb/VoxCPM1.5`)

*   **Output waveform**: 44.1 kHz mono 16-bit PCM WAV (`vae_hop_length = 1764`,
    `patch_size = 4`, `feat_dim = 64`, `hidden_size = 1024`, `6.25 Hz`
    autoregressive patch rate).
*   **Text frontend**: Normalizes whitespace runs (`\s+` → `" "`), applies
    `mask_multichar_chinese_tokens` (splits pure CJK Unified Ideograph tokens of
    length ≥ 2 whose `▁`-stripped form exists in the vocabulary into single
    characters), and appends `<|audio_start|>` (`101`).
*   **Autoregressive bounds**: Enforces upstream `min_patches = 2` (`stop_head`
    active for `step > min_patches`), the per-utterance runaway cap
    `min(target_text_len * 6 + 10, max_patches)` (`max_patches = 400`), and
    `max_cache_length = 512`, logging a warning on non-stop-head truncation.
*   **UnifiedCFM solver**: Reverse Euler integration (`cfm_num_timesteps = 10`),
    cosine sway schedule (`cfm_sway_coef = 1.0`), batched CFG
    (`cfm_cfg_value = 2.0`), CFG-Zero\* optimal scaling with zero-init steps
    (`use_cfg_zero_star = true`), and portable deterministic Box-Muller Gaussian
    initialization.
*   **Causal AudioVAE streaming**: Pure causal 1D convolutional decoder executed
    on CPU (avoiding mobile OpenCL 16,384 texture width limits) with rolling
    21-frame left-context overlap (`ceil(20.30) = 21` for exact streaming
    equivalence with full-sequence causal decode; step `11` on
    `decode_chunk = 32`, plus optional `decode_short = 12`).
*   **Multi-sentence chunking (zero-shot limitation)**: `TtsSessionFactory`
    splits multi-sentence prompts on sentence delimiters via `StreamTextSource`,
    and each chunk runs as an independent zero-shot utterance with freshly reset
    KV caches (while continuing the deterministic PRNG stream). Because Phase 1
    is zero-shot without voice-prompt conditioning, speaker timbre can vary
    across sentence chunks; single-utterance prompts keep consistent timbre.

## Directory Layout

```text
models/openbmb/voxcpm/
├── README.md                            # This file
├── runner/
│   ├── BUILD                            # Proto, per-stage cc_library, runner, and cc_test targets
│   ├── voxcpm.proto                     # VoxCpm protobuf schema (custom_model = 100)
│   ├── voxcpm_model_config.{h,cc}       # Default constants, C++ config struct, and validation
│   ├── io_types.h                       # Shared inter-stage I/O structs (TextPrompt, LatentPatch)
│   ├── text_frontend_stage.{h,cc}       # HF tokenization, CJK masking, and token embedding
│   ├── text_frontend_stage_test.cc      # Unit tests for CJK masking and TextFrontendStage
│   ├── latent_generator_stage.{h,cc}    # TSLM/RALM ping-pong KV loop, LocEnc, and UnifiedCFM DiT
│   ├── latent_generator_stage_test.cc   # Unit tests for CFM math and LatentGeneratorStage
│   ├── audio_vae_decoder_stage.{h,cc}   # Causal overlap-streaming AudioVAE decoder stage
│   ├── audio_vae_decoder_stage_test.cc  # Unit tests for causal overlap windowing and flushing
│   ├── voxcpm_factory.{h,cc}            # ModelResources loading and stage wiring
│   ├── voxcpm.cc                        # Metadata unpack, session lease, OmniRegistry registration
│   ├── voxcpm_test_utils.{h,cc}         # Synthetic .litertlm and WAV helpers for hermetic tests
│   ├── voxcpm_test.cc                   # Factory and OmniEngine/OmniRegistry integration tests
│   └── voxcpm_runner_test.cc            # In-process runner and posix_spawn CLI binary tests
└── export/
    ├── requirements.txt                 # Standalone pip/venv dependencies (litert-torch-nightly)
    ├── modules.py                       # MiniCPM-4, FSQ, LocEnc, LocDiT, AudioVAE modules
    ├── voxcpm.py                        # 6-subgraph export, key verification, and .litertlm packing
    ├── extension.py                     # @register_model_extension() VoxCpmExtension
    ├── export_main.py                   # CLI entrypoint exporting openbmb/VoxCPM1.5 to .litertlm
    ├── test_voxcpm.py                   # Schema, key verification, LiteRT parity, and bundle tests
    └── export_and_run_test.py           # Cross-language E2E test (requires Bazel runfiles; see below)
```

## Export

Export `openbmb/VoxCPM1.5` (from a Hugging Face repo ID or local checkpoint
directory containing `config.json`, `tokenizer.json`, `model.safetensors`, and
`audiovae.pth` or `audiovae/audiovae.pth`) into a self-contained
`voxcpm-1.5.litertlm` bundle.

Create a virtual environment, install `export/requirements.txt` (requires
`litert-torch-nightly`, which pulls matching
`litert-lm-builder-nightly` and `ai-edge-litert-nightly`; stable
`litert-torch==0.10.0` / `litert-lm-builder==0.19.2` lack `ModelExtension`
and `core.quantization`),
generate the `voxcpm_pb2.py` protobuf bindings from the repository root, and
run the exporter module:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r models/openbmb/voxcpm/export/requirements.txt

protoc --python_out=. models/openbmb/voxcpm/runner/voxcpm.proto

HF_HOME=/tmp/hf_cache python3 -m models.openbmb.voxcpm.export.export_main \
  --model_path=openbmb/VoxCPM1.5 \
  --output_dir=/tmp/voxcpm_out \
  --max_cache_length=512 \
  --prefill_chunk_size=64 \
  --quantization_recipe=dynamic_wi8_afp32 \
  --vae_quantization_recipe=none
```

Common export flags:

*   `--model_path` (or `--model`): Hugging Face repo ID (`openbmb/VoxCPM1.5`) or
    local checkpoint directory.
*   `--output_dir`: Destination directory where `voxcpm-1.5.litertlm` (or custom
    `--bundle_filename`) is written.
*   `--max_cache_length` (default `512`) and `--prefill_chunk_size` (default
    `64`): KV cache capacity and chunked prefill length for `tslm` and `ralm`.
*   `--quantization_recipe` (default `dynamic_wi8_afp32`): Default quantization
    for `text_embedder`, `tslm`, `ralm`, `loc_enc`, and `loc_dit`.
*   `--tslm_quantization_recipe`: Optional TSLM override (for example,
    `dynamic_wi4b32_afp32` for smaller 4-bit blockwise weights).
*   `--vae_quantization_recipe` (default `none`, FP32): Optional quantization
    recipe for `audio_vae_decoder`.
*   `--dry_run=True`: Resolves and prints the export plan without loading
    weights.

## Run Inference

Registered `--model_name` values: `voxcpm-1.5` (canonical), `openbmb/VoxCPM1.5`,
`voxcpm1.5`, `voxcpm_1.5`, `voxcpm`.

> **Tip (filename auto-detection):** If the `.litertlm` filename contains a
> registered alias (for example, `voxcpm-1.5.litertlm` or `voxcpm.litertlm`),
> you can omit `--model_name`.

```bash
bazel run --config=omni -c opt \
  //models/openbmb/voxcpm/runner:voxcpm_runner -- \
  --model_path=/tmp/voxcpm_out/voxcpm-1.5.litertlm \
  --model_name=voxcpm-1.5 \
  --text="Hello from VoxCPM on LiteRT Omni." \
  --language=en-US \
  --output_path=/tmp/voxcpm_output.wav
```

For Chinese synthesis (`zh-CN`, with automatic CJK multi-character masking):

```bash
bazel run --config=omni -c opt \
  //models/openbmb/voxcpm/runner:voxcpm_runner -- \
  --model_path=/tmp/voxcpm_out/voxcpm-1.5.litertlm \
  --text="你好世界" \
  --language=zh-CN \
  --output_path=/tmp/voxcpm_zh.wav
```

Common runtime flags include `--backend` (`cpu`, `gpu`, or `npu`; default
`cpu`), `--num_threads` (default `4`), `--language` (`en-US` or `zh-CN`; default
`en-US`), and `--cache_dir` (pass `:nocache` to disable on-disk backend
caching).

## Hermetic Tests

```bash
# C++ stage, factory, integration, and binary runner tests (synthetic weights)
bazel test --config=omni //models/openbmb/voxcpm/runner:all

# Python exporter unit tests (inside the venv with requirements.txt installed
# and voxcpm_pb2.py generated via protoc)
python3 -m models.openbmb.voxcpm.export.test_voxcpm
```

> **Note:** `export/export_and_run_test.py` looks up compiled `export_main` and
> `voxcpm_runner` binaries via Bazel runfiles (`TEST_SRCDIR`) and is not
> runnable directly under the standalone `pip`/`venv` workflow yet. For manual
> end-to-end verification, run `export_main` in the `venv` and invoke
> `bazel run --config=omni //models/openbmb/voxcpm/runner:voxcpm_runner`
> on the resulting `.litertlm` bundle.
