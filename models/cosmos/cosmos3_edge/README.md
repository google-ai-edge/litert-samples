# NVIDIA Cosmos3-Edge (LiteRT Omni)

On-device C++ runtime for
[nvidia/Cosmos3-Edge](https://huggingface.co/nvidia/Cosmos3-Edge), a unified
**Mixture-of-Transformers (MoT) Any-to-Any** model supporting:

*   **Multimodal Understanding / VLM (Mode A)**: Text or Image (PNG/JPEG/BMP,
    bicubic resized to 256×256) + text prompt → text answer
    (`--generate_image=false`).
*   **Single-Frame Text-to-Image Generation (Mode B)**: Text prompt → 256×256
    RGB PNG via 20-step `UniPCMultistepScheduler` (`bh2`, order 2) flow-matching
    denoising with classifier-free guidance (`cfg_weight = 6.0`) and a
    2D-collapsed Wan2.2 48-channel VAE decoder (`--generate_image=true`).

> **Note:** Upstream `Cosmos3OmniPipeline` has no single-frame
> (`num_frames = 1`) image-to-image mode; passing `--image_path` together with
> `--generate_image=true` is rejected with `INVALID_ARGUMENT`. Each turn runs to
> completion and emits one consolidated `TextOutput` (Mode A) or `ImageOutput`
> (Mode B).

## `.litertlm` Bundle Sections & Subgraph Tensor Contracts

Every tensor across all five LiteRT subgraphs has rank `<= 4` for full XNNPACK
CPU and OpenCL/Metal GPU delegate compatibility:

<!-- mdformat off(prevent table wrapping) -->

| Section / Key | Bundle Section Type | Signatures & Exact Tensor Contracts |
| :--- | :--- | :--- |
| `Any2AnyMetadataProto` | Metadata protobuf | `Any2AnyMetadata` with `litert.lm.proto.Cosmos3Edge` packed into `any2any_model_type.custom_model` (field `100`). |
| `HF_Tokenizer_Zlib` | Tokenizer | Compressed Hugging Face `tokenizer.json` (`vocab_size = 131072`; `<unk> = 0`, `<s> = 1`, `<\|im_start\|> = 10`, `<\|im_end\|> = 11`, `<think> = 12`, `</think> = 13`, `<\|vision_start\|> = 20`, `<\|vision_end\|> = 21`). |
| `text_embedder` | `tf_lite_text_embedder` | Default signature: `token_ids: INT32 [1, B]` → `embeddings: FLOAT32 [1, B, 2048]`. |
| `vision_encoder` | `tf_lite_vision_encoder` | 27-layer ViT + 2×2 patch merger. Default signature: `pixel_patches: FLOAT32 [1, 256, 768]` (2×2 block-major outer order, HWC inner order) → `image_embeds: FLOAT32 [1, 64, 2048]`. |
| `llm_backbone` | `tf_lite_llm_backbone` | 28-layer MoT understanding expert (`GQA 16/8`, `head_dim = 128`, `ReLU²`, 3D interleaved M-RoPE `[24, 20, 20]`, `theta = 1e8`) with 3 named signatures:<br>1. `prefill`: `(inputs_embeds: FLOAT32 [1, P, 2048], position_ids: INT32 [3, 1, P], attention_mask: FLOAT32 [1, 1, P, C], cache_pos: INT32 [1], kv_cache_k_{0..27}: FLOAT32 [1, 8, C, 128], kv_cache_v_{0..27}: FLOAT32 [1, 8, C, 128])` → `(kv_cache_k_{0..27}, kv_cache_v_{0..27})`<br>2. `decode`: `(inputs_embeds: FLOAT32 [1, 1, 2048], position_ids: INT32 [3, 1, 1], attention_mask: FLOAT32 [1, 1, 1, C], cache_pos: INT32 [1], kv_cache_k_{0..27}, kv_cache_v_{0..27})` → `(logits: FLOAT32 [1, 1, 131072], kv_cache_k_{0..27}, kv_cache_v_{0..27})`<br>3. `encode_for_gen`: `(inputs_embeds: FLOAT32 [1, 128, 2048], position_ids: INT32 [3, 1, 128], attention_mask: FLOAT32 [1, 1, 128, 128])` → `(k_und_for_gen: FLOAT32 [28, 8, 128, 128], v_und: FLOAT32 [28, 8, 128, 128])` (incorporating per-layer `und_k_norm`). |
| `cosmos3_gen_dit` | `GenericBinaryData` (`name="cosmos3_gen_dit"`) | 28-layer MoT generation DiT expert. Default signature: `(packed_latents: FLOAT32 [1, 64, 192], timestep: FLOAT32 [1], position_ids: INT32 [3, 1, 64], attention_mask: FLOAT32 [1, 1, 1, 192], k_und_for_gen: FLOAT32 [28, 8, 128, 128], v_und: FLOAT32 [28, 8, 128, 128])` → `velocity: FLOAT32 [1, 64, 192]`. |
| `cosmos3_vae_decoder` | `GenericBinaryData` (`name="cosmos3_vae_decoder"`) | Single-frame (`T = 1`) 2D-collapsed Wan2.2 48-channel VAE decoder. Default signature: `latents: FLOAT32 [1, 48, 16, 16]` (after `z * latents_std + latents_mean`) → `image: FLOAT32 [1, 3, 256, 256]` in `[-1, 1]`. |

<!-- mdformat on -->

## Directory Layout

```text
models/cosmos/cosmos3_edge/
├── README.md                              # Overview, subgraph contracts, export & CLI usage
├── runner/
│   ├── BUILD                              # Proto, per-stage cc_library, runner, and cc_test targets
│   ├── cosmos3_edge.proto                 # Cosmos3Edge protobuf schema (custom_model = 100)
│   ├── cosmos3_edge_model_config.{h,cc}    # Config validation, 3D M-RoPE, UniPC-2, latent unpack/denorm
│   ├── cosmos3_edge_model_config_test.cc   # Math, scheduler, M-RoPE, and config unit tests
│   ├── cosmos3_edge_text_embedder.{h,cc}   # Shared text embedder runner and ChatML tokenization helpers
│   ├── io_types.h                          # Shared inter-stage I/O structs
│   ├── fan_out_stage.{h,cc,_test.cc}       # Mode A VLM vs. Mode B T2I input routing
│   ├── text_stage.{h,cc,_test.cc}          # Mode A text embedding and turn-control routing
│   ├── image_stage.{h,cc,_test.cc}         # Antialiased bicubic resize + 2x2 block-major HWC patchify
│   ├── frontend_stage.{h,cc,_test.cc}      # Multimodal turn assembly + 3D M-RoPE ID construction
│   ├── und_llm_stage.{h,cc,_test.cc}       # Multi-signature prefill/decode + Mode B encode_for_gen
│   ├── gen_denoiser_stage.{h,cc,_test.cc}  # UniPC-2 CFG DiT denoising loop feeding text2image::VaeDecoderStage
│   ├── cosmos3_edge_factory.{h,cc}         # ModelResources loading and mode-specific stage wiring
│   ├── cosmos3_edge.cc                     # Metadata unpack, session lease, OmniRegistry registration
│   ├── cosmos3_edge_test_utils.{h,cc}      # Multi-signature synthetic .litertlm / PNG test builders
│   ├── cosmos3_edge_test.cc                # Factory, lease, and OmniEngine integration tests
│   └── cosmos3_edge_runner_test.cc         # In-process runner and posix_spawn CLI binary tests
└── export/
    ├── requirements.txt                   # Standalone pip/venv dependencies (litert-torch-nightly)
    ├── modules.py                         # Rank-<=4 PyTorch modules (ViT, MoT und/gen, exact T=1 2D Wan VAE)
    ├── cosmos3_edge.py                    # Converter V2/V1 exporter, checkpoint key verifier, metadata packer
    ├── extension.py                       # @register_model_extension() ModelExtension for export_hf
    ├── export_main.py                     # Thin CLI entrypoint invoking fire.Fire(export_hf.export)
    ├── test_cosmos3_edge.py               # 2D/3D VAE parity, static-prefix MoT parity, CompiledModel & peek tests
    └── export_and_run_test.py             # Cross-language E2E test (requires Bazel runfiles; see below)
```

## Export from Hugging Face (`nvidia/Cosmos3-Edge`)

Exports all five LiteRT subgraphs (`text_embedder` INT8, `vision_encoder` INT8,
multi-signature `llm_backbone` INT4-b32, `cosmos3_gen_dit` INT4-b32, and
single-frame 2D-collapsed `cosmos3_vae_decoder` FP32) and packs them with the
Hugging Face tokenizer and `litert.lm.proto.Cosmos3Edge` metadata into a single
`.litertlm` bundle.

Create a virtual environment, install `export/requirements.txt` (requires
`litert-torch-nightly`, which pulls matching
`litert-lm-builder-nightly` and `ai-edge-litert-nightly` providing
`export_hf` `ModelExtension` hooks, `HFCheckpointWeightsLoader`, and
`core.quantization` helpers),
generate the `cosmos3_edge_pb2.py` protobuf bindings from the repository root, and
run the exporter module:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r models/cosmos/cosmos3_edge/export/requirements.txt

protoc --python_out=. models/cosmos/cosmos3_edge/runner/cosmos3_edge.proto

HF_HOME=/tmp/hf_cache python3 -m models.cosmos.cosmos3_edge.export.export_main \
  --model=nvidia/Cosmos3-Edge \
  --output_dir=/tmp/cosmos3_edge_out \
  --use_v2=True \
  --quantization_recipe=dynamic_wi4b32_afp32 \
  --cache_length=512 \
  --prefill_lengths=128 \
  --prefill_chunk_size=128 \
  --vision_image_size=256 \
  --gen_image_size=256 \
  --gen_seq_len=128 \
  --default_steps=20 \
  --cfg_weight=6.0
```

> **Note on vision quantization:** `vision_encoder` defaults to
> `dynamic_wi8_afp32` (not `dynamic_wi4b32_afp32`) because the SigLIP2 MLP width
> (`4304`) is not divisible by 32. Pass
> `--vae_quantization_recipe=dynamic_fc_weight_only_conv_wi8_afp32` to quantize
> the 2D Wan2.2 VAE decoder to INT8 (~198 MB instead of ~793 MB FP32).

## Run Inference

Registered `--model_name` values: `cosmos3-edge` (canonical), `cosmos3_edge`,
`nvidia/Cosmos3-Edge`, `nvidia/cosmos3-edge`.

> **Tip (filename auto-detection):** Naming the bundle `cosmos3-edge.litertlm`
> (or any filename containing `cosmos3-edge` / `cosmos3_edge`) lets you omit
> `--model_name` when invoking `cosmos3_edge_runner`.

### Mode A: Multimodal Image + Text Understanding (VLM)

```bash
bazel run --config=omni -c opt \
  //models/cosmos/cosmos3_edge/runner:cosmos3_edge_runner -- \
  --model_name=cosmos3-edge \
  --model_path=/tmp/cosmos3_edge_out/model.litertlm \
  --image_path=/tmp/photo.png \
  --text="Describe this scene concisely." \
  --generate_image=false \
  --max_new_tokens=256 \
  --temperature=0.0
```

Omit `--image_path` for text-only chat turns, or pass
`--output_path=/tmp/answer.txt` to save the generated response to a file.

### Mode B: Single-Frame Text-to-Image Generation (256×256)

```bash
bazel run --config=omni -c opt \
  //models/cosmos/cosmos3_edge/runner:cosmos3_edge_runner -- \
  --model_name=cosmos3-edge \
  --model_path=/tmp/cosmos3_edge_out/model.litertlm \
  --text="A sunlit alpine lake reflecting snow-capped peaks, crisp photography" \
  --generate_image=true \
  --cfg_weight=6.0 \
  --seed=42 \
  --output_path=/tmp/cosmos3_output.png
```

Common runtime flags include `--backend` (`cpu`, `gpu`, or `npu`; default
`cpu`), `--num_threads` (default `4`), and `--cache_dir` (pass `:nocache` to
disable on-disk backend caching).

## Hermetic Tests

```bash
# C++ runtime, stage, integration, and CLI runner tests (Linux & macOS)
bazel test --config=omni //models/cosmos/cosmos3_edge/runner:all

# Python exporter unit tests (inside the venv with requirements.txt installed
# and cosmos3_edge_pb2.py generated via protoc)
python3 -m models.cosmos.cosmos3_edge.export.test_cosmos3_edge
```

> **Note:** `export/export_and_run_test.py` looks up compiled `export_main` and
> `cosmos3_edge_runner` binaries via Bazel runfiles (`TEST_SRCDIR`) and is not
> runnable directly under the standalone `pip`/`venv` workflow yet. For manual
> end-to-end verification, run `export_main` in the `venv` and invoke
> `bazel run --config=omni //models/cosmos/cosmos3_edge/runner:cosmos3_edge_runner`
> on the resulting `.litertlm` bundle.
