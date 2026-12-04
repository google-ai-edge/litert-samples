# NVIDIA Nemotron-Parse-2.0 (LiteRT Omni)

On-device C++ runtime for
[nvidia/NVIDIA-Nemotron-Parse-2.0](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-2.0),
an encoder-decoder **Any-to-Any** document-parsing vision-language model (~903M
parameters) that converts document page images (PNG/JPEG/BMP) into structured
Markdown, LaTeX equations, HTML tables, normalized bounding boxes
(`<x_*><y_*>`), and semantic block classes (`<class_*>`). Each page is decoded
synchronously within a single stage `Schedule()` call and emitted as one
complete `TextOutput` per page (non-streaming).

## Architecture & `.litertlm` Bundle Sections

`NVIDIA-Nemotron-Parse-2.0` pairs a C-RADIOv2-H vision encoder (32 ViT blocks +
`RadioWithNeck` 4x horizontal patch compression) with a 10-layer mBART NoPE
cross-attention autoregressive decoder (`hidden_size = 1024`,
`vocab_size = 72256`). To avoid recomputing per-layer encoder key/value
projections on every decoded token, the cross-attention key/value projections
are factored out into a dedicated `cross_kv_projector` subgraph that executes
once per page.

A `Nemotron-Parse-2.0` `.litertlm` bundle contains the following sections:

<!-- mdformat off(prevent table wrapping) -->

| Section / Key | Bundle Section Type | Description |
| :--- | :--- | :--- |
| `Any2AnyMetadataProto` | Metadata protobuf | `Any2AnyMetadata` with `litert.lm.proto.NemotronParse2` packed into `any2any_model_type.custom_model` (field `100`). |
| `HF_Tokenizer_Zlib` | Tokenizer | Compressed Hugging Face `tokenizer.json` (with coordinate `<x_*><y_*>` and `<class_*>` tokens marked `special = false`). |
| `vision_encoder` | `tf_lite_vision_encoder` | C-RADIOv2-H vision encoder (or shard 0 when `vision_encoder_stage1` is present). |
| `vision_encoder_stage1` | `GenericBinaryData("vision_encoder_stage1")` | Optional second vision shard (`blocks[16..31]` + `RadioWithNeck`) used when unquantized FP32 weights exceed 2 GiB. |
| `cross_kv_projector` | `GenericBinaryData("cross_kv_projector")` | Per-page linear projections mapping `encoder_hidden_states` to `2 * decoder_num_layers` static cross-attention K/V tensors. |
| `decoder` | `tf_lite_llm_backbone` | Stateful 10-layer mBART NoPE cross-attention step decoder (`StatefulLiteRtRunnerImpl` KV-cache ping-ponging). |

<!-- mdformat on -->

### Subgraph Signature Tensor Contracts

All subgraphs use strict named signature tensor resolution:

1.  **`tf_lite_vision_encoder`** (and optional **`vision_encoder_stage1`**):
    *   Input: `pixel_values` (`float32 [1, 3, H, W]`, aspect-ratio-preserving
        downscale-only `LongestMaxSizeHW` bilinear resize, center white `255`
        canvas padding, OpenAI CLIP mean/std normalization).
    *   Single-shard output: `encoder_hidden_states` (`float32 [1, N_enc, D]`,
        where `N_enc = (H / 16) * (W / 64) + 1`, default `1281` at `1280x1024`
        or `3329` at `2048x1664`, `D = 1024`).
    *   Two-shard split: shard 0 outputs `vit_hidden_states`
        (`float32 [1, N_vit, 1280]`), and `vision_encoder_stage1` maps
        `vit_hidden_states` to `encoder_hidden_states`
        (`float32 [1, N_enc, D]`).
2.  **`GenericBinaryData("cross_kv_projector")`**:
    *   Input: `encoder_hidden_states` (`float32 [1, N_enc, D]`).
    *   Outputs (`2 * L` tensors): `cross_k_0`, `cross_v_0`, ...,
        `cross_k_{L-1}`, `cross_v_{L-1}`, each
        `float32 [1, H_dec, N_enc, D_head]` (`[1, 16, N_enc, 64]`).
3.  **`tf_lite_llm_backbone`** (`StatefulLiteRtRunnerImpl`):
    *   Leading non-state inputs (`1 + 2 * L`): `input_ids` (`int32 [1, 1]`)
        followed by `cross_k_0`, `cross_v_0`, ..., `cross_k_{L-1}`,
        `cross_v_{L-1}` (`float32 [1, H_dec, N_enc, D_head]`).
    *   Trailing state inputs (`1 + 2 * L`): `step` (`int32 [1]`) and
        `self_k_0`, `self_v_0`, ..., `self_k_{L-1}`, `self_v_{L-1}`
        (`float32 [1, H_dec, L_cache, D_head]`) in any order.
    *   Leading non-state output (`1`): `logits` (`float32 [1, 1, V]`,
        `V = 72256`).
    *   Trailing state outputs (`1 + 2 * L`): `next_step` (`int32 [1]`) and
        `next_self_k_0`, `next_self_v_0`, ..., `next_self_k_{L-1}`,
        `next_self_v_{L-1}` (`float32 [1, H_dec, L_cache, D_head]`), paired
        1-to-1 by name (`out == "next_" + in`) with the trailing state inputs.

## Directory Layout

```text
models/nemotron/nemotron_parse_2/
├── README.md                              # This file
├── export/
│   ├── requirements.txt                   # Standalone pip/venv dependencies (litert-torch-nightly)
│   ├── modules.py                         # Self-contained PyTorch C-RADIOv2-H, neck, projector, and mBART step
│   ├── nemotron_parse_2.py                # Checkpoint key validation, V1 TFLite conversion, and .litertlm packaging
│   ├── extension.py                       # Out-of-tree export_hf ModelExtension registration
│   ├── export_main.py                     # Thin CLI entrypoint invoking litert_torch export_hf
│   ├── test_nemotron_parse_2.py           # Independent PyTorch/mBART & CompiledModel parity and bundle tests
│   └── export_and_run_test.py             # Cross-language E2E test (requires Bazel runfiles; see below)
└── runner/
    ├── BUILD                              # Proto, per-stage cc_library, runner, and cc_test targets
    ├── nemotron_parse_2.proto             # NemotronParse2 protobuf schema (custom_model = 100)
    ├── nemotron_parse_2_model_config.{h,cc} # Model dimensions, defaults, and validation
    ├── io_types.h                         # Shared inter-stage I/O structs
    ├── input_stage.{h,cc}                 # LongestMaxSizeHW bilinear resize, white pad, prompt tokenization
    ├── input_stage_test.cc                # Input preprocessing and tokenization unit tests
    ├── vision_encoder_stage.{h,cc}        # 1- or 2-shard C-RADIOv2-H + static cross-KV projection stage
    ├── vision_encoder_stage_test.cc       # Vision encoder and projector stage unit tests
    ├── decoder_stage.{h,cc}               # Stateful mBART cross-attention decoding + repetition penalty
    ├── decoder_stage_test.cc              # Decoder stage unit tests
    ├── nemotron_parse_2_factory.{h,cc}    # ModelResources loading and 3-stage pipeline assembly
    ├── nemotron_parse_2.cc                # Metadata unpack, session lease, OmniRegistry registration
    ├── nemotron_parse_2_test_utils.{h,cc} # Synthetic .litertlm / PNG / tokenizer builders for tests
    ├── nemotron_parse_2_test.cc           # Factory and OmniEngine/OmniRegistry integration tests
    └── nemotron_parse_2_runner_test.cc    # In-process runner and posix_spawn CLI binary tests
```

## Export to `.litertlm`

Export `nvidia/NVIDIA-Nemotron-Parse-2.0` (either from Hugging Face Hub or a
local checkpoint directory) into a quantized `.litertlm` bundle. The exporter
defaults to `1280x1024`, `cache_length = 4096`, `dynamic_wi8_afp32`, 2-shard V1
vision conversion with constant-folded CPE positional embeddings and query-block
chunked SDPA (`B_q = 512`), and automatically strips `Fixed: 9000` padding from
`tokenizer.json`.

Create a virtual environment, install `export/requirements.txt` (requires
`litert-torch-nightly`, which pulls matching `litert-lm-builder-nightly`
and `ai-edge-litert-nightly` for `export_hf` `ModelExtension` hooks and
`Any2Any` `.litertlm` builder support; pure PyTorch modules replace
`timm`, `open_clip_torch`, `einops`, and `trust_remote_code=True`),
generate the `nemotron_parse_2_pb2.py` protobuf bindings from the repository root, and
run the exporter module:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r models/nemotron/nemotron_parse_2/export/requirements.txt

protoc --python_out=. models/nemotron/nemotron_parse_2/runner/nemotron_parse_2.proto

HF_HOME=/tmp/hf_cache python3 -m models.nemotron.nemotron_parse_2.export.export_main \
  --model=nvidia/NVIDIA-Nemotron-Parse-2.0 \
  --output_dir=/tmp/nemotron_parse_2_out \
  --image_height=1280 \
  --image_width=1024 \
  --cache_length=4096 \
  --quantization_recipe=dynamic_wi8_afp32
```

Pass `--image_height=2048 --image_width=1664` to export at full upstream native
resolution (valid sizes require `H % 16 == 0` and `W % 64 == 0`).

## Run Inference

Registered `--model_name` values: `nemotron-parse-2.0` (canonical),
`nemotron_parse_2`, `nemotron-parse-2`, `nemotron_parse_2_0`, `nemotron-parse`,
`nemotron_parse`, `nvidia/NVIDIA-Nemotron-Parse-2.0`,
`nvidia/nvidia-nemotron-parse-2.0`.

### Parse a Document Page (Default Markdown + Bounding Boxes + Classes)

When `--text` is omitted, `nemotron_parse_2_runner` automatically applies the
upstream default task prompt
`</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>`:

```bash
bazel run --config=omni -c opt \
  //models/nemotron/nemotron_parse_2/runner:nemotron_parse_2_runner -- \
  --model_name=nemotron-parse-2.0 \
  --model_path=/tmp/nemotron_parse_2_out/model.litertlm \
  --image_path=/tmp/page.png \
  --max_new_tokens=4096 \
  --temperature=0.0 \
  --output_path=/tmp/page_parsed.md
```

### Custom Task Control Prompts

Pass `--text` to select alternate upstream Nemotron-Parse-2.0 formatting modes
(for example plain text extraction without bounding boxes, or OCR inside
embedded figures via `<predict_text_in_pic>`):

```bash
bazel run --config=omni -c opt \
  //models/nemotron/nemotron_parse_2/runner:nemotron_parse_2_runner -- \
  --model_name=nemotron-parse-2.0 \
  --model_path=/tmp/nemotron_parse_2_out/model.litertlm \
  --image_path=/tmp/page.png \
  --text="</s><s><output_plain>" \
  --max_new_tokens=4096 \
  --temperature=0.0 \
  --output_path=/tmp/page_plain.txt
```

### Filename Auto-Detection

Renaming the bundle so its filename contains a registered alias (for example
`nemotron-parse-2.0.litertlm` or `nemotron_parse_2.litertlm`) lets you omit
`--model_name`:

```bash
mv /tmp/nemotron_parse_2_out/model.litertlm \
  /tmp/nemotron_parse_2_out/nemotron-parse-2.0.litertlm

bazel run --config=omni -c opt \
  //models/nemotron/nemotron_parse_2/runner:nemotron_parse_2_runner -- \
  --model_path=/tmp/nemotron_parse_2_out/nemotron-parse-2.0.litertlm \
  --image_path=/tmp/page.png \
  --output_path=/tmp/page_parsed.md
```

Common runtime flags include `--backend` (`cpu`, `gpu`, or `npu`; default
`cpu`), `--num_threads` (default `4`), and `--cache_dir` (pass `:nocache` to
disable on-disk backend caching).

## Hermetic Tests

```bash
# C++ stage, integration, and binary runner tests (synthetic weights)
bazel test --config=omni //models/nemotron/nemotron_parse_2/runner:all

# Python exporter unit tests (inside the venv with requirements.txt installed
# and nemotron_parse_2_pb2.py generated via protoc)
python3 -m models.nemotron.nemotron_parse_2.export.test_nemotron_parse_2
```

> **Note:** `export/export_and_run_test.py` looks up compiled `export_main` and
> `nemotron_parse_2_runner` binaries via Bazel runfiles (`TEST_SRCDIR`) and is not
> runnable directly under the standalone `pip`/`venv` workflow yet. For manual
> end-to-end verification, run `export_main` in the `venv` and invoke
> `bazel run --config=omni //models/nemotron/nemotron_parse_2/runner:nemotron_parse_2_runner`
> on the resulting `.litertlm` bundle.
