# LFM3-1.7B for the Qualcomm SM8850 NPU

Self-contained scripts that build [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) (revision `1da06bec`) into `.litertlm` bundles for the Qualcomm SM8850 NPU (Hexagon v81), run by [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)'s NPU executor.

Two quantization modes are supported from one shared split-cache export:

- `wi8_afp32` (default, recommended): weight-only int8 linear weights with float activations (`LFM3-1.7B_Qualcomm_SM8850.litertlm`, 2,043 MB).
- `a16w4_oct` (experimental): static-range `INT16`x`INT4` quantized `FULLY_CONNECTED` layers with OCTAV 4-bit weight refinement, keeping `lm_head` and attention `gate_proj` at int8 (`LFM3-1.7B_a16w4_oct_Qualcomm_SM8850.litertlm`, 1,311 MB). Smaller and faster on SM8850, but per-channel 4-bit quantization can cause `<think>` loops that end at the token or context limit without a final answer.

Both modes use `lfm3_sm8850_extension.py` (fused `odml.rms_norm` composites, single-block 128-token prefill attention, native slice/neg/concat `rotate_half`, native broadcast per-head sigmoid gate, and unscaled weights) and compile with `qualcomm_vtcm_size=0` (auto-max, 8 MB on SM8850).

The recipe is scripts only: no compiled model and no file of Qualcomm's SDK.

## Before you start

- **Export and quantization environment**: `litert-torch` main `046b0e5` with [#1505](https://github.com/google-ai-edge/litert-torch/pull/1505) (split-cache export of conv layers) and [#1510](https://github.com/google-ai-edge/litert-torch/pull/1510) (`torch.ops.tfl.sum` with `keep_dims`), plus `torch==2.14.0`, `transformers==5.22.2`, `ai-edge-litert-nightly==2.4.0.dev20261121`, `litert-converter==0.6.0.dev20261119`, `litert-quantizer-nightly==0.12.0.dev20261123`, and `litert-lm-builder-nightly==0.20.0.dev20261119` on Python 3.12 (Linux x86_64).
- **Qualcomm compiler environment** (for the `compile` stage): a Linux x86_64 environment with `ai-edge-litert` and `ai-edge-litert-sdk-qualcomm` (checked with 2.4.0 of both, which carries QAIRT `2.52.0.261104`, on Python 3.11) and the Qualcomm AI Runtime SDK it uses; on Ubuntu x86_64 the compiler plugin also needs `libc++1` and (if `libatomic.so.1` is missing) `libatomic1` from `apt`.
- **Host memory**: peak memory during export and calibration is about 28 GB on Linux x86_64.

## Build

Run the unit tests (CPU, no weights, no download):

```bash
python lfm3_sm8850_extension_test.py
```

### 1. Export (shared by both quantization modes)

```bash
python build_lfm3_1_7b_sm8850.py download export embedder --work out_sm8850
```

### 2a. Build the `wi8_afp32` bundle (default, recommended)

```bash
<Qualcomm environment>/bin/python build_lfm3_1_7b_sm8850.py compile --work out_sm8850
python build_lfm3_1_7b_sm8850.py bundle --work out_sm8850
# writes out_sm8850/LFM3-1.7B_Qualcomm_SM8850.litertlm
python ../google_tensor_g6/verify_lfm3_1_7b_g6.py reference --work out_sm8850
```

### 2b. Build the `a16w4_oct` bundle (experimental)

This mode shrinks the bundle and increases throughput, but can stall inside `<think>` and end without a final answer on many prompts (see [Verified Galaxy S26 Ultra results](#verified-galaxy-s26-ultra-results-qualcomm-sm8850-qairt-2520261104)).

```bash
python build_lfm3_1_7b_sm8850.py quantize --quantization a16w4_oct --work out_sm8850
<Qualcomm environment>/bin/python build_lfm3_1_7b_sm8850.py compile --quantization a16w4_oct --work out_sm8850
python build_lfm3_1_7b_sm8850.py bundle --quantization a16w4_oct --work out_sm8850
# writes out_sm8850/LFM3-1.7B_a16w4_oct_Qualcomm_SM8850.litertlm
```

| Stage | What it does | Writes |
|---|---|---|
| `download` | Downloads the checkpoint's 10 required files at revision `1da06bec` | `out_sm8850/LFM3-1.7B/` |
| `export` | Runs `litert_torch.generative.export_hf` with `lfm3_sm8850_extension.py`, `--split_cache=True --prefill_lengths=128 --cache_length=2048 --sliding_window_ring_buffer_size=256 --quantization_recipe=weight_only_wi8_afp32 --keep_temporary_files=True --bundle_litert_lm=True` and `PYTHONHASHSEED=0` | `out_sm8850/export/` (including `model.tflite` and `model_quantized.tflite`) |
| `embedder` | Points `EMBEDDING_LOOKUP` directly at the int8 embedding table and drops the full-table `DEQUANTIZE` | `out_sm8850/export/embedder_direct.tflite` |
| `quantize` | For `a16w4_oct`: collects multi-chunk prefill and decode calibration samples on `model.tflite`, quantizes all `FULLY_CONNECTED` layers to `INT16`x`INT4` (keeping `lm_head` and `Linear_gate_proj` at weight-only `INT8`), and refines every `INT4` weight tensor with 10-iteration OCTAV clipping | `out_sm8850/export/model_a16w4_oct.tflite` |
| `compile` | Rewires weight `DEQUANTIZE` ops in front of `FULLY_CONNECTED` while preserving activation `DEQUANTIZE` ops, then runs `ApplyPlugin` for `SM8850` with `qualcomm_optimization_level="O3"`, `qualcomm_enable_weight_sharing="true"`, `qualcomm_vtcm_size=0` (8 MB auto-max), and `qualcomm_htp_dlbc_weights="false"`. Stops unless 100% of operators offload to one `DISPATCH_OP` per signature | `out_sm8850/compiled/model_compiled_SM8850.tflite` or `out_sm8850/compiled_a16w4_oct/model_compiled_SM8850.tflite` |
| `bundle` | Packages LlmMetadata, ExecutorMetadata, tokenizer, compiled model, direct embedder, and auxiliary model with `litert-lm-builder`, reading back and verifying every section against its source | `out_sm8850/LFM3-1.7B_Qualcomm_SM8850.litertlm` or `out_sm8850/LFM3-1.7B_a16w4_oct_Qualcomm_SM8850.litertlm` |

`--model DIR` uses a local copy of the checkpoint in a folder named `LFM3-1.7B` (transformers embeds the directory name into remote-code tensor names). Both quantization modes share `out_sm8850/export/` and write into separate `compiled` / `compiled_a16w4_oct` folders and bundle filenames.

## What `lfm3_sm8850_extension.py` does

`lfm3_sm8850_extension.py` subclasses [`../converted/lfm3_extension.py`](../converted/lfm3_extension.py) (`Lfm3Extension`) and keeps its `build_llm_metadata` (EOS id 124900 as the only stop token and history-stable chat template). For SM8850 HTP it:

- Enables `use_jinja_template`, `enable_neon_for_npu_greedy_sampling`, `use_hw_masking_for_npu`, and `use_hw_cache_update_for_npu` in `get_export_defaults`.
- Keeps fused `odml.rms_norm` composites (`Lfm2RMSNorm`), natively fused on SM8850 HTP.
- Keeps single-block 128-token prefill attention (fits 8 MB SM8850 VTCM without query tiling).
- Keeps native slice/neg/concat `rotate_half`, native broadcast per-head sigmoid gating, and unscaled weights.
- Replaces `Lfm3ShortConv` with `Lfm3LiteRTShortConv`: `short_conv` composite for prefill (using real slots from the split mask diagonal) and stacked-tap product + `torch.ops.tfl.sum` for decode.
- Floors sliding-window decode masks at `-3e4` so `-1e9` does not become `-inf` in 16-bit floats.

## Verified Galaxy S26 Ultra results (Qualcomm SM8850, QAIRT `2.52.0.261104`)

Measured on a Samsung Galaxy S26 Ultra (`Qualcomm SM8850`, `QAIRT 2.52.0.261104`, stock LiteRT-LM NPU executor):

| Configuration | Bundle size | Graph ops (prefill / decode) | NPU offload | Prefill tok/s | Decode tok/s |
|---|---:|---|---:|---:|---:|
| Baseline (`wi8_afp32`, `vtcm=4 MB`, earlier unfused/tiled export) | 2,078 MB | - | 100% (1 partition) | 597.7 (`p=256`) | 21.15 (`d=64`) |
| `wi8_afp32` + `vtcm=0` (8 MB) + `lfm3_sm8850_extension.py` (recommended) | 2,043 MB | 1,131 / 909 (3.4x fewer) | 100% (1 partition) | 2,200.7 (`p=256`, 3.68x) | 30.06 (`d=64`, 1.42x) |
| `a16w4_oct` + `vtcm=0` (8 MB) + `lfm3_sm8850_extension.py` (experimental) | 1,311 MB (-37%) | 1,362 / 1,147 | 100% (1 partition) | 3,513.7 (`p=256`, 5.88x) / 3,787.9 (`p=512`, 6.34x) | 55.32 (`d=64`, 2.62x) / 55.41 (`d=128`, 2.62x) |

Quality on prompts outside `CALIBRATION_PROMPTS` (Galaxy S26, `--backend=npu --max_output_tokens=1900`, where a final answer is text emitted after `</think>`):

- `wi8_afp32` produced a correct final answer on **7 of 8** unseen prompts and **6 of 6** prompts in `CALIBRATION_PROMPTS`, and matches the CPU reference on both `arithmetic` and `passage` (`verify_lfm3_1_7b_g6.py compare`, 2 of 2 at the 256-token reference limit).
- `a16w4_oct` produced a final answer on only **1 of 8** unseen prompts and **2 of 6** prompts in `CALIBRATION_PROMPTS`; on the remaining prompts it looped inside `<think>` until hitting the 1,900-token output limit or the 2,048-token context limit (the same behavior reproduces on CPU with `model_a16w4_oct.tflite` before NPU compilation). Use `wi8_afp32` unless you are specifically experimenting with 4-bit static quantization on SM8850.

## Check a bundle on a compatible SM8850 device

You need LiteRT-LM's `litert_lm_advanced_main` built for Android arm64 and LiteRT's `libLiteRtDispatch_Qualcomm.so` with the Qualcomm AI Runtime HTP libraries for Hexagon v81 from the same QAIRT release that compiled the model (`2.52.0.261104` for `ai-edge-litert-sdk-qualcomm` 2.4.0). For `wi8_afp32`, the prompts and `compare` check are the G6 recipe's:

```bash
adb shell mkdir -p /data/local/tmp/lfm3
adb push litert_lm_advanced_main <dispatch and HTP libraries> \
    out_sm8850/LFM3-1.7B_Qualcomm_SM8850.litertlm ../google_tensor_g6/prompts /data/local/tmp/lfm3/
mkdir -p replies
for p in arithmetic passage; do
  adb shell "cd /data/local/tmp/lfm3 && LD_LIBRARY_PATH=. ./litert_lm_advanced_main --backend=npu \
      --model_path=LFM3-1.7B_Qualcomm_SM8850.litertlm --litert_dispatch_lib_dir=. \
      --input_prompt_file=prompts/$p.txt --max_output_tokens=256" > replies/$p.txt
done
python ../google_tensor_g6/verify_lfm3_1_7b_g6.py compare --work out_sm8850 --replies replies
```

`compare` checks the phone's replies against the CPU reference from the uncompiled `wi8_afp32` export (`reference.json`), and on any difference reports how far apart the CPU's top two tokens were at that step.

## Limits

- 2,048 tokens total context (prompt + generation); prefill runs in 128-token chunks, with 256-slot ring caches in the 5 sliding-window layers.
- Greedy decoding only on the NPU executor.
- Single turns checked: on the NPU, stock LiteRT-LM keeps each turn's `<think>` tokens in the KV cache.
- SM8850 only: a compiled bundle targets one Qualcomm SoC.
- `a16w4_oct` is experimental: per-channel `INT16`x`INT4` quantization can loop in `<think>` and end without a final answer on many prompts.

## Checked

- `lfm3_sm8850_extension_test.py`: 23 of 23 tests pass on Linux x86_64 (`ModelExtensionTestMixin` contract tests, short-conv parity, composite RMSNorm + unscaled weights + native `rotate_half`, single-block 128-token prefill attention, sliding decode mask floor, CLI arg parsing, `octav_int4` and `apply_octav_int4`, `fuse_weight_fc_dequantize` preserving activation `DEQUANTIZE`, and `compile_model` with `qualcomm_vtcm_size=0`).
- `wi8_afp32` and `a16w4_oct` bundles compiled with `ai-edge-litert` 2.4.0 and `ai-edge-litert-sdk-qualcomm` 2.4.0 (`QAIRT 2.52.0.261104`), 100% single-partition NPU offload in both `prefill_128` and `decode`, and verified live on Galaxy S26 / S26 Ultra (`Qualcomm SM8850`).
- `wi8_afp32` matches the CPU reference (`verify_lfm3_1_7b_g6.py compare`, 2 of 2 on `arithmetic` and `passage`).

## Files

| File | What |
|---|---|
| `lfm3_sm8850_extension.py` | Clean Qualcomm SM8850 `ModelExtension`: fused `odml.rms_norm`, single-block 128-token prefill attention, native `rotate_half` and broadcast sigmoid gate, unscaled weights, split-cache short-conv, and NPU host flags |
| `build_lfm3_1_7b_sm8850.py` | Self-contained 6-stage builder (`download`, `export`, `embedder`, `quantize`, `compile`, `bundle`) supporting `--quantization wi8_afp32` and `--quantization a16w4_oct` with `qualcomm_vtcm_size=0` |
| `lfm3_sm8850_extension_test.py` | 23 unit tests covering the SM8850 extension, OCTAV INT4 refinement, weight-only FC `DEQUANTIZE` fusion, compiler flags, and CLI arg parsing |
