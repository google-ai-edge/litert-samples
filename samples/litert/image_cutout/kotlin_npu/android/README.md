# WeVisOne-VL-2B Image Cut-out — Qualcomm NPU (Android / Kotlin)

This sample runs [WeVisOne-VL-2B](https://huggingface.co/litert-community/WeVisOne-VL-2B) on Android using the **LiteRT Compiled Model API** (`2.4.2`) with **Qualcomm Hexagon HTP NPU** (`litert-npu-runtime-qualcomm` + QAIRT `2.52.0.261104`).

It supports both:
- **`LM: NPU (int8, SM8650 AOT)`** *(default)* — precompiled SM8650 (Hexagon v75) AOT INT8 decoder with vision encoder & vision adapter on NPU and mask decoder on GPU FP32.
- **`LM: GPU (int8 weights, fp32)`** — full GPU OpenCL path (kept side-by-side for A/B comparison).

---

## On-Device NPU Output (Samsung Galaxy S24 Ultra, SM8650)

Example run on `nasa_S67-34267.jpg` (`Cut out` → `"the man on the left"`) using **`LM: NPU (int8, SM8650 AOT)`** (`vision 0.4 s`, `prefill 46.6 s`, `15 tokens 2.3 s`, `cut-out 2.0 s`, peak app RSS `1.85 GiB`):

| Bounding Box & Mask Overlay | Isolated Cut-out (Tap Photo) |
|---|---|
| <img src="screenshots/s24u_npu_cutout_overlay.png" width="320" alt="S24 Ultra NPU cutout overlay on nasa_S67-34267.jpg"> | <img src="screenshots/s24u_npu_cutout_isolated.png" width="320" alt="S24 Ultra NPU isolated transparent cutout on checkerboard"> |

---

## Execution Pipeline (SM8650 NPU AOT Mode)

| Stage | Model | Accelerator | Notes |
|---|---|---|---|
| Vision encoder | `wevisone_vision_encoder_512_fp16.tflite` | **Qualcomm HTP NPU** | On-device QNN JIT once (`1565/1565` ops, 1 partition), cached in app `cache/` (~650 MB). |
| Vision adapter | `wevisone_vision_adapter_512_fp16.tflite` | **Qualcomm HTP NPU** | On-device QNN JIT once (`111/111` ops, 1 partition), cached in app `cache/` (~203 MB). |
| Language model (2B INT8) | `wevisone_decoder_b_int8_decode_fixed_SM8650.tflite` | **Qualcomm HTP NPU (AOT)** | Precompiled offline on x86-64 Linux (`1350/1350` ops, 1 partition, `1.62 GiB`). Loads in ~0.6 s with zero on-device JIT. |
| Matte / mask decoder | `wevisone_mask_decoder_gs16.tflite` | **GPU (FP32)** | Routed to GPU FP32 (`tryNpu = false`, `Precision.FP32`): on-device QNN JIT of its 2,262 1024×1024 ops stalls in `graph_sequencing`, and GPU `Precision.FP16` overflows GroupNorm `x²` to NaN on Adreno 750 because `vision_encoder` taps reach ~2,924. |

To stay within Hexagon v75's ~3.5 GiB Process Domain 0 (PD0) virtual address cap across stages and repeated photos, `WeVisOneEngine` explicitly closes `vision`/`mask` before loading the NPU `decoder` and closes `decoder`/`mask` before reloading `vision`.

---

## Prerequisites

- **Target device:** Qualcomm Snapdragon 8 Gen 3 (`SM8650` / Hexagon v75, e.g., Samsung Galaxy S24 Ultra, 12 GB RAM, Android 15).
- **Android build tools:** JDK 17 or 21, Android SDK 35 (`compileSdk = 35`, `buildToolsVersion = 35.0.0`), `adb`.
- **Linux x86-64 host (for AOT compilation):** Python 3.10–3.13, `ai-edge-litert==2.4.1`, `ai-edge-litert-sdk-qualcomm==2.4.1` (bundles **QAIRT `2.52.0.261104`**), and LLVM `libc++` runtime (`libc++1-18`, `libc++abi1-18`, `libunwind-18`, required by `libQnnHtp.so`).

---

## Step 1: Download Base Models from Hugging Face

Download the `cutout/` files from [`litert-community/WeVisOne-VL-2B`](https://huggingface.co/litert-community/WeVisOne-VL-2B) (revision `9f2f07d2678e6bb5d9212c5c20668059730a6a41`):

```bash
export HF_HUB_DISABLE_XET=1
hf download litert-community/WeVisOne-VL-2B \
  cutout/tokenizer.json \
  cutout/wevisone_embed_tokens_fp16.bin \
  cutout/wevisone_vision_encoder_512_fp16.tflite \
  cutout/wevisone_vision_adapter_512_fp16.tflite \
  cutout/wevisone_mask_decoder_gs16.tflite \
  cutout/wevisone_decoder_b_int8.tflite \
  --revision 9f2f07d2678e6bb5d9212c5c20668059730a6a41 \
  --local-dir "$HOME/Downloads/WeVisOne-VL-2B-LiteRT"
```

---

## Step 2: AOT-Compile the INT8 Decoder for SM8650 (Linux x86-64)

No precompiled SM8650 AOT decoder exists on Hugging Face, and on-device JIT OOM-kills a 12 GB phone (host compile peaks at ~45 GiB for all 152 partitions or ~8.2 GiB for the pruned 1-partition `decode` model).

On a Linux x86-64 machine:

```bash
# 1. Install libc++ runtime needed by libQnnHtp.so
sudo apt-get install -y libc++1-18 libc++abi1-18 libunwind-18

# 2. Set up Python venv with LiteRT + Qualcomm SDK (downloads QAIRT 2.52.0.261104)
python3 -m venv venv
source venv/bin/activate
pip install --upgrade setuptools wheel
pip install ai-edge-litert==2.4.1
pip install --no-build-isolation ai-edge-litert-sdk-qualcomm==2.4.1

# 3. Rewrite the 56 DynamicUpdateSlice KV-cache ops to SelectV2, verify bit-exactness on CPU,
#    and AOT-compile for SM8650 (takes ~2.5–3 min, ~8.2 GiB peak RSS)
python3 aot_compile_sm8650.py \
  --input "$HOME/Downloads/WeVisOne-VL-2B-LiteRT/cutout/wevisone_decoder_b_int8.tflite" \
  --output "$HOME/Downloads/WeVisOne-VL-2B-LiteRT/cutout/wevisone_decoder_b_int8_decode_fixed_SM8650.tflite" \
  --soc-model SM8650 \
  --opt-level O3 \
  --verify-cpu
```

Expected output artifact (checked by `ModelFiles.kt` and `install_to_device.sh`):
- **File:** `wevisone_decoder_b_int8_decode_fixed_SM8650.tflite`
- **Size:** `1,738,349,424` bytes (**1.62 GiB**)
- **SHA-256:** `c83d10925959007e24ba0fc8ebb74b3f0dc6330e1dd959fead7f5b8cf08c04e0`

*(If you compile with a different QAIRT/LiteRT version and get a different hash, update `ModelFiles.DECODER_INT8_SM8650` in `ModelFiles.kt` and `INT8_SM8650` in `install_to_device.sh` together.)*

---

## Step 3: Fetch QNN Runtime Libraries, Build, and Install

The bundled on-device QNN HTP libraries **must match or exceed** the QAIRT SDK version used during AOT compilation (`2.52.0.261104`; older runtimes such as `2.50.0.260828` reject `2.52` context binaries):

```bash
# 1. Download and stage QAIRT 2.52.0.261104 Android ARM64 + Hexagon unsigned Skel libraries
./fetch_qualcomm_library.sh qnn_libs

# 2. Build and install the debug APK with QNN libraries bundled
./gradlew :app:installDebug -Pnpu.libs="$(pwd)/qnn_libs"

# 3. Push the common models, SM8650 AOT decoder, and example photos to the device
FORM=int8-sm8650 ./install_to_device.sh "$HOME/Downloads/WeVisOne-VL-2B-LiteRT/cutout"
# Or install both GPU INT8 and NPU SM8650 AOT decoders side-by-side:
# FORM=int8+sm8650 ./install_to_device.sh "$HOME/Downloads/WeVisOne-VL-2B-LiteRT/cutout"
```

Open **WeVisOne Cut-out** on the phone, tap **Example** (or pick a photo), ensure **`LM: NPU (int8, SM8650 AOT)`** is selected, and tap **Run**.

*(Note: on the very first run after a fresh install, `vision_encoder` and `vision_adapter` perform a one-time on-device QNN JIT compilation lasting ~3 min while the UI shows `"Reading the photo"`. Both compiled binaries are cached automatically in `cache/` and load in ~1.6 s on all subsequent runs.)*

---

## Benchmarks (Samsung Galaxy S24 Ultra — SM-S928U, SM8650, Android 15, 12 GB RAM)

Measured on `examples/nasa_S67-34267.jpg` (3000 × 2029, task `matting`, query `"the man on the left"`, 299 prompt tokens → 15 generated tokens, 1 cut-out instance) with LiteRT `2.4.2` and QAIRT `2.52.0.261104`:

| Metric | GPU Baseline (`gpu-int8-fp32`) | SM8650 NPU AOT (`npu-int8-sm8650`) |
|---|---|---|
| **Outcome** | `done` (1 cut-out) | **`done` (1 cut-out)** |
| **Predicted box (`0..1000`)** | `[115, 246, 409, 1000]` | **`[116, 246, 408, 1000]`** *(±1 bin / 0.1%)* |
| **First decode logits range** | `[-20.03, +22.60]` | **`[-20.19, +22.61]`** *(0 NaNs / Infs)* |
| **`<OBJ>` hidden state (`tSeg`)** | reference (`[-204.8, +262.6]`) | **`0.999122` cosine similarity** (`[-201.9, +266.8]`, 0 NaNs) |
| **Vision encoder (512×512)** | 699 ms (GPU) | **395 ms (NPU — 1.8× faster)** |
| **Vision adapter** | 65 ms (GPU) | **19 ms (NPU — 3.4× faster)** |
| **Decoder model load** | GPU OpenCL build / cache load | **615 ms (AOT context binary)** |
| **Prefill (298 tokens)** | 1.96 s (`256+16+16+4+4+1+1`) | 46.60 s (`decode_1x298` single-token loop) |
| **Decode (15 tokens)** | 1.78 s (`118 ms/tok`) | **2.35 s (`156 ms/tok`)** |
| **Mask decoder (1024×1024)** | 2.36 s (GPU) | **2.00 s (GPU FP32, 0 NaNs, 557k fg px)** |
| **Total end-to-end time** | 53.85 s *(cold GPU build)* | **56.81 s** *(warm vision cache)* |
| **App Peak RSS (`VmHWM`)** | 6.49 GiB (`6,807 MB`) | **1.85 GiB (`1,942 MB` — 3.5× lower)** |

---

## Technical Findings & Known Limitations

### 1. Multi-token prefill fails QNN validation (`DynamicUpdateSlice` → `QNN error=3110`)
Under `ai-edge-litert==2.4.1` / `litert-npu-runtime-qualcomm:2.4.2` and QAIRT `2.52.0.261104`, LiteRT's Qualcomm compiler plugin lowers `DynamicUpdateSlice` (code `151`) to `qti.aisw:ElementWiseSelect`. For all 5 multi-token prefill signatures (`prefill_1024`, `prefill_256`, `prefill_64`, `prefill_16`, `prefill_4`), all **280** KV-cache updates (`5 × 56`) fail QNN validation with:
```text
QNN error=3110: Dimension at index 2/3 cannot be broadcast between input[1] (2048) and input[2] (1024/256/64/16/4).
```
This splits each multi-token prefill signature into 30 QNN partitions + 56 CPU `DynamicUpdateSlice` ops, yielding **152 QNN partitions** total (`5 × 30 + 1 + 1`).

### 2. Full 152-graph weight-shared AOT binary exceeds Hexagon v75 PD0 (~3.5 GiB VA)
Even when compiled offline on x86-64 with `--qualcomm_enable_weight_sharing=true` (29m 07s, 45.0 GiB peak host RSS), producing a compact **1.77 GiB** (`1,903,195,488` B) `.tflite` with `1,348.3 MiB` of deduplicated `sharedWeightsSize`, QNN DSP rejects loading the 152-graph context on-device (`err=1002`):
```text
QnnDsp <I> PD0 exhausted triggering on next_PD for context 3
QnnDsp <E> Failed to find available PD for contextId 3 on deviceId 0 coreId 0 with context size estimate 15124597248
```
QNN DSP's PD0 admission check sums `spillFill + ioTensor + opData + ddrTensor` across all 152 graphs (**14.09 GiB** total; `prefill_1024`'s 30 partitions alone contribute `5.1 GiB`), exceeding SM8650's ~3.5 GiB PD0 virtual address cap.

### 3. Unmodified `decode` / `prefill_1` has a silent `DynamicUpdateSlice` axis-1 bug
For slice length `1` (`decode` and `prefill_1`), `ElementWiseSelect` passes QNN validation only because `1` broadcasts to `2048`. However, inspecting the lowered QNN graph (`saver_output.c`) revealed that `libLiteRtCompilerPlugin_Qualcomm.so` **hardcodes the slice axis to `dims[1]` (`8` KV heads)** instead of the actual updated axis (`dims[2] = 2048` for K `[1, 8, 2048, 128]`, `dims[3] = 2048` for V `[1, 8, 128, 2048]`):
- The generated condition mask has shape `{8, 1, 1}` (`iota(8) != input_pos`) for all 56 KV updates.
- For `pos = 0..7`, it overwrites all 2,048 sequence slots of KV head `pos`; for `pos >= 8`, the condition is always `true`, so **no image or prompt tokens past position 7 are ever written to the KV cache**, causing the decoder to output repeated gibberish (`"ectionection..."`).
- **Workaround:** `aot_compile_sm8650.py` rewrites all 56 `DynamicUpdateSlice` ops in `decode` into explicit TFLite `NOT_EQUAL` + `SELECT_V2` ops using `[1, 1, 2048, 1]` and `[1, 1, 1, 2048]` boolean masks (verified `0.0` max abs diff against the original model on CPU at `pos = 42`).

### 4. `wevisone_decoder_b_fp16.tflite` cannot compile for SM8650 (Hexagon v75)
Attempting to AOT-compile `wevisone_decoder_b_fp16.tflite` (`3.22 GiB`) for SM8650 fails in QNN's FlatAlloc serializer with `status 0x3ea` (`1002`), exceeding Hexagon v75's hard **3.50 GiB** (`3,670,016 KB`) single-graph/context limit:
- Full 7-signature weight-shared compile: fails on `qnn_partition_150` (`prefill_1`) requiring **`3,917,545 KB` (3.74 GiB)** vs `3,670,016 KB` limit.
- `decode` alone (`--subgraphs=6`): requires **`4,528,969 KB` (4.32 GiB)** (or **`4,542,297 KB` / 4.33 GiB** with `--qualcomm_htp_dlbc_weights=true`).

Running the FP16 decoder on SM8650 HTP would require splitting the 28-layer model across multiple separate QNN contexts/shards.

### 5. Additional NPU Runtime Details
- **FP16 causal mask value:** `WeVisOneEngine` uses `NPU_NEG = -1e4f` on NPU forms (instead of `-0.7 * Float.MAX_VALUE` = `-2.38e38`, which overflows Hexagon HTP's FP16 datapath to `-Inf`).
- **No hybrid unpruned CPU prefill + NPU decode:** Leaving uncompiled `prefill_*` subgraphs inside the `.tflite` alongside the AOT `decode` graph causes XNNPACK to unpack 5 separate copies of the 1.5 GB weights (~6.4 GB RSS+swap) and trigger `lmkd` on a 12 GB phone. Pruning to `decode`-only keeps app peak RSS at **1.85 GiB**.
- **On-device JIT modes (`NPU (int8 weights, HTP)`, `NPU (fp16 weights, HTP)`):** Kept in the menu for reference, but will be OOM-killed by `lmkd` on 12 GB devices during on-device QNN JIT compilation (~45 GiB host peak).
- **Mask decoder on GPU FP32:** `wevisone_mask_decoder_gs16.tflite` (2,262 ops at 1024×1024) stalls for 3+ minutes during on-device QNN `graph_sequencing` JIT, and on Adreno 750 with LiteRT `2.4.2`, GPU `Precision.FP16` overflows GroupNorm `x²` to 100% `NaN` because `vision_encoder` taps reach ~2,924 (`2924² ≈ 8.55M > 65,504`). Routing `mask_decoder` to GPU `Precision.FP32` (`tryNpu = false`) completes cleanly in ~2.0 s with zero NaNs and avoids DSP PD0 contention.
