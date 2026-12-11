# LFM3-1.7B for the Qualcomm SM8850 NPU

A script that builds [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) (revision `1da06bec`) into one `.litertlm` bundle for the NPU of Qualcomm SM8850 (Hexagon v81), run by [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM)'s NPU executor. The export is the Tensor G6 recipe's, [`../google_tensor_g6/`](../google_tensor_g6/): its extension, export flags and embedder stage, the same files byte for byte. Only the compile differs, and it is the LFM2.5 text recipe's SM8850 compile, [`../../lfm2_5/`](../../lfm2_5/). Both are imported, not copied.

The recipe is a script only: no compiled model and no file of Qualcomm's SDK. It needs neither the Tensor SDK nor the Gemma terms.

## Before you start

- **litert-torch with #1505 and #1510**, for the export: the [G6 recipe's environment](../google_tensor_g6/README.md#environment).
- **Qualcomm's compiler**, for the compile stage: a Linux x86_64 environment with `ai-edge-litert` and `ai-edge-litert-sdk-qualcomm` (checked with 2.4.0 of both, which carries QAIRT `2.52.0.261104`, on Python 3.11) and the Qualcomm AI Runtime SDK it uses; on Ubuntu x86_64 the compiler plugin also needs `libc++1` from `apt`. The compile stage runs with the Python of that environment.
- **A Linux x86_64 host**, as for the G6 recipe: the export and the CPU references peak at about 27 GB and 28 GB of memory.

## Build

```bash
export PYTHONPATH=$PWD/../google_tensor_g6:$PWD/../../lfm2_5
python build_lfm3_1_7b_sm8850.py download export embedder --work out_sm8850
<Qualcomm environment>/bin/python build_lfm3_1_7b_sm8850.py compile --work out_sm8850
python build_lfm3_1_7b_sm8850.py bundle --work out_sm8850          # out_sm8850/LFM3-1.7B_Qualcomm_SM8850.litertlm
python ../google_tensor_g6/verify_lfm3_1_7b_g6.py reference --work out_sm8850
```

| Stage | What it does | Writes |
|---|---|---|
| `download` | The checkpoint's 10 files that the export reads (no option file) | `out_sm8850/LFM3-1.7B/` |
| `export`, `embedder` | The G6 recipe's stages, unchanged; they give the six files of [its table](../google_tensor_g6/README.md#build) | `out_sm8850/export/` |
| `compile` | The LFM2.5 recipe's SM8850 compile: each `FULLY_CONNECTED` pointed at its int8 weight, without the `DEQUANTIZE` in front of it, then the Qualcomm compiler plugin for `SM8850` with `qualcomm_optimization_level="O3"`, `qualcomm_enable_weight_sharing="true"` and `qualcomm_vtcm_size=4`. Stops unless every operator goes to the NPU | `out_sm8850/compiled/model_compiled_SM8850.tflite` |
| `bundle` | The G6 recipe's `write_bundle`: the LlmMetadata, ExecutorMetadata, tokenizer, compiled model, embedder and auxiliary model, read back and compared with their sources | `out_sm8850/LFM3-1.7B_Qualcomm_SM8850.litertlm` |

`--model DIR` uses a local copy of the checkpoint, in a folder named `LFM3-1.7B` as the G6 recipe explains. With an export already made by the G6 recipe, point `out_sm8850/export` at it and run `compile` and `bundle` only.

## Check a bundle on a compatible SM8850 device

You need LiteRT-LM's `litert_lm_advanced_main` built for Android arm64, as in the [G6 recipe](../google_tensor_g6/README.md#check-a-bundle-on-a-compatible-tensor-g6-device), and LiteRT's `libLiteRtDispatch_Qualcomm.so` with the Qualcomm AI Runtime's HTP libraries for Hexagon v81 from the same QAIRT release that compiled the model (`2.52.0.261104` for `ai-edge-litert-sdk-qualcomm` 2.4.0). The prompts are the G6 recipe's.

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

`compare` is the G6 recipe's: the CPU's text for each prompt from the uncompiled export, and on a difference how far apart the CPU's two best tokens were at that step.

## Limits

The G6 recipe's [limits](../google_tensor_g6/README.md#limits), for SM8850: 2,048 tokens in all, greedy decoding only, single turns checked, and a bundle for SM8850 only.

## Checked

- From the G6 recipe's export (the six files of its table, the same sha256), on Linux x86_64 with `ai-edge-litert` 2.4.0 and `ai-edge-litert-sdk-qualcomm` 2.4.0: the compile stage pointed 417 `FULLY_CONNECTED` at their int8 weights and dropped 307 `DEQUANTIZE`, and the compiled model is one `DISPATCH_OP` in each signature (`prefill_128`, `decode`). The bundle stage read its six sections back equal to their sources.
- The reference stage on that export gives the same `reference.json` as the G6 recipe's.
- That bundle on a Galaxy S26 Ultra with stock LiteRT-LM (main at `aec2e807`, built as above) and LiteRT's Qualcomm dispatch library with the QNN HTP libraries, by the steps above: `compare` finds both replies equal to `reference.json` (2 of 2).
- Not run from this folder: the `download`, `export` and `embedder` stages, which call the G6 recipe's code.

## Files

| File | What |
|---|---|
| `build_lfm3_1_7b_sm8850.py` | The five stages: the G6 recipe's `export`, `embedder` and `write_bundle`, the LFM2.5 recipe's SM8850 compile |
