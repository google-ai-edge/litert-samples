# LFM2.5 encoders for the CPU, the Google Tensor G6 NPU and the Qualcomm SM8850 NPU

Scripts that build the 9 public LFM2.5 encoder checkpoints of [Liquid AI](https://huggingface.co/LiquidAI) (bidirectional LFM2: an embedding model, a ColBERT retriever, two masked LMs, a masked diffusion LM, a PII tagger, a policy linter, a prompt router and a spellchecker) into two `.tflite` graphs each, at a fixed 128 tokens:

- `embedder_direct.tflite`: `token_ids` int32 [1, 128] to `embeddings` [1, 128, H], an `EMBEDDING_LOOKUP` on the int8 table. It runs on the CPU.
- `model_quantized.tflite`: the layers and the task head with int8 weights (`weight_only_wi8_afp32`), float32 inputs and outputs. The CPU runs it as it is; for an NPU you compile it ahead of time for Google Tensor G6 (Pixel 11) or Qualcomm SM8850. One export serves the CPU and both SoCs.

These are not language models, so LiteRT-LM does not run them: an app runs the two graphs with LiteRT's CompiledModel API, tokenizes, and reads the task's answer from the outputs ([Outputs](#outputs)). The recipe is scripts only: no compiled model and no file of a vendor SDK. It builds on the text recipe in [`../lfm2_5/`](../lfm2_5/), whose embedder and compile stages it uses and whose RMSNorm and rotation forms the core reuses.

## Before you start

Everything the [text recipe](../lfm2_5/README.md#before-you-start) lists for the compile stage: for Tensor G6 the Tensor SDK and the option file, for SM8850 Qualcomm's compiler (`ai-edge-litert-sdk-qualcomm` 2.4.0 carries QAIRT 2.52.0.261104 and needs `libc++1` from `apt` on Ubuntu x86_64). The encoder graphs call neither litert-torch change the text recipe needs; this recipe was run in the text recipe's environment.

## Environment

The [text recipe's environment](../lfm2_5/README.md#environment).

## Build

Run from this folder, with the text recipe on the path: its scripts and extension are imported by name.

```bash
export PYTHONPATH=$PWD/../lfm2_5
python lfm2_5_encoder_npu_test.py                                       # 7 tests, CPU, no download

python build_lfm2_5_encoders.py download export --slug lfm2_5_encoder_230m --target tensor_g6 --work out_230m
python verify_lfm2_5_encoders.py parity --slug lfm2_5_encoder_230m --work out_230m      # out_230m/pytorch_vs_tflite_parity.json
<Tensor SDK environment>/bin/python build_lfm2_5_encoders.py compile --slug lfm2_5_encoder_230m --target tensor_g6 --work out_230m
```

For SM8850 run `compile` with `--target qualcomm_sm8850` and the Python of the Qualcomm environment, in the same working directory. For the CPU, `--target cpu` with `download export`; there is no compile stage.

| Stage | What it does | Writes |
|---|---|---|
| `download` | The checkpoint's files at the pinned revision; for the spellchecker also the `config.json` of the encoder its config names (LFM2.5-Encoder-350M, pinned); for `tensor_g6`, the text recipe's option file | `WORK/<repo name>/`, `WORK/Gemma3-1B-IT_Google_Tensor_G6.pb` |
| `export` | `lfm2_5_encoder_npu.py`'s embedder and core through `litert_torch.convert`, each quantized with `weight_only_wi8_afp32`; then the text recipe's `embedder` stage, which points `EMBEDDING_LOOKUP` at the int8 table | `WORK/export/embedder_direct.tflite`, `WORK/export/model_quantized.tflite` |
| `compile` | The text recipe's compile stage on `model_quantized.tflite`: for `tensor_g6` `aot_compile` with `google_tensor_truncation_type="half"` and the option file; for `qualcomm_sm8850` each `FULLY_CONNECTED` pointed at its int8 weight, then the Qualcomm compiler plugin. Stops unless every operator goes to the NPU | `WORK/compiled_<target>/` |

`--model DIR` and `--options FILE` use local copies instead of downloads.

### Checkpoints

| `--slug` | Checkpoint | Revision | Task | Head scale |
|---|---|---|---|---:|
| `lfm2_5_embedding_350m` | [LiquidAI/LFM2.5-Embedding-350M](https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M) | `f35ae2c9` | `embedding` | 4 |
| `lfm2_5_colbert_350m` | [LiquidAI/LFM2.5-ColBERT-350M](https://huggingface.co/LiquidAI/LFM2.5-ColBERT-350M) | `9772bdf7` | `colbert` | 4 |
| `lfm2_5_encoder_230m` | [LiquidAI/LFM2.5-Encoder-230M](https://huggingface.co/LiquidAI/LFM2.5-Encoder-230M) | `0b649ad0` | `mlm` | 8 |
| `lfm2_5_encoder_350m` | [LiquidAI/LFM2.5-Encoder-350M](https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M) | `b886781f` | `mlm` | 8 |
| `lfm2_5_encoder_350m_diffusion` | [LiquidAI/LFM2.5-Encoder-350M-Diffusion](https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M-Diffusion) | `5bb1c16f` | `diffusion` | 8 |
| `lfm2_5_encoder_350m_pii_detector` | [LiquidAI/LFM2.5-Encoder-350M-PII-Detector](https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M-PII-Detector) | `b8c9cf3d` | `pii` | 4 |
| `lfm2_5_encoder_350m_policy_linter` | [LiquidAI/LFM2.5-Encoder-350M-Policy-Linter](https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M-Policy-Linter) | `2a56cb94` | `policy_linter` | 4 |
| `lfm2_5_encoder_350m_prompt_router` | [LiquidAI/LFM2.5-Encoder-350M-Prompt-Router](https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M-Prompt-Router) | `35ca4a04` | `prompt_router` | 4 |
| `lfm2_5_encoder_350m_spellchecker` | [LiquidAI/LFM2.5-Encoder-350M-Spellchecker](https://huggingface.co/LiquidAI/LFM2.5-Encoder-350M-Spellchecker) | `4e2f724c` | `spellchecker` | 8 |

For `lfm2_5_encoder_230m` the export stage gives these files in the environment above (on macOS arm64; Linux x86_64 gives the same byte counts and parity numbers):

| File | Bytes | sha256 |
|---|---:|---|
| `model_quantized.tflite` | 233,114,640 | `b6d89a1e68c007c6ade54b493782ff58a0fc01175997621a83075bb040e10b53` |
| `embedder_direct.tflite` | 67,896,904 | `61884c8ad55bfeeef9378b8ac3874bc3e2ed4cf9007b8d6e2805fef84aa83179` |

## Outputs

`model_quantized.tflite` takes `embeddings` (the embedder's output) and `attention_mask` (float, 1 on real tokens, then 0 up to 128), and per task:

| Task | More inputs | Outputs | The answer |
|---|---|---|---|
| `embedding` | | `embedding` [1, H] | L2-normalized vector of the first token; prefix the text with `query: ` or `document: ` |
| `colbert` | `conv_mask` [1, 128] | `token_embeddings` [1, 128, 128] | Per-token vectors, scored by MaxSim. A query is `[Q] ` and the text, padded with the pad token to 32 tokens; the padding is not attended to (`attention_mask` 0) but is read and scored (`conv_mask` 1 on all 32), as the checkpoint's query expansion. For a document `conv_mask` equals `attention_mask` |
| `mlm`, `diffusion` | | `logits` [1, 128, V] | Token scores at each position, read at the mask tokens |
| `pii` | | `logits` [1, 128, 161] | BIOES tag per token (`label_schema.json` of the checkpoint) |
| `policy_linter` | `rule_pool` [1, 8, 128] | `scores` [1, 128, 8] | A text token breaks rule r where sigmoid(score) > 0.5 |
| `prompt_router` | `text_pool` [1, 1, 128], `category_pool` [1, 8, 128] | `logits` [1, 8] | Softmax over the routes in use |
| `spellchecker` | | `detect_logits`, `base_logits` [1, 128, 2], `replace_logits`, `append_logits` [1, 128, 64,400] | One GECToR tagging step: the checkpoint's label logits are the last three concatenated |

The pools hold each rule's, route's or the text's tokens weighted 1 / count, built from the checkpoint's prompt (`Policy:` or `Categories:`, one `- item` line each, then `Text:`) as its README and modeling file do; `verify_lfm2_5_encoders.py` builds them the same way. Rows of unused rules or routes stay 0.

## Check a graph on a phone

These steps were run on a Pixel 11 Pro (Tensor G6) and a Galaxy S26 Ultra (SM8850) for four checkpoints ([Checked](#checked)).

`reference` runs the export on the host's CPU for the task's test inputs and writes the core's inputs as `.raw` files with an input list for LiteRT's `run_model`, and the outputs to compare with. Push `run_model` and `libLiteRt.so` of LiteRT 2.4.0 ([`android_arm64`](https://storage.googleapis.com/litert/binaries/2.4.0/android_arm64/run_model)), the SoC's dispatch library (as in the [text recipe](../lfm2_5/README.md#check-a-bundle-on-a-phone); for SM8850, take the Hexagon v81 HTP libraries from the same QAIRT release that compiled the model, `2.52.0.261104` for `ai-edge-litert-sdk-qualcomm` 2.4.0) and the compiled model (for SM8850 `compiled_qualcomm_sm8850/model_compiled_SM8850.tflite`):

```bash
python verify_lfm2_5_encoders.py reference --slug lfm2_5_encoder_230m --work out_230m  # out_230m/device_inputs/, reference.npz
adb shell mkdir -p /data/local/tmp/lfm2_5_enc
adb push run_model libLiteRt.so <dispatch library> out_230m/device_inputs /data/local/tmp/lfm2_5_enc/
adb push out_230m/compiled_tensor_g6/model_quantized_Google_Tensor_G6_apply_plugin.tflite /data/local/tmp/lfm2_5_enc/model.tflite
adb shell "cd /data/local/tmp/lfm2_5_enc && LD_LIBRARY_PATH=. ./run_model --graph=model.tflite \
    --accelerator=npu --dispatch_library_dir=. --input_list=device_inputs/input_list.txt --output_dir=out"
adb pull /data/local/tmp/lfm2_5_enc/out outputs
python verify_lfm2_5_encoders.py compare --slug lfm2_5_encoder_230m --work out_230m --outputs outputs --target tensor_g6
```

For the phone's CPU push `out_230m/export/model_quantized.tflite` and pass `--accelerator=cpu` and `--target cpu`. `compare` reads `outputs/Result_<i>/<output>.raw` and checks each output's Pearson r against the reference (at least 0.995 on an NPU, 0.998 on the CPU) and the task's decisions ([Checked](#checked)). On the Pixel 11 Pro, `run_model` wrote the router's 8 `logits` (32 bytes) as a 64-byte file with zeros after the values, as the Tensor dispatch library gives 64-byte-aligned output buffers; `compare` takes a file of the output's size rounded up to 64 bytes with a zero tail, and stops on any other size or a nonzero tail.

## What the module changes, and why

| Change | Why |
|---|---|
| The token embedder as its own graph, on the CPU | The NPU graph keeps float32 inputs and outputs and only builtin operators; the text recipe's embedder stage drops the `DEQUANTIZE` of the table |
| Each RMSNorm as the text recipe's `PlainRMSNorm` (x over max\|x\| first), and the L2 normalizations the same way | No `odml.rms_norm` composite, and no squares that leave the range of 16-bit floats |
| The power of two of the head (4 or 8, table above) from the final norm into the head; `ffn_norm` over 4 with `w1` times 4; `w3` over 16 with `w2` times 16; the C rows of the convolution's `in_proj` over 8 with `out_proj` times 8; `v_proj` over 4 with the attention's `out_proj` times 4 | Power-of-two weight rescaling keeps fp16 intermediates well within 16-bit float range; the float32 result is the same |
| The centered 3-tap convolution as three shifted products of `[0, B x, 0]`, with the rows of `conv_mask` 0 zeroed before `in_proj` | No `CONV_2D` or `PAD`; padding never reaches a real token, which matches the checkpoints' code on one unpadded input |
| Attention with no causal mask, queries in blocks of 26 (the text recipe's), `bmm_4d`, `rotate_half` as a matmul, padded keys at -30,000 | Forms the NPU compilers take; -1e9 is -inf in 16-bit floats |
| Spellchecker: `proj(h) @ E.T` of the replace and append labels as one fused linear layer each, four outputs | No axis over 65,536 (the label axis is 128,802) |
| Policy linter and router: pooling as `bmm_4d` with the pools as inputs, 8 slots | Fixed shapes for any rules or routes up to 8 |

## Limits

- 128 tokens per input, a batch of one. Longer text needs a new export with a larger `SEQ_LEN`.
- At most 8 rules (policy linter) or routes (router).
- The spellchecker check is one tagging step by argmax; the checkpoint's `correct()` also gates tags on the detection head and iterates.
- A graph compiled for one SoC does not run on another.

## Checked

- `lfm2_5_encoder_npu_test.py`: 7 of 7 on macOS arm64.
- All 9 checkpoints in float32 PyTorch on macOS arm64, on `verify_lfm2_5_encoders.py`'s test inputs: the reference and the core (before conversion) against each checkpoint's own modeling code from its repository, run on each input cut to its real length (ColBERT queries: the 32 query tokens): every row's cosine similarity at least 0.999999, every decision equal.
- ColBERT against PyLate 1.6.0 (`models.ColBERT` in float32): the token ids and attention mask of a query and a document are the ones PyLate feeds (`<|startoftext|>`, the `[Q] ` or `[D] ` token, the text; a query padded with `<|im_end|>` to 32 tokens, mask 0 there), and the reference's and the core's vectors equal PyLate's `encode` output (largest difference 6.5e-7; a document without the skiplist tokens).
- `download export` then `parity` on macOS arm64 in the environment above:

  | Checkpoint | Least Pearson r | Equal decisions |
  |---|---:|---|
  | LFM2.5-Encoder-230M (hashes above) | 0.999488 | 5 of 5 masked tokens |
  | LFM2.5-ColBERT-350M | 0.999894 | top document of 5 of 5 queries |
  | LFM2.5-Encoder-350M-Prompt-Router | 1.000000 | 5 of 5 routes |
  | LFM2.5-Encoder-350M-Spellchecker | 0.999603 | 48 of 48 tags |

- `compile` of those four exports on Linux x86_64, for `tensor_g6` (`ai-edge-litert` 2.3.0 with the Tensor SDK) and `qualcomm_sm8850` (`ai-edge-litert` and `ai-edge-litert-sdk-qualcomm` 2.4.0): every operator on the NPU, each compiled model one `DISPATCH_OP`. On Tensor G6 that is 1,838 (Encoder-230M), 1,965 (ColBERT), 1,993 (Prompt-Router) and 1,958 (Spellchecker) operators.
- Those compiled models on the phones' NPUs through `run_model --accelerator=npu` of LiteRT 2.4.0, with LiteRT 2.4.0's dispatch library (on the S26 Ultra with the Qualcomm AI Runtime's HTP libraries); the logs show one dispatch partition for the whole graph. `compare` against the reference of the same export:

  | Checkpoint | Pixel 11 Pro (Tensor G6) | Galaxy S26 Ultra (SM8850) |
  |---|---|---|
  | LFM2.5-Encoder-230M | least r 0.999934, 5 of 5 masked tokens | least r 0.999995, 5 of 5 masked tokens |
  | LFM2.5-ColBERT-350M | least r 0.999794, top document of 5 of 5 queries | least r 0.999999, top document of 5 of 5 queries |
  | LFM2.5-Encoder-350M-Spellchecker | least r 0.999889, 48 of 48 tags | least r 0.999995, 48 of 48 tags |
  | LFM2.5-Encoder-350M-Prompt-Router | least r 1.000000, 5 of 5 routes | least r 1.000000, 5 of 5 routes |

Not run from this folder yet: the export and compile of the other five checkpoints, and a phone's CPU.

## Files

| File | What |
|---|---|
| `lfm2_5_encoder_npu.py` | The embedder and the core with the forms above, and the float32 reference of each checkpoint |
| `lfm2_5_encoder_npu_test.py` | Cases on a small LFM2: the core of each head against the reference, padding, ColBERT query expansion, the L2 norm in 16-bit floats, builtin operators and int8 weights after export, the embedder's int8 table, `compare` reading a 64-byte padded output; CPU, no download |
| `build_lfm2_5_encoders.py` | The three stages and the checkpoint list |
| `verify_lfm2_5_encoders.py` | `parity` (the export against the float32 checkpoint), `reference` (CPU outputs and `run_model` inputs) and `compare` (the phone's outputs against the reference) |
