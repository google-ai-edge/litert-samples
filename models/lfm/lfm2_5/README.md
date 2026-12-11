# LFM2.5 text models for the CPU, the Google Tensor G6 NPU and the Qualcomm SM8850 NPU

Scripts that build the 11 public LFM2.5 text checkpoints of [Liquid AI](https://huggingface.co/LiquidAI) (`model_type` `lfm2`: short convolutions and attention) into `.litertlm` bundles run by [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM):

- **CPU**: int8 weights with int8 activations (`dynamic_wi8_afp32`), prefill signatures of 1,024, 256, 64, 16, 4 and 1 tokens, a 2,048-token cache, greedy sampling by default.
- **NPU**, for LiteRT-LM's NPU executor: int8 weights (`weight_only_wi8_afp32`), a split cache, prefill calls of 128 tokens, a 2,048-token cache, compiled ahead of time for Google Tensor G6 (Pixel 11) or Qualcomm SM8850. One export serves both SoCs; only the compile stage differs.

The recipe is scripts only: no compiled model and no file of a vendor SDK. You compile with your own access to the vendor's SDK and check your bundle against the CPU ([below](#check-a-bundle-on-a-phone)).

## Before you start

- **litert-torch with two changes that are not merged yet**, for the NPU export. [#1505](https://github.com/google-ai-edge/litert-torch/pull/1505) exports models with conv cache layers, such as LFM2.5's short convolutions, with a split cache; [#1510](https://github.com/google-ai-edge/litert-torch/pull/1510) adds `torch.ops.tfl.sum` with `keep_dims`, which the extension's single-token convolution calls. [Environment](#environment) builds litert-torch main `046b0e5` with both. The NPU export stage stops at once, naming what is missing, on a litert-torch without them.
- **Tensor SDK**, for the Tensor G6 compile. The compiler for Tensor G6 is in Google's Tensor SDK, a Beta that each developer signs up for on Google's [Tensor SDK page](https://developers.google.com/edge/litert/next/tensor-sdk). Install it as its documentation says (Linux x86_64). The compile stage runs with the Python of that environment.
- **Gemma terms**, for the Tensor G6 compile. It hands the compiler the option file Google published with its Gemma 3 1B bundle for Tensor G6, `Gemma3-1B-IT_Google_Tensor_G6.pb` from [litert-community/Gemma3-1B-IT](https://huggingface.co/litert-community/Gemma3-1B-IT) at revision `a9bd8564`. That repository is gated: accept the Gemma terms there and `hf auth login`. The download stage fetches the file for `--target tensor_g6`; it is not part of this recipe, and the bundle does not contain it.
- **Qualcomm's compiler**, for the SM8850 compile: a Linux x86_64 environment with `ai-edge-litert-sdk-qualcomm` (2.4.0 carries QAIRT 2.52.0.261104) and the Qualcomm AI Runtime SDK it uses; on Ubuntu x86_64 the compiler plugin also needs `libc++1` from `apt`. The compile stage runs with the Python of that environment.

## Environment

```bash
git clone https://github.com/google-ai-edge/litert-torch
git -C litert-torch checkout 046b0e5
git -C litert-torch fetch origin pull/1505/head pull/1510/head
git -C litert-torch cherry-pick -n fa1b0b9 e6a651c
uv venv --python 3.12 venv && . venv/bin/activate
uv pip install ./litert-torch \
    torch==2.14.0 transformers==5.22.2 ai-edge-litert-nightly==2.4.0.dev20261121 \
    litert-converter==0.6.0.dev20261119 litert-quantizer-nightly==0.12.0.dev20261123 \
    litert-lm-builder-nightly==0.20.0.dev20261119
```

`./litert-torch` is main `046b0e5` with the commits of #1505 (`fa1b0b9`) and #1510 (`e6a651c`) applied: the tree the hashes below come from. These are the versions the recipe was checked with, on Python 3.12.

## Build

`--slug` picks the checkpoint ([table](#checkpoints)); `--target` is `cpu`, `tensor_g6` or `qualcomm_sm8850`.

```bash
python lfm2_5_npu_extension_test.py                                    # 22 tests, CPU, no download

# CPU
python build_lfm2_5.py download export --slug lfm2_5_230m --target cpu --work out_230m_cpu

# NPU: the export, then the compile for one SoC
python build_lfm2_5.py download export embedder --slug lfm2_5_230m --target tensor_g6 --work out_230m
<Tensor SDK environment>/bin/python build_lfm2_5.py compile --slug lfm2_5_230m --target tensor_g6 --work out_230m
python build_lfm2_5.py bundle --slug lfm2_5_230m --target tensor_g6 --work out_230m   # out_230m/LFM2.5-230M_Google_Tensor_G6.litertlm
python verify_lfm2_5.py reference --slug lfm2_5_230m --work out_230m                  # out_230m/reference.json
python verify_lfm2_5.py parity --slug lfm2_5_230m --work out_230m                     # out_230m/pytorch_vs_tflite_parity.json
```

For SM8850 run `compile` and `bundle` with `--target qualcomm_sm8850` in the same working directory, `compile` with the Python of the Qualcomm environment; the bundle is `LFM2.5-230M_Qualcomm_SM8850.litertlm`.

| Stage | What it does | Writes |
|---|---|---|
| `download` | The checkpoint's files that the export reads, at the pinned revision; for `tensor_g6`, the option file | `WORK/<repo name>/`, `WORK/Gemma3-1B-IT_Google_Tensor_G6.pb` |
| `export`, `cpu` | litert-torch's stock exporter with `lfm2_5_cpu_extension.py`: `--prefill_lengths=1024,256,64,16,4,1 --cache_length=2048 --quantization_recipe=dynamic_wi8_afp32 --apply_gpu_composites=False --sampler_top_k=1 --use_jinja_template=True --externalize_embedder=False --single_token_embedder=False --bundle_litert_lm=True` and the checkpoint's `tokenizer.json`, with `PYTHONHASHSEED=0` | `WORK/<repo name>_int8_ekv2048.litertlm` |
| `export`, NPU | litert-torch's stock exporter with `lfm2_5_npu_extension.py`: `--split_cache=True --prefill_lengths=128 --cache_length=2048 --quantization_recipe=weight_only_wi8_afp32 --keep_temporary_files=True --bundle_litert_lm=True` and the checkpoint's `tokenizer.json`, with `PYTHONHASHSEED=0` | `WORK/export/` |
| `embedder` | Points the embedder's `EMBEDDING_LOOKUP` at the int8 table, which it dequantizes row by row, and drops the `DEQUANTIZE` of the whole table in front of it | `WORK/export/embedder_direct.tflite` |
| `compile`, `tensor_g6` | `ai_edge_litert.aot.aot_compile` with `Target(SocModel.TENSOR_G6)`, `keep_going=False`, `google_tensor_truncation_type="half"` and `google_tensor_extra_options_path` set to the option file. The two 2.6B models compile each signature on its own with the same options and merge them ([why](#the-26b-models-on-tensor-g6)). Stops unless every operator goes to the NPU | `WORK/compiled_tensor_g6/` |
| `compile`, `qualcomm_sm8850` | Points each `FULLY_CONNECTED` at its int8 weight, dropping the `DEQUANTIZE` in front of it, then the Qualcomm compiler plugin for `SM8850` with `qualcomm_optimization_level="O3"`, `qualcomm_enable_weight_sharing="true"` and `qualcomm_vtcm_size=4`. Stops unless every operator goes to the NPU | `WORK/compiled_qualcomm_sm8850/` |
| `bundle` | litert-lm-builder: the LlmMetadata, ExecutorMetadata, tokenizer, compiled model, embedder and auxiliary model, weights inside the graphs; reads the file back and compares every section with its source | `WORK/<repo name>_<SoC>.litertlm` |

`--model DIR` and `--options FILE` use local copies instead of downloads. The extension goes to the exporter by its module name, with this folder on `PYTHONPATH`: from a file path, litert-torch names the module after a hash of the path, and tensor names carry it.

### Checkpoints

The NPU export and embedder stages give these files in the environment above:

| `--slug` | Checkpoint | Revision | Layers (conv + attention) | `model_quantized.tflite` bytes | `model_quantized.tflite` sha256 | `embedder_direct.tflite` sha256 |
|---|---|---|---|---:|---|---|
| `lfm2_5_230m` | [LiquidAI/LFM2.5-230M](https://huggingface.co/LiquidAI/LFM2.5-230M) | `40cb2ad3` | 14 (8 + 6) | 236,115,216 | `3bfa4db750ddb8b88a17418b3f4094b3757a51dc8cc6faf1efc8ee416e91dce3` | `7ea2eb035bc5db25383aef6d35219245f7e3ee4c1bcbdb745727600dd2c63326` |
| `lfm2_5_230m_base` | [LiquidAI/LFM2.5-230M-Base](https://huggingface.co/LiquidAI/LFM2.5-230M-Base) | `9d2be551` | 14 (8 + 6) | 236,115,216 | `46b6fecc014cbbf872259c500216f64002c5e79b304c40546aaee963243ab4f6` | `f45c067debdbc7b74b9a843e55fdfd48fd5dd9f01df1f77e05eeae953a11909a` |
| `lfm2_5_350m` | [LiquidAI/LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M) | `9921cd4d` | 16 (10 + 6) | 363,118,176 | `4d8319e268f0f91156bbfcf92a6cc53c4a0ebc3d427950d8affe72021e01d988` | `eb873bf338e04b64cd8a551d2138c1aed0a3f81bc8ef90e6122760015220726a` |
| `lfm2_5_350m_base` | [LiquidAI/LFM2.5-350M-Base](https://huggingface.co/LiquidAI/LFM2.5-350M-Base) | `9960764e` | 16 (10 + 6) | 363,118,176 | `2ac53879f4b7063695e9c72ad99c247a005d29ab908ad7482cb7c2c6c078d21a` | `782316078602d7b54a2f17ce3bb9a9a01abfcbfa36d7acab7b4d44bea58d3d4c` |
| `lfm2_5_1_2b_instruct` | [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) | `b9d816ab` | 16 (10 + 6) | 1,183,592,160 | `288866136f452d242dc4456f99b6b2aabfd7050fa30a0dd394fc6c100f3145b1` | `1e7673ae037c6b094cb951189dd6a28d175953e841f0161b3c6177110bc80393` |
| `lfm2_5_1_2b_thinking` | [LiquidAI/LFM2.5-1.2B-Thinking](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking) | `fa4681e3` | 16 (10 + 6) | 1,183,592,160 | `63d9ef96f1606f3aff4b8b89547e1da437022427248eabd8bf2d6ce865b45674` | `489bc9172c424792df2b943d9a6e6daa6b80c623f8a743cd698ba3e1c409cdd6` |
| `lfm2_5_1_2b_base` | [LiquidAI/LFM2.5-1.2B-Base](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Base) | `7453bca9` | 16 (10 + 6) | 1,183,592,160 | `954d76e3242bc23894218c60d42cbc5b7ce8a8a5fc32f05b555fe1d52e1f8355` | `c6179c1fcab493dc889467ee8f05be222f7a5ca614c81a1810ce8ba43e16faf1` |
| `lfm2_5_1_2b_jp` | [LiquidAI/LFM2.5-1.2B-JP](https://huggingface.co/LiquidAI/LFM2.5-1.2B-JP) | `58ef35ca` | 16 (10 + 6) | 1,183,592,160 | `26f78974249ebef0489dbe90113e886096ad90bcc4d13e71911dff59b78f73d8` | `2592af726aeaddfa3c516a4e7a9b773f9552de80127bb66361e068691ff88a9a` |
| `lfm2_5_1_2b_jp_202606` | [LiquidAI/LFM2.5-1.2B-JP-202606](https://huggingface.co/LiquidAI/LFM2.5-1.2B-JP-202606) | `52b8b447` | 16 (10 + 6) | 1,183,592,160 | `0ea451785f9af877bdad83ed61471272e8f48982b2e825d1acdfb74049bed6ac` | `be36526159a56b99c505255fb5c68a149fc70d2bbc1a44b7f2d6d3155eab41ab` |
| `lfm2_5_2_6b` | [LiquidAI/LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B) | `7141b56c` | 30 (22 + 8) | 2,725,702,224 | `3ddcce33d5075c6d904dd075506eeedcb7176d8959a60e0ee0d26863ed7a6764` | `0c8df180ebf37b0bdfc0f8fb5f364805533780f9d20af108cd352281d7121931` |
| `lfm2_5_2_6b_base` | [LiquidAI/LFM2.5-2.6B-Base](https://huggingface.co/LiquidAI/LFM2.5-2.6B-Base) | `c57bdaed` | 30 (22 + 8) | 2,725,702,224 | `cf37c14b10e949e41956de236a40526ae56aa45a31f55c83b59ae5e4cc73859c` | `1487f0057c06c94ab22bcfcc2b218b0ffa10bbab9bfa98194035b6eafa18a5fc` |

Check a bundle by its replies, not by its hash.

## Check a bundle on a phone

These steps have not been run with a bundle from this folder yet.

You need LiteRT-LM's `litert_lm_advanced_main` built for Android arm64 (`bazel build --config=android_arm64 //runtime/engine:litert_lm_advanced_main`, as LiteRT-LM's build guide describes) and the SoC's LiteRT dispatch library: for Tensor G6, LiteRT 2.4.0's [`libLiteRtDispatch_GoogleTensor.so`](https://storage.googleapis.com/litert/binaries/2.4.0/android_arm64/libLiteRtDispatch_GoogleTensor.so); for SM8850, `libLiteRtDispatch_Qualcomm.so` with the Qualcomm AI Runtime's HTP libraries for Hexagon v81 from the same QAIRT release that compiled the model (`2.52.0.261104` for `ai-edge-litert-sdk-qualcomm` 2.4.0). The bundle turns on the NPU executor's handwritten sampler, masks and cache update itself, so the command line needs no NPU flag.

```bash
adb shell mkdir -p /data/local/tmp/lfm2_5
adb push litert_lm_advanced_main <dispatch libraries> \
    out_230m/LFM2.5-230M_Google_Tensor_G6.litertlm prompts /data/local/tmp/lfm2_5/
mkdir -p replies
for p in arithmetic passage; do
  adb shell "cd /data/local/tmp/lfm2_5 && LD_LIBRARY_PATH=. ./litert_lm_advanced_main --backend=npu \
      --model_path=LFM2.5-230M_Google_Tensor_G6.litertlm --litert_dispatch_lib_dir=. \
      --input_prompt_file=prompts/$p.txt --max_output_tokens=256" > replies/$p.txt
done
python verify_lfm2_5.py compare --slug lfm2_5_230m --work out_230m --replies replies
```

`reference.json` also holds `jp_qa` for the two JP models and the continuations `base_capital` and `base_math` for the base models; capture a reply for each name it holds. `compare` takes the line the Pixel's `libedgetpu_litert.so` prints to stdout and the CLI's `[thought]` markers out of each reply and compares it with the CPU's text for the same prompt: the uncompiled export through ai_edge_litert's interpreter, greedy, fed as the NPU executor feeds the bundle. On a difference it prints both texts there and how far apart the CPU's two best tokens were at that step: under about 0.3, the NPU's 16-bit floats can pick the other token.

## What the extensions change, and why

`lfm2_5_npu_extension.py` subclasses litert-torch's built-in `Lfm2Extension` and refuses any export without `split_cache`. `lfm2_5_cpu_extension.py` subclasses it in turn, keeps the built-in `lfm2` patches for the stock export, and shares its `build_llm_metadata`.

| Change | Why |
|---|---|
| `get_export_defaults`: the checkpoint's own Jinja template, without the built-in extension's `litert_lm_llm_metadata_override`; for the NPU, `enable_neon_for_npu_greedy_sampling`, `use_hw_masking_for_npu` and `use_hw_cache_update_for_npu` in the ExecutorMetadata | The override fetches one `lfm2` template from LiteRT-LM's main branch, while the 11 checkpoints carry different templates and two vocabularies. LiteRT-LM's NPU executor uses its handwritten sampler, masks and cache update only when the bundle asks for them |
| `build_llm_metadata`: the EOS id from the generation config as the only stop, as a token id (7, or 124900 for the 2.6B models) | `<\|im_end\|>`, the template's turn end, is the EOS token itself |
| `build_llm_metadata`: the template's conditions that keep the thought of the latest assistant turn dropped, so every earlier turn renders without it | LiteRT-LM renders the history again at each turn and needs the new render to extend the old one |
| `build_llm_metadata`: a `parse_content` macro in the older templates (350M-Base, 1.2B-Base, 1.2B-JP, 1.2B-JP-202606) that turn non-string content into JSON | LiteRT-LM passes message content as a list of parts; the macro renders it as the same string |
| Each RMSNorm as plain operators on x / max\|x\| | In 16-bit floats the squares of small activations underflow to 0; the NPU compilers also need no `odml.rms_norm` composite |
| `lm_head` with its weight times 8 and the final norm's weight over 8; each MLP's `w1` and `w3` times 4 and its `ffn_norm` over 4 | The NPU sums an int8 fully connected layer in 16-bit floats before its per-row scale, and these layers come closest to 65,504. The logits are the same |
| The single-token convolution as one product with the 3 stacked taps and a `tfl.sum` that keeps the reduced axis | Pixel 11's on-device compiler fails on litert-torch's tap-by-tap form over one-row slices of the state; `Tensor.sum` loses the kept axis in conversion |
| The prefill convolution through litert-torch's `short_conv` composite, with the real slots read from the mask's diagonal | Padding slots of a short prefill call stay out of the conv state |
| Prefill attention in blocks of 26 queries, and `rotate_half` as a matmul with a signed permutation | The blocks Pixel 11's on-device compiler takes for LFM3-1.7B's attention against 2,048 + 128 keys; it rejects the half-width slices of a head |

### The 2.6B models on Tensor G6

One compile of both signatures of a 2.6B model does not fit the 32-bit offsets of one flatbuffer. The compile stage runs the compiler plugin once per signature (`apply_plugin_main --subgraphs=<i>`, after `aot_compile`'s own MLIR pass) and merges the two results: one flatbuffer with both compiled subgraphs, then each bytecode at a 64-bit `bytecode_offset` in its `DISPATCH_OP`, and the signatures' tensor indices looked up again by name.

## Limits

- 2,048 tokens in all, for the prompt, the reply and every earlier turn; on the NPU, prefill runs in calls of 128 tokens.
- NPU: greedy decoding only; the NPU executor ignores the sampler settings.
- A bundle compiled for one SoC does not run on another.
- `verify_lfm2_5.py` checks single turns only.

## Checked

- `lfm2_5_npu_extension_test.py`: 22 of 22 on macOS arm64.
- LFM2.5-230M on macOS arm64 in the environment above:
  - The NPU export and embedder stages give the two hashes of its row. The other ten rows were not re-run from this folder.
  - `reference`: both prompts end with the stop id, after 39 and 43 tokens. `parity`: for both prompts the 32 greedy tokens equal those of the float32 checkpoint in PyTorch, and the first step's logits correlate at 0.9994 and 0.9996.
  - The CPU bundle through `litert-lm run` of the `litert-lm` 0.20.1 wheel on the CPU: `compare` finds both replies equal to `reference.json` (2 of 2).
  - The SM8850 compile stage's `FULLY_CONNECTED` rewrite on this export: 233 layers read their int8 weight, no `DEQUANTIZE` is left, and the file loads in ai_edge_litert's interpreter. The Qualcomm compiler itself did not run.

Not run from this folder yet: the Tensor G6 and SM8850 compiles (the merge for the 2.6B models only in its unit test), the bundle stage, and any bundle on a phone.

## Files

| File | What |
|---|---|
| `lfm2_5_npu_extension.py` | The out-of-tree `ModelExtension` for the NPU: the split-cache patches above, `get_export_defaults` and `build_llm_metadata` |
| `lfm2_5_cpu_extension.py` | The out-of-tree `ModelExtension` for the CPU: its own `get_export_defaults`, no model patch, the NPU extension's `build_llm_metadata` |
| `lfm2_5_npu_extension_test.py` | `ModelExtensionTestMixin` contract tests and cases of its own on a small LFM2: the convolution against litert-torch's composite, the rescaled weights, the plain RMSNorm, the mask diagonal, the query blocks against one block, the template rewrites, the stops, the export plan, the ExecutorMetadata and the per-signature merge; CPU, no download |
| `build_lfm2_5.py` | The five stages |
| `verify_lfm2_5.py` | `reference` (CPU references), `parity` (the export against the float32 checkpoint) and `compare` (the phone's replies against the references) |
| `prompts/` | The prompts, without a trailing newline: the CLI's `--input_prompt_file` reads them as they are |
