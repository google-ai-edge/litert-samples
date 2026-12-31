<!-- Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# OvisOCR3 with the LiteRT Tensor API

This C++ sample reads one PNG or JPEG and prints the text that
[OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) finds in it. The vision
tower is written in this directory with the
[LiteRT Tensor API](https://github.com/google-ai-edge/LiteRT/tree/main/tensor).
The text decoder graph and its weight hooks are LiteRT's
`tensor/models/qwen3_5`, used unchanged.

It was run on these platforms:

| Platform | CPU | GPU |
| --- | --- | --- |
| Linux x86-64 | FP32, INT8 | not built |
| macOS, Apple silicon | FP32 | Metal: FP32, INT8 |
| Android 17, Pixel 11 Pro | INT8 | OpenCL: INT8 |

On Linux or macOS, after the [download](#download-the-model) and the
[build](#build):

```bash
"$BIN" --model_dir="$MODEL" --image=/path/to/page.png
```

* **INT8.** Its logits differ from FP32, so the text can differ on documents
  other than the two checked.
* **Large images.** An image is scaled down to fit 768 image tokens by
  default and 1024 at most. One token covers 32 x 32 pixels.
* **Long text.** Output stops at 128 tokens unless you raise
  `--max_new_tokens`.

## Download the model

You need Bazelisk, Git with Git LFS, Bash, curl, a C++17 toolchain, Rust with
Cargo, and Python 3.12 in an active virtual environment. Run these commands in
Bash from the litert-samples root.

```bash
export SAMPLE="$PWD/models/ovis/ovisocr3/tensor_api"
export MODEL="$HOME/ovisocr3-model"
python3 -m pip install huggingface_hub
hf download ATH-MaaS/OvisOCR3 \
  model.safetensors config.json generation_config.json \
  tokenizer.json tokenizer_config.json vocab.json merges.txt \
  preprocessor_config.json video_preprocessor_config.json \
  chat_template.jinja prompts/plain_ocr.txt \
  --revision 5836ee09721235682afe7229595b688e7ba750bb --local-dir "$MODEL"
```

The program reads `model.safetensors`, `config.json`,
`generation_config.json`, `tokenizer.json` and the prompt. The other files are
for the comparison with Transformers.

## Build

The targets cannot be built in this repository's own Bazel workspace yet, so
build them in a LiteRT checkout. Get LiteRT at this revision and copy the
sample into it. Keep using the same shell for the later steps.

```bash
export WORK="$(mktemp -d)"
export LITERT="$WORK/LiteRT"
git clone --filter=blob:none --no-checkout https://github.com/google-ai-edge/LiteRT "$LITERT"
cd "$LITERT"
GIT_LFS_SKIP_SMUDGE=1 git checkout 87a9cb545caf723e81088b8d67889a113879d09b
DST=tensor/examples/ovisocr3
mkdir -p "$DST"
cp "$SAMPLE"/*.{h,cc} "$DST/"
sed 's|@litert_archive//tensor|//tensor|g' "$SAMPLE/BUILD" >"$DST/BUILD"
```

`prepare_tokenizer.sh` downloads tokenizers-cpp v0.1.1. To use an archive you
already have, export `TOKENIZERS_ARCHIVE` with its absolute path.

### Linux (CPU)

```bash
"$SAMPLE/prepare_tokenizer.sh" "$WORK/tok"
bazelisk --batch --output_base="$WORK/bzl" build -c opt \
  --override_repository=tokenizers_cpp="$WORK/tok" \
  //tensor/examples/ovisocr3:ovisocr3_main
BIN="$LITERT/bazel-bin/tensor/examples/ovisocr3/ovisocr3_main"
```

### macOS (CPU and Metal)

This build needs a full Xcode installation, not only the Command Line Tools.

The GPU target needs `tools/build_defs/swift/BUILD`, which LiteRT does not
contain at this revision. Add it as an alias to the `no_module` target in
`rules_swift`, then build both targets:

```bash
mkdir -p "$LITERT/tools/build_defs/swift"
cat >"$LITERT/tools/build_defs/swift/BUILD" <<'EOF'
package(default_visibility = ["//visibility:public"])

alias(
    name = "no_module",
    actual = "@build_bazel_rules_swift//swift:no_module",
)
EOF
```

```bash
"$SAMPLE/prepare_tokenizer.sh" "$WORK/tok"
bazelisk --batch --output_base="$WORK/bzl" build -c opt \
  --config=macos_arm64 \
  --override_repository=tokenizers_cpp="$WORK/tok" \
  //tensor/examples/ovisocr3:ovisocr3_main \
  //tensor/examples/ovisocr3:ovisocr3_gpu
BIN="$LITERT/bazel-bin/tensor/examples/ovisocr3/ovisocr3_main"
GPU_BIN="$LITERT/bazel-bin/tensor/examples/ovisocr3/ovisocr3_gpu"
```

### Android arm64 (CPU and OpenCL)

This build was done on Linux and needs no extra file in LiteRT. You also need
rustup, and adb to run the sample on a phone. Install the Android SDK with
platform 35, build tools 35.0.1 and NDK r28. Export `ANDROID_SDK_HOME` with the
SDK root.

```bash
export ANDROID_NDK_HOME="$ANDROID_SDK_HOME/ndk/28.0.13004108"
export ANDROID_SDK_API_LEVEL=35 ANDROID_NDK_API_LEVEL=26
export ANDROID_BUILD_TOOLS_VERSION=35.0.1 ANDROID_NDK_VERSION=28
rustup target add aarch64-linux-android
"$SAMPLE/prepare_tokenizer.sh" "$WORK/tok-android" android
bazelisk --batch --output_base="$WORK/abzl" build -c opt \
  --config=android_arm64 --symlink_prefix=mobile- \
  --override_repository=tokenizers_cpp="$WORK/tok-android" \
  //tensor/examples/ovisocr3:ovisocr3_main \
  //tensor/examples/ovisocr3:ovisocr3_gpu
ANDROID_BIN_DIR="$LITERT/mobile-bin/tensor/examples/ovisocr3"
```

## Run

On Linux or macOS, on the CPU:

```bash
"$BIN" --model_dir="$MODEL" --image=/path/to/page.png
```

On macOS, on the GPU:

```bash
"$GPU_BIN" --backend=gpu --model_dir="$MODEL" --image=/path/to/page.png
```

On an Android phone, on the GPU:

```bash
D=/data/local/tmp/ovisocr3
adb shell "mkdir -p $D/model/prompts"
adb push "$MODEL"/{model.safetensors,config.json,generation_config.json,tokenizer.json} "$D/model/"
adb push "$MODEL/prompts/plain_ocr.txt" "$D/model/prompts/"
adb push /path/to/page.png "$D/page.png"
adb push "$ANDROID_BIN_DIR/ovisocr3_gpu" "$D/"
adb shell "cd $D && chmod 755 ovisocr3_gpu && ./ovisocr3_gpu --backend=gpu \
  --weights=int8 --model_dir=$D/model --image=$D/page.png"
```

For the phone's CPU, use `ovisocr3_main` in place of `ovisocr3_gpu` in the last
two commands, and pass `--backend=cpu`.

The text goes to stdout and messages go to stderr.

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model_dir` | required | Checkpoint directory |
| `--image` | required | PNG or JPEG file |
| `--backend` | `cpu` | `cpu`, or `gpu` with the `ovisocr3_gpu` target |
| `--weights` | `fp32` | `fp32` or `int8` |
| `--max_new_tokens` | `128` | Maximum number of generated tokens |
| `--max_image_tokens` | `768` | Image token cap, from 1 to 1024 |
| `--prompt_file` | `prompts/plain_ocr.txt` in the model directory | UTF-8 prompt |
| `--dump_dir` | none | Directory for raw tensors, used by `verify/check.py` |

* **INT8.** `--weights=int8` quantizes the text decoder's linear weights and
  its output head when the model loads. The vision tower is not quantized.
  Both modes read the same checkpoint.
* **Image file.** The image must be a seekable file, so a pipe does not
  work. The program rejects images above 134217728 pixels and aspect ratios
  above 200.
* **Image size.** Each side is rounded to a multiple of 32, as in the model's
  own image processor.
* **Prompt.** The prompt must not contain the image or vision marker tokens.

## Files

* `preprocess.{h,cc}` decodes and resizes the image, cuts it into patches and
  prepares the position tables for the vision tower.
* `vision_weights.{h,cc}` opens the safetensors checkpoint and registers
  LiteRT's Qwen3.5 weight conversion hooks.
* `vision_graph.{h,cc}` builds the 12-block vision transformer. It merges each
  group of four patches into one 1024-element vector.
* `decoder.{h,cc}` tokenizes the prompt and puts the image vectors in place of
  the image tokens.

## How it was checked

The two test images are a short page and a receipt, both rendered by
`verify/ref_dump.py`. Every platform, backend and weight mode in the table at
the top printed exactly the text that Transformers gives for both images.

These are rendered images with a few lines of English. Only the default prompt
was checked.

## Compare with Transformers

This also needs the DejaVu Sans Mono font.

```bash
python3 -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install transformers==5.27.1 pillow numpy safetensors
OUT="$WORK/verify"
python3 "$SAMPLE/verify/ref_dump.py" "$MODEL" "$OUT/ref"
for name in page receipt resized; do
  for mode in fp32 int8; do
    if [[ $mode == int8 && $name == resized ]]; then continue; fi
    dump="$OUT/$mode/$name"
    mkdir -p "$dump"
    "$BIN" --model_dir="$MODEL" --image="$OUT/ref/$name.png" \
      --weights="$mode" --dump_dir="$dump" >"$dump/text.txt"
    flags=()
    if [[ $mode == int8 ]]; then flags=(--int8 "$OUT/fp32/$name"); fi
    if [[ $name == resized ]]; then flags=(--resized); fi
    python3 "$SAMPLE/verify/check.py" "$OUT/ref/$name" "$dump" "${flags[@]}"
  done
done
```

For page and receipt, `verify/check.py` ends with a `PASS` line. It exits with
an error when the text differs from Transformers, or when FP32 fails a numeric
limit. For the resized image it only prints the differences.

`ref_dump.py` also writes `large.jpg`, which has no reference:

```bash
"$BIN" --model_dir="$MODEL" --image="$OUT/ref/large.jpg"
```
