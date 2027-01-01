# MiniCPM-o 5.5 as a Python Package

The package `litert-minicpm-o-5-5` runs MiniCPM-o 5.5 without a build. It has

-   the `minicpm-o` command, which starts the [demos](../examples/README.md),
    and
-   a plugin for [LiteRT CLI](https://github.com/google-ai-edge/litert-cli),
    which serves the model with an OpenAI-compatible API.

It is not on PyPI yet. Until then, [build it](#build-the-package) yourself.

## Start a demo

```bash
pip install litert_minicpm_o_5_5-*.whl
minicpm-o chat
```

`minicpm-o screen` and `minicpm-o chrome` start the other demos. The first start
downloads the model (20.7 GB).

## Serve the model

This needs LiteRT CLI 0.5 or newer, for now from the nightly builds:

```bash
pip install litert-cli-nightly
litert serve minicpm-o-5.5 --port 8000
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "minicpm-o-5.5", "messages": [{"role": "user", "content": "Hi"}]}'
```

The model also hears and speaks:

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions -F model=minicpm-o-5.5 -F file=@question.wav
curl http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model": "minicpm-o-5.5", "input": "Good morning!"}' -o morning.wav
```

The demos can use this server with `--base_url=http://127.0.0.1:8000`, and so
can any OpenAI client. `litert serve` also takes the path of a model file
instead of `minicpm-o-5.5`.

## CPU or GPU

The model runs on the GPU on macOS and Windows, and on the CPU on Linux. To
change this, pass `--backend=gpu` or `cpu` to a demo, and `--accelerator=gpu` or
`cpu` to `litert serve`. The [demos](../examples/README.md#cpu-or-gpu) say what
a GPU needs.

On a GPU, the first start of the server writes about 20 GB of compiled weights
to `~/.cache/litert-cli`. The next start is faster with them. Without that much
disk space, start it with `--model-params cache_dir=:nocache`.

## Build the package

First build the program for your system:

```bash
bazel build --config=omni -c opt //models/openbmb/minicpm_o_5_5/runner:minicpm_o_5_5_stdio
```

macOS and Windows need
[other options](../examples/README.md#1-build-the-program-that-runs-the-model).

Then put it into a package. For the other systems, use `macos-arm64` and
`windows-x86_64`:

```bash
python3 models/openbmb/minicpm_o_5_5/plugin/package.py \
  --output_dir=/tmp/minicpm-o \
  --program=linux-x86_64=$PWD/bazel-bin/models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_stdio
```

`/tmp/minicpm-o` then has the wheel for `pip install`, and an `index.json`. If
you publish both at the same address,
`litert plugin install https://.../index.json` installs the package too.
