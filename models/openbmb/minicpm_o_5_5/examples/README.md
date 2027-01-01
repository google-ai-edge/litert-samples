# MiniCPM-o 5.5 Demos

[MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) reads, sees, hears
and speaks. These Python demos run it on your own machine.

Demo                                    | What it does
:-------------------------------------- | :---------------------------------
[`chat`](chat/)                         | Talks with you in the terminal
[`screen_assistant`](screen_assistant/) | Answers questions about the screen
[`chrome_agent`](chrome_agent/)         | Controls Google Chrome by voice

## Quick start

> **On Apple Silicon macOS (36 GB+ RAM)?** You can skip Bazel and install the
> pre-built preview wheel from the
> [`minicpm-o-5.5-v0.1.0` release](https://github.com/google-ai-edge/litert-samples/releases/tag/minicpm-o-5.5-v0.1.0)
> — see [`plugin/README.md`](../plugin/README.md) for the one-line install.

### 1. Build the program that runs the model

```bash
bazel build --config=omni -c opt //models/openbmb/minicpm_o_5_5/runner:minicpm_o_5_5_stdio
MODEL="--program=$PWD/bazel-bin/models/openbmb/minicpm_o_5_5/runner/minicpm_o_5_5_stdio"
```

-   **On a Mac**, install Xcode and use
    `--noenable_platform_specific_config --config=omni_macos` instead of
    `--config=omni`.
-   **On Windows**, install the C++ tools of Visual Studio 2022, and run all
    commands in Git Bash. Use
    `--noenable_platform_specific_config --config=omni_windows` instead of
    `--config=omni`, `bazel --output_user_root=C:/b` instead of `bazel` to keep
    paths short, and `python` instead of `python3`.

The demos also need some Python packages:

```bash
pip install -r models/openbmb/minicpm_o_5_5/examples/requirements.txt
```

### 2. Chat

```bash
python3 -m models.openbmb.minicpm_o_5_5.examples.chat.chat "$MODEL"
```

The first start downloads the model (20.7 GB) from
[Hugging Face](https://huggingface.co/litert-community/MiniCPM-o-5_5).
`--model_path=...` uses a file that you already have.

## CPU or GPU

The model runs on the GPU on macOS and Windows, and on the CPU on Linux.
`--backend=gpu` or `--backend=cpu` changes this.

A GPU needs room for 20.5 GB of weights: a Mac with 36 GB or more of memory, or
a graphics card with 24 GB or more. On Windows, it also needs
`pip install litert-lm-api`, which has the shader compiler.

## Use `litert serve` instead

The demos can share one server. Install the [plugin](../plugin/README.md) and
start it:

```bash
litert serve minicpm-o-5.5 --port 8000
```

Then give the demos its address. Nothing else changes:

```bash
MODEL="--base_url=http://127.0.0.1:8000"
```

## Write your own demo

[`omni_client`](omni_client/) runs the model for all demos. A demo only needs
this:

```python
from models.openbmb.minicpm_o_5_5.examples.omni_client import backends

model = backends.LocalBackend("path/to/minicpm_o_5_5_stdio", "path/to/minicpm_o_5_5.litertlm")
answer = model.generate(
    backends.BackendTurnRequest(
        prompt_text="What is in this picture?",
        image_path="photo.jpg",
        generate_audio=True,
        wav_output_path="answer.wav",
    )
)
print(answer.text)
model.close()
```

| Module          | Purpose                                                   |
| :-------------- | :-------------------------------------------------------- |
| `backends`      | Runs the model: `LocalBackend`, or `ServerBackend` with a |
:                 : server. `on_audio` plays speech while it arrives.         :
| `backend_flags` | The flags of the demos, such as `--program` and           |
:                 : `--base_url`                                              :
| `agent`         | Conversation with notes about the user and tool calls     |
| `voice_io`      | Microphone, speaker and speech detection                  |

Put a new demo in its own directory next to the others. Demos use `omni_client`,
but not each other.
