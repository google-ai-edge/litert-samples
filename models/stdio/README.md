# Run LiteRT Omni models in LiteRT CLI

> **Experimental.** The program, its protocol and the interface for runners of
> LiteRT CLI can change at any time, also in ways that break what you have built.

`omni_stdio_binary` builds a program that keeps a LiteRT Omni model loaded and
answers requests on stdin. LiteRT CLI starts it for `litert run` and
`litert serve`. [`PROTOCOL.md`](PROTOCOL.md) describes the
requests and answers, and [`verify_omni_stdio.py`](verify_omni_stdio.py) checks a
program or a plugin.

## Example: Whisper

LiteRT CLI knows this model already and only needs the program:

```bash
bazel build -c opt --config=omni //models/stdio/omni:omni_stdio
export LITERT_OMNI_PROGRAM=$PWD/bazel-bin/models/stdio/omni/omni_stdio

pip install litert-cli-nightly
litert run litert-community/whisper-tiny --input speech.wav
```

`$LITERT_OMNI_PROGRAM --list_models` prints the names of the models in it.

On a Mac with Apple silicon, build with
`--noenable_platform_specific_config --config=omni_macos` instead of
`--config=omni`, and on Windows with
`--noenable_platform_specific_config --config=omni_windows`.

## Use your own model

1.  Write its runner like the others in `models/<family>/<model>/runner`. Its
    `cc_library` registers the model and has `alwayslink = 1`.

2.  Build a program with it, in the `BUILD` file of the runner:

    ```python
    load("//models/stdio/omni:omni_stdio.bzl", "omni_stdio_binary")

    omni_stdio_binary(
        name = "my_model_stdio",
        models = [":my_model"],
    )
    ```

    `models` takes several models, from this repo and from LiteRT-LM. If two of
    them register the same name, give each a program of its own. If Bazel does
    not know a repository that a model of LiteRT-LM needs, copy its rule from the
    `WORKSPACE` of [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM).

3.  Write a small Python package that tells LiteRT CLI about the model and starts
    the program. `litert_cli/runners/__init__.py` in
    [LiteRT CLI](https://github.com/google-ai-edge/litert-cli) describes how.
    Users install it with `litert plugin install`.
