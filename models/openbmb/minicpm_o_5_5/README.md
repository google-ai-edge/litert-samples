# MiniCPM-o 5.5 for LiteRT

[MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) of OpenBMB reads,
sees, hears and speaks. This directory runs it on your own machine with
[LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM).

-   **Try it:** the [demos](examples/README.md) let you chat, ask about your
    screen, and control Chrome by voice
    ([1080p Chrome demo video](https://github.com/google-ai-edge/litert-samples/releases/download/minicpm-o-5.5-v0.1.0/minicpm_o_5_5_chrome_demo_1080p.mp4)).
    On Apple Silicon macOS (36 GB+ RAM), the
    [`minicpm-o-5.5-v0.1.0` preview wheel](https://github.com/google-ai-edge/litert-samples/releases/tag/minicpm-o-5.5-v0.1.0)
    includes the standalone `minicpm-o` command (no build and no `litert serve`
    required).
-   **Serve it:** the same [package](plugin/README.md) also registers a plugin
    for `litert serve`, which exposes an OpenAI-compatible API when `litert-cli`
    is installed.
-   **Change it:** the rest of this page is about the runtime in `runner/`.

The [model file](https://huggingface.co/litert-community/MiniCPM-o-5_5) was
converted with [LiteRT Torch](https://github.com/google-ai-edge/litert-torch).

## Run Inference with `minicpm_o_5_5_runner`

```bash
# Text + Image + Audio -> Text
bazel run --config=omni -c opt //models/openbmb/minicpm_o_5_5/runner:minicpm_o_5_5_runner -- \
  --model_name=minicpm-o-5.5 \
  --model_path=/path/to/minicpm_o_5_5.litertlm \
  --image_path=/path/to/image.jpg \
  --audio_path=/path/to/audio.wav \
  --text="Describe the image and respond to the audio." \
  --generate_audio=false

# Text -> Text + 24 kHz Speech WAV
bazel run --config=omni -c opt //models/openbmb/minicpm_o_5_5/runner:minicpm_o_5_5_runner -- \
  --model_name=minicpm-o-5.5 \
  --model_path=/path/to/minicpm_o_5_5.litertlm \
  --text="Hello! Please introduce yourself briefly." \
  --generate_audio=true \
  --output_path=/tmp/reply.wav
```

Registered `OmniRegistry` model names (also auto-inferred from `.litertlm`
filenames): `minicpm-o-5.5`, `openbmb/MiniCPM-o-5_5`, `minicpm_o_5_5`,
`minicpmo-5.5`, `minicpmo5.5`.

## Architecture & `.litertlm` Bundle Sections

| Section                  | Architecture                      | Key Specs                         |
| :----------------------- | :-------------------------------- | :-------------------------------- |
| `tf_lite_llm_backbone`   | Hybrid Qwen3.5-MoE (35B total /   | 40 layers (30 Gated DeltaNet + 10 |
:                          : ~3B active)                       : GQA), `hidden_size=2048`,         :
:                          :                                   : `vocab_size=248168`, 256 experts  :
:                          :                                   : top-8 + gated shared expert       :
:                          :                                   : (`tfl.custom "moe"`)              :
| `tf_lite_text_embedder`  | External token embedding          | `[248168, 2048]`                  |
| `tf_lite_vision_encoder` | MiniCPM-V 4.7 SigLIP +            | 27 layers (`1152`), 2x2 window    |
:                          : `vit_merger` + `resampler.mlp.0`  : attention merger after layer 6 +  :
:                          :                                   : 2x2 MLP downsample (16x           :
:                          :                                   : compression, `448x448 -> 64`      :
:                          :                                   : tokens)                           :
| `tf_lite_audio_encoder`  | Whisper-medium + 2-layer MLP      | 24 layers (`1024`), 80 mel bins,  |
:                          : projector                         : 5x avg-pool -> `2048`             :
| `tf_lite_tts_projector`  | Token-only TTS text embedding     | `tts.emb_text` (`248144 -> 768`), |
:                          : (`use_llm_hidden_state=false`)    : `audio_bos=248100`,               :
:                          :                                   : `text_eos=248101`                 :
| `tf_lite_tts_decoder`    | Autoregressive Llama TTS decoder  | 20 layers (`768`, 12 heads),      |
:                          :                                   : `6562` audio codes                :
| `tf_lite_audio_vocoder`  | CosyVoice2 Causal Token2Wav (Flow | `24 kHz` mono PCM output          |
:                          : DiT + Causal HiFT)                :                                   :
| `Any2AnyMetadataProto`   | `litert.lm.proto.Any2AnyMetadata` | Packs                             |
:                          :                                   : `litert.lm.proto.MiniCpmO5_5` in  :
:                          :                                   : `any2any_model_type.custom_model` :
| `HF_Tokenizer_Zlib`      | Compressed Hugging Face           | Qwen3.5 + MiniCPM-o 5.5 control   |
:                          : `tokenizer.json`                  : tokens                            :

## Directory Layout

```text
models/openbmb/minicpm_o_5_5/
├── README.md                              # This file
├── runner/
│   ├── BUILD                              # Proto, stage cc_library, runner, and cc_test targets
│   ├── minicpm_o_5_5.proto                # MiniCpmO5_5 protobuf schema (custom_model = 100)
│   ├── minicpm_o_5_5_model_config.{h,cc}  # Default constants, C++ config struct, and validation
│   ├── io_types.h                         # Shared inter-stage I/O structs
│   ├── text_stage.{h,cc}                  # HF tokenization and external token embedding stage
│   ├── vision_stage.{h,cc}                # SigLIP + window merger + resampler vision stage
│   ├── audio_stage.{h,cc}                 # Whisper-medium + 5x avg-pool audio encoder stage
│   ├── frontend_stage.{h,cc}              # Multimodal prompt framing and input embedding assembly
│   ├── llm_stage.{h,cc}                   # Hybrid Qwen3.5-MoE prefill/decode stage
│   ├── tts_stage.{h,cc}                   # Autoregressive Llama TTS acoustic token stage
│   ├── vocoder_stage.{h,cc}               # CosyVoice2 Causal Token2Wav 24 kHz vocoder stage
│   ├── minicpm_o_5_5_factory.{h,cc}       # ModelResources loading and stage wiring
│   ├── minicpm_o_5_5.cc                   # Metadata unpack, session lease, OmniRegistry registration
│   ├── minicpm_o_5_5_test_utils.{h,cc}    # Synthetic .litertlm helpers for hermetic tests
│   ├── minicpm_o_5_5_test.cc              # Stage, factory, and OmniEngine integration tests
│   └── minicpm_o_5_5_runner_test.cc       # In-process runner and CLI binary E2E tests
├── plugin/                                # Python package with the demos and a `litert serve` plugin
└── examples/
    ├── README.md                          # Quick start, and how to write a demo
    ├── omni_client/                       # Runs the model for all demos, directly or with a server
    ├── chat/                              # Chat in the terminal
    ├── screen_assistant/                  # Questions about the screen
    └── chrome_agent/                      # Google Chrome by voice
```

## Hermetic Verification

```bash
# C++ stage, factory, integration, and binary runner tests (synthetic weights)
bazel test --config=omni //models/openbmb/minicpm_o_5_5/runner:all
```
