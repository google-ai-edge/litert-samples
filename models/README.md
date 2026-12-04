# Model recipes

Each directory under `models/<family>/<model>/` is one recipe: the scripts that convert one model to [LiteRT](https://github.com/google-ai-edge/litert) or [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM), the checks that verify the result, and a README that records the toolchain, the steps and the results. The [model list](#model-list) at the end names every recipe with its published weights.

## How to use the models

A recipe produces one of three kinds of artifact; the **Artifact** column of the model list says which.

**`.litertlm` bundle (LLMs)**: runs on the [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) engine.

- Terminal: `pip install litert-lm`, then `litert-lm run model.litertlm --prompt "..."`.
- Apps: [PhotoTalk](../samples/litert/phototalk_sample_app/) (Android) and the [Qualcomm LLM chatbot](../samples/litert/qualcomm/llm_chatbot_npu/) (Android, NPU) under `samples/litert/`, and the samples under [`samples/litert_lm/`](../samples/litert_lm/).

**`.tflite` graphs (vision, audio, diffusion)**: run through the LiteRT CompiledModel API.

- Python: `pip install ai-edge-litert`. Apps: [`samples/litert/`](../samples/litert/) has the host code in Kotlin, Swift, Python and C++.
- Two recipes have their own app: [image generation](../samples/litert/image_generation/) runs Bonsai Image 4B, [text to speech](../samples/litert/text_to_speech_lm/) runs Qwen3-TTS.

**Tensor API program**: the graph is written in C++ with the [LiteRT Tensor API](https://github.com/google-ai-edge/LiteRT/tree/main/tensor), with no converter. Each `tensor_api/` directory is a complete program; its README has the Bazel build and run commands.

[LiteRT-CLI](https://github.com/google-ai-edge/LiteRT-CLI) (`litert`) downloads, converts, quantizes, runs and benchmarks models from one command.

Each model page (for example [`minicpm/minicpm5_2b/`](minicpm/minicpm5_2b/), [`bonsai/bonsai_image_4b/`](bonsai/bonsai_image_4b/) and [`qwen/qwen3_tts/`](qwen/qwen3_tts/)) has the same sections in the same order: Run, Which file, a section for the model's own switches (Thinking, for MiniCPM5-2B; Steps and seed, for Bonsai Image 4B; Language and voice, for Qwen3-TTS), Python, Android and iOS, Serve (`.litertlm` bundles only), Tested on, Conversion, References. The commands are the standard LiteRT-LM tools, or the model's own host script, with the model's file names filled in; a new model page copies the sections, and only the file names, the switches and the numbers change.

## Where to find examples

- [`samples/litert/`](../samples/litert/): CompiledModel API apps: speech recognition, text to speech, image generation, image segmentation and classification, PhotoTalk, Qualcomm NPU.
- [`samples/litert_interpreter/`](../samples/litert_interpreter/): Interpreter API apps for Android, iOS and Python: image classification, object detection, segmentation, audio classification.
- [`samples/litert_lm/`](../samples/litert_lm/): LiteRT-LM engine samples.
- [`samples/end_to_end/`](../samples/end_to_end/): a full pipeline from conversion to on-device classification (ImageNet).
- [`samples/web_demos/`](../samples/web_demos/) and [`samples/tensor_api_playground/`](../samples/tensor_api_playground/): browser demos; live at [google-ai-edge.github.io/litert-samples](https://google-ai-edge.github.io/litert-samples/).

## How to convert

- [conversion.md](conversion.md): the step-by-step guide from a Hugging Face checkpoint to a verified `.litertlm` bundle or `.tflite` graph. Read it before converting a new model; the recipes below are its worked examples.
- [`skills/`](../skills/): the same procedure as agent skills. [`litert-conversion-workflow`](../skills/litert-conversion-workflow/) covers LLM and VLM checkpoints; [`gpu-clean-conversion`](../skills/gpu-clean-conversion/), [`accuracy-safe-quantization`](../skills/accuracy-safe-quantization/) and [`on-device-verification`](../skills/on-device-verification/) cover `.tflite` models.
- A new recipe follows the directory layout in [conversion.md §9](conversion.md#9-publish): export, verification and repair as separately re-runnable scripts, plus a README with the versions and the gate results.

## Model list

| Recipe | Task | Artifact | Source model | Converted weights |
|---|---|---|---|---|
| [`minicpm/minicpm5_2b/`](minicpm/minicpm5_2b/) | Chat LLM with optional thinking (MiniCPM5-2B, 2.5B); runs on the CPU and GPU backends | `.litertlm` | [openbmb/MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) | [litert-community/MiniCPM5-2B](https://huggingface.co/litert-community/MiniCPM5-2B) |
| [`hunyuan/hy_mt2_1_8b/`](hunyuan/hy_mt2_1_8b/) | Translation LLM (Hy-MT2-1.8B, 33 languages); runs on the CPU and GPU backends | `.litertlm` | [tencent/Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) | [litert-community/Hy-MT2-1.8B](https://huggingface.co/litert-community/Hy-MT2-1.8B) |
| [`lfm/lfm2_5_audio/`](lfm/lfm2_5_audio/) | Any-to-any speech and text model (LFM2.5-Audio-1.5B, LiteRT Omni): out-of-tree C++ runner (`--config=omni`) and `export_hf` `ModelExtension` exporter for ASR, text chat, and interleaved speech synthesis | `.litertlm` | [LiquidAI/LFM2.5-Audio-1.5B](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B) | |
| [`omnigen/omnigen2/`](omnigen/omnigen2/) | Text-to-image FlowMatch diffusion model (OmniGen2, LiteRT Omni): out-of-tree C++ runner (`--config=omni`) and `export_hf` `ModelExtension` exporter for 256×256 text-to-image generation (`Qwen2.5-VL-3B-Instruct` + sharded 32-layer DiT + VAE) | `.litertlm` | [OmniGen2/OmniGen2](https://huggingface.co/OmniGen2/OmniGen2) | |
| [`tongyi/z_image_turbo/`](tongyi/z_image_turbo/) | Text-to-image FlowMatch diffusion model (Z-Image-Turbo, 6B S3-DiT, LiteRT Omni): out-of-tree C++ runner (`--config=omni`) and `export_hf` `ModelExtension` exporter for 8-step 256×256 text-to-image generation (`Qwen3-4B` + sharded 30-layer S3-DiT + VAE) | `.litertlm` | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | |
| [`deepseek/janus_pro/`](deepseek/janus_pro/) | Any-to-any multimodal understanding and image generation model (DeepSeek Janus-Pro 1B, LiteRT Omni): out-of-tree C++ runner (`--config=omni`) and `export_hf` `ModelExtension` exporter for VQA and 384×384 text-to-image generation | `.litertlm` | [deepseek-ai/Janus-Pro-1B](https://huggingface.co/deepseek-ai/Janus-Pro-1B) | |
| [`cosmos/cosmos3_edge/`](cosmos/cosmos3_edge/) | Any-to-any Mixture-of-Transformers multimodal understanding and text-to-image model (NVIDIA Cosmos3-Edge, LiteRT Omni): out-of-tree C++ runner (`--config=omni`) and `export_hf` `ModelExtension` exporter for VLM understanding and 256×256 single-frame image generation | `.litertlm` | [nvidia/Cosmos3-Edge](https://huggingface.co/nvidia/Cosmos3-Edge) | |
| [`voxtral/voxtral_mini_4b_realtime/`](voxtral/voxtral_mini_4b_realtime/) | Real-time causal streaming speech-to-text model (Mistral Voxtral-Mini-4B-Realtime-2602, LiteRT Omni): out-of-tree C++ runner (`--config=omni`) and `export_hf` `ModelExtension` exporter for multilingual streaming ASR across 13 languages | `.litertlm` | [mistralai/Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | |
| [`lfm/lfm3_1_7b/`](lfm/lfm3_1_7b/) | Chat LLM with optional thinking for local agents (LFM3-1.7B, a short-convolution and attention hybrid); runs on the CPU and GPU backends | `.litertlm` | [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | [litert-community/LFM3-1.7B-LiteRT](https://huggingface.co/litert-community/LFM3-1.7B-LiteRT) |
| [`lfm/lfm3_audio_2b/`](lfm/lfm3_audio_2b/) | Audio LLM: speech or text in, text out through LiteRT-LM, and speech out through four graphs and a host loop (LFM3-Audio-2B, the LFM3 decoder with an audio encoder); runs on the CPU and GPU backends | `.litertlm`, `.tflite` | [LiquidAI/LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B) | [litert-community/LFM3-Audio-2B-LiteRT](https://huggingface.co/litert-community/LFM3-Audio-2B-LiteRT) |
| [`lfm/lfm3_vl_2b/`](lfm/lfm3_vl_2b/) | Vision-language model with optional thinking (LFM3-VL-2B: an LFM3 text decoder, a 164M vision encoder and a projector); text and images, runs on the CPU and GPU backends | `.litertlm` | [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) | [litert-community/LFM3-VL-2B-LiteRT](https://huggingface.co/litert-community/LFM3-VL-2B-LiteRT) |
| [`smollm/smollm3_3b/`](smollm/smollm3_3b/) | Chat LLM that thinks before it answers by default (SmolLM3-3B, no rotary embedding on every fourth layer); runs on the CPU and GPU backends | `.litertlm` | [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | [litert-community/SmolLM3-3B](https://huggingface.co/litert-community/SmolLM3-3B) |
| [`vibethinker/vibethinker_3b/`](vibethinker/vibethinker_3b/) | Math and reasoning LLM that thinks before it answers (VibeThinker-3B, the Qwen2 architecture); runs on the CPU and GPU backends | `.litertlm` | [WeiboAI/VibeThinker-3B](https://huggingface.co/WeiboAI/VibeThinker-3B) | [litert-community/VibeThinker-3B](https://huggingface.co/litert-community/VibeThinker-3B) |
| [`ministral/ministral_3_3b_instruct_2512/`](ministral/ministral_3_3b_instruct_2512/) | Chat LLM, text only (Ministral-3-3B-Instruct-2512: the text decoder of a vision-language checkpoint); runs on the CPU and GPU backends | `.litertlm` | [mistralai/Ministral-3-3B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) | [litert-community/Ministral-3-3B-Instruct-2512](https://huggingface.co/litert-community/Ministral-3-3B-Instruct-2512) |
| [`qwen/qwen2_5_coder_1_5b_instruct/`](qwen/qwen2_5_coder_1_5b_instruct/) | Code LLM (Qwen2.5-Coder-1.5B-Instruct); runs on the CPU and GPU backends | `.litertlm` | [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) | [litert-community/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/litert-community/Qwen2.5-Coder-1.5B-Instruct) |
| [`nemotron/nemotron_3_nano_4b/`](nemotron/nemotron_3_nano_4b/) | Reasoning LLM (Nemotron-3-Nano-4B, a Mamba2-attention hybrid); runs on the CPU backend, and on GPU with `--cache no` | `.litertlm` | [nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) | [litert-community/Nemotron-3-Nano-4B](https://huggingface.co/litert-community/Nemotron-3-Nano-4B) |
| [`bonsai/bonsai_image_4b/`](bonsai/bonsai_image_4b/) | Text to image (Bonsai Image 4B, diffusion); three graphs and a Python host loop | `.tflite` | [prism-ml/bonsai-image-ternary-4B-unpacked](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-unpacked) | [litert-community/Bonsai-Image-ternary-4B](https://huggingface.co/litert-community/Bonsai-Image-ternary-4B) |
| [`qwen/qwen3_tts/`](qwen/qwen3_tts/) | Text to speech (Qwen3-TTS 0.6B); three graphs and host tables, plus a Tensor API version | `.tflite`, Tensor API | [Qwen/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) | [litert-community/Qwen3-TTS-12Hz-0.6B-Base](https://huggingface.co/litert-community/Qwen3-TTS-12Hz-0.6B-Base) |
| [`sam3/sam3_image/converted/`](sam3/sam3_image/converted/) | Detection and segmentation from a text prompt (SAM 3); three GPU-resident graphs | `.tflite` | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | [mlboydaisuke/SAM3-LiteRT](https://huggingface.co/mlboydaisuke/SAM3-LiteRT) |
| [`wav2vec2/wav2vec2_kws/`](wav2vec2/wav2vec2_kws/) | Keyword spotting (wav2vec2); two graphs | `.tflite` | [superb/wav2vec2-base-superb-ks](https://huggingface.co/superb/wav2vec2-base-superb-ks) | [litert-community/wav2vec2-keyword-spotting](https://huggingface.co/litert-community/wav2vec2-keyword-spotting) |
| [`zipformer/zipformer_ctc/`](zipformer/zipformer_ctc/) | Speech recognition (Zipformer-medium CR-CTC); one graph | `.tflite` | [Zengwei/icefall-asr-librispeech-zipformer-medium-cr-ctc-20241018](https://huggingface.co/Zengwei/icefall-asr-librispeech-zipformer-medium-cr-ctc-20241018) | [litert-community/Zipformer-medium-CR-CTC-LiteRT](https://huggingface.co/litert-community/Zipformer-medium-CR-CTC-LiteRT) |
| [`gliner/gliner2_5_small/`](gliner/gliner2_5_small/) | Entity extraction with fixed labels (GLiNER2.5 Small); one graph per window size, plus host preprocessing and decoding | `.tflite` | [fastino/gliner2.5-small-v1](https://huggingface.co/fastino/gliner2.5-small-v1) | [litert-community/GLiNER2.5-Small-LiteRT](https://huggingface.co/litert-community/GLiNER2.5-Small-LiteRT) |
| [`sam2/sam2_hiera_tiny_video/tensor_api/`](sam2/sam2_hiera_tiny_video/tensor_api/) | Video tracking (SAM 2.1 Hiera-Tiny) | Tensor API | | |
| [`llada/llada_8b/tensor_api/`](llada/llada_8b/tensor_api/) | Denoise step of a diffusion language model (LLaDA-8B) | Tensor API | | |
| [`qwen/qwen2_5_vl_72b/tensor_api/`](qwen/qwen2_5_vl_72b/tensor_api/) | Vision-language model (Qwen2.5-VL-72B-Instruct, 72B): the int4 text decoder written with the Tensor API, one 448 × 448 picture; checked on the GPU of a 128 GB Mac | `.litertlm`, Tensor API | [Qwen/Qwen2.5-VL-72B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct) | [litert-community/Qwen2.5-VL-72B-Instruct-LiteRT](https://huggingface.co/litert-community/Qwen2.5-VL-72B-Instruct-LiteRT) |
| [`gemma/gemma3/`](gemma/gemma3/), [`gemma/gemma4/`](gemma/gemma4/) | Reserved for the Gemma recipes | | | |
