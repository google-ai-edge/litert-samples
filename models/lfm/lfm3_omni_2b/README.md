# LFM3-Omni 2B

Model recipes, conversion scripts, instructions, and utilities for LFM3-Omni-2B, Liquid AI's multimodal model: text, images or speech in, text or speech out ([LiquidAI/LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B)).

- [`google_tensor_g6/`](google_tensor_g6/): a bundle for the Google Tensor G6 NPU (`SocModel.TENSOR_G6`), text, one image and speech in, text out, compiled with your own Tensor SDK access.
- [`qualcomm_sm8850/`](qualcomm_sm8850/): a bundle for the Qualcomm SM8850 NPU, from the same export (plus optional speech output subgraphs via `../lfm3_audio_2b/speech/`).
