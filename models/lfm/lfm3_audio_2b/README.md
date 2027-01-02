# LFM3-Audio 2B

Model recipes, conversion scripts, instructions, and utilities for LFM3-Audio-2B, Liquid AI's audio model: text or speech in, text, speech or both out ([LiquidAI/LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B)).

- [`converted/`](converted/): the CPU and GPU file of litert-community/LFM3-Audio-2B-LiteRT, and the speech output graphs.
- [`google_tensor_g6/`](google_tensor_g6/): a bundle for the Google Tensor G6 NPU (`SocModel.TENSOR_G6`), text and speech in, text out, compiled with your own Tensor SDK access.
- [`qualcomm_sm8850/`](qualcomm_sm8850/): a bundle for the Qualcomm SM8850 NPU, from the same export.
- [`speech/`](speech/): NPU-clean speech output subgraph exporter (`frame_embed`, `depth_proj`, `depth_pass`, `codec_decoder_f12`) for CPU, Google Tensor G6, and Qualcomm SM8850 (shared by LFM3-Audio-2B and LFM3-Omni-2B).
