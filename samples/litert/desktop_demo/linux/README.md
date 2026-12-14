# What the desktop sample measured on Linux

Measurements of [the desktop sample](../README.md) on Linux.

**Act 4**, the bundled meeting, thinking on, on a cloud machine with an NVIDIA A100 (40 GB, Ubuntu),
`flutter_edge_ai_litertlm` 1.23.0:

| Model | Processor | Follow-ups done | Rules kept | Calls | Run | Decode |
|---|---|---|---|---|---|---|
| 26B A4B (GPU file) | NVIDIA A100 (Vulkan), 32K window | 12 of 12 | 4 of 4 | 13 | 2.6 min (load 41 s) | 35 tok/s |
