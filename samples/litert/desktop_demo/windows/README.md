# What the desktop sample measured on Windows

Measurements of [the desktop sample](../README.md) on Windows x64.

Intel Core Ultra X7 358H (Panther Lake, Arc B390, 64 GB), Windows 11, `flutter_edge_ai_litertlm` 1.20.1, profile
builds in the desktop session.

**Act 1**, Gemma 4 12B, all three engines loaded in one process (`MAX_TOKENS=4096`), the default prompt (70 tokens
in, about 190 out), second sweep:

| Backend | Load | Time to first token | Decode |
|---|---|---|---|
| CPU | 12.1 s | 2.7 s | 8.7 tok/s |
| GPU (DirectX 12) | 10.0 s | 0.83 s | 14.2 tok/s |
| NPU (Intel's build) | 16.0 s | 0.46 s | 13.1 tok/s |

**Act 2**, the 7.3K-token transcript and "What cost centre code did finance assign, who said it, and at what
timestamp?":

| Engine | Window | Transcript in | First token of the answer | Answer |
|---|---|---|---|---|
| 12B, NPU | 32K | 19.3 s | 0.44 s | correct, with the cited line, 13.3 tok/s |
| 12B, GPU | 16K | 27.8 s | 0.98 s | correct, with the cited line, 13.1 tok/s |
| E2B, NPU (the mobile model) | 4K | refused: `7267 >= 4096` | — | — |

**Act 3**, the 12B commentating (1280×720, calibrated to a 60 fps budget: 896 m draw distance, vegetation ×5.5,
render scale 2.5, about 50K instances). The commentator's solo speed with the scene at its lightest is 10.6 tok/s
on the GPU and 10.7 on the NPU:

| Commentator | Scene | Commentator speed | First token |
|---|---|---|---|
| off | 54.8 fps | — | — |
| GPU | 51.9 fps | **4.9 tok/s, 46 % of its solo speed** | 7.9 s |
| NPU | 55.5 fps | 12.0 tok/s, all of it | 1.5 s |

On the GPU the scene and the model share the iGPU, and both lose: the frame rate drops and the model runs at half
speed. On the NPU the scene keeps its frame rate and the model its speed.

**Act 4**, the bundled meeting, thinking on; the GPU row ran on `flutter_edge_ai_litertlm` 1.23.0:

| Model | Processor | Follow-ups done | Rules kept | Calls | Run | Decode |
|---|---|---|---|---|---|---|
| 26B A4B (Intel's build) | Panther Lake NPU | 13 of 13 | 4 of 4 | 14 | 5.7 min (load 20 s) | 17 tok/s |
| 12B (Intel's build) | Panther Lake NPU | 9 of 9 | 4 of 4 | 12 | 6.7 min (load 15 s) | 13 tok/s |
| 26B A4B (GPU file) | Panther Lake GPU (Arc B390), 16K window | 9 of 9 | 4 of 4 | 10 | 3.2 min (load 38 s) | 22 tok/s |
