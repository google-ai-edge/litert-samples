# What the desktop sample measured on macOS

Measurements of [the desktop sample](../README.md) on Macs with Apple silicon.

**Act 2.** On a Mac (M4 Pro, 24 GB) the 12B on Metal at a 16K window takes the transcript in 33.8 s and answers
correctly.

**Act 4**, the bundled meeting, thinking on, on a Mac mini (M5 Pro, 64 GB, macOS 27), `flutter_edge_ai_litertlm`
1.23.0:

| Model | Processor | Follow-ups done | Rules kept | Calls | Run | Decode |
|---|---|---|---|---|---|---|
| 26B A4B (GPU file) | M5 Pro GPU (Metal), 32K window | 8 of 8 | 4 of 4 | 9 | 1.7 min (load 13 s) | 46 tok/s |

**The Neural Engine**, Acts 1, 2 and 3: a Mac mini (M5 Pro, 64 GB), macOS 27.0.1, `flutter_edge_ai_litertlm`
1.24.0-dev.20261211, Gemma 4 E2B on every lane, the Core AI files on the Neural Engine with multi-token prediction.
The first load of a Core AI file specializes it for the chip: 29 s for the 4K file, 2.6 min for the 32K one; later
loads take 5 to 6 s.

| Backend | Load | Time to first token | Decode |
|---|---|---|---|
| CPU | 2.2 s | 0.31 s | 29 tok/s |
| GPU (Metal) | 1.7 s | 0.035 s | 125 tok/s |
| NPU (Neural Engine) | 29 s (the first load) | 0.16 s | 63 tok/s |

| Engine | Window | Transcript in | Answer |
|---|---|---|---|
| E2B, Neural Engine (the 32K file) | 32K | 1.7 s | correct, with the cited line, 67 tok/s |
| E2B, Neural Engine (the 4K file) | 4K | refused: `7267 >= 4096` | — |

| Commentator | Scene | Commentator speed |
|---|---|---|
| off | 52 fps | — |
| GPU | 52 fps | 84 tok/s |
| NPU (Neural Engine) | 59 fps | 64 tok/s |

On its own the GPU decodes E2B twice as fast as the Neural Engine. Next to the scene the Neural Engine wins: with
the commentator there the scene ran at 59 fps, with the commentator on the GPU at 52.
