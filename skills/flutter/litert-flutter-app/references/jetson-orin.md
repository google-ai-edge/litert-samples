# NVIDIA Jetson Orin: your own Flutter app

Distilled from `samples/platforms/nvidia/README.md`.

## Contents

- Which boards, prerequisites, project settings
- Model file, backends, troubleshooting

## Which Jetsons

| Board | System | Verdict |
|---|---|---|
| Orin Nano 8 GB / Super, Orin NX, AGX Orin | JetPack 6 (L4T R36, Ubuntu 22.04) or newer | expected to work |
| Orin Nano 4 GB | JetPack 6 | may need swap to build; Gemma 4 E2B alone takes about 3.3 GB of RAM, so expect the GPU load to fail for memory |
| Any Orin on JetPack 5 (Ubuntu 20.04) | | does not work: the runtime needs a newer glibc; flash JetPack 6 |
| Jetson Nano (2019), TX2, Xavier | JetPack 4/5 | does not work |

## Prerequisites

- NVMe SSD with about 15 GB free; a USB webcam (or a phone as a network camera; CSI ports are not supported by the
  sample); a USB speakerphone (the Orin Nano developer kit has no audio jack).
- Check the system and install packages:

```sh
cat /etc/nv_tegra_release                 # R36 or newer = JetPack 6 or newer
dpkg --print-architecture                 # arm64
sudo apt install -y git curl unzip xz-utils clang cmake ninja-build pkg-config lld \
  libgtk-3-dev liblzma-dev libstdc++-12-dev libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  libasound2-dev libturbojpeg libunwind-dev python3-venv \
  libvulkan1 vulkan-tools pulseaudio-utils gstreamer1.0-plugins-base gstreamer1.0-plugins-good
vulkaninfo --summary | grep deviceName     # expect the NVIDIA Tegra Orin GPU
```

`libunwind-dev` is named on purpose: on Ubuntu 22.04 an LLVM `libunwind-*-dev` package also provides that name and apt
may keep the LLVM one. If `vulkaninfo` lists only `llvmpipe`, the NVIDIA Vulkan driver is missing:
`dpkg -S nvidia_icd.json` names the L4T package to `apt install --reinstall`.

Power: pick the highest mode (`sudo nvpmodel -q` shows the current one; Orin Nano Super MAXN SUPER is
`sudo nvpmodel -m 2`, Orin NX / AGX Orin MAXN is `sudo nvpmodel -m 0`); `sudo jetson_clocks` fixes the clocks until
reboot. Install Flutter from Git with `--branch <version>`.

## Project settings

- `NO_XIPH_LIBS=1 flutter build linux --release` on the board (codec libraries of the audio player exist only for
  x64). The first build downloads the LiteRT-LM runtime for Linux arm64 from GitHub.
- No NPU on a Jetson.

## Model file

`gemma-4-E2B-it.litertlm` (2.6 GB) from https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm, no login:
`wget -c -P ~/litert-demos/models <url>`; verify size or checksum.

## Backend expectations

- Chat model: GPU (LiteRT's WebGPU accelerator on Vulkan) or CPU; towers on the CPU. The GPU shares the board's RAM:
  on an 8 GB board close the browser and other apps before loading Gemma.
- Detector: GPU; CPU only when the user chooses it (in the settings, or with **Run detector on CPU** after a failed GPU
  load), never on its own.
- The first GPU start is slow (programs compiled once, then cached). Run a self-test twice: the first run compiles.
- A report that names `llvmpipe` or `SOFTWARE` as the adapter means no GPU. Expect the Tegra GPU with `backend=Vulkan`.
- If a model cannot load on the GPU, say so and offer the CPU; never switch on its own.

## Checks and troubleshooting

| Symptom | Fix |
|---|---|
| `version 'GLIBC_2.34' not found` or `'GLIBCXX_3.4.30' not found` | JetPack 5 or older: flash JetPack 6 |
| `flutter build linux` fails linking `libFLAC` / `libvorbis` | the app uses `flutter_soloud`: build with `NO_XIPH_LIBS=1` |
| `CMake Warning ... flutter_litert: no native runtime is available for linux-arm64` | nothing to fix: the detector uses the LiteRT runtime of the LiteRT-LM bundle |
| `Package 'libunwind', required by 'gstreamer-1.0', not found` | `sudo apt install libunwind-dev`, `rm -r build/linux`, rebuild |
| `file INSTALL cannot copy file ... Permission denied` | `rm -r build/linux`, rebuild |
| Build stops with `Killed` | out of memory: close apps or add swap |
| Report says `llvmpipe` or `SOFTWARE` | NVIDIA Vulkan driver missing (see above), or use the CPU |
| First detector check fails once with `LiteRtLockTensorBuffer ... RuntimeFailure` | start again: the first GPU run compiles programs |
| App closes while loading Gemma on an Orin Nano | out of memory: close apps, run the detector on the CPU, or use the CPU for Gemma |
| "No sound server" / "Microphone unavailable" | `pulseaudio --start` (JetPack 6 uses PulseAudio); install `pulseaudio-utils` |
| No sound from replies | choose the USB speakerphone in Settings > Sound (default may be HDMI or DisplayPort) |
| No camera listed | plug in a USB webcam, or use a phone as a network camera |

Full steps: https://github.com/google-ai-edge/litert-samples/tree/main/samples/platforms/nvidia
