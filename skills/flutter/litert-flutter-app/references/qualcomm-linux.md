# Qualcomm Linux boards (Arduino VENTUNO Q): your own Flutter app

Distilled from `samples/platforms/qualcomm/ventuno/README.md`.

## The board

| | |
|---|---|
| SoC | Qualcomm Dragonwing IQ8 (QCS8275): 4x Cortex-A78C + 4x Cortex-A55 |
| GPU | Adreno 623, Vulkan through Mesa (turnip) |
| NPU | Hexagon V75 |
| Memory | 16 GB (about 15 GB visible to Linux) |
| System | Ubuntu 24.04, glibc 2.39 (the board's own image; the kernel must expose `/dev/fastrpc-cdsp`) |

## Prerequisites

About 18 GB free; a USB camera as `/dev/video*` (or a phone as a network camera); a USB speakerphone or a microphone
and speaker.

```sh
dpkg --print-architecture                 # arm64
sudo apt update
sudo apt install --allow-downgrades libasound2t64/noble-updates libasound2-dev/noble-updates
sudo apt install -y git curl unzip xz-utils clang cmake ninja-build pkg-config lld \
  libgtk-3-dev liblzma-dev libstdc++-12-dev libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  libasound2-dev libturbojpeg python3-venv libvulkan1 vulkan-tools pulseaudio-utils \
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good qcom-fastrpc1
sudo usermod -aG fastrpc "$USER"          # then log out and back in
vulkaninfo --summary | grep deviceName     # expect Adreno623
```

The first ALSA line takes ALSA and its headers from Ubuntu: the board's Arduino repository has a newer ALSA without
headers. After logging in again `ls -l /dev/fastrpc-cdsp /dev/dma_heap/system` must list both and `groups` must include
`fastrpc`. Install Flutter from Git with `--branch <version>`.

## Project settings

- Enable the Qualcomm NPU stack in `pubspec.yaml`, under `litertlm_dart` (the package that runs the build hook; the
  older `flutter_edge_ai_litertlm:` key now fails the build):

  ```yaml
  hooks:
    user_defines:
      litertlm_dart:
        qualcomm_npu: true
  ```

- On Linux arm64 the build reads Qualcomm's NPU libraries out of Qualcomm's public QAIRT SDK zip (under Qualcomm's
  licence). If the build cannot download it, fetch the zip once and add `qualcomm_npu_qairt_zip: /path/to/the.zip`
  next to `qualcomm_npu: true`.
- Build on the board: `NO_XIPH_LIBS=1 flutter build linux --release`.

## Model file

| File | Runs on |
|---|---|
| `gemma-4-E2B-it_Qualcomm_QCS8275.litertlm` (2.72 GB) | NPU (Hexagon V75), its vision and audio towers too |
| `gemma-4-E2B-it.litertlm` (alternative) | CPU or GPU (Adreno 623); towers on the CPU |

From https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm (no login):

```sh
mkdir -p ~/litert-demos/models
wget -c -P ~/litert-demos/models https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it_Qualcomm_QCS8275.litertlm
```

Verify the size or checksum. NPU builds are compiled per chip: an NPU build for another chip fails to load here. Don't
use the package catalog's `LiteRtLmModels.gemma4E2bIt.npuQcs8275` or `npuSm8750`: they are pinned at an old revision
of files no longer offered; download the file above.

## Backend expectations

- The QCS8275 file runs on the NPU only: offer nothing else for it (read `isCompiledForNpu` with the plugin). For the
  GPU or CPU use the generic file. The reference app starts with tools off for the NPU build: that is the app's own
  default; the packages do not turn tools off.
- Offer the NPU only where `libcdsprpc.so.1` opens and `/dev/fastrpc-cdsp` is accessible; otherwise say why.
- Detector on the GPU (Adreno 623, WebGPU on Vulkan); CPU by choice.
- The reference app runs embeddings, speech to text and text to speech on the CPU.

## Checks and troubleshooting

| Symptom | Fix |
|---|---|
| NPU not offered: "not accessible to this user" | `sudo usermod -aG fastrpc "$USER"`, log out and in |
| NPU not offered: `libcdsprpc.so.1 did not open` | `sudo apt install qcom-fastrpc1` |
| NPU not offered: no `/dev/fastrpc-cdsp` | the kernel exposes no compute DSP: use the board's own Ubuntu image |
| GPU and CPU greyed out for the QCS8275 file | compiled for the NPU: use the generic file for GPU or CPU |
| Build stops reading the QAIRT zip | no network to Qualcomm: set `qualcomm_npu_qairt_zip` (above) |
| An NPU build for another chip fails to load | use `gemma-4-E2B-it_Qualcomm_QCS8275.litertlm` on this board |
| `libasound2-dev : Depends: libasound2t64 (= ...)` | install both from Ubuntu first (ALSA line above) |
| `ALSA_LIBRARY` NOTFOUND / `alsa/asoundlib.h` not found | `libasound2-dev` missing: run the ALSA line again |
| `flutter build linux` fails linking `libFLAC` / `libvorbis` | the app uses `flutter_soloud`: build with `NO_XIPH_LIBS=1` |
| `CMake Warning ... flutter_litert: no native runtime is available for linux-arm64` | nothing to fix |
| `file INSTALL cannot copy file ... Permission denied` | `rm -r build/linux`, rebuild |
| `pactl did not run` | `sudo apt install pulseaudio-utils` |
| No camera picture | use a phone as a network camera |

Full steps: https://github.com/google-ai-edge/litert-samples/tree/main/samples/platforms/qualcomm/ventuno
